// Small-batch flash attention for quantized (q8_0 / q4_0) KV caches, GQA-grouped.  (v3)
//
// Why: on Ampere, llama.cpp only uses the quantized-KV vector kernel for 1-token batches. A speculative
// verify batch (e.g. 8 tokens) goes to the MMA kernel, which first converts the *whole* K and V cache of
// every layer to f16 and then re-reads it once per pair of query heads. At 164k context that adds ~35 ms
// per verify step. This kernel reads each K/V row of the quantized cache exactly once per KV head: one
// block handles all G query heads x T tokens (G*T <= 64 rows) sharing a KV head, on f16 tensor cores
// (mma.m16n8k16, fp32 accumulate). The KV range is split across blocks (flash-decoding) and merged by a
// combine kernel.
//
// v3: no f16 copy of K/V in shared memory. Raw quantized tiles stream into a 3-slot cp.async ring and
// are decoded straight into mma B fragments. To make each thread's values contiguous bytes, the head
// dimension is permuted: for S = Q K^T the contraction order inside every 16-wide k-step is permuted (Q is
// stored with the same permutation), and for O = P V the output columns inside each warp's 32-wide slice
// are permuted (undone when writing the result).
//
// Requirements (checked by the caller): sm_80+, D == 256, K/V q8_0 or q4_0, f16 mask without head dim
// (16-byte aligned rows), no ALiBi / softcap / sinks, n_tokens*gqa <= 64, n_tokens <= 16, 16-byte aligned
// K/V rows and row strides.
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>
#include <float.h>

namespace gqaq {

constexpr int NW = 8;          // warps per team
constexpr int NT = 32 * NW;    // threads per team
constexpr int BN = 64;         // KV rows per tile
constexpr int MT_MAX = 16;     // max. tokens per launch; the mask rows of a tile ride along with its K tile

enum kv_type { KV_Q8_0 = 0, KV_Q4_0 = 1 };

template <int TYPE> struct kv_traits;
template <> struct kv_traits<KV_Q8_0> { static constexpr int block_bytes = 34; };
template <> struct kv_traits<KV_Q4_0> { static constexpr int block_bytes = 18; };

// A block runs NTEAM independent teams on different KV ranges (separate splits) so that one team's MMA
// phase overlaps the other team's loads and decode. Two teams only fit into shared memory for q4_0 with RP <= 64.
template <int TK, int TV, int RP = 64> struct team_cfg {
    static constexpr int NTEAM = (TK == KV_Q4_0 && TV == KV_Q4_0 && RP <= 64) ? 2 : 1;
    static constexpr int NSLOT = (NTEAM == 2) ? 2 : 3;   // raw tile ring per team: NSLOT-1 items in flight
};

template <int D, int TYPE> struct row_info {
    static constexpr int bytes = (D / 32) * kv_traits<TYPE>::block_bytes;  // bytes of one KV-head row
};

template <int D, int RP, int TK, int TV> struct smem_layout {
    static constexpr int DP      = D + 8;   // padded half row (avoids ldmatrix bank conflicts)
    static constexpr int BNP     = BN + 8;
    static constexpr int RBK     = row_info<D, TK>::bytes;
    static constexpr int RBV     = row_info<D, TV>::bytes;
    static constexpr int kv_bytes = BN * (RBK > RBV ? RBK : RBV);
    // For Q8_0 with RP=64 (G=8, T<=8), MT_SLOT=8 brings smem to 100,352 B <= 99 KiB (101,376 B) on sm_86.
    static constexpr int MT_SLOT = (TK == KV_Q8_0 && RP == 64) ? 8 : MT_MAX;
    static constexpr int slot_bytes = kv_bytes + MT_SLOT * BN * 2;
    static constexpr int NTEAM = team_cfg<TK, TV, RP>::NTEAM;
    static constexpr int NSLOT = team_cfg<TK, TV, RP>::NSLOT;
    static constexpr int off_q    = 0;
    static constexpr int off_team = off_q + RP * DP * 2;
    // per team, relative to its base:
    static constexpr int off_p    = 0;
    static constexpr int off_red  = off_p + RP * BNP * 2;
    static constexpr int off_raw  = off_red + NW * RP * 4;
    static constexpr int team_bytes = off_raw + NSLOT * slot_bytes;
    static constexpr int total    = off_team + NTEAM * team_bytes;
};

__device__ __forceinline__ uint32_t smem_u32(const void * p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float * c, const uint32_t * a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t h2u(half2 h) { return *(uint32_t *) &h; }
__device__ __forceinline__ half2 u2h(uint32_t u) { return *(half2 *) &u; }

// 4 bytes from a 2-byte aligned smem address
__device__ __forceinline__ uint32_t lds4(const char * p) {
    const uint16_t * q = (const uint16_t *) p;
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}

// q8: two signed bytes (b0 low, b1 high of u, other bytes ignored) -> half2(b0, b1) exact
// x ^ 0x80 maps int8 to [0,255]; 0x64XX is the half 1024 + XX
__device__ __forceinline__ half2 i8x2_to_h2(uint32_t u /* already xor'ed with 0x80808080 */, uint32_t sel) {
    const uint32_t h = __byte_perm(u, 0x64646464u, sel);
    return __hsub2(u2h(h), __floats2half2_rn(1152.0f, 1152.0f));
}

// q4: nibbles at bits [0,4) and [16,20) of u -> half2(n0 - 8, n1 - 8)
__device__ __forceinline__ half2 u4x2_to_h2(uint32_t u) {
    const uint32_t h = (u & 0x000F000Fu) | 0x64006400u;
    return __hsub2(u2h(h), __floats2half2_rn(1032.0f, 1032.0f));
}

// async copy of BN rows of one KV head (row stride nb1 bytes) into smem; rows >= n_valid are zero-filled
template <int RB>
__device__ __forceinline__ void load_raw_async(char * raw, const char * src, const int64_t nb1, const int n_valid, const int tid) {
    static_assert(RB % 16 == 0, "cp.async path needs 16-byte rows");
    constexpr int CPR = RB / 16;
    for (int i = tid; i < BN * CPR; i += NT) {
        const int row = i / CPR;
        const int off = (i - row * CPR) * 16;
        const bool ok = row < n_valid;
        const char * s = src + (ok ? row * nb1 + off : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(smem_u32(raw + row * RB + off)), "l"(s), "r"(ok ? 16 : 0));
    }
}

template <int RB>
__device__ __forceinline__ void load_raw_async_sparse(
        char * raw, const char * src, const int64_t nb1,
        const int32_t * sidx, const int kv0, const int n_valid, const int tid) {
    static_assert(RB % 16 == 0, "cp.async path needs 16-byte rows");
    constexpr int CPR = RB / 16;
    for (int i = tid; i < BN * CPR; i += NT) {
        const int row = i / CPR;
        const int off = (i - row * CPR) * 16;
        const bool ok = row < n_valid;
        const int kv_row = ok ? (sidx ? sidx[kv0 + row] : (kv0 + row)) : 0;
        const char * s = src + (ok ? (int64_t) kv_row * nb1 + off : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(smem_u32(raw + row * RB + off)), "l"(s), "r"(ok ? 16 : 0));
    }
}
// barrier for the NT threads of one team (id 0 is __syncthreads)
__device__ __forceinline__ void team_sync(const int team) {
    asm volatile("bar.sync %0, %1;" :: "r"(team + 1), "n"(NT) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

// head-dim permutation for the S contraction: slot s of k-step ks holds element perm_k(ks, s)
__host__ __device__ __forceinline__ int perm_k(int ks, int s) {
    return ks * 16 + 4 * ((s & 7) >> 1) + 2 * (s >> 3) + (s & 1);
}

struct params {
    const char * Q; const char * K; const char * V; const half * mask;
    float * dst; float2 * meta;
    const int32_t * sparse_idx;
    const int32_t * sparse_count;
    const uint8_t * sparse_qmask;
    int sparse_stride;
    float scale;
    int T, H, G, Hkv, n_kv, n_split, tiles_per_split;
    int64_t nb01, nb02, nb03;     // Q strides (bytes)
    int64_t nb11, nb12, nb13;     // K strides
    int64_t nb21, nb22, nb23;     // V strides
    int64_t nb31, nb33;           // mask strides
};

// grid: x = Hkv * n_seq, y = n_split / NTEAM. RP = padded rows (multiple of 16, >= T*G).
template <int D, int RP, int TK, int TV, bool SPARSE = false>
__global__ void __launch_bounds__(NT * team_cfg<TK, TV, RP>::NTEAM, 1) fattn_gqaq(const params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using L = smem_layout<D, RP, TK, TV>;
    constexpr int RT  = RP / 16;          // row tiles
    constexpr int DP  = L::DP;
    constexpr int BNP = L::BNP;
    constexpr int RBK = L::RBK;
    constexpr int RBV = L::RBV;
    constexpr int NTO = 4;                // output n-tiles per warp: 32 columns = one quant block
    static_assert(D == 32 * NW, "each warp owns one 32-wide quant block of the output");
    static_assert(BN == 8 * NW, "one 8-row S tile per warp");
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BBK = kv_traits<TK>::block_bytes;
    constexpr int BBV = kv_traits<TV>::block_bytes;

    constexpr int NTEAM = L::NTEAM;
    constexpr int NSLOT = L::NSLOT;
    constexpr int PD    = NSLOT - 1;      // prefetch distance in items

    const int team = threadIdx.x / NT, tid = threadIdx.x % NT;

    extern __shared__ __align__(16) char smem[];
    half  * Qs   = (half  *)(smem + L::off_q);
    char  * tb   = smem + L::off_team + team * L::team_bytes;
    half  * Ps   = (half  *)(tb + L::off_p);
    float * red  = (float *)(tb + L::off_red);   // [NW][RP]
    char  * raw  = tb + L::off_raw;

    const int warp = tid / 32, lane = tid % 32;
    const int g = lane >> 2, c = lane & 3;
    const int hkv = blockIdx.x % p.Hkv, seq = blockIdx.x / p.Hkv;
    const int R = p.T * p.G;

    const char * Kh = p.K + seq * p.nb13 + hkv * p.nb12;
    const char * Vh = p.V + seq * p.nb23 + hkv * p.nb22;
    const int32_t * sidx = (SPARSE && p.sparse_idx) ? (p.sparse_idx + (int64_t) seq * p.sparse_stride) : nullptr;
    const int n_kv_eff   = SPARSE ? p.sparse_count[seq] : p.n_kv;
    const int n_tiles    = (n_kv_eff + BN - 1) / BN;
    const int tps        = SPARSE ? ((n_tiles + p.n_split - 1) / p.n_split) : p.tiles_per_split;
    const int split      = blockIdx.y * NTEAM + team;
    const int tile0      = split * tps;
    const int tile1      = min(n_tiles, tile0 + tps);
    const int n_items    = 2 * max(0, tile1 - tile0);   // K0 V0 K1 V1 ...

    auto issue = [&](int item) {
        const int tile = tile0 + item / 2;
        const int kv0 = tile * BN;
        char * slot = raw + (item % NSLOT) * L::slot_bytes;
        if constexpr (SPARSE) {
            const int n_val = min(BN, n_kv_eff - kv0);
            if (item & 1) {
                load_raw_async_sparse<RBV>(slot, Vh, p.nb21, sidx, kv0, n_val, tid);
            } else {
                load_raw_async_sparse<RBK>(slot, Kh, p.nb11, sidx, kv0, n_val, tid);
                if (p.sparse_qmask) {
                    half * ms = (half *)(slot + L::kv_bytes);
                    const uint8_t * qm_base = p.sparse_qmask + (int64_t) seq * p.sparse_stride;
                    for (int i = tid; i < p.T * BN; i += NT) {
                        const int t = i / BN, col = i - t * BN;
                        const uint8_t qm = col < n_val ? qm_base[kv0 + col] : 0u;
                        ms[t * BN + col] = ((qm >> t) & 1u) ? __float2half(0.0f) : __float2half(-INFINITY);
                    }
                } else if (p.mask) {
                    half * ms = (half *)(slot + L::kv_bytes);
                    const half * mbase = p.mask + seq * (p.nb33 / 2);
                    const int64_t ms1  = p.nb31 / 2;
                    for (int i = tid; i < p.T * BN; i += NT) {
                        const int t = i / BN, col = i - t * BN;
                        ms[t * BN + col] = col < n_val ? mbase[t * ms1 + (sidx ? sidx[kv0 + col] : (kv0 + col))] : __float2half(-INFINITY);
                    }
                }
            }
        } else {
            if (item & 1) load_raw_async<RBV>(slot, Vh + (int64_t) kv0 * p.nb21, p.nb21, min(BN, p.n_kv - kv0), tid);
            else {
                load_raw_async<RBK>(slot, Kh + (int64_t) kv0 * p.nb11, p.nb11, min(BN, p.n_kv - kv0), tid);
                if (p.mask) {
                    // T rows x BN halves = T x 8 chunks of 16 bytes; columns past n_kv are zero-filled (masked below)
                    char * ms = slot + L::kv_bytes;
                    const char * mbase = (const char *) p.mask + seq * p.nb33 + (int64_t) kv0 * 2;
                    for (int i = tid; i < p.T * (BN / 8); i += NT) {
                        const int t = i / (BN / 8), ch = i - t * (BN / 8);
                        const bool ok = kv0 + ch * 8 < p.n_kv;
                        const char * src = ok ? mbase + t * p.nb31 + ch * 16 : (const char *) p.mask;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(smem_u32(ms + (t * BN + ch * 8) * 2)), "l"(src), "r"(ok ? 16 : 0));
                    }
                }
            }
        }
    };
#pragma unroll
    for (int i = 0; i < PD; ++i) {
        if (i < n_items) issue(i);
        cp_async_commit();
    }

    // ---- Q (pre-scaled, head dim permuted) -> smem f16, row r = t*G + gi
    for (int i = threadIdx.x; i < RP * D; i += NT * NTEAM) {
        const int r = i / D, s = i - r * D;
        float v = 0.0f;
        if (r < R) {
            const int t = r / p.G, gi = r - t * p.G;
            v = ((const float *)(p.Q + seq * p.nb03 + (hkv * p.G + gi) * p.nb02 + t * p.nb01))[perm_k(s >> 4, s & 15)] * p.scale;
        }
        Qs[r * DP + s] = __float2half(v);
    }
    __syncthreads();

    float m[RT][2], l[RT][2];
    float o[RT][NTO][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        m[rt][0] = m[rt][1] = -1e30f;
        l[rt][0] = l[rt][1] = 0.0f;
#pragma unroll
        for (int nt = 0; nt < NTO; ++nt) o[rt][nt][0] = o[rt][nt][1] = o[rt][nt][2] = o[rt][nt][3] = 0.0f;
    }

    int  mrow[RT][2];     // token index of each accumulator row (mask row in the slot)
    bool rvalid[RT][2];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = rt * 16 + g + 8 * h;
            rvalid[rt][h] = r < R;
            const int t = rvalid[rt][h] ? r / p.G : 0;
            mrow[rt][h] = t;
        }

    const int n0 = warp * 8;      // this warp's 8 KV rows of each tile (S)

    for (int item = 0; item < n_items; ++item) {
        team_sync(team);                       // the team is done with the slot that item+PD overwrites
        if (item + PD < n_items) issue(item + PD);
        cp_async_commit();
        cp_async_wait<PD>();                   // item has landed (this thread's part)
        team_sync(team);                       // ... and the whole team's part

        const char * slot = raw + (item % NSLOT) * L::slot_bytes;
        const int kv0 = (tile0 + item / 2) * BN;

        if ((item & 1) == 0) {
            // ================= S = Q K^T for KV rows n0..n0+7 =================
            float s[RT][4];
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) s[rt][0] = s[rt][1] = s[rt][2] = s[rt][3] = 0.0f;
            const char * krow = slot + (n0 + g) * RBK;
#pragma unroll
            for (int blk = 0; blk < D / 32; ++blk) {
                const char * kb = krow + blk * BBK;
                const half dk = *(const half *) kb;
                const half2 d2 = __halves2half2(dk, dk);
                uint32_t bb[2][2];                     // [k-step in block][b0/b1]
                if constexpr (TK == KV_Q8_0) {
#pragma unroll
                    for (int hk = 0; hk < 2; ++hk) {
                        const uint32_t u = lds4(kb + 2 + hk * 16 + 4 * c) ^ 0x80808080u;
                        bb[hk][0] = h2u(__hmul2(i8x2_to_h2(u, 0x4140), d2));
                        bb[hk][1] = h2u(__hmul2(i8x2_to_h2(u, 0x4342), d2));
                    }
                } else {
                    const uint32_t u = lds4(kb + 2 + 4 * c);              // bytes 4c..4c+3
                    const uint32_t lo01 = __byte_perm(u, 0, 0x4140), lo23 = __byte_perm(u, 0, 0x4342);
                    bb[0][0] = h2u(__hmul2(u4x2_to_h2(lo01), d2));
                    bb[0][1] = h2u(__hmul2(u4x2_to_h2(lo23), d2));
                    bb[1][0] = h2u(__hmul2(u4x2_to_h2(lo01 >> 4), d2));
                    bb[1][1] = h2u(__hmul2(u4x2_to_h2(lo23 >> 4), d2));
                }
#pragma unroll
                for (int hk = 0; hk < 2; ++hk) {
                    const int ks = blk * 2 + hk;
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt) {
                        uint32_t a[4];
                        ldmatrix_x4(a[0], a[1], a[2], a[3], Qs + (rt * 16 + (lane & 15)) * DP + ks * 16 + (lane >> 4) * 8);
                        mma16816(s[rt], a, bb[hk][0], bb[hk][1]);
                    }
                }
            }

            // mask + per-warp row max
            const int kvc = kv0 + n0 + 2 * c;
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float v0 = s[rt][2*h] * LOG2E, v1 = s[rt][2*h + 1] * LOG2E;
                    if (!rvalid[rt][h] || kvc >= n_kv_eff) { v0 = v1 = -INFINITY; }
                    else {
                        if (kvc + 1 >= n_kv_eff) v1 = -INFINITY;
                        if (p.mask || p.sparse_qmask) {
                            const half2 mk = *(const half2 *)((const half *)(slot + L::kv_bytes) + mrow[rt][h] * BN + n0 + 2 * c);
                            v0 += __low2float(mk) * LOG2E;
                            v1 += __high2float(mk) * LOG2E;
                        }
                    }
                    s[rt][2*h] = v0; s[rt][2*h + 1] = v1;
                    float mx = fmaxf(v0, v1);
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
                    if (c == 0) red[warp * RP + rt * 16 + g + 8 * h] = mx;
                }
            }
            team_sync(team);

            // online softmax: P -> smem, rescale O
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                float alpha[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = rt * 16 + g + 8 * h;
                    float mx = red[r];
#pragma unroll
                    for (int w = 1; w < NW; ++w) mx = fmaxf(mx, red[w * RP + r]);
                    const float m_new = fmaxf(m[rt][h], mx);
                    alpha[h] = exp2f(m[rt][h] - m_new);
                    m[rt][h] = m_new;
                    const float p0 = exp2f(s[rt][2*h] - m_new), p1 = exp2f(s[rt][2*h + 1] - m_new);
                    l[rt][h] = l[rt][h] * alpha[h] + p0 + p1;
                    *(half2 *)(Ps + r * BNP + n0 + 2 * c) = __floats2half2_rn(p0, p1);
                }
#pragma unroll
                for (int nt = 0; nt < NTO; ++nt) {
                    o[rt][nt][0] *= alpha[0]; o[rt][nt][1] *= alpha[0];
                    o[rt][nt][2] *= alpha[1]; o[rt][nt][3] *= alpha[1];
                }
            }
        } else {
            // ================= O += P V, this warp's quant block of D =================
            // fragment column n of n-tile nt <-> output element 32*warp + 4*n + nt
#pragma unroll
            for (int ks = 0; ks < BN / 16; ++ks) {
                uint32_t a[RT][4];
#pragma unroll
                for (int rt = 0; rt < RT; ++rt)
                    ldmatrix_x4(a[rt][0], a[rt][1], a[rt][2], a[rt][3], Ps + (rt * 16 + (lane & 15)) * BNP + ks * 16 + (lane >> 4) * 8);
                // rows ks*16 + {2c, 2c+1, 2c+8, 2c+9}
                uint32_t w[4];
                half dv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row = ks * 16 + 2 * c + (j & 1) + 8 * (j >> 1);
                    const char * vb = slot + row * RBV + warp * BBV;
                    dv[j] = *(const half *) vb;
                    if constexpr (TV == KV_Q8_0) {
                        w[j] = lds4(vb + 2 + 4 * g) ^ 0x80808080u;           // elements 4g..4g+3
                    } else {
                        const uint32_t u = lds4(vb + 2 + 4 * (g & 3));       // g<4: low nibbles, g>=4: high
                        w[j] = g >= 4 ? (u >> 4) : u;
                    }
                }
                const half2 s01 = __halves2half2(dv[0], dv[1]), s89 = __halves2half2(dv[2], dv[3]);
#pragma unroll
                for (int nt = 0; nt < NTO; ++nt) {
                    uint32_t b0, b1;
                    if constexpr (TV == KV_Q8_0) {
                        // byte nt of rows (2c, 2c+1) -> lanes of half2
                        const uint32_t sel = nt | ((4 + nt) << 4);
                        b0 = h2u(__hmul2(i8x2_to_h2(__byte_perm(w[0], w[1], sel), 0x5140), s01));
                        b1 = h2u(__hmul2(i8x2_to_h2(__byte_perm(w[2], w[3], sel), 0x5140), s89));
                    } else {
                        const uint32_t sel = nt | ((4 + nt) << 4);
                        b0 = h2u(__hmul2(u4x2_to_h2(__byte_perm(__byte_perm(w[0], w[1], sel), 0, 0x4140)), s01));
                        b1 = h2u(__hmul2(u4x2_to_h2(__byte_perm(__byte_perm(w[2], w[3], sel), 0, 0x4140)), s89));
                    }
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt) mma16816(o[rt][nt], a[rt], b0, b1);
                }
            }
        }
    }

    // ---- reduce l over the quad and over warps
    team_sync(team);
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float v = l[rt][h];
            v += __shfl_xor_sync(0xffffffff, v, 1);
            v += __shfl_xor_sync(0xffffffff, v, 2);
            if (c == 0) red[warp * RP + rt * 16 + g + 8 * h] = v;
        }
    team_sync(team);

#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = rt * 16 + g + 8 * h;
            if (r >= R) continue;
            float lsum = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) lsum += red[w * RP + r];
            const int t = r / p.G, gi = r - t * p.G;
            const int64_t row = ((int64_t) seq * p.T + t) * p.H + hkv * p.G + gi;
            const bool final_out = p.n_split == 1;
            const float mul = final_out ? (lsum > 0.0f ? 1.0f / lsum : 0.0f) : 1.0f;
            float * out = p.dst + (final_out ? row : row * p.n_split + split) * D + 32 * warp;
#pragma unroll
            for (int nt = 0; nt < NTO; ++nt) {
                // C columns 2c, 2c+1 of n-tile nt -> elements 4*(2c) + nt, 4*(2c+1) + nt
                out[8 * c + nt]     = o[rt][nt][2*h]     * mul;
                out[8 * c + 4 + nt] = o[rt][nt][2*h + 1] * mul;
            }
            if (!final_out && warp == 0 && c == 0) p.meta[row * p.n_split + split] = make_float2(m[rt][h] * 0.6931471805599453f, lsum);
        }
#endif
}

// merge n_split partial results: grid (T, H, n_seq), block D
template <int D>
__global__ void combine(const float * parts, const float2 * meta, float * dst, const int n_split) {
    const int row = (blockIdx.z * gridDim.x + blockIdx.x) * gridDim.y + blockIdx.y;
    parts += (int64_t) row * n_split * D;
    meta  += (int64_t) row * n_split;
    float mx = -FLT_MAX;
    for (int s = 0; s < n_split; ++s) mx = fmaxf(mx, meta[s].x);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const float w = expf(meta[s].x - mx);
        num += w * parts[s * D + threadIdx.x];
        den += w * meta[s].y;
    }
    dst[(int64_t) row * D + threadIdx.x] = den > 0.0f ? num / den : 0.0f;
}

// number of splits for a requested split count: a multiple of NTEAM with no fully empty block
template <int TK, int TV, int RP = 64>
inline void split_count(params & p, int n_split_req) {
    constexpr int NTEAM = team_cfg<TK, TV, RP>::NTEAM;
    const int n_tiles = (p.n_kv + BN - 1) / BN;
    int ns = n_split_req < 1 ? 1 : n_split_req;
    ns = ((ns + NTEAM - 1) / NTEAM) * NTEAM;
    if (ns > n_tiles) ns = ((n_tiles + NTEAM - 1) / NTEAM) * NTEAM;
    p.tiles_per_split = (n_tiles + ns - 1) / ns;
    p.n_split = ns;
}

template <int D, int RP, int TK, int TV>
inline size_t smem_bytes() { return smem_layout<D, RP, TK, TV>::total; }

// host-side launch; parts/meta must hold n_split * T * H * n_seq rows when n_split > 1.
// n_split must be a multiple of team_cfg<TK, TV>::NTEAM (see split_count).
template <int D, int RP, int TK, int TV, bool SPARSE = false>
inline void launch(params p, int n_seq, float * parts, float2 * meta, cudaStream_t stream) {
    const size_t smem = smem_bytes<D, RP, TK, TV>();
    static bool attr_set[64] = {false};  // per template instance and device
    int dev = 0;
    cudaGetDevice(&dev);
    if (!attr_set[dev & 63]) {
        cudaFuncSetAttribute(fattn_gqaq<D, RP, TK, TV, SPARSE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        attr_set[dev & 63] = true;
    }
    float * final_dst = p.dst;
    if (p.n_split > 1) { p.dst = parts; p.meta = meta; }
    constexpr int NTEAM = team_cfg<TK, TV, RP>::NTEAM;
    fattn_gqaq<D, RP, TK, TV, SPARSE><<<dim3(p.Hkv * n_seq, p.n_split / NTEAM), NT * NTEAM, smem, stream>>>(p);
    if (p.n_split > 1) {
        combine<D><<<dim3(p.T, p.H, n_seq), D, 0, stream>>>(parts, meta, final_dst, p.n_split);
    }
}

} // namespace gqaq
