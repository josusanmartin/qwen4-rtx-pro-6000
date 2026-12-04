#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "tree-verify.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// S = g*S + k*delta, the one form of the state update (gated_delta_net_cuda, the lazy kernel and the snapshot
// rebuild), so a rebuilt snapshot is bit-identical to the one the kernel would have stored
static __device__ __forceinline__ float gdn_state_update(const float g, const float s, const float k, const float d) {
    return __fmaf_rn(k, d, __fmul_rn(g, s));
}

// Lazy rollback snapshots (see ggml_cuda_gdn_lazy): instead of the K-1 older snapshots the kernel writes the start
// state to plane 1 and per token g, k and delta to plane 2 or 3 (alternating), in the row of the cell. A rollback by
// p tokens is rebuilt from them. The row after the K planes holds the headers (int32):
//   [0] magic, [1] number of cells, [2] K; at GDN_LAZY_HDR + GDN_LAZY_HDR_CELL*cell: magic, n_tokens, side plane, block counter
#define GDN_LAZY_MAGIC      0x4c415a59
#define GDN_LAZY_TREE_MAGIC 0x54524545
#define GDN_LAZY_HDR        16
#define GDN_LAZY_HDR_CELL   8

// side data offsets in a row (floats): g [K][H], k [K][H_k][S], delta [K][H][S]
static __device__ __forceinline__ int64_t gdn_side_k(const int K, const int H, const int H_k, const int S, const int t, const int kh) {
    return (int64_t) K*H + ((int64_t) t*H_k + kh)*S;
}
static __device__ __forceinline__ int64_t gdn_side_d(const int K, const int H, const int H_k, const int S, const int t, const int h) {
    return (int64_t) K*H + (int64_t) K*H_k*S + ((int64_t) t*H + h)*S;
}

template <int S_v, bool KDA, bool keep_rs_t, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const int32_t * state_ids,
                                     int64_t       state_row_stride) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();

    // with state_ids the input state is read from the cache row of the sequence (the gather was skipped)
    const int64_t state_in_offset = state_ids ? (int64_t) state_ids[sequence] * state_row_stride + h_idx * S_v * S_v
                                              : sequence * H * S_v * S_v + h_idx * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = gdn_state_update(g_val, s_shard[r], k_reg[r], delta_col);
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}


// One sequence, n_tokens <= K, GDA (scalar gate). cache: plane 0 row 0 of the recurrent state; the input state is
// row ids[0] (plane p, cell c): plane 0, a real snapshot, or (header of c valid, p >= 1) rebuilt from plane 1 + side.
// Writes the final state to plane 0, the start state to plane 1 and the side data of cell cd.
template <int S_v, bool is_tree_t = false, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__(
    (ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4,
    is_tree_t ? 4 : 2)
gated_delta_net_lazy_cuda(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                          const float * __restrict__ g, const float * __restrict__ beta,
                          float * cache, const int32_t * __restrict__ ids, float * __restrict__ dst, int * hdr, const int64_t size, const int64_t cd,
                          const int K, const int H, const int H_k, const int n_tokens,
                          const int64_t sq1, const int64_t sq2, const int64_t sv1, const int64_t sv2, const int64_t sb1, const int64_t sb2,
                          const uint3 neqk1_magic, const float scale,
                          const ggml_cuda_spec_tree_meta * __restrict__ tree_meta) {
    extern __shared__ float tree_smem[];
    const int h = blockIdx.x;
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;
    const int kh  = fastmodulo(h, neqk1_magic);
    const int64_t D = (int64_t) H*S_v*S_v;

    // Each warp gets its own bank-conflict-free 3-slot slice (3 * 16 * 32 * 4 = 6,144 B/warp, 24,576 B/CTA -> 4 CTAs/SM = 16 warps/SM)
    float * warp_smem = is_tree_t
            ? (tree_smem + (size_t) threadIdx.y * (GGML_CUDA_TREE_MAX_SLOTS * rows_per_lane * warp_size))
            : nullptr;

    ggml_cuda_pdl_sync();

    const int64_t row = ids[0];
    const int64_t p   = row / size;
    const int64_t c   = row - p*size;
    const int * hs    = hdr + GDN_LAZY_HDR + GDN_LAZY_HDR_CELL*c;
    const int   ntok  = hs[1];
    const int   side  = hs[2];
    const bool  rec_chain = p >= 1 && hs[0] == GDN_LAZY_MAGIC && p < ntok && (side == 2 || side == 3);
    const bool  rec_tree  = p >= 1 && hs[0] == GDN_LAZY_TREE_MAGIC && (side == 2 || side == 3) &&
                            tree_meta != nullptr && tree_meta->prev_acc_len > 0;
    const bool  rec       = rec_chain || rec_tree;

    const int64_t el = (int64_t) h*S_v*S_v + (int64_t) col*S_v;
    const float * src = cache + (rec ? (size + c) : row)*D + el;
    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = src[r * lanes_per_col + lane_in_col];
    }
    if (rec_chain) {
        const float * sd = cache + ((int64_t) side*size + c)*D;
        for (int t = 0; t < ntok - p; t++) {
            const float gv = sd[t*H + h];
            const float dv = sd[gdn_side_d(GGML_CUDA_TREE_MAX_N, H, H_k, S_v, t, h) + col];
            const float * kt = sd + gdn_side_k(GGML_CUDA_TREE_MAX_N, H, H_k, S_v, t, kh);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = gdn_state_update(gv, s_shard[r], kt[r * lanes_per_col + lane_in_col], dv);
            }
        }
    } else if (rec_tree) {
        const float * sd = cache + ((int64_t) side*size + c)*D;
        const int n_rep = tree_meta->prev_acc_len;
        for (int j = 0; j < n_rep; j++) {
            const int t = tree_meta->prev_acc_nodes[j];
            const float gv = sd[t*H + h];
            const float dv = sd[gdn_side_d(GGML_CUDA_TREE_MAX_N, H, H_k, S_v, t, h) + col];
            const float * kt = sd + gdn_side_k(GGML_CUDA_TREE_MAX_N, H, H_k, S_v, t, kh);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = gdn_state_update(gv, s_shard[r], kt[r * lanes_per_col + lane_in_col], dv);
            }
        }
    }

    // the start state of this step is the base of its rollbacks
    float * p0 = cache + cd*D + el;
    float * p1 = cache + (size + cd)*D + el;
    const int nside = (rec && side == 2) ? 3 : 2;
    float * sw = cache + ((int64_t) nside*size + cd)*D;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        p1[r * lanes_per_col + lane_in_col] = s_shard[r];
    }

    const bool is_tree = is_tree_t && tree_meta != nullptr && tree_meta->active && n_tokens == tree_meta->n_nodes && n_tokens <= GGML_CUDA_TREE_MAX_N;
    constexpr int K_side = GGML_CUDA_TREE_MAX_N;

    // Preload tree load/save schedules into 64-bit registers once before the token loop so tree_meta is never touched inside the loop
    uint64_t load_packed = 0;
    uint64_t save_packed = 0;
    if constexpr (is_tree_t) {
        if (is_tree) {
            for (int j = 0; j < n_tokens; j++) {
                load_packed |= ((uint64_t) ((tree_meta->load_slot[j] + 2) & 0xF)) << (4 * j);
                save_packed |= ((uint64_t) ((tree_meta->save_slot[j] + 1) & 0xF)) << (4 * j);
            }
        }
    }

    float * attn_data = dst + (int64_t) h*S_v;
    for (int t = 0; t < n_tokens; t++) {
        if constexpr (is_tree_t) {
            if (is_tree) {
                const int ls = (int) ((load_packed >> (4 * t)) & 0xFu) - 2;
                if (ls >= 0) {
                    const float * sp = warp_smem + (size_t) ls * (rows_per_lane * warp_size) + lane;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[r] = sp[r * warp_size];
                    }
                }
            }
        }

        const float * q_t = q + t*sq2 + kh*sq1;
        const float * k_t = k + t*sq2 + kh*sq1;
        const float * v_t = v + t*sv2 + h*sv1;
        const float beta_val = beta[t*sb2 + h*sb1];
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }
        const float g_val = expf(g[t*sb2 + h*sb1]);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kv_shard += s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[r]    = gdn_state_update(g_val, s_shard[r], k_reg[r], delta_col);
            attn_partial += s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);
        if (lane_in_col == 0) {
            attn_data[col] = attn_col * scale;
            sw[gdn_side_d(K_side, H, H_k, S_v, t, h) + col] = delta_col;
            if (col == 0) {
                sw[t*H + h] = g_val;
            }
        }
        if (h < H_k && col == 0) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                sw[gdn_side_k(K_side, H, H_k, S_v, t, kh) + r * lanes_per_col + lane_in_col] = k_reg[r];
            }
        }
        if constexpr (is_tree_t) {
            if (is_tree) {
                const int ss = (int) ((save_packed >> (4 * t)) & 0xFu) - 1;
                if (ss >= 0) {
                    float * sp = warp_smem + (size_t) ss * (rows_per_lane * warp_size) + lane;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        sp[r * warp_size] = s_shard[r];
                    }
                }
            }
        }
        attn_data += (int64_t) S_v*H;
    }
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        p0[r * lanes_per_col + lane_in_col] = s_shard[r];
    }

    // the last block publishes the header of cd (all blocks have read the header of c by then)
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        __threadfence();
        int * hd = hdr + GDN_LAZY_HDR + GDN_LAZY_HDR_CELL*cd;
        const int nblocks = gridDim.x*gridDim.y*gridDim.z;
        if (atomicAdd(&hd[3], 1) == nblocks - 1) {
            hd[0] = is_tree ? GDN_LAZY_TREE_MAGIC : GDN_LAZY_MAGIC;
            hd[1] = n_tokens;
            hd[2] = nside;
            hd[3] = 0;
            hdr[0] = hd[0];
            hdr[1] = (int) size;
            hdr[2] = K;
        }
    }
}

// Rebuild the state of row `row` (plane p >= 1 of cell c, header valid) into dst, one element per thread;
// otherwise copy the row. Used by the state gather of larger batches and by the CPU state save.
static __global__ void gdn_lazy_gather(const float * cache, const int * hdr, const int32_t * ids, float * dst, const int64_t dst_stride,
                                       const int64_t size, const int K, const int H, const int H_k, const int S_v, const int64_t D,
                                       const int64_t row_override, const ggml_cuda_spec_tree_meta * tree_meta) {
    const int64_t j   = blockIdx.y;
    const int64_t row = row_override >= 0 ? row_override : ids[j];
    const int64_t p   = row / size;
    const int64_t c   = row - p*size;
    const int * hs = hdr + GDN_LAZY_HDR + GDN_LAZY_HDR_CELL*c;
    const int ntok = hs[1];
    const int side = hs[2];
    const bool rec_chain = p >= 1 && hs[0] == GDN_LAZY_MAGIC && p < ntok && (side == 2 || side == 3);
    const bool rec_tree  = p >= 1 && hs[0] == GDN_LAZY_TREE_MAGIC && (side == 2 || side == 3) &&
                           tree_meta != nullptr && tree_meta->prev_acc_len > 0;
    const float * sd = cache + ((int64_t) side*size + c)*D;
    for (int64_t e = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; e < D; e += (int64_t) gridDim.x*blockDim.x) {
        if (!rec_chain && !rec_tree) {
            dst[j*dst_stride + e] = cache[row*D + e];
            continue;
        }
        const int h   = (int) (e / ((int64_t) S_v*S_v));
        const int col = (int) ((e / S_v) % S_v);
        const int i   = (int) (e % S_v);
        const int kh  = h % H_k;
        float s = cache[(size + c)*D + e];
        if (rec_chain) {
            for (int t = 0; t < ntok - p; t++) {
                s = gdn_state_update(sd[t*H + h], s, sd[gdn_side_k(GGML_CUDA_TREE_MAX_N, H, H_k, S_v, t, kh) + i], sd[gdn_side_d(GGML_CUDA_TREE_MAX_N, H, H_k, S_v, t, h) + col]);
            }
        } else {
            const int n_rep = tree_meta->prev_acc_len;
            for (int jj = 0; jj < n_rep; jj++) {
                const int t = tree_meta->prev_acc_nodes[jj];
                s = gdn_state_update(sd[t*H + h], s,
                    sd[gdn_side_k(GGML_CUDA_TREE_MAX_N, H, H_k, S_v, t, kh) + i],
                    sd[gdn_side_d(GGML_CUDA_TREE_MAX_N, H, H_k, S_v, t, h) + col]);
            }
        }
        dst[j*dst_stride + e] = s;
    }
}

template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int32_t * state_ids, int64_t state_row_stride, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_ids, state_row_stride);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_ids, state_row_stride);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_ids, state_row_stride);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_ids, state_row_stride);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}


#include <mutex>
#include <unordered_map>

static std::mutex gdn_lazy_mutex;
static std::unordered_map<const void *, ggml_cuda_gdn_lazy_cache> gdn_lazy_caches;

bool ggml_cuda_gdn_lazy_lookup(const void * base, ggml_cuda_gdn_lazy_cache & info) {
    std::lock_guard<std::mutex> lock(gdn_lazy_mutex);
    auto it = gdn_lazy_caches.find(base);
    if (it == gdn_lazy_caches.end()) {
        return false;
    }
    info = it->second;
    return true;
}

void ggml_cuda_gdn_lazy_get_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * ids, ggml_tensor * dst,
                                 const ggml_cuda_gdn_lazy_cache & info) {
    const int64_t D = (int64_t) info.H*info.S_v*info.S_v;
    const float * base = (const float *) src->data;
    const int * hdr = (const int *) (base + info.size*info.K*D);
    const dim3 grid(64, ids->ne[0], 1);
    const ggml_cuda_spec_tree_meta * tree_meta = ggml_cuda_tree_get_meta_dev(ctx.device);
    gdn_lazy_gather<<<grid, 256, 0, ctx.stream()>>>(base, hdr, (const int32_t *) ids->data, (float *) dst->data, dst->nb[1]/sizeof(float),
        info.size, info.K, info.H, info.H_k, info.S_v, D, -1, tree_meta);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_gdn_lazy_materialize(int device, float * base, const ggml_cuda_gdn_lazy_cache & info, int64_t row) {
    ggml_cuda_set_device(device);
    const int64_t D = (int64_t) info.H*info.S_v*info.S_v;
    int * hdr = (int *) (base + info.size*info.K*D);
    const int64_t c = row % info.size;
    float * tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, D*sizeof(float)));
    const ggml_cuda_spec_tree_meta * tree_meta = ggml_cuda_tree_get_meta_dev(device);
    gdn_lazy_gather<<<dim3(64, 1, 1), 256>>>(base, hdr, nullptr, tmp, 0, info.size, info.K, info.H, info.H_k, info.S_v, D, row, tree_meta);
    CUDA_CHECK(cudaGetLastError());
    if (row < info.size * info.K) {
        CUDA_CHECK(cudaMemcpy(base + row*D, tmp, D*sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(hdr + GDN_LAZY_HDR + GDN_LAZY_HDR_CELL*c, 0, 4*sizeof(int)));
    } else {
        // Non-destructive materialization into plane 0 (unused while rolled back) when p >= physical planes (4)
        CUDA_CHECK(cudaMemcpy(base + c*D, tmp, D*sizeof(float), cudaMemcpyDeviceToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(tmp));
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && (ggml_get_op_params_i32(dst, 0) < 4 || v->ne[2] > GGML_CUDA_TREE_MAX_N) && S_v == 128 && q->ne[0] == 128,
    };
}

static int32_t *           gdn_saved_id_dev [GGML_CUDA_MAX_DEVICES] = {};
static const ggml_tensor * gdn_saved_id_node[GGML_CUDA_MAX_DEVICES] = {};

void ggml_cuda_gdn_save_elided_id(ggml_backend_cuda_context & ctx, const ggml_tensor * gr) {
    const int dev = ctx.device;
    if (gdn_saved_id_dev[dev] == nullptr) {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        CUDA_CHECK(cudaMalloc(&gdn_saved_id_dev[dev], sizeof(int32_t)));
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    CUDA_CHECK(cudaMemcpyAsync(gdn_saved_id_dev[dev], gr->src[1]->data, sizeof(int32_t), cudaMemcpyDeviceToDevice, ctx.stream()));
    gdn_saved_id_node[dev] = gr;
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    // the state gather was skipped: read the rows of the cache by index
    const int32_t * state_ids        = nullptr;
    int64_t         state_row_stride = 0;
    {
        const ggml_tensor * root = src_state;
        while (root->view_src) {
            root = root->view_src;
        }
        if (root->op == GGML_OP_GET_ROWS && ctx.gdn_elided_state_gathers.count(root)) {
            s_d              = (const float *) root->src[0]->data;
            state_ids        = (gdn_saved_id_node[ctx.device] == root && gdn_saved_id_dev[ctx.device] != nullptr)
                    ? gdn_saved_id_dev[ctx.device]
                    : (const int32_t *) root->src[1]->data;
            if (gdn_saved_id_node[ctx.device] == root) {
                gdn_saved_id_node[ctx.device] = nullptr;
            }
            state_row_stride = root->src[0]->nb[1] / sizeof(float);
        }
    }

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(state_ids || ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    // lazy rollback snapshots: one sequence of at most 16 tokens (both linear and tree verify modes),
    // read through the cache row ids, cache tensor with 4+ physical planes + a header row
    const bool tree_active = ggml_cuda_tree_is_active(ctx.device);
    if (cache != nullptr && keep_rs && !kda && state_ids && n_seqs == 1 && K >= 4 &&
            n_tokens <= GGML_CUDA_TREE_MAX_N && S_v == 128 &&
            cache->base == s_d && cache->n_rows > 0) {
        static const bool disabled = getenv("GGML_CUDA_NO_GDN_LAZY") != nullptr;
        const int64_t D    = S_v*S_v*H;
        const int64_t size = cache->slot_stride / D;
        const int64_t cd   = (cache->data - cache->base) / D;
        if (!disabled && size > 0 && cache->slot_stride == size*D && cache->n_rows == size*K + 1 && (cache->data - cache->base) % D == 0 &&
                cd >= 0 && cd < size && H % neqk1 == 0) {
            {
                std::lock_guard<std::mutex> lock(gdn_lazy_mutex);
                gdn_lazy_caches[cache->base] = { size, K, (int) H, (int) neqk1, (int) S_v };
            }
            const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
            int * hdr = (int *) (cache->base + size*K*D);
            const ggml_cuda_spec_tree_meta * tree_meta = ggml_cuda_tree_get_meta_dev(ctx.device);
            if (tree_active) {
                // 4-warp CTAs (same 384-CTA grid & atomic count as linear) with 3-slot heavy-child-last smem:
                // 4 * 3 * 4 * 128 * 4 = 24,576 B/CTA -> with 100 KB SMEM carveout: 4 CTAs/SM = 16 warps/SM!
                static bool carved[GGML_CUDA_MAX_DEVICES] = {};
                if (!carved[ctx.device]) {
                    cudaFuncSetAttribute(gated_delta_net_lazy_cuda<128, true>,
                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    carved[ctx.device] = true;
                }
                int num_warps = 4;
                while (num_warps > 1 && H*(S_v / (gdn_cols_per_warp * num_warps)) < nsm) {
                    num_warps /= 2;
                }
                const dim3 grid_dims(H, 1, S_v / (gdn_cols_per_warp * num_warps));
                const dim3 block_dims(32, num_warps, 1);
                const size_t smem_bytes = (size_t) num_warps * GGML_CUDA_TREE_MAX_SLOTS * gdn_cols_per_warp * S_v * sizeof(float);
                const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, smem_bytes, stream);
                ggml_cuda_kernel_launch(gated_delta_net_lazy_cuda<128, true>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, cache->base, state_ids, dst_d, hdr, size, cd, K, (int) H, (int) neqk1, (int) n_tokens,
                    sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, tree_meta);
            } else {
                int num_warps = 4;
                while (num_warps > 1 && H*(S_v / (gdn_cols_per_warp * num_warps)) < nsm) {
                    num_warps /= 2;
                }
                const dim3 grid_dims(H, 1, S_v / (gdn_cols_per_warp * num_warps));
                const dim3 block_dims(32, num_warps, 1);
                const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, stream);
                ggml_cuda_kernel_launch(gated_delta_net_lazy_cuda<128, false>, launch_params,
                    q_d, k_d, v_d, g_d, b_d, cache->base, state_ids, dst_d, hdr, size, cd, K, (int) H, (int) neqk1, (int) n_tokens,
                    sq1, sq2, sv1, sv2, sb1, sb2, init_fastdiv_values(neqk1), scale, tree_meta);
            }
            return;
        }
    }
    // any other write of a lazy-capable cache makes its snapshots real: drop the headers of the cells written
    if (cache != nullptr && keep_rs && cache->base != nullptr && cache->slot_stride > 0) {
        const int64_t D    = S_v*S_v*H;
        const int64_t size = cache->slot_stride / D;
        if (size > 0 && cache->n_rows == size*K + 1 && (cache->data - cache->base) % D == 0) {
            const int64_t cd = (cache->data - cache->base) / D;
            int * hdr = (int *) (cache->base + size*K*D);
            CUDA_CHECK(cudaMemsetAsync(hdr + GDN_LAZY_HDR + GDN_LAZY_HDR_CELL*cd, 0, GDN_LAZY_HDR_CELL*n_seqs*sizeof(int), stream));
        }
    }
    if (!state_ids) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    }
    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, stream);
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
