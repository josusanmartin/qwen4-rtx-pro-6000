// Dispatch for the small-batch quantized-KV GQA flash-attention kernel (fattn-gqaq.cuh).
#include "common.cuh"
#include "fattn.cuh"
#include "fattn-common.cuh"
#include "fattn-gqaq.cuh"
#include <algorithm>
#include <cstdlib>

static bool gqaq_disabled() {
    static const bool off = getenv("GGML_CUDA_NO_GQAQ") != nullptr;
    return off;
}

static bool gqaq_sparse_disabled() {
    static const bool off = getenv("GGML_CUDA_NO_GQAQ_SPARSE") != nullptr;
    return off;
}

static inline size_t qsa_direct_idx_offset() {
    return 16;
}

static inline size_t qsa_direct_qmask_offset(const int max_union) {
    return 16 + (((size_t) max_union * sizeof(int32_t) + 15) & ~(size_t) 15);
}

static inline size_t qsa_direct_total_bytes(const int max_union) {
    return qsa_direct_qmask_offset(max_union) + (size_t) max_union;
}

static constexpr int QSA_COMPACT_NBLK = 64;

static __device__ __forceinline__ uint32_t qsa_u32_nz_byte_mask(const uint32_t w) {
    const uint32_t nz = ((w | ((w & 0x7F7F7F7Fu) + 0x7F7F7F7Fu)) & 0x80808080u);
    return ((nz >> 7) & 1u) | ((nz >> 14) & 2u) | ((nz >> 21) & 4u) | ((nz >> 28) & 8u);
}

static __global__ void qsa_qmask_scatter_kernel(
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        uint32_t      * __restrict__ word_qmask,
        const int64_t n_kv, const int64_t n_top, const int64_t n_pick,
        const int64_t n_blk, const int64_t n_extra,
        const int64_t sk0, const int64_t sk1,
        const int64_t ss0, const int64_t ss1,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1) {
    const int64_t t = blockIdx.x;
    const uint32_t qbit = 1u << (unsigned) t;
    const int32_t * top_k_row = top_k + t * sk1;

    auto mark_cell = [&](const int32_t c) {
        if (c >= 0 && c < n_kv) {
            atomicOr(&word_qmask[c >> 2], qbit << ((c & 3) << 3));
        }
    };

    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top) * se0 + t * se1];
            mark_cell(c);
            continue;
        }
        const int32_t p = top_k_row[i * sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p * ss0 + t * ss1] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            mark_cell(p);
            continue;
        }
        if (sb1 == 0 && blocks[0] < 0) {
            if ((n_blk & 3) == 0 && (int64_t) (p + 1) * n_blk <= n_kv) {
                const uint32_t qword = qbit * 0x01010101u;
                const int64_t w0 = ((int64_t) p * n_blk) >> 2;
                for (int64_t w = 0; w < (n_blk >> 2); ++w) {
                    atomicOr(&word_qmask[w0 + w], qword);
                }
            } else {
                for (int64_t k = 0; k < n_blk; ++k) {
                    mark_cell((int32_t) (p * n_blk + k));
                }
            }
        } else {
            for (int64_t k = 0; k < n_blk; ++k) {
                mark_cell(blocks[k * sb0 + p * sb1]);
            }
        }
    }
}

static __global__ void qsa_qmask_compact_count_kernel(
        const uint4 * __restrict__ w4,
        int32_t     * __restrict__ blk_counts,
        const int n_vec4) {
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk_vecs = (n_vec4 + QSA_COMPACT_NBLK - 1) / QSA_COMPACT_NBLK;
    const int v0 = blk * chunk_vecs;
    const int v1 = min(n_vec4, v0 + chunk_vecs);

    int cnt = 0;
    for (int v = v0 + tid; v < v1; v += 256) {
        const uint4 x = w4[v];
        if ((x.x | x.y | x.z | x.w) != 0u) {
            const uint32_t sel = qsa_u32_nz_byte_mask(x.x)
                               | (qsa_u32_nz_byte_mask(x.y) << 4)
                               | (qsa_u32_nz_byte_mask(x.z) << 8)
                               | (qsa_u32_nz_byte_mask(x.w) << 12);
            cnt += __popc(sel);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, d);
    }
    __shared__ int s_warp[8];
    if (lane == 0) {
        s_warp[warp] = cnt;
    }
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_warp[w];
        }
        blk_counts[blk] = tot;
    }
}

static __global__ void qsa_qmask_compact_scatter_kernel(
        const uint4 * __restrict__ w4,
        const int32_t * __restrict__ blk_counts,
        int32_t * __restrict__ indices,
        uint8_t * __restrict__ qmasks,
        int32_t * __restrict__ counts,
        const int n_vec4, const int max_union) {
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int s_blk_off;
    __shared__ int s_blk_cnt;
    __shared__ int s_warp_off[8];
    __shared__ int s_iter_tot;

    if (tid == 0) {
        int off = 0;
        for (int b = 0; b < blk; ++b) {
            off += blk_counts[b];
        }
        int tot = off;
        for (int b = blk; b < QSA_COMPACT_NBLK; ++b) {
            tot += blk_counts[b];
        }
        s_blk_off = off;
        s_blk_cnt = blk_counts[blk];
        if (blk == 0) {
            counts[0] = min(tot, max_union);
        }
    }
    __syncthreads();

    if (s_blk_cnt == 0 || s_blk_off >= max_union) {
        return;
    }

    const int chunk_vecs = (n_vec4 + QSA_COMPACT_NBLK - 1) / QSA_COMPACT_NBLK;
    const int v0 = blk * chunk_vecs;
    const int v1 = min(n_vec4, v0 + chunk_vecs);

    int base_out = s_blk_off;
    for (int iter = v0; iter < v1 && base_out < max_union; iter += 256) {
        const int v = iter + tid;
        uint4 x = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sel = 0u;
        if (v < v1) {
            x = w4[v];
            if ((x.x | x.y | x.z | x.w) != 0u) {
                sel = qsa_u32_nz_byte_mask(x.x)
                    | (qsa_u32_nz_byte_mask(x.y) << 4)
                    | (qsa_u32_nz_byte_mask(x.z) << 8)
                    | (qsa_u32_nz_byte_mask(x.w) << 12);
            }
        }
        const int my_cnt = __popc(sel);
        int w_scan = my_cnt;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, w_scan, d);
            if (lane >= d) { w_scan += n; }
        }
        const int lane_off = w_scan - my_cnt;
        if (lane == 31) {
            s_warp_off[warp] = w_scan;
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int c = s_warp_off[w];
                s_warp_off[w] = acc;
                acc += c;
            }
            s_iter_tot = acc;
        }
        __syncthreads();

        int out = base_out + s_warp_off[warp] + lane_off;
        while (sel != 0u && out < max_union) {
            const int bit = __ffs(sel) - 1;
            const uint32_t w = (bit < 4) ? x.x : (bit < 8) ? x.y : (bit < 12) ? x.z : x.w;
            indices[out] = (v << 4) + bit;
            qmasks[out]  = (uint8_t) ((w >> ((bit & 3) << 3)) & 0xFFu);
            ++out;
            sel &= sel - 1u;
        }
        base_out += s_iter_tot;
        __syncthreads();
    }
}

void ggml_cuda_qsa_build_compact_mask(ggml_backend_cuda_context & ctx, const ggml_tensor * sel, int T, int max_union) {
    const ggml_tensor * top_k  = sel->src[1];
    const ggml_tensor * score  = sel->src[2];
    const ggml_tensor * blocks = sel->src[3];
    const ggml_tensor * extra  = sel->src[4];

    const int64_t n_kv   = sel->ne[0];
    const int64_t n_pick = blocks ? blocks->ne[1] : (score ? score->ne[0] : n_kv);
    const int n_vec4     = (int) ((n_kv + 15) / 16);

    ggml_cuda_pool_alloc<uint32_t> word_qmask(ctx.pool(), (size_t) n_vec4 * 4);
    ggml_cuda_pool_alloc<int32_t>  blk_counts(ctx.pool(), QSA_COMPACT_NBLK);
    cudaStream_t stream = ctx.stream();

    CUDA_CHECK(cudaMemsetAsync(word_qmask.ptr, 0, (size_t) n_vec4 * sizeof(uint4), stream));

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);
    qsa_qmask_scatter_kernel<<<T, 512, 0, stream>>>(
        (const int32_t *) top_k->data,
        score  ? (const float   *) score->data  : nullptr,
        blocks ? (const int32_t *) blocks->data : nullptr,
        extra  ? (const int32_t *) extra->data  : nullptr,
        word_qmask.ptr,
        n_kv, top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
        top_k->nb[0]/si, top_k->nb[1]/si,
        score  ? score->nb[0]/sf  : 0, score  ? score->nb[1]/sf  : 0,
        blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
        extra  ? extra->nb[0]/si  : 0, extra  ? extra->nb[1]/si  : 0);

    char    * dst_base = (char *) sel->data;
    int32_t * counts   = (int32_t *) dst_base;
    int32_t * indices  = (int32_t *) (dst_base + qsa_direct_idx_offset());
    uint8_t * qmasks   = (uint8_t *) (dst_base + qsa_direct_qmask_offset(max_union));

    qsa_qmask_compact_count_kernel<<<QSA_COMPACT_NBLK, 256, 0, stream>>>(
        (const uint4 *) word_qmask.ptr, blk_counts.ptr, n_vec4);
    qsa_qmask_compact_scatter_kernel<<<QSA_COMPACT_NBLK, 256, 0, stream>>>(
        (const uint4 *) word_qmask.ptr, blk_counts.ptr, indices, qmasks, counts, n_vec4, max_union);
    CUDA_CHECK(cudaGetLastError());
}

template <int RP, int TK>
static void gqaq_launch(ggml_backend_cuda_context & ctx, gqaq::params p, int n_seq, const ggml_tensor * mask, int32_t n_kv_max, bool direct_qsa_mask = false) {
    // two full waves of blocks: n_split / NTEAM blocks per (kv head, seq)
    constexpr int NTEAM = gqaq::team_cfg<TK, TK, RP>::NTEAM;
    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];

    const bool use_sparse = direct_qsa_mask || (!gqaq_sparse_disabled() && n_kv_max > 0 && mask != nullptr &&
        p.n_kv >= std::max<int>(4096, 2 * n_kv_max));

    ggml_cuda_pool_alloc<int32_t> sparse_idx(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> sparse_cnt(ctx.pool());
    if (use_sparse) {
        const int max_union = std::min<int>(p.n_kv, p.T * n_kv_max);
        if (direct_qsa_mask) {
            const char * base = (const char *) mask->data;
            p.mask          = nullptr;
            p.sparse_count  = (const int32_t *) base;
            p.sparse_idx    = (const int32_t *) (base + qsa_direct_idx_offset());
            p.sparse_qmask  = (const uint8_t *) (base + qsa_direct_qmask_offset(max_union));
            p.sparse_stride = max_union;
        } else {
            const int ncols1 = p.T <= 8 ? 8 : 16;
            sparse_idx.alloc((size_t) n_seq * max_union);
            sparse_cnt.alloc((size_t) n_seq);
            ggml_cuda_flash_attn_ext_compact_mask(mask, sparse_idx.ptr, sparse_cnt.ptr, p.T, ncols1, max_union, ctx.stream());
            p.sparse_idx    = sparse_idx.ptr;
            p.sparse_count  = sparse_cnt.ptr;
            p.sparse_qmask  = nullptr;
            p.sparse_stride = max_union;
        }

        const int max_tiles = (max_union + gqaq::BN - 1) / gqaq::BN;
        int ns = std::max(1, (device.nsm * NTEAM) / (p.Hkv * n_seq));
        if (ns > max_tiles) ns = max_tiles;
        ns = ((ns + NTEAM - 1) / NTEAM) * NTEAM;
        if (ns < NTEAM) ns = NTEAM;
        p.n_split         = ns;
        p.tiles_per_split = (max_tiles + ns - 1) / ns;
    } else {
        const bool short_verify = TK == gqaq::KV_Q4_0 && (RP == 48 || RP == 64 || RP == 80 || RP == 96) &&
            (p.T >= 7 && p.T <= 16) &&
            p.G == 6 && p.Hkv == 4 && n_seq == 1 && p.n_kv <= 24576 &&
            device.cc == GGML_CUDA_CC_AMPERE_GA10X && device.nsm == 82;
        const int waves = short_verify ? 1 : 2;
        gqaq::split_count<TK, TK, RP>(p, std::max(1, (waves * device.nsm * NTEAM) / (p.Hkv * n_seq)));
    }

    ggml_cuda_pool_alloc<float>  parts(ctx.pool());
    ggml_cuda_pool_alloc<float2> meta(ctx.pool());
    if (p.n_split > 1) {
        parts.alloc((size_t) p.n_split * p.T * p.H * n_seq * 256);
        meta.alloc((size_t) p.n_split * p.T * p.H * n_seq);
    }
    if (use_sparse) {
        gqaq::launch<256, RP, TK, TK, true>(p, n_seq, parts.ptr, meta.ptr, ctx.stream());
    } else {
        gqaq::launch<256, RP, TK, TK, false>(p, n_seq, parts.ptr, meta.ptr, ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_fattn_gqaq_can_use_direct_mask(const int device, const ggml_tensor * dst, const ggml_tensor * sel, int & out_T, int & out_max_union) {
    if (gqaq_disabled() || gqaq_sparse_disabled()) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) return false;
    if (dst->src[4] != nullptr || dst->src[5] != nullptr) return false;
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (K->type != V->type || (K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_Q4_0)) return false;
    if (K->ne[0] != 256 || V->ne[0] != 256 || Q->ne[0] != 256) return false;
    if (!mask || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1) return false;

    float max_bias, softcap;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) return false;

    if (Q->ne[2] % K->ne[2] != 0) return false;
    const int G = Q->ne[2] / K->ne[2];
    const int T = Q->ne[1];
    if (T < 1 || T > 8) return false;
    const int rows = T * G;
    const int max_rows = K->type == GGML_TYPE_Q4_0 ? 96 : 64;
    if (rows > max_rows) return false;
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) return false;
    if (mask->ne[0] != K->ne[1] || mask->ne[1] < T) return false;
    if ((uintptr_t) mask->data % 16 != 0 || mask->nb[1] % 16 != 0 || mask->nb[3] % 16 != 0) return false;

    auto al16 = [](const ggml_tensor * t) {
        return ((uintptr_t) t->data % 16 == 0) && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0;
    };
    if (!al16(K) || !al16(V) || Q->nb[0] != sizeof(float)) return false;

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0 || K->ne[1] < std::max<int64_t>(4096, 2 * (int64_t) n_kv_max)) return false;

    if (!sel || sel->op != GGML_OP_TOP_K_MASK || sel->type != GGML_TYPE_F16 || !ggml_is_contiguous(sel)) return false;
    if (sel->data != mask->data || sel->ne[0] != K->ne[1] || sel->ne[1] < T || sel->ne[2] != 1 || sel->ne[3] != 1) return false;
    if (!sel->src[0] || sel->src[0]->op != GGML_OP_FILL) return false;
    float fill_val = 1.0f;
    memcpy(&fill_val, sel->src[0]->op_params, sizeof(float));
    if (fill_val != 0.0f) return false;

    const int max_union = std::min<int>((int) K->ne[1], T * n_kv_max);
    if (qsa_direct_total_bytes(max_union) > ggml_nbytes(sel)) return false;

    out_T = T;
    out_max_union = max_union;
    return true;
}

bool ggml_cuda_fattn_gqaq_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool direct_qsa_mask = false);

bool ggml_cuda_fattn_gqaq_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool direct_qsa_mask) {
    if (gqaq_disabled()) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) return false;
    if (dst->src[4] != nullptr || dst->src[5] != nullptr) return false;           // sinks / kv_rows
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (K->type != V->type || (K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_Q4_0)) return false;
    if (K->ne[0] != 256 || V->ne[0] != 256 || Q->ne[0] != 256) return false;
    if (!mask || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1) return false;

    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) return false;

    if (Q->ne[2] % K->ne[2] != 0) return false;
    const int G = Q->ne[2] / K->ne[2];
    const int T = Q->ne[1];
    const int rows = T * G;
    // Q8_0 RP=64 fits in 100,352 B <= 99 KiB on sm_86 with MT_SLOT=8 (so require T <= 8 when Q8_0 && rows > 48).
    const int max_rows = K->type == GGML_TYPE_Q4_0 ? 96 : 64;
    if (rows > max_rows) return false;
    if (K->type == GGML_TYPE_Q8_0 && rows > 48 && T > 8) return false;
    const int n_seq = Q->ne[3];
    if (K->ne[3] != 1 && K->ne[3] != n_seq) return false;
    if (mask->ne[3] != 1 && mask->ne[3] != n_seq) return false;
    if (mask->ne[1] < T) return false;
    if (T > gqaq::MT_MAX) return false;
    if ((uintptr_t) mask->data % 16 != 0 || mask->nb[1] % 16 != 0 || mask->nb[3] % 16 != 0) return false;

    auto al16 = [](const ggml_tensor * t) {
        return ((uintptr_t) t->data % 16 == 0) && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0;
    };
    if (!al16(K) || !al16(V)) return false;
    if (Q->nb[0] != sizeof(float)) return false;

    gqaq::params p{};
    p.Q = (const char *) Q->data; p.K = (const char *) K->data; p.V = (const char *) V->data;
    p.mask = (const half *) mask->data;
    p.dst = (float *) dst->data;
    p.scale = scale;
    p.T = T; p.H = Q->ne[2]; p.G = G; p.Hkv = K->ne[2]; p.n_kv = K->ne[1];
    p.nb01 = Q->nb[1]; p.nb02 = Q->nb[2]; p.nb03 = Q->nb[3];
    p.nb11 = K->nb[1]; p.nb12 = K->nb[2]; p.nb13 = K->ne[3] > 1 ? K->nb[3] : 0;
    p.nb21 = V->nb[1]; p.nb22 = V->nb[2]; p.nb23 = V->ne[3] > 1 ? V->nb[3] : 0;
    p.nb31 = mask->nb[1]; p.nb33 = mask->ne[3] > 1 ? mask->nb[3] : 0;

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int RP = ((rows + 15) / 16) * 16;
    const bool q8 = K->type == GGML_TYPE_Q8_0;
    // For deep context Q4_0 with RP > 64 (NTEAM=1), splitting into two NTEAM=2 launches (T1=8 -> RP=48, T2=T-8 -> RP<=48)
    // is ~2.2-2.6 ms faster across 16 layers at 222k ctx because each 2-team CTA overlaps MMA with KV decode.
    if (!q8 && n_kv_max == 0 && n_seq == 1 && G == 6 && RP > 64 && T > 8 && p.n_kv > 190000) {
        gqaq::params p1 = p;
        p1.T = 8;
        gqaq_launch<48, gqaq::KV_Q4_0>(ctx, p1, 1, mask, 0);

        gqaq::params p2 = p;
        p2.T    = T - 8;
        p2.Q    = p.Q + (size_t) 8 * p.nb01;
        p2.mask = (const half *) ((const char *) p.mask + (size_t) 8 * p.nb31);
        p2.dst  = p.dst + (size_t) 8 * p.H * 256;
        const int rp2 = ((p2.T * G + 15) / 16) * 16;
        switch (rp2) {
            case 16: gqaq_launch<16, gqaq::KV_Q4_0>(ctx, p2, 1, mask, 0); break;
            case 32: gqaq_launch<32, gqaq::KV_Q4_0>(ctx, p2, 1, mask, 0); break;
            default: gqaq_launch<48, gqaq::KV_Q4_0>(ctx, p2, 1, mask, 0); break;
        }
        return true;
    }
    switch (RP) {
        case 16: q8 ? gqaq_launch<16, gqaq::KV_Q8_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask) : gqaq_launch<16, gqaq::KV_Q4_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask); break;
        case 32: q8 ? gqaq_launch<32, gqaq::KV_Q8_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask) : gqaq_launch<32, gqaq::KV_Q4_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask); break;
        case 48: q8 ? gqaq_launch<48, gqaq::KV_Q8_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask) : gqaq_launch<48, gqaq::KV_Q4_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask); break;
        case 64: q8 ? gqaq_launch<64, gqaq::KV_Q8_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask) : gqaq_launch<64, gqaq::KV_Q4_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask); break;
        case 80: q8 ? gqaq_launch<80, gqaq::KV_Q8_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask) : gqaq_launch<80, gqaq::KV_Q4_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask); break;
        default: gqaq_launch<96, gqaq::KV_Q4_0>(ctx, p, n_seq, mask, n_kv_max, direct_qsa_mask); break;
    }
    return true;
}
