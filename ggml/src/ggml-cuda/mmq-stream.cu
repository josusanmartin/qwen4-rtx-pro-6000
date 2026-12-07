#include "mmq-stream.cuh"
#include "mmq.cuh"
#include "quantize.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// ---------------------------------------------------------------- repack registry
namespace {

struct stream_repack_registry {
    std::mutex mtx;
    std::unordered_map<const void *, ggml_backend_buffer_t> ptr_to_buf;
    std::unordered_set<uint64_t> prepared_uids;
};

static stream_repack_registry & get_registry() {
    static stream_repack_registry reg;
    return reg;
}

static bool env_flag_set(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

} // namespace

bool ggml_cuda_stream_enabled(const int cc) {
    static const bool disabled = env_flag_set("GGML_CUDA_NO_STREAM_REPACK");
    if (disabled) {
        return false;
    }
    return ampere_mma_available(cc) && cc < GGML_CUDA_CC_RUBIN;
}

bool ggml_cuda_stream_is_repacked(const ggml_tensor * src0) {
    if (!src0 || src0->view_src != nullptr || src0->data == nullptr) {
        return false;
    }
    auto & reg = get_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    return reg.ptr_to_buf.find(src0->data) != reg.ptr_to_buf.end();
}

void ggml_cuda_stream_on_buffer_free(ggml_backend_buffer_t buffer) {
    if (!buffer) {
        return;
    }
    auto & reg = get_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    reg.prepared_uids.clear();
    for (auto it = reg.ptr_to_buf.begin(); it != reg.ptr_to_buf.end(); ) {
        if (it->second == buffer) {
            it = reg.ptr_to_buf.erase(it);
        } else {
            ++it;
        }
    }
}

void ggml_cuda_stream_on_tensor_write(const void * data) {
    if (!data) {
        return;
    }
    auto & reg = get_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    if (reg.ptr_to_buf.erase(data) > 0) {
        reg.prepared_uids.clear();
    }
}

// ---------------------------------------------------------------- GPU repack kernels
static __device__ __forceinline__ uint32_t stream_load_u32_b2(const uint8_t * p) {
    const uint16_t lo = *(const uint16_t *) p;
    const uint16_t hi = *(const uint16_t *) (p + 2);
    return (uint32_t) lo | ((uint32_t) hi << 16);
}

static __global__ void k_repack_iq4_xs(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int tile0, const int ntiles_chunk, const int nsb) {
    const int idx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (idx >= ntiles_chunk * nsb) {
        return;
    }
    const int lt = idx / nsb;
    const int b  = idx % nsb;
    const int tile = tile0 + lt;
    const int lane = threadIdx.x % 32;
    const int g = lane / 4;
    const int t = lane % 4;

    const block_iq4_xs * r0 = (const block_iq4_xs *) (src + ((size_t)(16*tile + g    )*nsb + b)*sizeof(block_iq4_xs));
    const block_iq4_xs * r1 = (const block_iq4_xs *) (src + ((size_t)(16*tile + g + 8)*nsb + b)*sizeof(block_iq4_xs));
    uint8_t * o = dst + ((size_t) lt * nsb + b) * (16 * sizeof(block_iq4_xs));

    auto perm_nibs = [](uint32_t v) -> uint32_t {
        const uint32_t b0 = (v      ) & 0xFFu, b1 = (v >>  8) & 0xFFu;
        const uint32_t b2 = (v >> 16) & 0xFFu, b3 = (v >> 24) & 0xFFu;
        const uint32_t out0 = (b0 & 0xFu) | ((b1 & 0xFu) << 4);
        const uint32_t out1 = (b2 & 0xFu) | ((b3 & 0xFu) << 4);
        const uint32_t out2 = (b0 >> 4)   | ((b1 >> 4)   << 4);
        const uint32_t out3 = (b2 >> 4)   | ((b3 >> 4)   << 4);
        return out0 | (out1 << 8) | (out2 << 16) | (out3 << 24);
    };

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int4 out;
        out.x = (int) perm_nibs(*(const uint32_t *) (r0->qs + 16*(2*j    ) + 4*t));
        out.y = (int) perm_nibs(*(const uint32_t *) (r1->qs + 16*(2*j    ) + 4*t));
        out.z = (int) perm_nibs(*(const uint32_t *) (r0->qs + 16*(2*j + 1) + 4*t));
        out.w = (int) perm_nibs(*(const uint32_t *) (r1->qs + 16*(2*j + 1) + 4*t));
        *(int4 *) (o + 512*j + 16*lane) = out;
    }
    if (t == 0) {
        const int2 h0 = *(const int2 *) r0;
        const int2 h1 = *(const int2 *) r1;
        *(int4 *) (o + 2048 + 16*g) = make_int4(h0.x, h0.y, h1.x, h1.y);
    }
}

static __global__ void k_repack_q4_K(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int tile0, const int ntiles_chunk, const int nsb) {
    const int idx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (idx >= ntiles_chunk * nsb) {
        return;
    }
    const int lt = idx / nsb;
    const int b  = idx % nsb;
    const int tile = tile0 + lt;
    const int lane = threadIdx.x % 32;
    const int g = lane / 4;
    const int t = lane % 4;

    const block_q4_K * r0 = (const block_q4_K *) (src + ((size_t)(16*tile + g    )*nsb + b)*sizeof(block_q4_K));
    const block_q4_K * r1 = (const block_q4_K *) (src + ((size_t)(16*tile + g + 8)*nsb + b)*sizeof(block_q4_K));
    uint8_t * o = dst + ((size_t) lt * nsb + b) * (16 * sizeof(block_q4_K));

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int4 out;
        out.x = *(const int *) (r0->qs + 32*j + 4*t);
        out.y = *(const int *) (r0->qs + 32*j + 16 + 4*t);
        out.z = *(const int *) (r1->qs + 32*j + 4*t);
        out.w = *(const int *) (r1->qs + 32*j + 16 + 4*t);
        *(int4 *) (o + 512*j + 16*lane) = out;
    }
    if (t == 0) {
        *(int4 *) (o + 2048 + 32*g +  0) = *(const int4 *) r0;
        *(int4 *) (o + 2048 + 32*g + 16) = *(const int4 *) r1;
    }
}

static __global__ void k_repack_q5_K(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int tile0, const int ntiles_chunk, const int nsb) {
    const int idx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (idx >= ntiles_chunk * nsb) {
        return;
    }
    const int lt = idx / nsb;
    const int b  = idx % nsb;
    const int tile = tile0 + lt;
    const int lane = threadIdx.x % 32;
    const int g = lane / 4;
    const int t = lane % 4;

    const block_q5_K * r0 = (const block_q5_K *) (src + ((size_t)(16*tile + g    )*nsb + b)*sizeof(block_q5_K));
    const block_q5_K * r1 = (const block_q5_K *) (src + ((size_t)(16*tile + g + 8)*nsb + b)*sizeof(block_q5_K));
    uint8_t * o = dst + ((size_t) lt * nsb + b) * (16 * sizeof(block_q5_K));

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int4 out;
        out.x = *(const int *) (r0->qs + 32*j + 4*t);
        out.y = *(const int *) (r0->qs + 32*j + 16 + 4*t);
        out.z = *(const int *) (r1->qs + 32*j + 4*t);
        out.w = *(const int *) (r1->qs + 32*j + 16 + 4*t);
        *(int4 *) (o + 512*j + 16*lane) = out;
    }
    {
        int4 qh;
        qh.x = *(const int *) (r0->qh + 4*t);
        qh.y = *(const int *) (r0->qh + 16 + 4*t);
        qh.z = *(const int *) (r1->qh + 4*t);
        qh.w = *(const int *) (r1->qh + 16 + 4*t);
        *(int4 *) (o + 2048 + 16*lane) = qh;
    }
    if (t == 0) {
        *(int4 *) (o + 2560 + 32*g +  0) = *(const int4 *) r0;
        *(int4 *) (o + 2560 + 32*g + 16) = *(const int4 *) r1;
    }
}

static __global__ void k_repack_q6_K(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int tile0, const int ntiles_chunk, const int nsb) {
    const int idx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (idx >= ntiles_chunk * nsb) {
        return;
    }
    const int lt = idx / nsb;
    const int b  = idx % nsb;
    const int tile = tile0 + lt;
    const int lane = threadIdx.x % 32;
    const int g = lane / 4;
    const int t = lane % 4;

    const block_q6_K * r0 = (const block_q6_K *) (src + ((size_t)(16*tile + g    )*nsb + b)*sizeof(block_q6_K));
    const block_q6_K * r1 = (const block_q6_K *) (src + ((size_t)(16*tile + g + 8)*nsb + b)*sizeof(block_q6_K));
    uint8_t * o = dst + ((size_t) lt * nsb + b) * (16 * sizeof(block_q6_K));

#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int4 out;
            out.x = (int) stream_load_u32_b2(r0->ql + 64*n + 32*k + 4*t);
            out.y = (int) stream_load_u32_b2(r0->ql + 64*n + 32*k + 16 + 4*t);
            out.z = (int) stream_load_u32_b2(r1->ql + 64*n + 32*k + 4*t);
            out.w = (int) stream_load_u32_b2(r1->ql + 64*n + 32*k + 16 + 4*t);
            *(int4 *) (o + 512*(2*n + k) + 16*lane) = out;
        }
        int4 qh;
        qh.x = (int) stream_load_u32_b2(r0->qh + 32*n + 4*t);
        qh.y = (int) stream_load_u32_b2(r0->qh + 32*n + 16 + 4*t);
        qh.z = (int) stream_load_u32_b2(r1->qh + 32*n + 4*t);
        qh.w = (int) stream_load_u32_b2(r1->qh + 32*n + 16 + 4*t);
        *(int4 *) (o + 2048 + 512*n + 16*lane) = qh;
    }
    if (t == 0) {
        int4 sc0, sc1;
        sc0.x = (int) stream_load_u32_b2((const uint8_t *) r0->scales +  0);
        sc0.y = (int) stream_load_u32_b2((const uint8_t *) r0->scales +  4);
        sc0.z = (int) stream_load_u32_b2((const uint8_t *) r0->scales +  8);
        sc0.w = (int) stream_load_u32_b2((const uint8_t *) r0->scales + 12);
        sc1.x = (int) stream_load_u32_b2((const uint8_t *) r1->scales +  0);
        sc1.y = (int) stream_load_u32_b2((const uint8_t *) r1->scales +  4);
        sc1.z = (int) stream_load_u32_b2((const uint8_t *) r1->scales +  8);
        sc1.w = (int) stream_load_u32_b2((const uint8_t *) r1->scales + 12);
        *(int4 *) (o + 3072 + 32*g +  0) = sc0;
        *(int4 *) (o + 3072 + 32*g + 16) = sc1;
        const uint16_t d0 = *(const uint16_t *) &r0->d;
        const uint16_t d1 = *(const uint16_t *) &r1->d;
        *(uint32_t *) (o + 3328 + 4*g) = (uint32_t) d0 | ((uint32_t) d1 << 16);
    }
}

static __global__ void k_repack_q8_0(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int tile0, const int ntiles_chunk, const int nsb) {
    const int idx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (idx >= ntiles_chunk * nsb) {
        return;
    }
    const int lt = idx / nsb;
    const int b  = idx % nsb;
    const int tile = tile0 + lt;
    const int lane = threadIdx.x % 32;
    const int g = lane / 4;
    const int t = lane % 4;

    const int stride_blk = 8 * nsb;
    const block_q8_0 * r0 = (const block_q8_0 *) src + (size_t)(16*tile + g    ) * stride_blk + 8*b;
    const block_q8_0 * r1 = (const block_q8_0 *) src + (size_t)(16*tile + g + 8) * stride_blk + 8*b;
    uint8_t * o = dst + ((size_t) lt * nsb + b) * (16 * 8 * sizeof(block_q8_0));

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int4 out;
        out.x = (int) stream_load_u32_b2((const uint8_t *) r0[s].qs + 4*t);
        out.y = (int) stream_load_u32_b2((const uint8_t *) r1[s].qs + 4*t);
        out.z = (int) stream_load_u32_b2((const uint8_t *) r0[s].qs + 16 + 4*t);
        out.w = (int) stream_load_u32_b2((const uint8_t *) r1[s].qs + 16 + 4*t);
        *(int4 *) (o + 512*s + 16*lane) = out;
    }
    if (t < 2) {
        uint32_t d[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int s = 4*t + u;
            const uint16_t d0 = *(const uint16_t *) &r0[s].d;
            const uint16_t d1 = *(const uint16_t *) &r1[s].d;
            d[u] = (uint32_t) d0 | ((uint32_t) d1 << 16);
        }
        *(int4 *) (o + 4096 + 32*g + 16*t) = make_int4((int) d[0], (int) d[1], (int) d[2], (int) d[3]);
    }
}

static bool is_repackable_type(const ggml_type t) {
    static const bool allow_q8 = !env_flag_set("GGML_CUDA_NO_STREAM_REPACK_Q8");
    return t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
           (allow_q8 && t == GGML_TYPE_Q8_0);
}

void ggml_cuda_stream_prepare_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_stream_enabled(cc)) {
        return;
    }

    const uint64_t uid = cgraph->uid;
    if (uid != 0) {
        auto & reg = get_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        if (reg.prepared_uids.find(uid) != reg.prepared_uids.end()) {
            return;
        }
    }

    static const bool allow_non_weights = env_flag_set("GGML_CUDA_STREAM_REPACK_ALL");
    static const bool allow_mul_mat_id  = !env_flag_set("GGML_CUDA_NO_STREAM_REPACK_ID");

    // First pass: find any tensors referenced by non-MUL_MAT/MUL_MAT_ID ops (e.g. GET_ROWS, CPY) or incompatible ops.
    std::unordered_set<const void *> banned;
    std::vector<const ggml_tensor *> candidates;
    candidates.reserve(64);
    std::unordered_set<const void *> seen_cand;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!node || ggml_is_empty(node)) {
            continue;
        }
        const bool is_mm    = node->op == GGML_OP_MUL_MAT;
        const bool is_mm_id = allow_mul_mat_id && node->op == GGML_OP_MUL_MAT_ID;
        if (!is_mm && !is_mm_id) {
            for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
                const ggml_tensor * st = node->src[s];
                if (st->data) {
                    banned.insert(st->data);
                }
                if (st->view_src && st->view_src->data) {
                    banned.insert(st->view_src->data);
                }
            }
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!src0 || !src1 || !src0->data) {
            continue;
        }
        if (src0->view_src != nullptr) {
            if (src0->view_src->data) {
                banned.insert(src0->view_src->data);
            }
            continue;
        }
        if (src1->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
            banned.insert(src0->data);
            continue;
        }
        if (!is_repackable_type(src0->type)) {
            continue;
        }
        if (src0->name[0] != '\0' && std::strstr(src0->name, "embd") != nullptr) {
            banned.insert(src0->data);
            continue;
        }
        if (!src0->buffer) {
            continue;
        }
        const bool is_weight = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                               !(src0->flags & GGML_TENSOR_FLAG_PARAM);
        if (!is_weight && !allow_non_weights) {
            continue;
        }
        if (is_mm) {
            if (src0->ne[2] != 1 || src0->ne[3] != 1) {
                continue;
            }
        } else {
            if (src0->ne[3] != 1 || src0->ne[2] < 1) {
                continue;
            }
        }
        if (src0->ne[0] % QK_K != 0 || src0->ne[0] == 0 || src0->ne[1] < 16) {
            continue;
        }
        if (((uintptr_t) src0->data & 15) != 0) {
            continue;
        }
        // Only 2D Q8_0 MUL_MAT supports partial tail rows (ne[1] % 16 != 0, e.g. hc_down_inject ne[1]=260).
        if (src0->ne[1] % 16 != 0 && !(is_mm && src0->type == GGML_TYPE_Q8_0)) {
            continue;
        }
        const size_t bs         = ggml_type_size(src0->type);
        const size_t blck       = (size_t) ggml_blck_size(src0->type);
        const size_t unit_bytes = (QK_K / blck) * bs;
        if (src0->nb[0] != bs || src0->nb[1] != (size_t)(src0->ne[0] / QK_K) * unit_bytes) {
            continue;
        }
        if (is_mm_id && src0->nb[2] != (size_t) src0->ne[1] * src0->nb[1]) {
            continue;
        }
        if (!ggml_cuda_should_use_mmq(src0->type, cc, 64, is_mm_id ? src0->ne[2] : 0)) {
            continue;
        }
        if (seen_cand.insert(src0->data).second) {
            candidates.push_back(src0);
        }
    }

    if (candidates.empty()) {
        if (uid != 0) {
            auto & reg = get_registry();
            std::lock_guard<std::mutex> lock(reg.mtx);
            if (reg.prepared_uids.size() > 256) {
                reg.prepared_uids.clear();
            }
            reg.prepared_uids.insert(uid);
        }
        return;
    }

    // Filter out already-repacked and banned tensors.
    std::vector<const ggml_tensor *> todo;
    {
        auto & reg = get_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        for (const ggml_tensor * t : candidates) {
            if (banned.find(t->data) != banned.end()) {
                continue;
            }
            if (reg.ptr_to_buf.find(t->data) != reg.ptr_to_buf.end()) {
                continue;
            }
            todo.push_back(t);
        }
        if (todo.empty() && uid != 0) {
            if (reg.prepared_uids.size() > 256) {
                reg.prepared_uids.clear();
            }
            reg.prepared_uids.insert(uid);
        }
    }

    if (todo.empty()) {
        return;
    }

    // Repack each tensor in-place using a <= 4 MiB temporary scratch buffer from the CUDA pool.
    constexpr size_t TARGET_SCRATCH = 4 * 1024 * 1024;
    size_t max_scratch = 0;
    for (const ggml_tensor * t : todo) {
        const size_t nsb = (size_t) (t->ne[0] / QK_K);
        const size_t ntiles = (size_t) (t->ne[1] / 16) * (size_t) t->ne[2];
        const size_t unit_bytes = (QK_K / (size_t) ggml_blck_size(t->type)) * ggml_type_size(t->type);
        const size_t tile_bytes = nsb * 16 * unit_bytes;
        const size_t chunk_tiles = std::max<size_t>(1, std::min<size_t>(ntiles, TARGET_SCRATCH / tile_bytes));
        max_scratch = std::max(max_scratch, chunk_tiles * tile_bytes);
    }

    ggml_cuda_pool_alloc<uint8_t> scratch(ctx.pool(), max_scratch);
    cudaStream_t stream = ctx.stream();

    for (const ggml_tensor * t : todo) {
        const int nsb    = (int) (t->ne[0] / QK_K);
        const int ntiles = (int) ((t->ne[1] / 16) * t->ne[2]);
        const size_t unit_bytes = (QK_K / (size_t) ggml_blck_size(t->type)) * ggml_type_size(t->type);
        const size_t tile_bytes = (size_t) nsb * 16 * unit_bytes;
        const int chunk_tiles = (int) std::max<size_t>(1, std::min<size_t>((size_t) ntiles, max_scratch / tile_bytes));
        uint8_t * data = (uint8_t *) t->data;

        for (int t0 = 0; t0 < ntiles; t0 += chunk_tiles) {
            const int nt = std::min(chunk_tiles, ntiles - t0);
            const int nunits = nt * nsb;
            const int nblocks = (nunits + 3) / 4;
            switch (t->type) {
                case GGML_TYPE_IQ4_XS:
                    k_repack_iq4_xs<<<nblocks, 128, 0, stream>>>(data, scratch.get(), t0, nt, nsb);
                    break;
                case GGML_TYPE_Q4_K:
                    k_repack_q4_K<<<nblocks, 128, 0, stream>>>(data, scratch.get(), t0, nt, nsb);
                    break;
                case GGML_TYPE_Q5_K:
                    k_repack_q5_K<<<nblocks, 128, 0, stream>>>(data, scratch.get(), t0, nt, nsb);
                    break;
                case GGML_TYPE_Q6_K:
                    k_repack_q6_K<<<nblocks, 128, 0, stream>>>(data, scratch.get(), t0, nt, nsb);
                    break;
                case GGML_TYPE_Q8_0:
                    k_repack_q8_0<<<nblocks, 128, 0, stream>>>(data, scratch.get(), t0, nt, nsb);
                    break;
                default:
                    GGML_ABORT("unexpected type in stream repack");
            }
            CUDA_CHECK(cudaMemcpyAsync(
                data + (size_t) t0 * tile_bytes,
                scratch.get(),
                (size_t) nt * tile_bytes,
                cudaMemcpyDeviceToDevice,
                stream));
        }

        auto & reg = get_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        reg.ptr_to_buf[t->data] = t->buffer;
    }
}

// ---------------------------------------------------------------- streaming matmul kernels
#if defined(CP_ASYNC_AVAILABLE)

static __device__ __forceinline__ void stream_mma_s8(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

static __device__ __forceinline__ void stream_mma_s8_k16(int (&c)[4], int a0, int a1, int b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}

static __device__ __forceinline__ void stream_lut_iq4(int q, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, int & lo, int & hi) {
    const uint32_t sel = ((q >> 1) & 0x44444444u) | 0x32103210u;
    const uint32_t l0 = __byte_perm(t0, t1, q),       h0 = __byte_perm(t2, t3, q);
    const uint32_t l1 = __byte_perm(t0, t1, q >> 16), h1 = __byte_perm(t2, t3, q >> 16);
    lo = (int) __byte_perm(l0, h0, sel);
    hi = (int) __byte_perm(l1, h1, sel >> 16);
}

static __device__ __forceinline__ int stream_unpack_q45_scales(const int scales[3], int idx) {
    if (idx == 0) return scales[0] & 0x3F3F3F3F;
    if (idx == 2) return scales[1] & 0x3F3F3F3F;
    if (idx == 1) return (scales[2] & 0x0F0F0F0F) | ((scales[0] & 0xC0C0C0C0) >> 2);
    return ((scales[2] >> 4) & 0x0F0F0F0F) | ((scales[1] & 0xC0C0C0C0) >> 2);
}

static __device__ __forceinline__ float4 stream_ldg_f4(const int4 * p) {
    return __ldg((const float4 *) p);
}

template <int NWARPS, int KSPLIT, int NCG, bool HAS_IDS = false, bool HC_DOWN_SILU = false>
static __device__ __forceinline__ void stream_reduce_and_store(
        float (&sum)[NCG][4], float * __restrict__ dst,
        const int nrows_x, const int ncols, const int stride_col_dst,
        const int tile, const int g, const int t,
        const int * __restrict__ pair = nullptr, const int ncols_dst = 0, const int stride_channel_dst = 0,
        float * __restrict__ lo_dst = nullptr, const int stride_col_lo = 0, const int n_lo = 0, const float lo_scale = 1.0f) {
    const int warp_in_blk = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if constexpr (KSPLIT > 1) {
        static_assert(NWARPS == KSPLIT);
        __shared__ float sbuf[(KSPLIT - 1) * NCG * 4 * 32];
        if (warp_in_blk > 0) {
#pragma unroll
            for (int c = 0; c < NCG; ++c) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sbuf[(((warp_in_blk - 1)*NCG + c)*4 + l)*32 + lane] = sum[c][l];
                }
            }
        }
        __syncthreads();
        if (warp_in_blk > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < KSPLIT - 1; ++w) {
#pragma unroll
            for (int c = 0; c < NCG; ++c) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sum[c][l] += sbuf[((w*NCG + c)*4 + l)*32 + lane];
                }
            }
        }
    }
    const int r0 = 16*tile + g;
    if (r0 >= nrows_x) {
        return;
    }
    const bool has_r1 = (r0 + 8 < nrows_x);
    auto store_val = [&](const int r, const int col, const float val) {
        if constexpr (HC_DOWN_SILU) {
            if (r < n_lo) {
                const float v = val * lo_scale;
                lo_dst[(int64_t) col * stride_col_lo + r] = v / (1.0f + expf(-v));
                return;
            }
        }
        dst[(int64_t) col * stride_col_dst + r] = val;
    };
#pragma unroll
    for (int c = 0; c < NCG; ++c) {
        const int col0 = 8*c + 2*t;
        const int col1 = col0 + 1;
        if (col0 < ncols) {
            if constexpr (HAS_IDS) {
                const int e0 = pair[2 + col0];
                float * d0 = dst + (int64_t)(e0 / ncols_dst) * stride_channel_dst + (int64_t)(e0 % ncols_dst) * stride_col_dst;
                d0[r0] = sum[c][0];
                if (has_r1) { d0[r0 + 8] = sum[c][2]; }
            } else {
                store_val(r0, col0, sum[c][0]);
                if (has_r1) { store_val(r0 + 8, col0, sum[c][2]); }
            }
        }
        if (col1 < ncols) {
            if constexpr (HAS_IDS) {
                const int e1 = pair[2 + col1];
                float * d1 = dst + (int64_t)(e1 / ncols_dst) * stride_channel_dst + (int64_t)(e1 % ncols_dst) * stride_col_dst;
                d1[r0] = sum[c][1];
                if (has_r1) { d1[r0 + 8] = sum[c][3]; }
            } else {
                store_val(r0, col1, sum[c][1]);
                if (has_r1) { store_val(r0 + 8, col1, sum[c][3]); }
            }
        }
    }
}

#endif // defined(CP_ASYNC_AVAILABLE)

template <int NWARPS, int KSPLIT, int MINBLK, int NCG, bool HAS_IDS = false>
static __global__ void __launch_bounds__(NWARPS*32, MINBLK) k_stream_iq4_xs(
        const uint8_t * __restrict__ w, const int4 * __restrict__ y_ptr, float * __restrict__ dst,
        const int nrows_x, const int ncols_in, const int nsb,
        const int stride_col_dst, const int stride_channel_dst, const int stride_sample_dst,
        const int * __restrict__ pairs = nullptr, const size_t stride_expert_bytes = 0) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int TILEB = 2176;
    const int warp_in_blk = threadIdx.x / 32;
    const int tile = (KSPLIT > 1) ? blockIdx.x : (blockIdx.x * NWARPS + warp_in_blk);
    if (tile >= nrows_x / 16) {
        return;
    }
    int ncols = ncols_in;
    const int * pair = nullptr;
    if constexpr (HAS_IDS) {
        pair  = pairs + (size_t) blockIdx.y * MMQ_FEW_PAIR_INTS;
        ncols = pair[1];
        if (ncols == 0) {
            return;
        }
        w += (size_t) pair[0] * stride_expert_bytes;
    }
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint8_t * wt = w + (size_t) tile * nsb * TILEB;

    const int4 * y_base = y_ptr + ((int64_t) blockIdx.z * gridDim.y + blockIdx.y) * nsb * NCG * MMQ_FEW_Q8_1_INT4;
    float * dst_base = HAS_IDS ? dst : (dst + (int64_t) blockIdx.z * stride_sample_dst + (int64_t) blockIdx.y * stride_channel_dst);

    float sum[NCG][4] = {{0.0f}};
    for (int b = (KSPLIT > 1 ? warp_in_blk : 0); b < nsb; b += KSPLIT) {
        const uint8_t * wb = wt + (size_t) b * TILEB;
        const int4 qs[4] = {
            __ldg((const int4 *) (wb +    0 + 16*lane)),
            __ldg((const int4 *) (wb +  512 + 16*lane)),
            __ldg((const int4 *) (wb + 1024 + 16*lane)),
            __ldg((const int4 *) (wb + 1536 + 16*lane)),
        };
        const int4 hdr = __ldg((const int4 *) (wb + 2048) + g);

        const int4 * yb = y_base + (size_t) b * NCG * MMQ_FEW_Q8_1_INT4;
        const uint32_t dsh0 = (uint32_t) hdr.x, sl0 = (uint32_t) hdr.y;
        const uint32_t dsh1 = (uint32_t) hdr.z, sl1 = (uint32_t) hdr.w;
        const uint32_t sh0 = dsh0 >> 16, sh1 = dsh1 >> 16;

        float sd4[NCG][4] = {{0.0f}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int4 v = qs[j];
            int4 xv[NCG];
            float4 dv[NCG];
#pragma unroll
            for (int c = 0; c < NCG; ++c) {
                const int4 * yc = yb + c * MMQ_FEW_Q8_1_INT4;
                xv[c] = __ldg(yc + j*32 + lane);
                dv[c] = stream_ldg_f4(yc + 4*32 + 4*t + j);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int s = 2*j + h;
                int a0, a2, a1, a3;
                stream_lut_iq4(h ? v.z : v.x, t0, t1, t2, t3, a0, a2);
                stream_lut_iq4(h ? v.w : v.y, t0, t1, t2, t3, a1, a3);
                const int l0 = (int) (((sl0 >> (4*s)) & 0xFu) | (((sh0 >> (2*s)) & 3u) << 4)) - 32;
                const int l1 = (int) (((sl1 >> (4*s)) & 0xFu) | (((sh1 >> (2*s)) & 3u) << 4)) - 32;
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
                    int cc[4];
                    stream_mma_s8(cc, a0, a1, a2, a3, h ? xv[c].z : xv[c].x, h ? xv[c].w : xv[c].y);
                    const float dx = h ? dv[c].z : dv[c].x;
                    const float dy = h ? dv[c].w : dv[c].y;
                    sd4[c][0] += dx * float(cc[0] * l0);
                    sd4[c][1] += dy * float(cc[1] * l0);
                    sd4[c][2] += dx * float(cc[2] * l1);
                    sd4[c][3] += dy * float(cc[3] * l1);
                }
            }
        }
        const float f0 = __half2float(__ushort_as_half(dsh0 & 0xFFFFu));
        const float f1 = __half2float(__ushort_as_half(dsh1 & 0xFFFFu));
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
            sum[c][0] += f0 * sd4[c][0];
            sum[c][1] += f0 * sd4[c][1];
            sum[c][2] += f1 * sd4[c][2];
            sum[c][3] += f1 * sd4[c][3];
        }
    }
    stream_reduce_and_store<NWARPS, KSPLIT, NCG, HAS_IDS>(sum, dst_base, nrows_x, ncols, stride_col_dst, tile, g, t, pair, ncols_in, stride_channel_dst);
#else
    GGML_UNUSED_VARS(w, y_ptr, dst, nrows_x, ncols_in, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst, pairs, stride_expert_bytes);
    NO_DEVICE_CODE;
#endif
}

template <bool IS_Q5, int NWARPS, int KSPLIT, int MINBLK, int NCG, bool HAS_IDS = false>
static __global__ void __launch_bounds__(NWARPS*32, MINBLK) k_stream_q45_K(
        const uint8_t * __restrict__ w, const int4 * __restrict__ y_ptr, float * __restrict__ dst,
        const int nrows_x, const int ncols_in, const int nsb,
        const int stride_col_dst, const int stride_channel_dst, const int stride_sample_dst,
        const int * __restrict__ pairs = nullptr, const size_t stride_expert_bytes = 0) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int TILEB = IS_Q5 ? 2816 : 2304;
    const int warp_in_blk = threadIdx.x / 32;
    const int tile = (KSPLIT > 1) ? blockIdx.x : (blockIdx.x * NWARPS + warp_in_blk);
    if (tile >= nrows_x / 16) {
        return;
    }
    int ncols = ncols_in;
    const int * pair = nullptr;
    if constexpr (HAS_IDS) {
        pair  = pairs + (size_t) blockIdx.y * MMQ_FEW_PAIR_INTS;
        ncols = pair[1];
        if (ncols == 0) {
            return;
        }
        w += (size_t) pair[0] * stride_expert_bytes;
    }
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const uint8_t * wt = w + (size_t) tile * nsb * TILEB;

    const int4 * y_base = y_ptr + ((int64_t) blockIdx.z * gridDim.y + blockIdx.y) * nsb * NCG * MMQ_FEW_Q8_1_INT4;
    float * dst_base = HAS_IDS ? dst : (dst + (int64_t) blockIdx.z * stride_sample_dst + (int64_t) blockIdx.y * stride_channel_dst);

    float sum[NCG][4] = {{0.0f}};
    for (int b = (KSPLIT > 1 ? warp_in_blk : 0); b < nsb; b += KSPLIT) {
        const uint8_t * wb = wt + (size_t) b * TILEB;
        const int4 qs[4] = {
            __ldg((const int4 *) (wb +    0 + 16*lane)),
            __ldg((const int4 *) (wb +  512 + 16*lane)),
            __ldg((const int4 *) (wb + 1024 + 16*lane)),
            __ldg((const int4 *) (wb + 1536 + 16*lane)),
        };
        [[maybe_unused]] int4 qh;
        int4 hdr0, hdr1;
        if constexpr (IS_Q5) {
            qh   = __ldg((const int4 *) (wb + 2048 + 16*lane));
            hdr0 = __ldg((const int4 *) (wb + 2560) + 2*g);
            hdr1 = __ldg((const int4 *) (wb + 2560) + 2*g + 1);
        } else {
            hdr0 = __ldg((const int4 *) (wb + 2048) + 2*g);
            hdr1 = __ldg((const int4 *) (wb + 2048) + 2*g + 1);
        }
        const int4 * yb = y_base + (size_t) b * NCG * MMQ_FEW_Q8_1_INT4;
        const int sc0_arr[3] = {hdr0.y, hdr0.z, hdr0.w};
        const int sc1_arr[3] = {hdr1.y, hdr1.z, hdr1.w};
        const int sc0[2] = {stream_unpack_q45_scales(sc0_arr, 0), stream_unpack_q45_scales(sc0_arr, 1)};
        const int mn0[2] = {stream_unpack_q45_scales(sc0_arr, 2), stream_unpack_q45_scales(sc0_arr, 3)};
        const int sc1[2] = {stream_unpack_q45_scales(sc1_arr, 0), stream_unpack_q45_scales(sc1_arr, 1)};
        const int mn1[2] = {stream_unpack_q45_scales(sc1_arr, 2), stream_unpack_q45_scales(sc1_arr, 3)};

        float sum_d[NCG][4] = {{0.0f}};
        float sum_m[NCG][4] = {{0.0f}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int4 v = qs[j];
            int4 xv[NCG];
            int4 dsv[NCG];
#pragma unroll
            for (int c = 0; c < NCG; ++c) {
                const int4 * yc = yb + c * MMQ_FEW_Q8_1_INT4;
                xv[c]  = __ldg(yc + j*32 + lane);
                dsv[c] = __ldg(yc + 4*32 + 4*t + j);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int s = 2*j + h;
                const int sh = 4*h;
                int a0 = (v.x >> sh) & 0x0F0F0F0F;
                int a2 = (v.y >> sh) & 0x0F0F0F0F;
                int a1 = (v.z >> sh) & 0x0F0F0F0F;
                int a3 = (v.w >> sh) & 0x0F0F0F0F;
                if constexpr (IS_Q5) {
                    a0 |= ((qh.x >> s) & 0x01010101) << 4;
                    a2 |= ((qh.y >> s) & 0x01010101) << 4;
                    a1 |= ((qh.z >> s) & 0x01010101) << 4;
                    a3 |= ((qh.w >> s) & 0x01010101) << 4;
                }
                const int l0 = (sc0[s/4] >> (8*(s%4))) & 0xFF;
                const int l1 = (sc1[s/4] >> (8*(s%4))) & 0xFF;
                const float m0 = (float) ((mn0[s/4] >> (8*(s%4))) & 0xFF);
                const float m1 = (float) ((mn1[s/4] >> (8*(s%4))) & 0xFF);
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
                    int cc[4];
                    stream_mma_s8(cc, a0, a1, a2, a3, h ? xv[c].z : xv[c].x, h ? xv[c].w : xv[c].y);
                    const half2 * ds = (const half2 *) &dsv[c];
                    const float2 fds0 = __half22float2(ds[2*h + 0]);
                    const float2 fds1 = __half22float2(ds[2*h + 1]);
                    sum_d[c][0] += fds0.x * float(cc[0] * l0);
                    sum_d[c][1] += fds1.x * float(cc[1] * l0);
                    sum_d[c][2] += fds0.x * float(cc[2] * l1);
                    sum_d[c][3] += fds1.x * float(cc[3] * l1);
                    sum_m[c][0] += m0 * fds0.y;
                    sum_m[c][1] += m0 * fds1.y;
                    sum_m[c][2] += m1 * fds0.y;
                    sum_m[c][3] += m1 * fds1.y;
                }
            }
        }
        const float2 dm0 = __half22float2(*(const half2 *) &hdr0.x);
        const float2 dm1 = __half22float2(*(const half2 *) &hdr1.x);
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
            sum[c][0] += dm0.x * sum_d[c][0] - dm0.y * sum_m[c][0];
            sum[c][1] += dm0.x * sum_d[c][1] - dm0.y * sum_m[c][1];
            sum[c][2] += dm1.x * sum_d[c][2] - dm1.y * sum_m[c][2];
            sum[c][3] += dm1.x * sum_d[c][3] - dm1.y * sum_m[c][3];
        }
    }
    stream_reduce_and_store<NWARPS, KSPLIT, NCG, HAS_IDS>(sum, dst_base, nrows_x, ncols, stride_col_dst, tile, g, t, pair, ncols_in, stride_channel_dst);
#else
    GGML_UNUSED_VARS(w, y_ptr, dst, nrows_x, ncols_in, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst, pairs, stride_expert_bytes);
    NO_DEVICE_CODE;
#endif
}

template <int NWARPS, int KSPLIT, int MINBLK, int NCG, bool HAS_IDS = false>
static __global__ void __launch_bounds__(NWARPS*32, MINBLK) k_stream_q6_K(
        const uint8_t * __restrict__ w, const int4 * __restrict__ y_ptr, float * __restrict__ dst,
        const int nrows_x, const int ncols_in, const int nsb,
        const int stride_col_dst, const int stride_channel_dst, const int stride_sample_dst,
        const int * __restrict__ pairs = nullptr, const size_t stride_expert_bytes = 0) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int TILEB = 3360;
    const int warp_in_blk = threadIdx.x / 32;
    const int tile = (KSPLIT > 1) ? blockIdx.x : (blockIdx.x * NWARPS + warp_in_blk);
    if (tile >= nrows_x / 16) {
        return;
    }
    int ncols = ncols_in;
    const int * pair = nullptr;
    if constexpr (HAS_IDS) {
        pair  = pairs + (size_t) blockIdx.y * MMQ_FEW_PAIR_INTS;
        ncols = pair[1];
        if (ncols == 0) {
            return;
        }
        w += (size_t) pair[0] * stride_expert_bytes;
    }
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const uint8_t * wt = w + (size_t) tile * nsb * TILEB;

    const int4 * y_base = y_ptr + ((int64_t) blockIdx.z * gridDim.y + blockIdx.y) * nsb * NCG * MMQ_FEW_Q8_1_INT4;
    float * dst_base = HAS_IDS ? dst : (dst + (int64_t) blockIdx.z * stride_sample_dst + (int64_t) blockIdx.y * stride_channel_dst);

    float sum[NCG][4] = {{0.0f}};
    for (int b = (KSPLIT > 1 ? warp_in_blk : 0); b < nsb; b += KSPLIT) {
        const uint8_t * wb = wt + (size_t) b * TILEB;
        const int4 * yb = y_base + (size_t) b * NCG * MMQ_FEW_Q8_1_INT4;
        const int4 sc0 = __ldg((const int4 *) (wb + 3072) + 2*g);
        const int4 sc1 = __ldg((const int4 *) (wb + 3072) + 2*g + 1);
        const uint32_t d01 = __ldg((const uint32_t *) (wb + 3328) + g);
        const int sc0_w[4] = {sc0.x, sc0.y, sc0.z, sc0.w};
        const int sc1_w[4] = {sc1.x, sc1.y, sc1.z, sc1.w};

        float sum_d[NCG][4] = {{0.0f}};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int4 ql0 = __ldg((const int4 *) (wb + 512*(2*n + 0) + 16*lane));
            const int4 ql1 = __ldg((const int4 *) (wb + 512*(2*n + 1) + 16*lane));
            const int4 qh  = __ldg((const int4 *) (wb + 2048 + 512*n + 16*lane));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int s = 4*n + j;
                const int4 v = (j % 2 == 0) ? ql0 : ql1;
                const int shl = 4*(j / 2);
                const int shh = 2*j;
                const int lo0 = __vsub4(((v.x >> shl) & 0x0F0F0F0F) | (((qh.x >> shh) & 0x03030303) << 4), 0x20202020);
                const int hi0 = __vsub4(((v.y >> shl) & 0x0F0F0F0F) | (((qh.y >> shh) & 0x03030303) << 4), 0x20202020);
                const int lo1 = __vsub4(((v.z >> shl) & 0x0F0F0F0F) | (((qh.z >> shh) & 0x03030303) << 4), 0x20202020);
                const int hi1 = __vsub4(((v.w >> shl) & 0x0F0F0F0F) | (((qh.w >> shh) & 0x03030303) << 4), 0x20202020);
                const int sw0 = sc0_w[s/2] >> (16*(s%2));
                const int sw1 = sc1_w[s/2] >> (16*(s%2));
                const int sc_lo0 = (int8_t) sw0, sc_hi0 = (int8_t) (sw0 >> 8);
                const int sc_lo1 = (int8_t) sw1, sc_hi1 = (int8_t) (sw1 >> 8);
                const int sj = s / 2, sh = s % 2;
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
                    const int4 * yc = yb + c * MMQ_FEW_Q8_1_INT4;
                    const int4 xv = __ldg(yc + sj*32 + lane);
                    const float4 dv = stream_ldg_f4(yc + 4*32 + 4*t + sj);
                    int clo[4], chi[4];
                    stream_mma_s8_k16(clo, lo0, lo1, sh ? xv.z : xv.x);
                    stream_mma_s8_k16(chi, hi0, hi1, sh ? xv.w : xv.y);
                    const float dx = sh ? dv.z : dv.x;
                    const float dy = sh ? dv.w : dv.y;
                    sum_d[c][0] += dx * float(clo[0]*sc_lo0 + chi[0]*sc_hi0);
                    sum_d[c][1] += dy * float(clo[1]*sc_lo0 + chi[1]*sc_hi0);
                    sum_d[c][2] += dx * float(clo[2]*sc_lo1 + chi[2]*sc_hi1);
                    sum_d[c][3] += dy * float(clo[3]*sc_lo1 + chi[3]*sc_hi1);
                }
            }
        }
        const float2 fd = __half22float2(*(const half2 *) &d01);
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
            sum[c][0] += fd.x * sum_d[c][0];
            sum[c][1] += fd.x * sum_d[c][1];
            sum[c][2] += fd.y * sum_d[c][2];
            sum[c][3] += fd.y * sum_d[c][3];
        }
    }
    stream_reduce_and_store<NWARPS, KSPLIT, NCG, HAS_IDS>(sum, dst_base, nrows_x, ncols, stride_col_dst, tile, g, t, pair, ncols_in, stride_channel_dst);
#else
    GGML_UNUSED_VARS(w, y_ptr, dst, nrows_x, ncols_in, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst, pairs, stride_expert_bytes);
    NO_DEVICE_CODE;
#endif
}

template <int NWARPS, int KSPLIT, int MINBLK, int NCG, bool HAS_IDS = false, bool SPLIT_K_CTA = false, bool HC_DOWN_SILU = false>
static __global__ void __launch_bounds__(NWARPS*32, MINBLK) k_stream_q8_0(
        const uint8_t * __restrict__ w, const int4 * __restrict__ y_ptr, float * __restrict__ dst,
        const int nrows_x, const int ncols_in, const int nsb,
        const int stride_col_dst, const int stride_channel_dst, const int stride_sample_dst,
        const int * __restrict__ pairs = nullptr, const size_t stride_expert_bytes = 0,
        float * __restrict__ partials = nullptr, int * __restrict__ split_counters = nullptr,
        float * __restrict__ lo_dst = nullptr, const int stride_col_lo = 0, const int n_lo = 0, const float lo_scale = 1.0f) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int TILEB = 4352;
    const int warp_in_blk = threadIdx.x / 32;
    const int ntiles_total = (nrows_x + 15) / 16;
    const int full_tiles   = nrows_x / 16;
    const int tile = (KSPLIT > 1 || SPLIT_K_CTA) ? blockIdx.x : (blockIdx.x * NWARPS + warp_in_blk);
    if (tile >= ntiles_total) {
        return;
    }
    int ncols = ncols_in;
    const int * pair = nullptr;
    if constexpr (HAS_IDS) {
        pair  = pairs + (size_t) blockIdx.y * MMQ_FEW_PAIR_INTS;
        ncols = pair[1];
        if (ncols == 0) {
            return;
        }
        w += (size_t) pair[0] * stride_expert_bytes;
    }
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;

    const int4 * y_base = SPLIT_K_CTA
        ? y_ptr
        : (y_ptr + ((int64_t) blockIdx.z * gridDim.y + blockIdx.y) * nsb * NCG * MMQ_FEW_Q8_1_INT4);
    float * dst_base = (HAS_IDS || SPLIT_K_CTA)
        ? dst
        : (dst + (int64_t) blockIdx.z * stride_sample_dst + (int64_t) blockIdx.y * stride_channel_dst);

    const int bk     = SPLIT_K_CTA ? blockIdx.y : 0;
    const int n_bk   = SPLIT_K_CTA ? gridDim.y  : 1;
    const int b_init = SPLIT_K_CTA ? (bk * KSPLIT + warp_in_blk) : (KSPLIT > 1 ? warp_in_blk : 0);
    const int b_step = SPLIT_K_CTA ? (n_bk * KSPLIT) : KSPLIT;

    float sum[NCG][4] = {{0.0f}};
    if (tile < full_tiles) {
        const uint8_t * wt = w + (size_t) tile * nsb * TILEB;
        for (int b = b_init; b < nsb; b += b_step) {
            const uint8_t * wb = wt + (size_t) b * TILEB;
            const int4 * yb = y_base + (size_t) b * NCG * MMQ_FEW_Q8_1_INT4;
            const int4 d_lo = __ldg((const int4 *) (wb + 4096) + 2*g + 0);
            const int4 d_hi = __ldg((const int4 *) (wb + 4096) + 2*g + 1);
            const uint32_t d_u32[8] = {
                (uint32_t) d_lo.x, (uint32_t) d_lo.y, (uint32_t) d_lo.z, (uint32_t) d_lo.w,
                (uint32_t) d_hi.x, (uint32_t) d_hi.y, (uint32_t) d_hi.z, (uint32_t) d_hi.w
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int4 v0 = __ldg((const int4 *) (wb + 512*(2*j + 0) + 16*lane));
                const int4 v1 = __ldg((const int4 *) (wb + 512*(2*j + 1) + 16*lane));
                const float2 f0 = __half22float2(*(const half2 *) &d_u32[2*j + 0]);
                const float2 f1 = __half22float2(*(const half2 *) &d_u32[2*j + 1]);
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
                    const int4 * yc = yb + c * MMQ_FEW_Q8_1_INT4;
                    const int4 xv = __ldg(yc + j*32 + lane);
                    const float4 dv = stream_ldg_f4(yc + 4*32 + 4*t + j);
                    int cc0[4], cc1[4];
                    stream_mma_s8(cc0, v0.x, v0.y, v0.z, v0.w, xv.x, xv.y);
                    stream_mma_s8(cc1, v1.x, v1.y, v1.z, v1.w, xv.z, xv.w);
                    sum[c][0] += f0.x * (dv.x * float(cc0[0])) + f1.x * (dv.z * float(cc1[0]));
                    sum[c][1] += f0.x * (dv.y * float(cc0[1])) + f1.x * (dv.w * float(cc1[1]));
                    sum[c][2] += f0.y * (dv.x * float(cc0[2])) + f1.y * (dv.z * float(cc1[2]));
                    sum[c][3] += f0.y * (dv.y * float(cc0[3])) + f1.y * (dv.w * float(cc1[3]));
                }
            }
        }
    } else {
        // Untouched raw block_q8_0 tail rows [full_tiles*16 .. nrows_x-1]
        const int r0_abs = 16*tile + g;
        const int r1_abs = r0_abs + 8;
        const bool ok0 = (r0_abs < nrows_x);
        const bool ok1 = (r1_abs < nrows_x);
        const int stride_blk = 8 * nsb;
        const block_q8_0 * base_raw = (const block_q8_0 *) (w + (size_t) full_tiles * nsb * TILEB);
        const block_q8_0 * row0_ptr = ok0 ? (base_raw + (size_t)(r0_abs - 16*full_tiles) * stride_blk) : nullptr;
        const block_q8_0 * row1_ptr = ok1 ? (base_raw + (size_t)(r1_abs - 16*full_tiles) * stride_blk) : nullptr;
        for (int b = b_init; b < nsb; b += b_step) {
            const int4 * yb = y_base + (size_t) b * NCG * MMQ_FEW_Q8_1_INT4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int4 xv[NCG];
                float4 dv[NCG];
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
                    const int4 * yc = yb + c * MMQ_FEW_Q8_1_INT4;
                    xv[c] = __ldg(yc + j*32 + lane);
                    dv[c] = stream_ldg_f4(yc + 4*32 + 4*t + j);
                }
                const int s0 = 8*b + 2*j;
                const int s1 = s0 + 1;
                const int a0_0 = ok0 ? (int) stream_load_u32_b2((const uint8_t *) row0_ptr[s0].qs + 4*t) : 0;
                const int a1_0 = ok1 ? (int) stream_load_u32_b2((const uint8_t *) row1_ptr[s0].qs + 4*t) : 0;
                const int a2_0 = ok0 ? (int) stream_load_u32_b2((const uint8_t *) row0_ptr[s0].qs + 16 + 4*t) : 0;
                const int a3_0 = ok1 ? (int) stream_load_u32_b2((const uint8_t *) row1_ptr[s0].qs + 16 + 4*t) : 0;
                const int a0_1 = ok0 ? (int) stream_load_u32_b2((const uint8_t *) row0_ptr[s1].qs + 4*t) : 0;
                const int a1_1 = ok1 ? (int) stream_load_u32_b2((const uint8_t *) row1_ptr[s1].qs + 4*t) : 0;
                const int a2_1 = ok0 ? (int) stream_load_u32_b2((const uint8_t *) row0_ptr[s1].qs + 16 + 4*t) : 0;
                const int a3_1 = ok1 ? (int) stream_load_u32_b2((const uint8_t *) row1_ptr[s1].qs + 16 + 4*t) : 0;
                const float f0x = ok0 ? __half2float(row0_ptr[s0].d) : 0.0f;
                const float f0y = ok1 ? __half2float(row1_ptr[s0].d) : 0.0f;
                const float f1x = ok0 ? __half2float(row0_ptr[s1].d) : 0.0f;
                const float f1y = ok1 ? __half2float(row1_ptr[s1].d) : 0.0f;
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
                    int cc0[4], cc1[4];
                    stream_mma_s8(cc0, a0_0, a1_0, a2_0, a3_0, xv[c].x, xv[c].y);
                    stream_mma_s8(cc1, a0_1, a1_1, a2_1, a3_1, xv[c].z, xv[c].w);
                    sum[c][0] += f0x * (dv[c].x * float(cc0[0])) + f1x * (dv[c].z * float(cc1[0]));
                    sum[c][1] += f0x * (dv[c].y * float(cc0[1])) + f1x * (dv[c].w * float(cc1[1]));
                    sum[c][2] += f0y * (dv[c].x * float(cc0[2])) + f1y * (dv[c].z * float(cc1[2]));
                    sum[c][3] += f0y * (dv[c].y * float(cc0[3])) + f1y * (dv[c].w * float(cc1[3]));
                }
            }
        }
    }

    if constexpr (SPLIT_K_CTA) {
        if constexpr (KSPLIT > 1) {
            __shared__ float sbuf[(KSPLIT - 1) * NCG * 4 * 32];
            if (warp_in_blk > 0) {
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        sbuf[(((warp_in_blk - 1)*NCG + c)*4 + l)*32 + lane] = sum[c][l];
                    }
                }
            }
            __syncthreads();
            if (warp_in_blk > 0) {
                return;
            }
#pragma unroll
            for (int w_i = 0; w_i < KSPLIT - 1; ++w_i) {
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        sum[c][l] += sbuf[((w_i*NCG + c)*4 + l)*32 + lane];
                    }
                }
            }
        } else if (warp_in_blk > 0) {
            return;
        }
        const size_t slice_stride = (size_t) NCG * 4 * 32;
        float * my_p = partials + ((size_t) tile * n_bk + bk) * slice_stride;
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                my_p[(c*4 + l)*32 + lane] = sum[c][l];
            }
        }
        __syncwarp();
        __threadfence();
        int is_last = 0;
        if (lane == 0) {
            is_last = (atomicAdd(&split_counters[tile], 1) == n_bk - 1) ? 1 : 0;
        }
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (!is_last) {
            return;
        }
        if (lane == 0) {
            split_counters[tile] = 0;
        }
        float final_sum[NCG][4] = {{0.0f}};
        const float * tile_p = partials + (size_t) tile * n_bk * slice_stride;
        for (int k_i = 0; k_i < n_bk; ++k_i) {
            const float * pk = tile_p + (size_t) k_i * slice_stride;
#pragma unroll
            for (int c = 0; c < NCG; ++c) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    final_sum[c][l] += __ldcg(pk + (c*4 + l)*32 + lane);
                }
            }
        }
        stream_reduce_and_store<1, 1, NCG, false, HC_DOWN_SILU>(
            final_sum, dst_base, nrows_x, ncols, stride_col_dst, tile, g, t,
            nullptr, 0, 0, lo_dst, stride_col_lo, n_lo, lo_scale);
    } else {
        stream_reduce_and_store<NWARPS, KSPLIT, NCG, HAS_IDS, HC_DOWN_SILU>(
            sum, dst_base, nrows_x, ncols, stride_col_dst, tile, g, t,
            pair, ncols_in, stride_channel_dst, lo_dst, stride_col_lo, n_lo, lo_scale);
    }
#else
    GGML_UNUSED_VARS(w, y_ptr, dst, nrows_x, ncols_in, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst, pairs, stride_expert_bytes, partials, split_counters, lo_dst, stride_col_lo, n_lo, lo_scale);
    NO_DEVICE_CODE;
#endif
}

static int * get_splitk_counters(const int device) {
    static constexpr int MAX_SPLITK_TILES = 128;
    static std::mutex mtx;
    static int * ptrs[GGML_CUDA_MAX_DEVICES] = { nullptr };
    if (ptrs[device] != nullptr) {
        return ptrs[device];
    }
    std::lock_guard<std::mutex> lock(mtx);
    if (ptrs[device] == nullptr) {
        int * p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, MAX_SPLITK_TILES * sizeof(int)));
        CUDA_CHECK(cudaMemset(p, 0, MAX_SPLITK_TILES * sizeof(int)));
        ptrs[device] = p;
    }
    return ptrs[device];
}

template <ggml_type type, int NCG>
static void launch_stream_for_type_ncg(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, cudaStream_t stream) {
    const int nrows_x = (int) src0->ne[1];
    const int ncols   = (int) dst->ne[1];
    const int nsb     = (int) (src0->ne[0] / QK_K);
    const int ntiles  = (nrows_x + 15) / 16;

    const int stride_col_dst     = (int) (dst->nb[1] / sizeof(float));
    const int stride_channel_dst = (int) (dst->nb[2] / sizeof(float));
    const int stride_sample_dst  = (int) (dst->nb[3] / sizeof(float));

    const uint8_t * w_ptr = (const uint8_t *) src0->data;
    float * dst_ptr = (float *) dst->data;

    if constexpr (type == GGML_TYPE_Q8_0) {
        constexpr int MINBLK = (NCG <= 2) ? 4 : 2;
        constexpr int MINBLK_2W = (NCG <= 2) ? 8 : 4;
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        const int max_splitk_tiles = (nsm >= 128) ? 96 : 32;
        const bool can_splitk_cta = (ntiles <= max_splitk_tiles) && (nsb >= 8) && (src1->ne[2] == 1) && (src1->ne[3] == 1) &&
                                    ctx.curr_stream_no == 0;
        if (can_splitk_cta) {
            const int bk = (nsm >= 128 && ntiles <= 32 && nsb >= 16) ? 8 : 4;
            const bool use_ks4 = (nsb >= bk * 4);
            ggml_cuda_pool_alloc<float> partials(ctx.pool(), (size_t) ntiles * bk * NCG * 4 * 32);
            int * counters = get_splitk_counters(ctx.device);
            const dim3 grid_sk(ntiles, bk, 1);
            if (use_ks4) {
                k_stream_q8_0<4, 4, MINBLK, NCG, false, true><<<grid_sk, dim3(128, 1, 1), 0, stream>>>(
                    w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst,
                    nullptr, 0, partials.get(), counters);
            } else {
                k_stream_q8_0<2, 2, MINBLK_2W, NCG, false, true><<<grid_sk, dim3(64, 1, 1), 0, stream>>>(
                    w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst,
                    nullptr, 0, partials.get(), counters);
            }
            return;
        }
        const int max_ks4_tiles = (nsm >= 128) ? 2048 : 1024;
        const bool use_ks4 = (ntiles < max_ks4_tiles) && (nsb >= 4);
        const dim3 grid(use_ks4 ? ntiles : (ntiles + 3) / 4, (int) src1->ne[2], (int) src1->ne[3]);
        if (use_ks4) {
            k_stream_q8_0<4, 4, MINBLK, NCG><<<grid, dim3(128, 1, 1), 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst);
        } else {
            k_stream_q8_0<4, 1, MINBLK, NCG><<<grid, dim3(128, 1, 1), 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst);
        }
        return;
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int max_ks4_tiles = (nsm >= 128) ? 2048 : 1024;
    const bool use_ks4 = (ntiles < max_ks4_tiles) && (nsb >= 4);
    const dim3 grid(use_ks4 ? ntiles : (ntiles + 3) / 4, (int) src1->ne[2], (int) src1->ne[3]);
    const dim3 block(128, 1, 1);

    if constexpr (type == GGML_TYPE_IQ4_XS) {
        constexpr int MINBLK = (NCG == 1) ? 8 : (NCG == 2 ? 4 : 2);
        if (use_ks4) {
            k_stream_iq4_xs<4, 4, MINBLK, NCG><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst);
        } else {
            k_stream_iq4_xs<4, 1, MINBLK, NCG><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst);
        }
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        constexpr bool IS_Q5 = (type == GGML_TYPE_Q5_K);
        constexpr int MINBLK = (NCG <= 2) ? 4 : 2;
        if (use_ks4) {
            k_stream_q45_K<IS_Q5, 4, 4, MINBLK, NCG><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst);
        } else {
            k_stream_q45_K<IS_Q5, 4, 1, MINBLK, NCG><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst);
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        constexpr int MINBLK = (NCG <= 2) ? 4 : 2;
        if (nsb == 1 && ntiles <= 1024) {
            const dim3 grid1(ntiles, (int) src1->ne[2], (int) src1->ne[3]);
            k_stream_q6_K<1, 1, 8, NCG><<<grid1, dim3(32, 1, 1), 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst);
        } else if (use_ks4) {
            k_stream_q6_K<4, 4, MINBLK, NCG><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst);
        } else {
            k_stream_q6_K<4, 1, MINBLK, NCG><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, stride_channel_dst, stride_sample_dst);
        }
    }
}

template <ggml_type type>
static void launch_stream_for_type(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const int ncg, cudaStream_t stream) {
    switch (ncg) {
        case 1: launch_stream_for_type_ncg<type, 1>(ctx, src0, src1, dst, src1_q, stream); break;
        case 2: launch_stream_for_type_ncg<type, 2>(ctx, src0, src1, dst, src1_q, stream); break;
        case 3: launch_stream_for_type_ncg<type, 3>(ctx, src0, src1, dst, src1_q, stream); break;
        default: GGML_ABORT("unsupported ncg in stream matmul");
    }
}

void ggml_cuda_launch_mul_mat_q_stream(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const int ncg, cudaStream_t stream) {
    switch (src0->type) {
        case GGML_TYPE_IQ4_XS: launch_stream_for_type<GGML_TYPE_IQ4_XS>(ctx, src0, src1, dst, src1_q, ncg, stream); break;
        case GGML_TYPE_Q4_K:   launch_stream_for_type<GGML_TYPE_Q4_K>  (ctx, src0, src1, dst, src1_q, ncg, stream); break;
        case GGML_TYPE_Q5_K:   launch_stream_for_type<GGML_TYPE_Q5_K>  (ctx, src0, src1, dst, src1_q, ncg, stream); break;
        case GGML_TYPE_Q6_K:   launch_stream_for_type<GGML_TYPE_Q6_K>  (ctx, src0, src1, dst, src1_q, ncg, stream); break;
        case GGML_TYPE_Q8_0:   launch_stream_for_type<GGML_TYPE_Q8_0>  (ctx, src0, src1, dst, src1_q, ncg, stream); break;
        default: GGML_ABORT("unsupported type in stream matmul");
    }
}

template <ggml_type type>
static void launch_stream_id_for_type(
        const ggml_tensor * src0, ggml_tensor * dst,
        const int4 * src1_q, const int * pairs, const int npairs_max, cudaStream_t stream) {
    const int nrows_x   = (int) src0->ne[1];
    const int ncols_dst = (int) dst->ne[1];
    const int nsb       = (int) (src0->ne[0] / QK_K);
    const int ntiles    = nrows_x / 16;

    const int stride_col_dst      = (int) (dst->nb[1] / sizeof(float));
    const int stride_channel_dst  = (int) (dst->nb[2] / sizeof(float));
    const size_t stride_exp_bytes = src0->nb[2];

    const uint8_t * w_ptr = (const uint8_t *) src0->data;
    float * dst_ptr = (float *) dst->data;

    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int max_ks4_pairs = (nsm >= 128) ? 28 : 12;
    const bool use_ks4 = (nsb >= 8) && (npairs_max <= max_ks4_pairs);
    const dim3 grid(use_ks4 ? ntiles : (ntiles + 3) / 4, npairs_max, 1);
    const dim3 block(128, 1, 1);

    if constexpr (type == GGML_TYPE_IQ4_XS) {
        if (use_ks4) {
            k_stream_iq4_xs<4, 4, 8, 1, true><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols_dst, nsb, stride_col_dst, stride_channel_dst, 0, pairs, stride_exp_bytes);
        } else {
            k_stream_iq4_xs<4, 1, 8, 1, true><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols_dst, nsb, stride_col_dst, stride_channel_dst, 0, pairs, stride_exp_bytes);
        }
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        constexpr bool IS_Q5 = (type == GGML_TYPE_Q5_K);
        if (use_ks4) {
            k_stream_q45_K<IS_Q5, 4, 4, 4, 1, true><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols_dst, nsb, stride_col_dst, stride_channel_dst, 0, pairs, stride_exp_bytes);
        } else {
            k_stream_q45_K<IS_Q5, 4, 1, 4, 1, true><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols_dst, nsb, stride_col_dst, stride_channel_dst, 0, pairs, stride_exp_bytes);
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        if (use_ks4) {
            k_stream_q6_K<4, 4, 4, 1, true><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols_dst, nsb, stride_col_dst, stride_channel_dst, 0, pairs, stride_exp_bytes);
        } else {
            k_stream_q6_K<4, 1, 4, 1, true><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols_dst, nsb, stride_col_dst, stride_channel_dst, 0, pairs, stride_exp_bytes);
        }
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        if (use_ks4) {
            k_stream_q8_0<4, 4, 4, 1, true><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols_dst, nsb, stride_col_dst, stride_channel_dst, 0, pairs, stride_exp_bytes);
        } else {
            k_stream_q8_0<4, 1, 4, 1, true><<<grid, block, 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols_dst, nsb, stride_col_dst, stride_channel_dst, 0, pairs, stride_exp_bytes);
        }
    }
}

void ggml_cuda_launch_mul_mat_id_q_stream(
        const ggml_tensor * src0, ggml_tensor * dst,
        const int4 * src1_q, const int * pairs, const int npairs_max, cudaStream_t stream) {
    switch (src0->type) {
        case GGML_TYPE_IQ4_XS: launch_stream_id_for_type<GGML_TYPE_IQ4_XS>(src0, dst, src1_q, pairs, npairs_max, stream); break;
        case GGML_TYPE_Q4_K:   launch_stream_id_for_type<GGML_TYPE_Q4_K>  (src0, dst, src1_q, pairs, npairs_max, stream); break;
        case GGML_TYPE_Q5_K:   launch_stream_id_for_type<GGML_TYPE_Q5_K>  (src0, dst, src1_q, pairs, npairs_max, stream); break;
        case GGML_TYPE_Q6_K:   launch_stream_id_for_type<GGML_TYPE_Q6_K>  (src0, dst, src1_q, pairs, npairs_max, stream); break;
        case GGML_TYPE_Q8_0:   launch_stream_id_for_type<GGML_TYPE_Q8_0>  (src0, dst, src1_q, pairs, npairs_max, stream); break;
        default: GGML_ABORT("unsupported type in stream mul_mat_id");
    }
}

// ---------------------------------------------------------------- fused HC & DFlash2 kernels

static const int4 * lookup_mmq_few_prequant_d4(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    if (src1->ne[2] != 1 || src1->ne[3] != 1) {
        return nullptr;
    }
    auto it = ctx.mmq_few_prequant.find(src1);
    if (it == ctx.mmq_few_prequant.end() && src1->view_src && src1->view_offs == 0 && ggml_is_contiguous(src1) &&
            ggml_is_contiguous(src1->view_src) && ggml_nelements(src1) == ggml_nelements(src1->view_src)) {
        it = ctx.mmq_few_prequant.find(src1->view_src);
    }
    if (it == ctx.mmq_few_prequant.end()) {
        return nullptr;
    }
    return (const int4 *) it->second[0];
}

// Port #2: Fused HC up-mix: MUL_MAT(w_up Q6_K [256, 4*n_embd], lo) -> [RESHAPE] -> DSV4_HC_PRE_GATED (+ Q8_1 prequant)
template <int NCG, bool Q_D4, bool Q_DS4>
static __global__ void __launch_bounds__(256, NCG <= 2 ? 4 : 2) k_stream_q6_K_hc_pre(
        const uint8_t * __restrict__ w,
        const float * __restrict__ lo,
        const float * __restrict__ xn,
        float * __restrict__ dst,
        const int n_embd,
        const int ncols,
        const int64_t s_lo1,
        const int64_t sx1,
        const int64_t sx2,
        const float hc_scale,
        int4 * __restrict__ q_out_d4,
        int4 * __restrict__ q_out_ds4) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int TILEB = 3360;
    __shared__ int4  y_smem[NCG * MMQ_FEW_Q8_1_INT4];
    __shared__ float sh_mix[4][NCG * 8][33];

    // Step A: cooperatively quantize lo [256, ncols] directly into shared memory (D4 layout).
    {
        const int iu = (threadIdx.x % 64) * 4;
        const int s  = iu / QK8_1;
        const int k  = iu % QK8_1;
        for (int c_idx = threadIdx.x / 64; c_idx < NCG * 8; c_idx += 4) {
            const float4 xi = (c_idx < ncols)
                ? *(const float4 *) (lo + (int64_t) c_idx * s_lo1 + iu)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
            amax = warp_reduce_max<8>(amax);
            const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const float d     = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
            char4 q;
            q.x = (signed char) roundf(xi.x * d_inv);
            q.y = (signed char) roundf(xi.y * d_inv);
            q.z = (signed char) roundf(xi.z * d_inv);
            q.w = (signed char) roundf(xi.w * d_inv);
            const int g_col = c_idx % 8;
            int4 * yg = y_smem + (c_idx / 8) * MMQ_FEW_Q8_1_INT4;
            ((int *) (yg + (s / 2) * WARP_SIZE + 4 * g_col + (k % 16) / 4))[2 * (s % 2) + k / 16] = *(const int *) &q;
            if (k == 0) {
                int4 * ds = yg + 4 * WARP_SIZE + 4 * (g_col / 2) + s / 2;
                ((float *) ds)[2 * (s % 2) + g_col % 2] = d;
            }
        }
    }
    __syncthreads();

    // Step B: each warp computes one 16-row repacked Q6_K tile (nsb=1), applies xn * sigmoid(gate), writes sh_mix.
    const int w_id = threadIdx.x / 32;
    const int ih   = w_id / 2;
    const int sub  = w_id % 2;
    const int lane = threadIdx.x % 32;
    const int g    = lane / 4;
    const int t    = lane % 4;
    const int tile = ih * (n_embd / 16) + 2 * blockIdx.x + sub;
    const uint8_t * wb = w + (size_t) tile * TILEB;

    const int4 sc0 = __ldg((const int4 *) (wb + 3072) + 2*g);
    const int4 sc1 = __ldg((const int4 *) (wb + 3072) + 2*g + 1);
    const uint32_t d01 = __ldg((const uint32_t *) (wb + 3328) + g);
    const int sc0_w[4] = {sc0.x, sc0.y, sc0.z, sc0.w};
    const int sc1_w[4] = {sc1.x, sc1.y, sc1.z, sc1.w};

    float sum_d[NCG][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int4 ql0 = __ldg((const int4 *) (wb + 512*(2*n + 0) + 16*lane));
        const int4 ql1 = __ldg((const int4 *) (wb + 512*(2*n + 1) + 16*lane));
        const int4 qh  = __ldg((const int4 *) (wb + 2048 + 512*n + 16*lane));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            const int4 v = (j % 2 == 0) ? ql0 : ql1;
            const int shl = 4*(j / 2);
            const int shh = 2*j;
            const int lo0 = __vsub4(((v.x >> shl) & 0x0F0F0F0F) | (((qh.x >> shh) & 0x03030303) << 4), 0x20202020);
            const int hi0 = __vsub4(((v.y >> shl) & 0x0F0F0F0F) | (((qh.y >> shh) & 0x03030303) << 4), 0x20202020);
            const int lo1 = __vsub4(((v.z >> shl) & 0x0F0F0F0F) | (((qh.z >> shh) & 0x03030303) << 4), 0x20202020);
            const int hi1 = __vsub4(((v.w >> shl) & 0x0F0F0F0F) | (((qh.w >> shh) & 0x03030303) << 4), 0x20202020);
            const int sw0 = sc0_w[s/2] >> (16*(s%2));
            const int sw1 = sc1_w[s/2] >> (16*(s%2));
            const int sc_lo0 = (int8_t) sw0, sc_hi0 = (int8_t) (sw0 >> 8);
            const int sc_lo1 = (int8_t) sw1, sc_hi1 = (int8_t) (sw1 >> 8);
            const int sj = s / 2, sh = s % 2;
#pragma unroll
            for (int c = 0; c < NCG; ++c) {
                const int4 * yc = y_smem + c * MMQ_FEW_Q8_1_INT4;
                const int4 xv   = yc[sj*32 + lane];
                const float4 dv = *((const float4 *) (yc + 4*32 + 4*t + sj));
                int clo[4], chi[4];
                stream_mma_s8_k16(clo, lo0, lo1, sh ? xv.z : xv.x);
                stream_mma_s8_k16(chi, hi0, hi1, sh ? xv.w : xv.y);
                const float dx = sh ? dv.z : dv.x;
                const float dy = sh ? dv.w : dv.y;
                sum_d[c][0] += dx * float(clo[0]*sc_lo0 + chi[0]*sc_hi0);
                sum_d[c][1] += dy * float(clo[1]*sc_lo0 + chi[1]*sc_hi0);
                sum_d[c][2] += dx * float(clo[2]*sc_lo1 + chi[2]*sc_hi1);
                sum_d[c][3] += dy * float(clo[3]*sc_lo1 + chi[3]*sc_hi1);
            }
        }
    }
    const float2 fd = __half22float2(*(const half2 *) &d01);
    const int r0_loc = 16 * sub + g;
    const int r1_loc = r0_loc + 8;
#pragma unroll
    for (int c = 0; c < NCG; ++c) {
        const int col0 = 8 * c + 2 * t;
        const int col1 = col0 + 1;
        if (col0 < ncols) {
            const float g0 = fd.x * sum_d[c][0];
            const float g2 = fd.y * sum_d[c][2];
            sh_mix[ih][col0][r0_loc] = 1.0f / (1.0f + expf(-g0));
            sh_mix[ih][col0][r1_loc] = 1.0f / (1.0f + expf(-g2));
        }
        if (col1 < ncols) {
            const float g1 = fd.x * sum_d[c][1];
            const float g3 = fd.y * sum_d[c][3];
            sh_mix[ih][col1][r0_loc] = 1.0f / (1.0f + expf(-g1));
            sh_mix[ih][col1][r1_loc] = 1.0f / (1.0f + expf(-g3));
        }
    }
    __syncthreads();

    // Step C: coalesced float4 xn loads + FMA across ih=0..3, scale, store dst, and optional Q8_1 prequant.
    if (w_id * 4 >= ncols) {
        return;
    }
    const int col   = threadIdx.x / 8;
    const int lane8 = threadIdx.x % 8;
    const int k4    = 4 * lane8;
    const int i0    = 32 * blockIdx.x + k4;
    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < ncols) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s_ih = 0; s_ih < 4; ++s_ih) {
            const float4 xv = *(const float4 *) (xn + i0 + (int64_t) s_ih * sx1 + (int64_t) col * sx2);
            acc.x += xv.x * sh_mix[s_ih][col][k4 + 0];
            acc.y += xv.y * sh_mix[s_ih][col][k4 + 1];
            acc.z += xv.z * sh_mix[s_ih][col][k4 + 2];
            acc.w += xv.w * sh_mix[s_ih][col][k4 + 3];
        }
        r = make_float4(hc_scale * acc.x, hc_scale * acc.y, hc_scale * acc.z, hc_scale * acc.w);
        *(float4 *) (dst + (int64_t) col * n_embd + i0) = r;
    }
    if constexpr (Q_D4 || Q_DS4) {
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = warp_reduce_max<8>(amax);
        const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const float d     = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
        char4 q;
        q.x = (signed char) roundf(r.x * d_inv);
        q.y = (signed char) roundf(r.y * d_inv);
        q.z = (signed char) roundf(r.z * d_inv);
        q.w = (signed char) roundf(r.w * d_inv);
        [[maybe_unused]] float sum_q = 0.0f;
        if constexpr (Q_DS4) {
            sum_q = d * warp_reduce_sum<8>(float(q.x + q.y + q.z + q.w));
        }
        if (col < ncols) {
            const int offs  = ((i0 / QK_K) * NCG + col / MMQ_FEW_NCOLS) * MMQ_FEW_Q8_1_INT4;
            const int iu    = i0 % QK_K;
            const int s     = iu / QK8_1;
            const int k     = iu % QK8_1;
            const int g_col = col % MMQ_FEW_NCOLS;
            if constexpr (Q_D4) {
                int4 * yg = q_out_d4 + offs;
                ((int *) (yg + (s / 2) * WARP_SIZE + 4 * g_col + (k % 16) / 4))[2 * (s % 2) + k / 16] = *(const int *) &q;
                if (k == 0) {
                    int4 * ds = yg + 4 * WARP_SIZE + 4 * (g_col / 2) + s / 2;
                    ((float *) ds)[2 * (s % 2) + g_col % 2] = d;
                }
            }
            if constexpr (Q_DS4) {
                int4 * yg = q_out_ds4 + offs;
                ((int *) (yg + (s / 2) * WARP_SIZE + 4 * g_col + (k % 16) / 4))[2 * (s % 2) + k / 16] = *(const int *) &q;
                if (k == 0) {
                    int4 * ds = yg + 4 * WARP_SIZE + 4 * (g_col / 2) + s / 2;
                    ((half2 *) ds)[2 * (s % 2) + g_col % 2] = make_half2(d, sum_q);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, lo, xn, dst, n_embd, ncols, s_lo1, sx1, sx2, hc_scale, q_out_d4, q_out_ds4);
    NO_DEVICE_CODE;
#endif
}

template <int NCG>
static void launch_stream_q6_K_hc_pre_ncg(
        const uint8_t * w, const float * lo, const float * xn, float * dst,
        int n_embd, int ncols, int64_t s_lo1, int64_t sx1, int64_t sx2, float hc_scale,
        int4 * q_d4, int4 * q_ds4, cudaStream_t stream) {
    const dim3 grid(n_embd / 32, 1, 1);
    const dim3 block(256, 1, 1);
    if (q_d4 && q_ds4) {
        k_stream_q6_K_hc_pre<NCG, true,  true> <<<grid, block, 0, stream>>>(w, lo, xn, dst, n_embd, ncols, s_lo1, sx1, sx2, hc_scale, q_d4, q_ds4);
    } else if (q_d4) {
        k_stream_q6_K_hc_pre<NCG, true,  false><<<grid, block, 0, stream>>>(w, lo, xn, dst, n_embd, ncols, s_lo1, sx1, sx2, hc_scale, q_d4, q_ds4);
    } else if (q_ds4) {
        k_stream_q6_K_hc_pre<NCG, false, true> <<<grid, block, 0, stream>>>(w, lo, xn, dst, n_embd, ncols, s_lo1, sx1, sx2, hc_scale, q_d4, q_ds4);
    } else {
        k_stream_q6_K_hc_pre<NCG, false, false><<<grid, block, 0, stream>>>(w, lo, xn, dst, n_embd, ncols, s_lo1, sx1, sx2, hc_scale, q_d4, q_ds4);
    }
}

bool ggml_cuda_op_mul_mat_q_stream_hc_pre(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up, const ggml_tensor * lo,
        ggml_tensor * hc_pre, const bool want_d4, const bool want_ds4) {
    const ggml_tensor * xn = hc_pre->src[0];
    const bool gated = ggml_get_op_params_i32(hc_pre, 1) != 0;
    if (!gated || !w_up || !lo || !xn) {
        return false;
    }
    if (w_up->type != GGML_TYPE_Q6_K || !ggml_cuda_stream_is_repacked(w_up) ||
            w_up->ne[0] != QK_K || w_up->ne[2] != 1 || w_up->ne[3] != 1) {
        return false;
    }
    if (lo->type != GGML_TYPE_F32 || xn->type != GGML_TYPE_F32 || hc_pre->type != GGML_TYPE_F32 ||
            lo->ne[0] != QK_K || lo->ne[2] != 1 || lo->ne[3] != 1 ||
            lo->nb[0] != sizeof(float) || lo->nb[1] % 16 != 0 || !ggml_cuda_is_aligned(lo, 16)) {
        return false;
    }
    const int64_t n_embd = xn->ne[0];
    const int64_t hc     = xn->ne[1];
    const int64_t ncols  = lo->ne[1];
    if (hc != 4 || ncols < 1 || ncols > 3 * MMQ_FEW_NCOLS ||
            xn->ne[2] != ncols || xn->ne[3] != 1 || xn->nb[0] != sizeof(float) ||
            xn->nb[1] % 16 != 0 || xn->nb[2] % 16 != 0 || !ggml_cuda_is_aligned(xn, 16) ||
            w_up->ne[1] != n_embd * hc || n_embd % 32 != 0 ||
            hc_pre->ne[0] != n_embd || hc_pre->ne[1] != ncols || hc_pre->ne[2] != 1 || hc_pre->ne[3] != 1 ||
            !ggml_is_contiguous(hc_pre) || !ggml_cuda_is_aligned(hc_pre, 16)) {
        return false;
    }

    const int ncg = (int) ((ncols + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS);
    int4 * q_d4  = nullptr;
    int4 * q_ds4 = nullptr;
    if ((want_d4 || want_ds4) && (n_embd % QK_K == 0)) {
        const size_t nbytes = (size_t) (n_embd / QK_K) * ncg * MMQ_FEW_Q8_1_INT4 * sizeof(int4);
        std::array<const void *, 2> qs = { nullptr, nullptr };
        if (want_d4) {
            ctx.mmq_few_prequant_bufs.push_back(std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), nbytes));
            q_d4 = (int4 *) ctx.mmq_few_prequant_bufs.back()->get();
            qs[0] = q_d4;
        }
        if (want_ds4) {
            ctx.mmq_few_prequant_bufs.push_back(std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), nbytes));
            q_ds4 = (int4 *) ctx.mmq_few_prequant_bufs.back()->get();
            qs[1] = q_ds4;
        }
        ctx.mmq_few_prequant[hc_pre] = qs;
    }

    const float hc_scale = ggml_get_op_params_f32(hc_pre, 0);
    const int64_t s_lo1 = lo->nb[1] / sizeof(float);
    const int64_t sx1   = xn->nb[1] / sizeof(float);
    const int64_t sx2   = xn->nb[2] / sizeof(float);
    cudaStream_t stream = ctx.stream();

    switch (ncg) {
        case 1: launch_stream_q6_K_hc_pre_ncg<1>((const uint8_t *) w_up->data, (const float *) lo->data, (const float *) xn->data, (float *) hc_pre->data, (int) n_embd, (int) ncols, s_lo1, sx1, sx2, hc_scale, q_d4, q_ds4, stream); break;
        case 2: launch_stream_q6_K_hc_pre_ncg<2>((const uint8_t *) w_up->data, (const float *) lo->data, (const float *) xn->data, (float *) hc_pre->data, (int) n_embd, (int) ncols, s_lo1, sx1, sx2, hc_scale, q_d4, q_ds4, stream); break;
        case 3: launch_stream_q6_K_hc_pre_ncg<3>((const uint8_t *) w_up->data, (const float *) lo->data, (const float *) xn->data, (float *) hc_pre->data, (int) n_embd, (int) ncols, s_lo1, sx1, sx2, hc_scale, q_d4, q_ds4, stream); break;
        default: return false;
    }
    return true;
}

// Port #3: Fused HC down-inject + scale + silu
template <int NCG>
static void launch_stream_q8_0_hc_down_silu_ncg(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_down, ggml_tensor * mm_dst, ggml_tensor * silu_dst,
        const int4 * src1_q, const int n_lo, const float lo_scale, cudaStream_t stream) {
    const int nrows_x = (int) w_down->ne[1];
    const int ncols   = (int) mm_dst->ne[1];
    const int nsb     = (int) (w_down->ne[0] / QK_K);
    const int ntiles  = (nrows_x + 15) / 16;

    const int stride_col_dst = (int) (mm_dst->nb[1] / sizeof(float));
    const int stride_col_lo  = (int) (silu_dst->nb[1] / sizeof(float));
    const uint8_t * w_ptr = (const uint8_t *) w_down->data;
    float * dst_ptr       = (float *) mm_dst->data;
    float * lo_ptr        = (float *) silu_dst->data;

    constexpr int MINBLK    = (NCG <= 2) ? 4 : 2;
    constexpr int MINBLK_2W = (NCG <= 2) ? 8 : 4;
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int max_splitk_tiles = (nsm >= 128) ? 96 : 32;
    const bool can_splitk_cta = (ntiles <= max_splitk_tiles) && (nsb >= 8) && ctx.curr_stream_no == 0;
    if (can_splitk_cta) {
        const int bk = (nsm >= 128 && ntiles <= 32 && nsb >= 16) ? 8 : 4;
        const bool use_ks4 = (nsb >= bk * 4);
        ggml_cuda_pool_alloc<float> partials(ctx.pool(), (size_t) ntiles * bk * NCG * 4 * 32);
        int * counters = get_splitk_counters(ctx.device);
        const dim3 grid_sk(ntiles, bk, 1);
        if (use_ks4) {
            k_stream_q8_0<4, 4, MINBLK, NCG, false, true, true><<<grid_sk, dim3(128, 1, 1), 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, 0, 0,
                nullptr, 0, partials.get(), counters, lo_ptr, stride_col_lo, n_lo, lo_scale);
        } else {
            k_stream_q8_0<2, 2, MINBLK_2W, NCG, false, true, true><<<grid_sk, dim3(64, 1, 1), 0, stream>>>(
                w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, 0, 0,
                nullptr, 0, partials.get(), counters, lo_ptr, stride_col_lo, n_lo, lo_scale);
        }
        return;
    }
    const bool use_ks4 = (ntiles < 1024) && (nsb >= 4);
    const dim3 grid(use_ks4 ? ntiles : (ntiles + 3) / 4, 1, 1);
    if (use_ks4) {
        k_stream_q8_0<4, 4, MINBLK, NCG, false, false, true><<<grid, dim3(128, 1, 1), 0, stream>>>(
            w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, 0, 0,
            nullptr, 0, nullptr, nullptr, lo_ptr, stride_col_lo, n_lo, lo_scale);
    } else {
        k_stream_q8_0<4, 1, MINBLK, NCG, false, false, true><<<grid, dim3(128, 1, 1), 0, stream>>>(
            w_ptr, src1_q, dst_ptr, nrows_x, ncols, nsb, stride_col_dst, 0, 0,
            nullptr, 0, nullptr, nullptr, lo_ptr, stride_col_lo, n_lo, lo_scale);
    }
}

bool ggml_cuda_op_mul_mat_q_stream_hc_down_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_down, const ggml_tensor * xn,
        ggml_tensor * mm_dst, ggml_tensor * silu_dst,
        const int n_lo, const float lo_scale) {
    if (!w_down || !xn || !mm_dst || !silu_dst) {
        return false;
    }
    if (w_down->type != GGML_TYPE_Q8_0 || !ggml_cuda_stream_is_repacked(w_down) ||
            w_down->ne[2] != 1 || w_down->ne[3] != 1 || w_down->ne[0] % QK_K != 0) {
        return false;
    }
    if (xn->type != GGML_TYPE_F32 || mm_dst->type != GGML_TYPE_F32 || silu_dst->type != GGML_TYPE_F32 ||
            xn->ne[0] != w_down->ne[0] || xn->ne[2] != 1 || xn->ne[3] != 1 ||
            xn->ne[1] < 1 || xn->ne[1] > 3 * MMQ_FEW_NCOLS ||
            xn->nb[0] != sizeof(float) || mm_dst->nb[0] != sizeof(float) || silu_dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (n_lo <= 0 || n_lo > w_down->ne[1] || n_lo % 16 != 0 ||
            silu_dst->ne[0] != n_lo || silu_dst->ne[1] != xn->ne[1] || silu_dst->ne[2] != 1 || silu_dst->ne[3] != 1) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int ncg = (int) ((xn->ne[1] + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS);
    const int4 * pre = lookup_mmq_few_prequant_d4(ctx, xn);
    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool());
    if (!pre) {
        const int nunits = (int) (w_down->ne[0] / QK_K);
        src1_q.alloc((int64_t) nunits * ncg * MMQ_FEW_Q8_1_INT4);
        quantize_mmq_few_q8_1_cuda((const float *) xn->data, src1_q.get(), MMQ_Q8_1_DS_LAYOUT_D4,
            xn->ne[0], xn->nb[1] / sizeof(float), xn->nb[2] / sizeof(float), xn->nb[3] / sizeof(float),
            xn->ne[1], 1, 1, stream);
        pre = src1_q.get();
    }

    switch (ncg) {
        case 1: launch_stream_q8_0_hc_down_silu_ncg<1>(ctx, w_down, mm_dst, silu_dst, pre, n_lo, lo_scale, stream); break;
        case 2: launch_stream_q8_0_hc_down_silu_ncg<2>(ctx, w_down, mm_dst, silu_dst, pre, n_lo, lo_scale, stream); break;
        case 3: launch_stream_q8_0_hc_down_silu_ncg<3>(ctx, w_down, mm_dst, silu_dst, pre, n_lo, lo_scale, stream); break;
        default: return false;
    }
    return true;
}

// Port #4: Fused DFlash2 LM-head (repacked Q6_K) + Top-K (k<=16) + unary gather
static constexpr int STREAM_TOPK_CHUNKS_3W = 246; // 3 x 82 SMs (RTX 3090), <= 256 so nchunks*16 <= 4096
static constexpr int STREAM_TOPK_CHUNKS_2W = 164; // 2 x 82 SMs (RTX 3090), <= 176 so nchunks*16 <= 2816

template <int NCG>
static __global__ void __launch_bounds__(256, NCG == 1 ? 3 : 2) k_stream_q6_K_topk16(
        const uint8_t * __restrict__ w,
        const int4 * __restrict__ y_ptr,
        const int nrows_x,
        const int ncols,
        const int nsb,
        const int nchunks,
        float * __restrict__ cv,
        uint32_t * __restrict__ ci) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int TILEB = 3360;
    __shared__ float red[NCG][8][32][4];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int total_tiles = nrows_x / 16;

    float    my_v[NCG];
    uint32_t my_i[NCG];
    float    mv[NCG];
    uint32_t mi[NCG];
#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
        my_v[cg] = -INFINITY;
        my_i[cg] = 0xFFFFFFFFu;
        mv[cg]   = -INFINITY;
        mi[cg]   = 0xFFFFFFFFu;
    }

    auto beats = [](float a, uint32_t ai, float b, uint32_t bi) {
        return a > b || (a == b && ai < bi);
    };

    for (int tile = (int) blockIdx.x; tile < total_tiles; tile += nchunks) {
        const uint8_t * wt = w + (size_t) tile * nsb * TILEB;
        float sum[NCG][4] = {{0.0f}};
        for (int b = warp; b < nsb; b += 8) {
            const uint8_t * wb = wt + (size_t) b * TILEB;
            const int4 * yb    = y_ptr + (size_t) b * NCG * MMQ_FEW_Q8_1_INT4;
            const int4 sc0     = __ldg((const int4 *) (wb + 3072) + 2*g);
            const int4 sc1     = __ldg((const int4 *) (wb + 3072) + 2*g + 1);
            const uint32_t d01 = __ldg((const uint32_t *) (wb + 3328) + g);
            const int sc0_w[4] = {sc0.x, sc0.y, sc0.z, sc0.w};
            const int sc1_w[4] = {sc1.x, sc1.y, sc1.z, sc1.w};

            float sum_d[NCG][4] = {{0.0f}};
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int4 ql0 = __ldg((const int4 *) (wb + 512*(2*n + 0) + 16*lane));
                const int4 ql1 = __ldg((const int4 *) (wb + 512*(2*n + 1) + 16*lane));
                const int4 qh  = __ldg((const int4 *) (wb + 2048 + 512*n + 16*lane));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int s = 4*n + j;
                    const int4 v = (j % 2 == 0) ? ql0 : ql1;
                    const int shl = 4*(j / 2);
                    const int shh = 2*j;
                    const int lo0 = __vsub4(((v.x >> shl) & 0x0F0F0F0F) | (((qh.x >> shh) & 0x03030303) << 4), 0x20202020);
                    const int hi0 = __vsub4(((v.y >> shl) & 0x0F0F0F0F) | (((qh.y >> shh) & 0x03030303) << 4), 0x20202020);
                    const int lo1 = __vsub4(((v.z >> shl) & 0x0F0F0F0F) | (((qh.z >> shh) & 0x03030303) << 4), 0x20202020);
                    const int hi1 = __vsub4(((v.w >> shl) & 0x0F0F0F0F) | (((qh.w >> shh) & 0x03030303) << 4), 0x20202020);
                    const int sw0 = sc0_w[s/2] >> (16*(s%2));
                    const int sw1 = sc1_w[s/2] >> (16*(s%2));
                    const int sc_lo0 = (int8_t) sw0, sc_hi0 = (int8_t) (sw0 >> 8);
                    const int sc_lo1 = (int8_t) sw1, sc_hi1 = (int8_t) (sw1 >> 8);
                    const int sj = s / 2, sh = s % 2;
#pragma unroll
                    for (int c = 0; c < NCG; ++c) {
                        const int4 * yc = yb + c * MMQ_FEW_Q8_1_INT4;
                        const int4 xv   = __ldg(yc + sj*32 + lane);
                        const float4 dv = stream_ldg_f4(yc + 4*32 + 4*t + sj);
                        int clo[4], chi[4];
                        stream_mma_s8_k16(clo, lo0, lo1, sh ? xv.z : xv.x);
                        stream_mma_s8_k16(chi, hi0, hi1, sh ? xv.w : xv.y);
                        const float dx = sh ? dv.z : dv.x;
                        const float dy = sh ? dv.w : dv.y;
                        sum_d[c][0] += dx * float(clo[0]*sc_lo0 + chi[0]*sc_hi0);
                        sum_d[c][1] += dy * float(clo[1]*sc_lo0 + chi[1]*sc_hi0);
                        sum_d[c][2] += dx * float(clo[2]*sc_lo1 + chi[2]*sc_hi1);
                        sum_d[c][3] += dy * float(clo[3]*sc_lo1 + chi[3]*sc_hi1);
                    }
                }
            }
            const float2 fd = __half22float2(*(const half2 *) &d01);
#pragma unroll
            for (int c = 0; c < NCG; ++c) {
                sum[c][0] += fd.x * sum_d[c][0];
                sum[c][1] += fd.x * sum_d[c][1];
                sum[c][2] += fd.y * sum_d[c][2];
                sum[c][3] += fd.y * sum_d[c][3];
            }
        }

        const int row0 = tile * 16;
        __syncthreads();
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                red[cg][warp][lane][l] = sum[cg][l];
            }
        }
        __syncthreads();

#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            const int col = 8 * cg + warp;
            if (col < ncols) {
                const int p        = lane & 15;
                const int src_lane = ((p & 7) << 2) | (warp >> 1);
                const int src_c    = (warp & 1) + ((p >> 3) << 1);
                float val = 0.0f;
#pragma unroll
                for (int w2 = 0; w2 < 8; ++w2) {
                    val += red[cg][w2][src_lane][src_c];
                }
                const uint32_t r = (uint32_t) (row0 + p);
                const bool active = (lane < 16) && ((int) r < nrows_x);
                uint32_t hmask = __ballot_sync(0xFFFFFFFFu, active && beats(val, r, mv[cg], mi[cg]));
                if (hmask && lane < 16) {
                    float    v_reg = my_v[cg];
                    uint32_t i_reg = my_i[cg];
                    float    m_v   = mv[cg];
                    uint32_t m_i   = mi[cg];
                    while (hmask) {
                        const int bit = __ffs(hmask) - 1;
                        hmask &= hmask - 1;
                        const float    nv = __shfl_sync(0xFFFFu, val, bit);
                        const uint32_t ni = (uint32_t) (row0 + bit);
                        if (!beats(nv, ni, m_v, m_i)) {
                            continue;
                        }
                        const int pos = __popc(__ballot_sync(0xFFFFu, beats(v_reg, i_reg, nv, ni)));
                        const float    up_v = __shfl_up_sync(0xFFFFu, v_reg, 1);
                        const uint32_t up_i = __shfl_up_sync(0xFFFFu, i_reg, 1);
                        if (lane == pos) {
                            v_reg = nv;
                            i_reg = ni;
                        } else if (lane > pos) {
                            v_reg = up_v;
                            i_reg = up_i;
                        }
                        m_v = __shfl_sync(0xFFFFu, v_reg, 15);
                        m_i = __shfl_sync(0xFFFFu, i_reg, 15);
                    }
                    my_v[cg] = v_reg;
                    my_i[cg] = i_reg;
                    mv[cg]   = m_v;
                    mi[cg]   = m_i;
                }
            }
        }
    }

#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
        const int col = 8 * cg + warp;
        if (col < ncols && lane < 16) {
            const int64_t dst = ((int64_t) col * nchunks + blockIdx.x) * 16 + lane;
            cv[dst] = my_v[cg];
            ci[dst] = my_i[cg];
        }
    }
#else
    GGML_UNUSED_VARS(w, y_ptr, nrows_x, ncols, nsb, nchunks, cv, ci);
    NO_DEVICE_CODE;
#endif
}

template <int ITEMS>
static __global__ void __launch_bounds__(256) k_stream_topk16_merge(
        const float * __restrict__ cv,
        const uint32_t * __restrict__ ci,
        const int ncand,
        const int top_k,
        int32_t * __restrict__ idx_dst,
        float * __restrict__ val_dst) {
    __shared__ float    sv[8][16];
    __shared__ uint32_t si[8][16];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float *    v  = cv + (int64_t) row * ncand;
    const uint32_t * ix = ci + (int64_t) row * ncand;

    float    mv[ITEMS];
    uint32_t mi[ITEMS];
    const int base = warp * 32 * ITEMS;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int idx = base + lane + j * 32;
        mv[j] = idx < ncand ? v[idx]  : -INFINITY;
        mi[j] = idx < ncand ? ix[idx] : 0xFFFFFFFFu;
    }

    float    lv = INFINITY;
    uint32_t li = 0xFFFFFFFFu;
    for (int r = 0; r < top_k; ++r) {
        float    bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const float    a  = mv[j];
            const uint32_t id = mi[j];
            if ((r == 0 || a < lv || (a == lv && id > li)) && (a > bv || (a == bv && id < bi))) {
                bv = a;
                bi = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float    ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sv[warp][r] = bv;
            si[warp][r] = bi;
        }
        lv = bv;
        li = bi;
    }
    if (lane == 0) {
        for (int r = top_k; r < 16; ++r) {
            sv[warp][r] = -INFINITY;
            si[warp][r] = 0xFFFFFFFFu;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float    c_v[4];
        uint32_t c_i[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k2 = lane + j * 32;
            c_v[j] = sv[k2 >> 4][k2 & 15];
            c_i[j] = si[k2 >> 4][k2 & 15];
        }
        float    glv = INFINITY;
        uint32_t gli = 0xFFFFFFFFu;
        for (int r = 0; r < top_k; ++r) {
            float    bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float    a  = c_v[j];
                const uint32_t id = c_i[j];
                if ((r == 0 || a < glv || (a == glv && id > gli)) && (a > bv || (a == bv && id < bi))) {
                    bv = a;
                    bi = id;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float    ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                idx_dst[(int64_t) row * top_k + r] = (int32_t) bi;
                val_dst[(int64_t) row * top_k + r] = bv;
            }
            glv = bv;
            gli = bi;
        }
    }
}

bool ggml_cuda_op_mul_mat_q_stream_topk_get_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_out, const ggml_tensor * cur,
        ggml_tensor * topk_dst, ggml_tensor * get_rows_dst) {
    if (!w_out || !cur || !topk_dst || !get_rows_dst) {
        return false;
    }
    if (w_out->type != GGML_TYPE_Q6_K || !ggml_cuda_stream_is_repacked(w_out) ||
            w_out->ne[0] % QK_K != 0 || w_out->ne[1] % 16 != 0 || w_out->ne[1] < 16 ||
            w_out->ne[2] != 1 || w_out->ne[3] != 1) {
        return false;
    }
    const int64_t ncols = cur->ne[1];
    const int64_t top_k = topk_dst->ne[0];
    if (cur->type != GGML_TYPE_F32 || topk_dst->type != GGML_TYPE_I32 || get_rows_dst->type != GGML_TYPE_F32 ||
            cur->ne[0] != w_out->ne[0] || cur->ne[2] != 1 || cur->ne[3] != 1 || cur->nb[0] != sizeof(float) ||
            ncols < 1 || ncols > 3 * MMQ_FEW_NCOLS ||
            top_k < 1 || top_k > 16 || topk_dst->ne[1] != ncols || topk_dst->ne[2] != 1 || topk_dst->ne[3] != 1 ||
            !ggml_is_contiguous(topk_dst) || !ggml_is_contiguous(get_rows_dst) ||
            ggml_nelements(get_rows_dst) != top_k * ncols) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int nrows_x = (int) w_out->ne[1];
    const int nsb     = (int) (w_out->ne[0] / QK_K);
    const int ncg     = (int) ((ncols + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS);
    const int nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    const int target_chunks = (nsm >= 128)
        ? (ncg == 1 ? std::min(564, 3 * nsm) : std::min(376, 2 * nsm))
        : (ncg == 1 ? STREAM_TOPK_CHUNKS_3W : STREAM_TOPK_CHUNKS_2W);
    const int nchunks = std::min(target_chunks, nrows_x / 16);

    const int4 * pre = lookup_mmq_few_prequant_d4(ctx, cur);
    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool());
    if (!pre) {
        src1_q.alloc((int64_t) nsb * ncg * MMQ_FEW_Q8_1_INT4);
        quantize_mmq_few_q8_1_cuda((const float *) cur->data, src1_q.get(), MMQ_Q8_1_DS_LAYOUT_D4,
            cur->ne[0], cur->nb[1] / sizeof(float), cur->nb[2] / sizeof(float), cur->nb[3] / sizeof(float),
            cur->ne[1], 1, 1, stream);
        pre = src1_q.get();
    }

    const size_t ncand_total = (size_t) ncols * nchunks * 16;
    ggml_cuda_pool_alloc<float>    cv(ctx.pool(), ncand_total);
    ggml_cuda_pool_alloc<uint32_t> ci(ctx.pool(), ncand_total);

    const uint8_t * w_ptr = (const uint8_t *) w_out->data;
    const int ncand = nchunks * 16;
    auto launch_merge = [&]() {
        if (ncand <= 256 * 11) {
            k_stream_topk16_merge<11><<<dim3((int) ncols, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                cv.get(), ci.get(), ncand, (int) top_k, (int32_t *) topk_dst->data, (float *) get_rows_dst->data);
        } else if (ncand <= 256 * 16) {
            k_stream_topk16_merge<16><<<dim3((int) ncols, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                cv.get(), ci.get(), ncand, (int) top_k, (int32_t *) topk_dst->data, (float *) get_rows_dst->data);
        } else if (ncand <= 256 * 24) {
            k_stream_topk16_merge<24><<<dim3((int) ncols, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                cv.get(), ci.get(), ncand, (int) top_k, (int32_t *) topk_dst->data, (float *) get_rows_dst->data);
        } else {
            k_stream_topk16_merge<36><<<dim3((int) ncols, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                cv.get(), ci.get(), ncand, (int) top_k, (int32_t *) topk_dst->data, (float *) get_rows_dst->data);
        }
    };
    switch (ncg) {
        case 1:
            k_stream_q6_K_topk16<1><<<dim3(nchunks, 1, 1), dim3(256, 1, 1), 0, stream>>>(w_ptr, pre, nrows_x, (int) ncols, nsb, nchunks, cv.get(), ci.get());
            launch_merge();
            break;
        case 2:
            k_stream_q6_K_topk16<2><<<dim3(nchunks, 1, 1), dim3(256, 1, 1), 0, stream>>>(w_ptr, pre, nrows_x, (int) ncols, nsb, nchunks, cv.get(), ci.get());
            launch_merge();
            break;
        case 3:
            k_stream_q6_K_topk16<3><<<dim3(nchunks, 1, 1), dim3(256, 1, 1), 0, stream>>>(w_ptr, pre, nrows_x, (int) ncols, nsb, nchunks, cv.get(), ci.get());
            launch_merge();
            break;
        default: return false;
    }
    return true;
}

#else // HIP or MUSA

bool ggml_cuda_stream_enabled(int) { return false; }
bool ggml_cuda_stream_is_repacked(const ggml_tensor *) { return false; }
void ggml_cuda_stream_on_buffer_free(ggml_backend_buffer_t) {}
void ggml_cuda_stream_on_tensor_write(const void *) {}
void ggml_cuda_stream_prepare_graph(ggml_backend_cuda_context &, const ggml_cgraph *) {}
void ggml_cuda_launch_mul_mat_q_stream(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const int4 *, int, cudaStream_t) {
    GGML_ABORT("unsupported");
}
void ggml_cuda_launch_mul_mat_id_q_stream(const ggml_tensor *, ggml_tensor *, const int4 *, const int *, int, cudaStream_t) {
    GGML_ABORT("unsupported");
}
bool ggml_cuda_op_mul_mat_q_stream_hc_pre(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool, bool) {
    return false;
}
bool ggml_cuda_op_mul_mat_q_stream_hc_down_silu(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *, int, float) {
    return false;
}
bool ggml_cuda_op_mul_mat_q_stream_topk_get_rows(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *) {
    return false;
}

#endif
