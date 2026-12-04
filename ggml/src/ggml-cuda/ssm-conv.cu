#include "common.cuh"
#include "ssm-conv.cuh"
#include "tree-verify.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

// Recurrent conv of one sequence with the conv state read from and written to the cache: replaces the state
// gather (GET_ROWS), the CONCAT of state and new columns, the CPY of the new state and SSM_CONV + SILU.
// x columns 0..d_conv-2 are the cached state (row state_ids[0]), columns d_conv-1.. the new tokens (strided view).
// Same ring-buffer accumulation as ssm_conv_f32 (with a zero bias), so the output is bit-identical.
template <size_t d_conv>
static __global__ void ssm_conv_state_silu_f32(
        const float * state_src, const int32_t * state_ids, const int64_t state_row_stride,
        const char * xnew, const size_t xnew_nb_t, const size_t xnew_nb_c,
        const float * wts, const int stride_w, float * dst, const int stride_y, char * state_dst,
        const int nr, const int n_t, const int n_win, const int win_off, const int slot0,
        const size_t sd_nb0, const size_t sd_nb1, const size_t sd_nb2,
        const ggml_cuda_spec_tree_meta * tree_meta, const bool apply_silu) {
    ggml_cuda_pdl_lc();
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (c >= nr) {
        return;
    }
    constexpr int ns = d_conv - 1;
    // independent loads first: weights and new columns, then the state row (behind the id load)
    float w[d_conv];
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = wts[c*stride_w + j];
    }

    const bool is_tree = tree_meta != nullptr && tree_meta->active && n_t == tree_meta->n_nodes && n_t <= GGML_CUDA_TREE_MAX_N;
    if (is_tree) {
        // Bank-conflict-free shared staging so dynamic ancestor indexing never spills xv[] to local memory
        __shared__ float s_xv[ns + GGML_CUDA_TREE_MAX_N][128];
        const int tid = threadIdx.x;
        if (state_src != nullptr) {
            const float * st = state_src + (int64_t) state_ids[0]*state_row_stride + (int64_t) c*ns;
#pragma unroll
            for (int k = 0; k < ns; k++) {
                s_xv[k][tid] = st[k];
            }
            for (int t = 0; t < n_t; t++) {
                s_xv[ns + t][tid] = *(const float *) (xnew + (size_t) t*xnew_nb_t + (size_t) c*xnew_nb_c);
            }
        } else {
            // Fallback reading pre-concatenated [ns + n_t, nr] tensor `cat`
            for (int j = 0; j < ns + n_t; j++) {
                s_xv[j][tid] = *(const float *) (xnew + (size_t) j*xnew_nb_t + (size_t) c*xnew_nb_c);
            }
        }
        // Tree conv: each node u convolves along its ancestor chain (p3, p2, p1, u)
        for (int u = 0; u < n_t; u++) {
            const int p1 = tree_meta->parent[u];
            const int p2 = p1 >= 0 ? tree_meta->parent[p1] : (p1 - 1);
            const int p3 = p2 >= 0 ? tree_meta->parent[p2] : (p2 - 1);
            const int idxs[4] = { p3 + ns, p2 + ns, p1 + ns, u + ns };
            float sumf = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                sumf += s_xv[idxs[j]][tid] * w[j];
            }
            dst[u*stride_y + c] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        }
        // Save starting state xv[0..2] in plane 0, and tree node inputs xv[3..3+n_t-1] in planes 1..6
        // (slot = 1 + t/3, k = t%3) for k_commit_conv_tree.
#pragma unroll
        for (int k = 0; k < ns; k++) {
            *(float *) (state_dst + (size_t) k*sd_nb0 + (size_t) c*sd_nb2) = s_xv[k][tid];
        }
        for (int t = 0; t < n_t; t++) {
            const int slot = 1 + t / ns;
            const int k    = t % ns;
            *(float *) (state_dst + (size_t) k*sd_nb0 + (size_t) slot*sd_nb1 + (size_t) c*sd_nb2) = s_xv[ns + t][tid];
        }
        return;
    }

    const float * st = state_src + (int64_t) state_ids[0]*state_row_stride + (int64_t) c*ns;

    constexpr int max_t = 32;
    float xv[ns + max_t];
#pragma unroll
    for (int t = 0; t < max_t; t++) {
        xv[ns + t] = t < n_t ? *(const float *) (xnew + (size_t) t*xnew_nb_t + (size_t) c*xnew_nb_c) : 0.0f;
    }
#pragma unroll
    for (int k = 0; k < ns; k++) {
        xv[k] = st[k];
    }

    auto xin = [&](const int j) -> float {
        return xv[j];
    };

    const float b = 0.0f;

    // x[(i + j) % d_conv] of the ring buffer in ssm_conv_f32 is column i + j
#pragma unroll
    for (int i = 0; i < max_t; i++) {
        if (i < n_t) {
            float sumf = 0.0f;
#pragma unroll
            for (size_t j = 0; j < d_conv; j++) {
                sumf += xin(i + j) * w[j];
            }
            sumf += b;
            dst[i*stride_y + c] = ggml_cuda_op_silu_single(sumf);
        }
    }
    // the new states: window w (columns win_off + w ..) into slot slot0 - w, slot 0 is the newest state
#pragma unroll
    for (int t = 0; t < max_t + 1; t++) {
        const int w = t - win_off;
        if (w >= 0 && w < n_win) {
#pragma unroll
            for (int k = 0; k < ns; k++) {
                *(float *) (state_dst + (size_t) k*sd_nb0 + (size_t) (slot0 - w)*sd_nb1 + (size_t) c*sd_nb2) = xv[t + k];
            }
        }
    }
}

void ggml_cuda_op_ssm_conv_state_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * state_gather, const ggml_tensor * xnew,
        const ggml_tensor * conv, ggml_tensor * silu, const ggml_cuda_conv_state_store & store) {
    const ggml_tensor * w = conv->src[1];
    const int64_t nc  = w->ne[0];
    const int64_t nr  = w->ne[1];
    const int     n_t = (int) silu->ne[1];
    GGML_ASSERT(nc == 4);
    const int threads = 128;
    const ggml_cuda_spec_tree_meta * tree_meta = ggml_cuda_tree_get_meta_dev(ctx.device);
    const ggml_cuda_kernel_launch_params launch_params(dim3((nr + threads - 1)/threads, 1, 1), dim3(threads, 1, 1), 0, ctx.stream());
    const float   * st_src = state_gather ? (const float   *) state_gather->src[0]->data : nullptr;
    const int32_t * st_ids = state_gather ? (const int32_t *) state_gather->src[1]->data : nullptr;
    const int64_t   st_str = state_gather ? (int64_t) (state_gather->src[0]->nb[1]/sizeof(float)) : 0;
    const bool      apply_silu = (silu != conv);
    ggml_cuda_kernel_launch(ssm_conv_state_silu_f32<4>, launch_params,
        st_src, st_ids, st_str,
        (const char *) xnew->data, xnew->nb[0], xnew->nb[1],
        (const float *) w->data, (int) (w->nb[1]/sizeof(float)), (float *) silu->data, (int) (silu->nb[1]/sizeof(float)),
        (char *) store.data, (int) nr, n_t, store.n_win, store.win_off, store.slot0, store.nb0, store.nb1, store.nb2, tree_meta, apply_silu);
}
