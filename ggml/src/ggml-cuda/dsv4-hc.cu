#include "common.cuh"
#include "dsv4-hc.cuh"
#include "quantize.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <bool gated, bool q_d4, bool q_ds4>
static __global__ void dsv4_hc_pre_prequant_f32(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        int n_embd,
        int hc,
        int64_t sx1,
        int64_t sx2,
        int64_t sw1,
        int64_t sw2,
        float scale,
        int4 * __restrict__ q_out_d4,
        int4 * __restrict__ q_out_ds4,
        int ncg) {
    ggml_cuda_pdl_sync();
    const int it = blockIdx.x;
    const int i0 = (blockIdx.y * blockDim.x + threadIdx.x) * 4;

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ih = 0; ih < hc; ++ih) {
        const float4 xv = *(const float4 *) (x + i0 + ih * sx1 + it * sx2);
        if constexpr (gated) {
            const float4 wraw = *(const float4 *) (weights + i0 + ih * sw1 + it * sw2);
            sum.x += xv.x * (1.0f / (1.0f + expf(-wraw.x)));
            sum.y += xv.y * (1.0f / (1.0f + expf(-wraw.y)));
            sum.z += xv.z * (1.0f / (1.0f + expf(-wraw.z)));
            sum.w += xv.w * (1.0f / (1.0f + expf(-wraw.w)));
        } else {
            const float wv = weights[ih * sw1 + it * sw2];
            sum.x += xv.x * wv;
            sum.y += xv.y * wv;
            sum.z += xv.z * wv;
            sum.w += xv.w * wv;
        }
    }
    float4 r = make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w);
    *(float4 *) (dst + (int64_t) it * n_embd + i0) = r;

    const int offs = ((i0 / QK_K) * ncg + it / MMQ_FEW_NCOLS) * MMQ_FEW_Q8_1_INT4;
    if constexpr (q_d4) {
        quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_D4>(r, q_out_d4 + offs, i0 % QK_K, it % MMQ_FEW_NCOLS);
    }
    if constexpr (q_ds4) {
        quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4>(r, q_out_ds4 + offs, i0 % QK_K, it % MMQ_FEW_NCOLS);
    }
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool want_d4, const bool want_ds4) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    if ((want_d4 || want_ds4) && n_embd % QK_K == 0 && n_tokens <= 3*MMQ_FEW_NCOLS &&
            ggml_is_contiguous(dst) && dst->ne[0] == n_embd && dst->ne[1] == n_tokens && dst->ne[2] == 1 && dst->ne[3] == 1 &&
            nbx0 == sizeof(float) && nbx1 % 16 == 0 && nbx2 % 16 == 0 &&
            ggml_cuda_is_aligned(x, 16) && ggml_cuda_is_aligned(dst, 16) &&
            (!gated || (nbw0 == sizeof(float) && nbw1 % 16 == 0 && nbw2 % 16 == 0 && ggml_cuda_is_aligned(weights, 16)))) {
        const int ncg = (int) ((n_tokens + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS);
        const size_t nbytes = (size_t) (n_embd / QK_K) * ncg * MMQ_FEW_Q8_1_INT4 * sizeof(int4);
        std::array<const void *, 2> qs = { nullptr, nullptr };
        int4 * q_d4  = nullptr;
        int4 * q_ds4 = nullptr;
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
        ctx.mmq_few_prequant[dst] = qs;

        const ggml_cuda_kernel_launch_params lp(dim3((unsigned) n_tokens, (unsigned) (n_embd / QK_K), 1), dim3(64, 1, 1), 0, ctx.stream());
        const int64_t sw1_arg = gated ? (int64_t) (nbw1 / sizeof(float)) : (int64_t) (nbw0 / sizeof(float));
        const int64_t sw2_arg = gated ? (int64_t) (nbw2 / sizeof(float)) : (int64_t) (nbw1 / sizeof(float));
        const float * px = (const float *) x->data;
        const float * pw = (const float *) weights->data;
        float * pd = (float *) dst->data;
        if (gated) {
            if (q_d4 && q_ds4) {
                ggml_cuda_kernel_launch(dsv4_hc_pre_prequant_f32<true, true, true>,  lp, px, pw, pd, (int) n_embd, (int) hc, (int64_t)(nbx1/sizeof(float)), (int64_t)(nbx2/sizeof(float)), sw1_arg, sw2_arg, scale, q_d4, q_ds4, ncg);
            } else if (q_d4) {
                ggml_cuda_kernel_launch(dsv4_hc_pre_prequant_f32<true, true, false>, lp, px, pw, pd, (int) n_embd, (int) hc, (int64_t)(nbx1/sizeof(float)), (int64_t)(nbx2/sizeof(float)), sw1_arg, sw2_arg, scale, q_d4, q_ds4, ncg);
            } else {
                ggml_cuda_kernel_launch(dsv4_hc_pre_prequant_f32<true, false, true>, lp, px, pw, pd, (int) n_embd, (int) hc, (int64_t)(nbx1/sizeof(float)), (int64_t)(nbx2/sizeof(float)), sw1_arg, sw2_arg, scale, q_d4, q_ds4, ncg);
            }
        } else {
            if (q_d4 && q_ds4) {
                ggml_cuda_kernel_launch(dsv4_hc_pre_prequant_f32<false, true, true>,  lp, px, pw, pd, (int) n_embd, (int) hc, (int64_t)(nbx1/sizeof(float)), (int64_t)(nbx2/sizeof(float)), sw1_arg, sw2_arg, scale, q_d4, q_ds4, ncg);
            } else if (q_d4) {
                ggml_cuda_kernel_launch(dsv4_hc_pre_prequant_f32<false, true, false>, lp, px, pw, pd, (int) n_embd, (int) hc, (int64_t)(nbx1/sizeof(float)), (int64_t)(nbx2/sizeof(float)), sw1_arg, sw2_arg, scale, q_d4, q_ds4, ncg);
            } else {
                ggml_cuda_kernel_launch(dsv4_hc_pre_prequant_f32<false, false, true>, lp, px, pw, pd, (int) n_embd, (int) hc, (int64_t)(nbx1/sizeof(float)), (int64_t)(nbx2/sizeof(float)), sw1_arg, sw2_arg, scale, q_d4, q_ds4, ncg);
            }
        }
        return;
    }

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gate_scale_in  ? gate_scale_in->src[0]
                              : (gate_scale_out ? gate_scale_out->src[0]->src[0] : dst->src[2]);

    const float gate_in  = gate_scale_in  ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gate_scale_out ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}

template <int block_size, bool gated, bool q_d4, bool q_ds4>
static __global__ void dsv4_hc_post_rms_norm_mul_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ w,
        float * __restrict__ dst_post,
        float * __restrict__ dst_mul,
        const int n_embd,
        const int hc,
        const int w_nrows,
        const int64_t sx1,
        const int64_t sr1,
        const int64_t sr2,
        const int64_t sp0,
        const int64_t sp1,
        const int64_t sd1,
        const int64_t sd2,
        const float gate_in,
        const float gate_out,
        const float eps,
        int4 * __restrict__ q_out_d4,
        int4 * __restrict__ q_out_ds4,
        const int ncg) {
    ggml_cuda_pdl_sync();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int ih  = row % hc;
    const int it  = row / hc;

    float p = post[ih * sp0 + it * sp1];
    if constexpr (gated) {
        p = gate_out * (1.0f / (1.0f + expf(-(gate_in * p))));
    }

    const float4 * x4   = (const float4 *) (x        + it * sx1);
    const float4 * r4   = (const float4 *) (residual + ih * sr1 + it * sr2);
    const float4 * w4   = (const float4 *) (w        + (int64_t)(ih % w_nrows) * n_embd);
    float4       * dp4  = (float4       *) (dst_post + ih * sd1 + it * sd2);
    float4       * dm4  = (float4       *) (dst_mul  + (int64_t) row * n_embd);
    const int n4 = n_embd / 4;

    __shared__ float s_sum[block_size / WARP_SIZE];
    __shared__ float s_scale;

    if (n4 == block_size) {
        // Fast register-resident path (e.g. n_embd=2048, block_size=512): read inputs once, no re-read of combined.
        const float4 bx = x4[tid];
        const float4 rv = r4[tid];
        const float4 wv = w4[tid];
        const float4 cv = make_float4(bx.x * p + rv.x, bx.y * p + rv.y, bx.z * p + rv.z, bx.w * p + rv.w);
        dp4[tid] = cv;

        float sum = cv.x*cv.x + cv.y*cv.y + cv.z*cv.z + cv.w*cv.w;
        sum = warp_reduce_sum(sum);
        if (tid % WARP_SIZE == 0) {
            s_sum[tid / WARP_SIZE] = sum;
        }
        __syncthreads();
        if (tid < WARP_SIZE) {
            constexpr int nwarps = block_size / WARP_SIZE;
            float v = tid < nwarps ? s_sum[tid] : 0.0f;
            v = warp_reduce_sum<nwarps>(v);
            if (tid == 0) {
                s_scale = rsqrtf(v / (float) n_embd + eps);
            }
        }
        __syncthreads();
        const float scale = s_scale;

        const float4 r = make_float4(cv.x*scale*wv.x, cv.y*scale*wv.y, cv.z*scale*wv.z, cv.w*scale*wv.w);
        dm4[tid] = r;
        if constexpr (q_d4 || q_ds4) {
            const int flat_col = ih * n_embd + 4 * tid;
            const int offs = ((flat_col / QK_K) * ncg + it / MMQ_FEW_NCOLS) * MMQ_FEW_Q8_1_INT4;
            if constexpr (q_d4) {
                quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_D4>(r, q_out_d4 + offs, flat_col % QK_K, it % MMQ_FEW_NCOLS);
            }
            if constexpr (q_ds4) {
                quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4>(r, q_out_ds4 + offs, flat_col % QK_K, it % MMQ_FEW_NCOLS);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (int col4 = tid; col4 < n4; col4 += block_size) {
        const float4 bx = x4[col4];
        const float4 rv = r4[col4];
        const float4 cv = make_float4(bx.x * p + rv.x, bx.y * p + rv.y, bx.z * p + rv.z, bx.w * p + rv.w);
        dp4[col4] = cv;
        sum += cv.x*cv.x + cv.y*cv.y + cv.z*cv.z + cv.w*cv.w;
    }
    sum = warp_reduce_sum(sum);
    if (tid % WARP_SIZE == 0) {
        s_sum[tid / WARP_SIZE] = sum;
    }
    __syncthreads();
    if (tid < WARP_SIZE) {
        constexpr int nwarps = block_size / WARP_SIZE;
        float v = tid < nwarps ? s_sum[tid] : 0.0f;
        v = warp_reduce_sum<nwarps>(v);
        if (tid == 0) {
            s_scale = rsqrtf(v / (float) n_embd + eps);
        }
    }
    __syncthreads();
    const float scale = s_scale;

    for (int col4 = tid; col4 < n4; col4 += block_size) {
        const float4 cv = dp4[col4];
        const float4 wv = w4[col4];
        const float4 r  = make_float4(cv.x*scale*wv.x, cv.y*scale*wv.y, cv.z*scale*wv.z, cv.w*scale*wv.w);
        dm4[col4] = r;
        if constexpr (q_d4 || q_ds4) {
            const int flat_col = ih * n_embd + 4 * col4;
            const int offs = ((flat_col / QK_K) * ncg + it / MMQ_FEW_NCOLS) * MMQ_FEW_Q8_1_INT4;
            if constexpr (q_d4) {
                quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_D4>(r, q_out_d4 + offs, flat_col % QK_K, it % MMQ_FEW_NCOLS);
            }
            if constexpr (q_ds4) {
                quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4>(r, q_out_ds4 + offs, flat_col % QK_K, it % MMQ_FEW_NCOLS);
            }
        }
    }
}

bool ggml_cuda_op_dsv4_hc_post_rms_norm_mul_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * post_dst, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out,
        ggml_tensor * rms_norm, ggml_tensor * mul_tensor,
        const bool want_d4, const bool want_ds4, const int64_t prequant_ne0) {
    const ggml_tensor * x        = post_dst->src[0];
    const ggml_tensor * residual = post_dst->src[1];
    const ggml_tensor * comb     = post_dst->src[3];
    if (comb != nullptr) {
        return false;
    }

    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gate_scale_in  ? gate_scale_in->src[0]
                              : (gate_scale_out ? gate_scale_out->src[0]->src[0] : post_dst->src[2]);
    const ggml_tensor * w     = mul_tensor->src[0] == rms_norm ? mul_tensor->src[1] : mul_tensor->src[0];

    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
            post_dst->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
            mul_tensor->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    // Restrict to few-row decode/verify (n_tokens <= 24) where norm.cu also uses block_size=512 for bit-exact parity.
    if (n_tokens > 3*MMQ_FEW_NCOLS ||
            post_dst->ne[0] != n_embd || post_dst->ne[1] != hc || post_dst->ne[2] != n_tokens || post_dst->ne[3] != 1 ||
            !ggml_are_same_shape(post_dst, mul_tensor) || !ggml_is_contiguous(post_dst) ||
            !ggml_is_contiguous(mul_tensor) || !ggml_is_contiguous(w) ||
            w->ne[0] != n_embd || (w->ne[1] != 1 && w->ne[1] != hc) || w->ne[2] != 1 || w->ne[3] != 1 ||
            n_embd % 1024 != 0 || x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float) ||
            x->nb[1] % 16 != 0 || residual->nb[1] % 16 != 0 || residual->nb[2] % 16 != 0 ||
            !ggml_cuda_is_aligned(x, 16) || !ggml_cuda_is_aligned(residual, 16) ||
            !ggml_cuda_is_aligned(post_dst, 16) || !ggml_cuda_is_aligned(mul_tensor, 16) || !ggml_cuda_is_aligned(w, 16) ||
            post_dst->data == mul_tensor->data) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    if (eps < 0.0f) {
        return false;
    }
    const float gate_in  = gate_scale_in  ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gate_scale_out ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    int4 * q_d4  = nullptr;
    int4 * q_ds4 = nullptr;
    const int ncg = (int) ((n_tokens + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS);
    const int64_t q_ne0 = n_embd * hc;
    if ((want_d4 || want_ds4) && prequant_ne0 == q_ne0 && q_ne0 % QK_K == 0 &&
            n_tokens >= 1 && n_tokens <= 3*MMQ_FEW_NCOLS) {
        const size_t nbytes = (size_t) (q_ne0 / QK_K) * ncg * MMQ_FEW_Q8_1_INT4 * sizeof(int4);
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
        ctx.mmq_few_prequant[mul_tensor] = qs;
    }

    const int nrows_total = (int) (hc * n_tokens);
    const bool use_512 = (n_embd % 2048 == 0);
    const ggml_cuda_kernel_launch_params lp(dim3(nrows_total, 1, 1), dim3(use_512 ? 512 : 256, 1, 1), 0, ctx.stream());

    const float * px  = (const float *) x->data;
    const float * pr  = (const float *) residual->data;
    const float * pp  = (const float *) post->data;
    const float * pw  = (const float *) w->data;
    float * pdp       = (float *) post_dst->data;
    float * pdm       = (float *) mul_tensor->data;

    const int64_t sx1 = x->nb[1]        / sizeof(float);
    const int64_t sr1 = residual->nb[1] / sizeof(float);
    const int64_t sr2 = residual->nb[2] / sizeof(float);
    const int64_t sp0 = post->nb[0]     / sizeof(float);
    const int64_t sp1 = post->nb[1]     / sizeof(float);
    const int64_t sd1 = post_dst->nb[1] / sizeof(float);
    const int64_t sd2 = post_dst->nb[2] / sizeof(float);
    const int w_nrows = (int) w->ne[1];

    auto dispatch = [&](auto bs_tag, auto gated_tag) {
        constexpr int BS = decltype(bs_tag)::value;
        constexpr bool G = decltype(gated_tag)::value;
        if (q_d4 && q_ds4) {
            ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_mul_f32<BS, G, true,  true>,  lp, px, pr, pp, pw, pdp, pdm, (int) n_embd, (int) hc, w_nrows, sx1, sr1, sr2, sp0, sp1, sd1, sd2, gate_in, gate_out, eps, q_d4, q_ds4, ncg);
        } else if (q_d4) {
            ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_mul_f32<BS, G, true,  false>, lp, px, pr, pp, pw, pdp, pdm, (int) n_embd, (int) hc, w_nrows, sx1, sr1, sr2, sp0, sp1, sd1, sd2, gate_in, gate_out, eps, q_d4, q_ds4, ncg);
        } else if (q_ds4) {
            ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_mul_f32<BS, G, false, true>,  lp, px, pr, pp, pw, pdp, pdm, (int) n_embd, (int) hc, w_nrows, sx1, sr1, sr2, sp0, sp1, sd1, sd2, gate_in, gate_out, eps, q_d4, q_ds4, ncg);
        } else {
            ggml_cuda_kernel_launch(dsv4_hc_post_rms_norm_mul_f32<BS, G, false, false>, lp, px, pr, pp, pw, pdp, pdm, (int) n_embd, (int) hc, w_nrows, sx1, sr1, sr2, sp0, sp1, sd1, sd2, gate_in, gate_out, eps, q_d4, q_ds4, ncg);
        }
    };
    if (use_512) {
        if (gated) dispatch(std::integral_constant<int, 512>{}, std::true_type{});
        else       dispatch(std::integral_constant<int, 512>{}, std::false_type{});
    } else {
        if (gated) dispatch(std::integral_constant<int, 256>{}, std::true_type{});
        else       dispatch(std::integral_constant<int, 256>{}, std::false_type{});
    }
    return true;
}
