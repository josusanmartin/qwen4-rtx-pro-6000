#include "norm.cuh"
#include "unary.cuh"
#include "quantize.cuh"
#include "convert.cuh"
#include <cstdint>

template <int block_size>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = (xc[col] - mean) * inv_std;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float>
static __global__ void rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * mul4   = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = rms_norm_load4(addc, i);
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        rms_norm_store4(dstc, i, r);
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]));
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col]);
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<T>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(scale * xi);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum(sum_xx);
    sum_xg = warp_reduce_sum(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out); \
    } while (0)

template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename T>
static void rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

template <typename T>
static void rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

template <int block_size, bool q_d4, bool q_ds4>
static __global__ void rms_norm_mul_prequant_f32(
        const float * __restrict__ x,
        const float * __restrict__ w,
        float * __restrict__ dst,
        const int ncols,
        const int ne1,
        const int w_nrows,
        const bool merge_ne1,
        const float eps,
        int4 * __restrict__ q_out_d4,
        int4 * __restrict__ q_out_ds4,
        const int ncg) {
    ggml_cuda_pdl_sync();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int i1  = row % ne1;
    const int i2  = row / ne1;
    const int tok = merge_ne1 ? i2 : row;
    const int col_base = merge_ne1 ? (i1 * ncols) : 0;

    const float4 * x4 = (const float4 *) (x   + (int64_t) row * ncols);
    const float4 * w4 = (const float4 *) (w   + (int64_t) (i1 % w_nrows) * ncols);
    float4       * d4 = (float4       *) (dst + (int64_t) row * ncols);
    const int ncols4 = ncols / 4;

    float sum = 0.0f;
    for (int col4 = tid; col4 < ncols4; col4 += block_size) {
        const float4 xv = x4[col4];
        sum += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_sum[block_size / WARP_SIZE];
    __shared__ float s_scale;
    if (tid % WARP_SIZE == 0) {
        s_sum[tid / WARP_SIZE] = sum;
    }
    __syncthreads();
    if (tid < WARP_SIZE) {
        constexpr int nwarps = block_size / WARP_SIZE;
        float v = tid < nwarps ? s_sum[tid] : 0.0f;
        v = warp_reduce_sum<nwarps>(v);
        if (tid == 0) {
            s_scale = rsqrtf(v / (float) ncols + eps);
        }
    }
    __syncthreads();
    const float scale = s_scale;

    for (int col4 = tid; col4 < ncols4; col4 += block_size) {
        const float4 xv = x4[col4];
        const float4 wv = w4[col4];
        const float4 r  = make_float4(xv.x*scale*wv.x, xv.y*scale*wv.y, xv.z*scale*wv.z, xv.w*scale*wv.w);
        d4[col4] = r;
        const int flat_col = col_base + 4*col4;
        const int offs = ((flat_col / QK_K) * ncg + tok / MMQ_FEW_NCOLS) * MMQ_FEW_Q8_1_INT4;
        if constexpr (q_d4) {
            quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_D4>(r, q_out_d4 + offs, flat_col % QK_K, tok % MMQ_FEW_NCOLS);
        }
        if constexpr (q_ds4) {
            quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4>(r, q_out_ds4 + offs, flat_col % QK_K, tok % MMQ_FEW_NCOLS);
        }
    }
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
        const bool want_d4, const bool want_ds4, const int64_t prequant_ne0) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    if ((want_d4 || want_ds4) && rms_norm_src->type == GGML_TYPE_F32 && ne03 == 1 &&
            ggml_is_contiguous(rms_norm_src) && ggml_is_contiguous(mul_src) && ggml_is_contiguous(mul_tensor) &&
            mul_ncols == ne00 && (mul_nrows == 1 || mul_nrows == ne01) && mul_nchannels == 1 && mul_nsamples == 1 &&
            ne00 % 1024 == 0 &&
            ggml_cuda_is_aligned(rms_norm_src, 16) && ggml_cuda_is_aligned(mul_src, 16) && ggml_cuda_is_aligned(mul_tensor, 16)) {
        const bool merge_ne1 = (prequant_ne0 == ne00 * ne01) && (ne01 > 1);
        const bool plain_2d  = (prequant_ne0 == ne00) && (ne02 == 1);
        const int64_t q_ne0  = merge_ne1 ? (ne00 * ne01) : ne00;
        const int64_t q_ntok = merge_ne1 ? ne02 : ne01;
        if ((merge_ne1 || plain_2d) && q_ne0 % QK_K == 0 && q_ntok >= 1 && q_ntok <= 3*MMQ_FEW_NCOLS) {
            const int ncg = (int) ((q_ntok + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS);
            const size_t nbytes = (size_t) (q_ne0 / QK_K) * ncg * MMQ_FEW_Q8_1_INT4 * sizeof(int4);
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
            ctx.mmq_few_prequant[mul_tensor] = qs;

            const int nrows_total = (int) (ne01 * ne02);
            const bool use_512 = (ne00 % 2048 == 0);
            const ggml_cuda_kernel_launch_params lp(dim3(nrows_total, 1, 1), dim3(use_512 ? 512 : 256, 1, 1), 0, stream);
            const float * px = (const float *) rms_norm_src->data;
            const float * pw = (const float *) mul_src->data;
            float * pd = (float *) mul_tensor->data;
            if (use_512) {
                if (q_d4 && q_ds4) {
                    ggml_cuda_kernel_launch(rms_norm_mul_prequant_f32<512, true, true>,  lp, px, pw, pd, (int) ne00, (int) ne01, mul_nrows, merge_ne1, eps, q_d4, q_ds4, ncg);
                } else if (q_d4) {
                    ggml_cuda_kernel_launch(rms_norm_mul_prequant_f32<512, true, false>, lp, px, pw, pd, (int) ne00, (int) ne01, mul_nrows, merge_ne1, eps, q_d4, q_ds4, ncg);
                } else {
                    ggml_cuda_kernel_launch(rms_norm_mul_prequant_f32<512, false, true>, lp, px, pw, pd, (int) ne00, (int) ne01, mul_nrows, merge_ne1, eps, q_d4, q_ds4, ncg);
                }
            } else {
                if (q_d4 && q_ds4) {
                    ggml_cuda_kernel_launch(rms_norm_mul_prequant_f32<256, true, true>,  lp, px, pw, pd, (int) ne00, (int) ne01, mul_nrows, merge_ne1, eps, q_d4, q_ds4, ncg);
                } else if (q_d4) {
                    ggml_cuda_kernel_launch(rms_norm_mul_prequant_f32<256, true, false>, lp, px, pw, pd, (int) ne00, (int) ne01, mul_nrows, merge_ne1, eps, q_d4, q_ds4, ncg);
                } else {
                    ggml_cuda_kernel_launch(rms_norm_mul_prequant_f32<256, false, true>, lp, px, pw, pd, (int) ne00, (int) ne01, mul_nrows, merge_ne1, eps, q_d4, q_ds4, ncg);
                }
            }
            return;
        }
    }

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

// residual add -> rms_norm -> mul: sum = a + b is written (it is the residual of the next block) and normed in
// registers. Same per-thread accumulation and block reduction as the vec path of rms_norm_f32, so the result is
// bit-identical to the unfused ADD + RMS_NORM(+MUL).
template <int block_size, int vpt, bool q_d4 = false, bool q_ds4 = false>
static __global__ void add_rms_norm_mul_f32(
        const float * a, const float * b, float * sum, const float * mul, float * dst, const int ncols,
        const int64_t stride_a, const int64_t stride_b, const int64_t stride_sum, const int64_t stride_dst, const float eps,
        int4 * q_out_d4 = nullptr, int4 * q_out_ds4 = nullptr, const int ncg = 0) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const float4 * a4   = (const float4 *) (a   + row*stride_a);
    const float4 * b4   = (const float4 *) (b   + row*stride_b);
    float4       * sum4 = (float4       *) (sum + row*stride_sum);
    float4       * dst4 = (float4       *) (dst + row*stride_dst);
    const float4 * mul4 = (const float4 *) mul;
    const int ncols4 = ncols / 4;

    float4 xs[vpt];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            const float4 va = a4[i];
            const float4 vb = b4[i];
            xs[k] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
            sum4[i] = xs[k];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = mul4[i];
            r.x *= m.x;
            r.y *= m.y;
            r.z *= m.z;
            r.w *= m.w;
            dst4[i] = r;
            // the few-row MMQ src1 of the consumers (see quantize_mmq_few_q8_1): whole warps take this branch
            if constexpr (q_d4 || q_ds4) {
                const int i0   = 4*i;
                const int offs = ((i0/QK_K)*ncg + row/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
                if constexpr (q_d4) {
                    quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_D4>(r, q_out_d4 + offs, i0 % QK_K, row % MMQ_FEW_NCOLS);
                }
                if constexpr (q_ds4) {
                    quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4>(r, q_out_ds4 + offs, i0 % QK_K, row % MMQ_FEW_NCOLS);
                }
            }
        }
    }
}

// add: c = a + b (same shape, f32, rows contiguous), rms_norm(c), mul by a broadcast [ncols] weight
bool ggml_cuda_op_add_rms_norm_mul_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul,
        const bool want_d4, const bool want_ds4) {
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    const int64_t ncols = add->ne[0];
    const int64_t nrows = ggml_nrows(add);
    const int64_t n4    = ncols / 4;
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || !ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, add) ||
            !ggml_are_same_shape(add, mul) || ggml_nelements(w) != ncols || !ggml_is_contiguous(w) ||
            ncols % 4 != 0 || n4 <= 1024 || n4 > 4096 || add->ne[2] != 1 || add->ne[3] != 1 ||
            a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || add->nb[0] != sizeof(float) || mul->nb[0] != sizeof(float) ||
            !ggml_cuda_is_aligned(a, 16) || !ggml_cuda_is_aligned(b, 16) || !ggml_cuda_is_aligned(add, 16) ||
            !ggml_cuda_is_aligned(mul, 16) || !ggml_cuda_is_aligned(w, 16) ||
            a->nb[1] % 16 != 0 || b->nb[1] % 16 != 0 || add->nb[1] % 16 != 0 || mul->nb[1] % 16 != 0) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const dim3 blocks_num(nrows, 1, 1);
    const dim3 block_dims(1024, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, 32 * sizeof(float), ctx.stream() };

    // also quantize the output for the few-row MMQ consumers: whole units, whole warps per float4 row slice
    int4 * q_d4  = nullptr;
    int4 * q_ds4 = nullptr;
    const int ncg = (int) ((nrows + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS);
    if ((want_d4 || want_ds4) && ncols % QK_K == 0 && ncols % (4*WARP_SIZE) == 0 && nrows <= 3*MMQ_FEW_NCOLS && ggml_is_contiguous(mul)) {
        const size_t nbytes = (size_t) (ncols/QK_K)*ncg*MMQ_FEW_Q8_1_INT4*sizeof(int4);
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
        ctx.mmq_few_prequant[mul] = qs;
    }
    const float * pa = (const float *) a->data;
    const float * pb = (const float *) b->data;
    const float * pw = (const float *) w->data;
    float * ps = (float *) add->data;
    float * pd = (float *) mul->data;
    const int64_t sa = a->nb[1]/sizeof(float), sb = b->nb[1]/sizeof(float), ss = add->nb[1]/sizeof(float), sd = mul->nb[1]/sizeof(float);
    if (q_d4 && q_ds4) {
        ggml_cuda_kernel_launch(add_rms_norm_mul_f32<1024, 4, true, true>, launch_params, pa, pb, ps, pw, pd, (int) ncols, sa, sb, ss, sd, eps, q_d4, q_ds4, ncg);
    } else if (q_d4) {
        ggml_cuda_kernel_launch(add_rms_norm_mul_f32<1024, 4, true, false>, launch_params, pa, pb, ps, pw, pd, (int) ncols, sa, sb, ss, sd, eps, q_d4, q_ds4, ncg);
    } else if (q_ds4) {
        ggml_cuda_kernel_launch(add_rms_norm_mul_f32<1024, 4, false, true>, launch_params, pa, pb, ps, pw, pd, (int) ncols, sa, sb, ss, sd, eps, q_d4, q_ds4, ncg);
    } else {
        ggml_cuda_kernel_launch(add_rms_norm_mul_f32<1024, 4>, launch_params, pa, pb, ps, pw, pd, (int) ncols, sa, sb, ss, sd, eps, q_d4, q_ds4, ncg);
    }
    return true;
}

// gated delta net output norm: rms_norm(x) * w * silu(z) per row of 128. Same ops and reduction as the vec
// rms_norm_f32<32> + MUL followed by SILU and MUL, so bit-identical to the unfused nodes. z may be a strided view.
template <bool q_d4 = false, bool q_ds4 = false, bool use_sigmoid = false>
static __global__ void rms_norm_mul_silu_gate_f32(
        const float * x, const float * w, const char * z, float * dst, const int ncols, const int ne1,
        const int64_t sx1, const int64_t sx2, const size_t nbz1, const size_t nbz2, const float eps,
        int4 * q_out_d4 = nullptr, int4 * q_out_ds4 = nullptr, const int ncg = 0) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int i1  = row % ne1;
    const int i2  = row / ne1;

    ggml_cuda_pdl_sync();

    const float4 * x4 = (const float4 *) (x + i1*sx1 + i2*sx2);
    const float4 * z4 = (const float4 *) (z + i1*nbz1 + i2*nbz2);
    const float4 * w4 = (const float4 *) w;
    float4       * d4 = (float4 *) (dst + (int64_t) row*ncols);
    const int ncols4 = ncols / 4;

    float4 xs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    if (tid < ncols4) {
        xs = x4[tid];
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, 32>(tmp, (float *) nullptr); // one warp: no shared memory
    const float scale = rsqrtf(tmp / ncols + eps);
    if (tid < ncols4) {
        float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = w4[tid];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        const float4 g = z4[tid];
        if constexpr (use_sigmoid) {
            r.x = r.x / (1.0f + expf(-g.x));
            r.y = r.y / (1.0f + expf(-g.y));
            r.z = r.z / (1.0f + expf(-g.z));
            r.w = r.w / (1.0f + expf(-g.w));
        } else {
            r.x = r.x * ggml_cuda_op_silu_single(g.x);
            r.y = r.y * ggml_cuda_op_silu_single(g.y);
            r.z = r.z * ggml_cuda_op_silu_single(g.z);
            r.w = r.w * ggml_cuda_op_silu_single(g.w);
        }
        d4[tid] = r;
    }
    // the consumer reads [ncols*ne1, ne2]: column i2, values i1*ncols + 4*tid (one warp, 128 values per row)
    if constexpr (q_d4 || q_ds4) {
        const int i0   = i1*ncols + 4*tid;
        const int offs = ((i0/QK_K)*ncg + i2/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < ncols4) {
            r = d4[tid];
        }
        if constexpr (q_d4) {
            quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_D4>(r, q_out_d4 + offs, i0 % QK_K, i2 % MMQ_FEW_NCOLS);
        }
        if constexpr (q_ds4) {
            quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4>(r, q_out_ds4 + offs, i0 % QK_K, i2 % MMQ_FEW_NCOLS);
        }
    }
}

bool ggml_cuda_op_rms_norm_mul_silu_gate_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul_w,
        ggml_tensor * silu, ggml_tensor * mul_gate, const bool want_d4, const bool want_ds4, const bool use_sigmoid) {
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * w = mul_w->src[0] == rms_norm ? mul_w->src[1] : mul_w->src[0];
    const ggml_tensor * z = silu->src[0];
    const int64_t ncols = x->ne[0];
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 || mul_gate->type != GGML_TYPE_F32 ||
            mul_w->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 ||
            ncols % 4 != 0 || ncols/4 > 32 || ncols/4 <= 0 || x->ne[3] != 1 || ggml_nelements(w) != ncols || !ggml_is_contiguous(w) ||
            !ggml_are_same_shape(x, z) || !ggml_are_same_shape(x, mul_w) || !ggml_are_same_shape(x, mul_gate) ||
            !ggml_is_contiguous(mul_gate) || x->nb[0] != sizeof(float) || z->nb[0] != sizeof(float) ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || z->nb[1] % 16 != 0 || z->nb[2] % 16 != 0 ||
            !ggml_cuda_is_aligned(x, 16) || !ggml_cuda_is_aligned(z, 16) || !ggml_cuda_is_aligned(w, 16) || !ggml_cuda_is_aligned(mul_gate, 16) ||
            x->ne[1]*x->ne[2] > INT_MAX) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    const int nrows = x->ne[1]*x->ne[2];
    const ggml_cuda_kernel_launch_params launch_params{ dim3(nrows, 1, 1), dim3(32, 1, 1), 0, ctx.stream() };
    // the consumer views the output as [ncols*ne1, ne2]: quantize it when that is whole units and the rows fit
    int4 * q_d4 = nullptr;
    int4 * q_ds4 = nullptr;
    const int64_t nv  = ncols*x->ne[1];
    const int     ncg = (int) ((x->ne[2] + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS);
    if ((want_d4 || want_ds4) && ncols == 4*WARP_SIZE && nv % QK_K == 0 && x->ne[2] <= 3*MMQ_FEW_NCOLS) {
        const size_t nbytes = (size_t) (nv/QK_K)*ncg*MMQ_FEW_Q8_1_INT4*sizeof(int4);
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
        ctx.mmq_few_prequant[mul_gate] = qs;
    }
    const float * px = (const float *) x->data;
    const float * pw = (const float *) w->data;
    const char  * pz = (const char *) z->data;
    float * pd = (float *) mul_gate->data;
    const int64_t s1 = x->nb[1]/sizeof(float), s2 = x->nb[2]/sizeof(float);
    if (use_sigmoid) {
        if (q_d4 && q_ds4) {
            ggml_cuda_kernel_launch(rms_norm_mul_silu_gate_f32<true, true, true>, launch_params, px, pw, pz, pd, (int) ncols, (int) x->ne[1], s1, s2, z->nb[1], z->nb[2], eps, q_d4, q_ds4, ncg);
        } else if (q_d4) {
            ggml_cuda_kernel_launch(rms_norm_mul_silu_gate_f32<true, false, true>, launch_params, px, pw, pz, pd, (int) ncols, (int) x->ne[1], s1, s2, z->nb[1], z->nb[2], eps, q_d4, q_ds4, ncg);
        } else if (q_ds4) {
            ggml_cuda_kernel_launch(rms_norm_mul_silu_gate_f32<false, true, true>, launch_params, px, pw, pz, pd, (int) ncols, (int) x->ne[1], s1, s2, z->nb[1], z->nb[2], eps, q_d4, q_ds4, ncg);
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_silu_gate_f32<false, false, true>, launch_params, px, pw, pz, pd, (int) ncols, (int) x->ne[1], s1, s2, z->nb[1], z->nb[2], eps, q_d4, q_ds4, ncg);
        }
    } else {
        if (q_d4 && q_ds4) {
            ggml_cuda_kernel_launch(rms_norm_mul_silu_gate_f32<true, true, false>, launch_params, px, pw, pz, pd, (int) ncols, (int) x->ne[1], s1, s2, z->nb[1], z->nb[2], eps, q_d4, q_ds4, ncg);
        } else if (q_d4) {
            ggml_cuda_kernel_launch(rms_norm_mul_silu_gate_f32<true, false, false>, launch_params, px, pw, pz, pd, (int) ncols, (int) x->ne[1], s1, s2, z->nb[1], z->nb[2], eps, q_d4, q_ds4, ncg);
        } else if (q_ds4) {
            ggml_cuda_kernel_launch(rms_norm_mul_silu_gate_f32<false, true, false>, launch_params, px, pw, pz, pd, (int) ncols, (int) x->ne[1], s1, s2, z->nb[1], z->nb[2], eps, q_d4, q_ds4, ncg);
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_silu_gate_f32<false, false, false>, launch_params, px, pw, pz, pd, (int) ncols, (int) x->ne[1], s1, s2, z->nb[1], z->nb[2], eps, q_d4, q_ds4, ncg);
        }
    }
    return true;
}
