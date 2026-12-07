// Custom SM120 (RTX PRO 6000 Blackwell) low-latency FP8/FP4 CUDA kernels for Qwen4-35B-A3B:
//   1. fp8_w8a16_gemv: pure bf16x2 __hfma2 W8A16 GEMV/Small-GEMM (zero X conversion!)
//   2. fp4_w4a16_gemv: SM120 native <cuda_fp4.h> W4A16 GEMV
//   3. fp8_pertensor_quant: fast multi-CTA FP8 dynamic per-tensor quantizer for torch._scaled_mm
//   4. hc_mix_fp8: fused 2-kernel zero-barrier FP8 Hyper-Connections mix (replaces 12.1us Triton BF16!)

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>

namespace {

__device__ __forceinline__ __half2 fp8x2_to_half2(uint16_t v) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3);
    return __half2(h2);
}

__device__ __forceinline__ __nv_bfloat162 fp8x2_to_bf16x2(uint16_t v) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3);
    float2 f = __half22float2(__half2(h2));
    return __float22bfloat162_rn(f);
}

__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t byte_val) {
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(byte_val, __NV_E2M1);
    return __half2(h2);
}

__device__ __forceinline__ __half2 bf16x2_to_half2(__nv_bfloat162 b) {
    float2 f = __bfloat1622float2(b);
    return __float22half2_rn(f);
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* addr_as_i = reinterpret_cast<int*>(addr);
    int old = *addr_as_i, assumed;
    int val_i = __float_as_int(val);
    while (val > __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(addr_as_i, assumed, val_i);
        if (assumed == old) break;
    }
}

// ============================================================================
// 1. W8A16 FP8 GEMV/Small-GEMM with pure bf16x2 __hfma2 (ZERO X conversion!)
// ============================================================================
template <int BM, int WARPS_PER_BLOCK>
__global__ void fp8_w8a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int m_cnt = min(BM, M - m_base);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k_vec16 = K >> 4; // 16 FP8 bytes per uint4

    for (int i = lane; i < k_vec16; i += 32) {
        uint4 wv = __ldg(w_row + i);
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv);
        __nv_bfloat162 wb[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wb[j] = fp8x2_to_bf16x2(w16[j]);
        }

        const int k_off = i << 4;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)(m_base + m) * K + k_off);
                uint4 xv0 = __ldg(xp);
                uint4 xv1 = __ldg(xp + 1);
                const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                __nv_bfloat162 p0 = __hmul2(xb0[0], wb[0]);
                p0 = __hfma2(xb0[1], wb[1], p0);
                p0 = __hfma2(xb0[2], wb[2], p0);
                p0 = __hfma2(xb0[3], wb[3], p0);
                __nv_bfloat162 p1 = __hmul2(xb1[0], wb[4]);
                p1 = __hfma2(xb1[1], wb[5], p1);
                p1 = __hfma2(xb1[2], wb[6], p1);
                p1 = __hfma2(xb1[3], wb[7], p1);
                float2 f0 = __bfloat1622float2(p0);
                float2 f1 = __bfloat1622float2(p1);
                acc[m] += (f0.x + f0.y) + (f1.x + f1.y);
            }
        }
    }

    const float sc = __ldg(scale + row);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            float v = acc[m];
            v += __shfl_down_sync(0xffffffff, v, 16);
            v += __shfl_down_sync(0xffffffff, v, 8);
            v += __shfl_down_sync(0xffffffff, v, 4);
            v += __shfl_down_sync(0xffffffff, v, 2);
            v += __shfl_down_sync(0xffffffff, v, 1);
            if (lane == 0) {
                Y[(size_t)(m_base + m) * N + row] = __float2bfloat16(v * sc);
            }
        }
    }
}

// ============================================================================
// 2. W4A16 NVFP4 GEMV (SM120 native fp4x2->half2)
// ============================================================================
template <int BM, int WARPS_PER_BLOCK>
__global__ void fp4_w4a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sf,
    const float* __restrict__ inv_gs_ptr,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_base = blockIdx.y * BM;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int m_cnt = min(BM, M - m_base);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp4 + (size_t)row * (K >> 1));
    const uint16_t* sf_row = reinterpret_cast<const uint16_t*>(W_sf + (size_t)row * (K >> 4));
    const int k_vec32 = K >> 5;

    for (int i = lane; i < k_vec32; i += 32) {
        uint4 wv = __ldg(w_row + i);
        uint16_t sf2 = __ldg(sf_row + i);
        float2 s01 = __half22float2(fp8x2_to_half2(sf2));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);

        __half2 wh0[8], wh1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wh0[j] = fp4x2_to_half2(wb[j]);
            wh1[j] = fp4x2_to_half2(wb[8 + j]);
        }

        const int k_off = i << 5;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)(m_base + m) * K + k_off);
                uint4 xv0 = __ldg(xp), xv1 = __ldg(xp + 1);
                const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                __half2 p0 = __hmul2(bf16x2_to_half2(xb0[0]), wh0[0]);
                p0 = __hfma2(bf16x2_to_half2(xb0[1]), wh0[1], p0);
                p0 = __hfma2(bf16x2_to_half2(xb0[2]), wh0[2], p0);
                p0 = __hfma2(bf16x2_to_half2(xb0[3]), wh0[3], p0);
                p0 = __hfma2(bf16x2_to_half2(xb1[0]), wh0[4], p0);
                p0 = __hfma2(bf16x2_to_half2(xb1[1]), wh0[5], p0);
                p0 = __hfma2(bf16x2_to_half2(xb1[2]), wh0[6], p0);
                p0 = __hfma2(bf16x2_to_half2(xb1[3]), wh0[7], p0);

                uint4 xv2 = __ldg(xp + 2), xv3 = __ldg(xp + 3);
                const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
                const __nv_bfloat162* xb3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
                __half2 p1 = __hmul2(bf16x2_to_half2(xb2[0]), wh1[0]);
                p1 = __hfma2(bf16x2_to_half2(xb2[1]), wh1[1], p1);
                p1 = __hfma2(bf16x2_to_half2(xb2[2]), wh1[2], p1);
                p1 = __hfma2(bf16x2_to_half2(xb2[3]), wh1[3], p1);
                p1 = __hfma2(bf16x2_to_half2(xb3[0]), wh1[4], p1);
                p1 = __hfma2(bf16x2_to_half2(xb3[1]), wh1[5], p1);
                p1 = __hfma2(bf16x2_to_half2(xb3[2]), wh1[6], p1);
                p1 = __hfma2(bf16x2_to_half2(xb3[3]), wh1[7], p1);

                float2 f0 = __half22float2(p0);
                float2 f1 = __half22float2(p1);
                acc[m] = fmaf(f0.x + f0.y, s01.x, fmaf(f1.x + f1.y, s01.y, acc[m]));
            }
        }
    }

    const float inv_gs = __ldg(inv_gs_ptr);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            float v = acc[m];
            v += __shfl_down_sync(0xffffffff, v, 16);
            v += __shfl_down_sync(0xffffffff, v, 8);
            v += __shfl_down_sync(0xffffffff, v, 4);
            v += __shfl_down_sync(0xffffffff, v, 2);
            v += __shfl_down_sync(0xffffffff, v, 1);
            if (lane == 0) {
                Y[(size_t)(m_base + m) * N + row] = __float2bfloat16(v * inv_gs);
            }
        }
    }
}

// ============================================================================
// 3. Fast FP8 per-tensor quantizer (1-CTA for small tensors, multi-CTA for large!)
// ============================================================================
__global__ void fp8_pertensor_quant_small_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_fp8,
    float* __restrict__ scale_out,
    int numel
) {
    __shared__ float s_max[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float amax = 0.0f;
    const uint4* xp = reinterpret_cast<const uint4*>(X);
    const int n_vec8 = numel >> 3;
    for (int i = tid; i < n_vec8; i += blockDim.x) {
        uint4 v = xp[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            amax = fmaxf(amax, fabsf(f.x));
            amax = fmaxf(amax, fabsf(f.y));
        }
    }
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, off));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_max[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
        if (lane == 0) {
            float sc = fmaxf(v / 448.0f, 1e-12f);
            s_max[0] = 1.0f / sc;
            scale_out[0] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = s_max[0];
    uint2* out_p = reinterpret_cast<uint2*>(X_fp8);
    for (int i = tid; i < n_vec8; i += blockDim.x) {
        uint4 v = xp[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint8_t q[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            __nv_fp8_e4m3 q0(f.x * inv_sc);
            __nv_fp8_e4m3 q1(f.y * inv_sc);
            q[2 * j]     = q0.__x;
            q[2 * j + 1] = q1.__x;
        }
        out_p[i] = *reinterpret_cast<const uint2*>(q);
    }
}

__global__ void fp8_amax_multi_kernel(
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ scale_out,
    int n_vec8
) {
    __shared__ float s_max[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gtid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float amax = 0.0f;
    const uint4* xp = reinterpret_cast<const uint4*>(X);
    for (int i = gtid; i < n_vec8; i += stride) {
        uint4 v = xp[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            amax = fmaxf(amax, fabsf(f.x));
            amax = fmaxf(amax, fabsf(f.y));
        }
    }
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, off));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_max[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
        if (lane == 0) {
            float sc = fmaxf(v / 448.0f, 1e-12f);
            atomicMaxFloat(scale_out, sc);
        }
    }
}

__global__ void fp8_quant_multi_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_fp8,
    const float* __restrict__ scale_in,
    int n_vec8
) {
    const float inv_sc = 1.0f / scale_in[0];
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const uint4* xp = reinterpret_cast<const uint4*>(X);
    uint2* out_p = reinterpret_cast<uint2*>(X_fp8);
    for (int i = gtid; i < n_vec8; i += stride) {
        uint4 v = xp[i];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint8_t q[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            __nv_fp8_e4m3 q0(f.x * inv_sc);
            __nv_fp8_e4m3 q1(f.y * inv_sc);
            q[2 * j]     = q0.__x;
            q[2 * j + 1] = q1.__x;
        }
        out_p[i] = *reinterpret_cast<const uint2*>(q);
    }
}

// ============================================================================
// 4. Fused SM120 FP8 Hyper-Connections Mix (2 zero-barrier kernels!)
//   Phase 1: T[M, R] = silu(X[M, K] @ W_down[R, K]^T * scale_down / HC)
//            K = HC*HS = 8192, R = 256. 1 block (128 threads = 4 warps) per r in [0..255]!
//   Phase 2: Out[M, HS] = mean_{g=0..HC-1}(sigmoid(T[M, R] @ W_up[g*HS+j, R]^T * scale_up) * X[M, g*HS+j])
//            16 threads (half-warp) per j in [0..HS-1] -> 16*16 = 256 = R -> 1 uint4 load per branch!
// ============================================================================
template <int BM>
__global__ void hc_mix_down_silu_fp8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_down,
    const float* __restrict__ scale_down,
    __nv_bfloat16* __restrict__ T,
    int M, int R, int K, float inv_hc
) {
    // 1 block of 128 threads (4 warps) computes 1 output row r in [0..R-1]
    const int r = blockIdx.x;
    const int m_base = blockIdx.y * BM;
    if (r >= R) return;
    const int m_cnt = min(BM, M - m_base);
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_down + (size_t)r * K);
    const int k_vec16 = K >> 4; // 8192 / 16 = 512 => 4 iters per thread across 128 threads!

    for (int i = tid; i < k_vec16; i += 128) {
        uint4 wv = __ldg(w_row + i);
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv);
        __nv_bfloat162 wb[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wb[j] = fp8x2_to_bf16x2(w16[j]);

        const int k_off = i << 4;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)(m_base + m) * K + k_off);
                uint4 xv0 = __ldg(xp), xv1 = __ldg(xp + 1);
                const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                __nv_bfloat162 p0 = __hmul2(xb0[0], wb[0]);
                p0 = __hfma2(xb0[1], wb[1], p0);
                p0 = __hfma2(xb0[2], wb[2], p0);
                p0 = __hfma2(xb0[3], wb[3], p0);
                __nv_bfloat162 p1 = __hmul2(xb1[0], wb[4]);
                p1 = __hfma2(xb1[1], wb[5], p1);
                p1 = __hfma2(xb1[2], wb[6], p1);
                p1 = __hfma2(xb1[3], wb[7], p1);
                float2 f0 = __bfloat1622float2(p0);
                float2 f1 = __bfloat1622float2(p1);
                acc[m] += (f0.x + f0.y) + (f1.x + f1.y);
            }
        }
    }

    __shared__ float s_red[4][BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            float v = acc[m];
            v += __shfl_down_sync(0xffffffff, v, 16);
            v += __shfl_down_sync(0xffffffff, v, 8);
            v += __shfl_down_sync(0xffffffff, v, 4);
            v += __shfl_down_sync(0xffffffff, v, 2);
            v += __shfl_down_sync(0xffffffff, v, 1);
            if (lane == 0) s_red[warp][m] = v;
        }
    }
    __syncthreads();

    if (tid < m_cnt) {
        float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        float a = sum * scale_down[0] * inv_hc;
        float t = a / (1.0f + expf(-a));
        T[(size_t)(m_base + tid) * R + r] = __float2bfloat16(t);
    }
}

template <int BM, int HC>
__global__ void hc_mix_up_combine_fp8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ T,
    const uint8_t* __restrict__ W_up,
    const float* __restrict__ scale_up,
    __nv_bfloat16* __restrict__ Out,
    int M, int R, int HS
) {
    // 16 threads (half-warp) per j in [0..HS-1]; 8 half-warps per 128-thread block
    const int tid = threadIdx.x;
    const int hw_id = tid >> 4;   // 0..7
    const int hlane = tid & 15;   // 0..15
    const int j = blockIdx.x * 8 + hw_id;
    const int m_base = blockIdx.y * BM;
    if (j >= HS) return;
    const int m_cnt = min(BM, M - m_base);
    const int r_vec16 = R >> 4;   // 256 / 16 = 16 -> exactly 1 iter when R=256!
    const float sc_up = scale_up[0];
    constexpr float INV_HC = 1.0f / float(HC);

    float out_acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) out_acc[m] = 0.0f;

    #pragma unroll
    for (int g = 0; g < HC; ++g) {
        const int w_row_idx = g * HS + j;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_up + (size_t)w_row_idx * R);
        float dot[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) dot[m] = 0.0f;

        for (int i = hlane; i < r_vec16; i += 16) {
            uint4 wv = __ldg(w_row + i);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv);
            __nv_bfloat162 wb[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) wb[q] = fp8x2_to_bf16x2(w16[q]);

            const int r_off = i << 4;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const uint4* tp = reinterpret_cast<const uint4*>(T + (size_t)(m_base + m) * R + r_off);
                    uint4 tv0 = __ldg(tp), tv1 = __ldg(tp + 1);
                    const __nv_bfloat162* tb0 = reinterpret_cast<const __nv_bfloat162*>(&tv0);
                    const __nv_bfloat162* tb1 = reinterpret_cast<const __nv_bfloat162*>(&tv1);
                    __nv_bfloat162 p0 = __hmul2(tb0[0], wb[0]);
                    p0 = __hfma2(tb0[1], wb[1], p0);
                    p0 = __hfma2(tb0[2], wb[2], p0);
                    p0 = __hfma2(tb0[3], wb[3], p0);
                    __nv_bfloat162 p1 = __hmul2(tb1[0], wb[4]);
                    p1 = __hfma2(tb1[1], wb[5], p1);
                    p1 = __hfma2(tb1[2], wb[6], p1);
                    p1 = __hfma2(tb1[3], wb[7], p1);
                    float2 f0 = __bfloat1622float2(p0);
                    float2 f1 = __bfloat1622float2(p1);
                    dot[m] += (f0.x + f0.y) + (f1.x + f1.y);
                }
            }
        }
        // Half-warp (16-lane) reduction
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
                float v = dot[m];
                v += __shfl_down_sync(0xffffffff, v, 8, 16);
                v += __shfl_down_sync(0xffffffff, v, 4, 16);
                v += __shfl_down_sync(0xffffffff, v, 2, 16);
                v += __shfl_down_sync(0xffffffff, v, 1, 16);
                if (hlane == 0) {
                    float gate = 1.0f / (1.0f + expf(-(v * sc_up)));
                    float xv = __bfloat162float(X[(size_t)(m_base + m) * (HC * HS) + w_row_idx]);
                    out_acc[m] = fmaf(gate, xv, out_acc[m]);
                }
            }
        }
    }

    if (hlane == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
                Out[(size_t)(m_base + m) * HS + j] = __float2bfloat16(out_acc[m] * INV_HC);
            }
        }
    }
}

} // namespace

torch::Tensor fp8_w8a16_gemv(torch::Tensor X, torch::Tensor W, torch::Tensor scale) {
    const int M = X.size(0), K = X.size(1), N = W.size(0);
    auto Y = torch::empty({M, N}, X.options());
    constexpr int WARPS = 4;
    auto stream = c10::cuda::getCurrentCUDAStream().stream();

    auto launch = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid((N + WARPS - 1) / WARPS, (M + BM - 1) / BM);
        dim3 block(WARPS * 32);
        fp8_w8a16_gemv_kernel<BM, WARPS><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
            reinterpret_cast<const uint8_t*>(W.data_ptr()),
            scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(Y.data_ptr()),
            M, N, K
        );
    };
    if (M == 1) launch(std::integral_constant<int, 1>{});
    else if (M <= 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
    return Y;
}

torch::Tensor fp4_w4a16_gemv(torch::Tensor X, torch::Tensor W_fp4, torch::Tensor W_sf, torch::Tensor inv_gs) {
    const int M = X.size(0), K = X.size(1), N = W_fp4.size(0);
    auto Y = torch::empty({M, N}, X.options());
    constexpr int WARPS = 4;
    auto stream = c10::cuda::getCurrentCUDAStream().stream();

    auto launch = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid((N + WARPS - 1) / WARPS, (M + BM - 1) / BM);
        dim3 block(WARPS * 32);
        fp4_w4a16_gemv_kernel<BM, WARPS><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
            reinterpret_cast<const uint8_t*>(W_fp4.data_ptr()),
            reinterpret_cast<const uint8_t*>(W_sf.data_ptr()),
            inv_gs.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(Y.data_ptr()),
            M, N, K
        );
    };
    if (M == 1) launch(std::integral_constant<int, 1>{});
    else if (M <= 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
    return Y;
}

std::pair<torch::Tensor, torch::Tensor> fp8_pertensor_quant(torch::Tensor X) {
    auto X_fp8 = torch::empty(X.sizes(), X.options().dtype(torch::kFloat8_e4m3fn));
    auto scale = torch::empty({}, X.options().dtype(torch::kFloat32));
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const int numel = (int)X.numel();
    if (numel <= 65536) {
        fp8_pertensor_quant_small_kernel<<<1, 1024, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
            reinterpret_cast<uint8_t*>(X_fp8.data_ptr()),
            scale.data_ptr<float>(),
            numel
        );
    } else {
        cudaMemsetAsync(scale.data_ptr<float>(), 0, sizeof(float), stream);
        const int n_vec8 = numel >> 3;
        const int blocks = min(188, (n_vec8 + 255) / 256);
        fp8_amax_multi_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
            scale.data_ptr<float>(),
            n_vec8
        );
        fp8_quant_multi_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
            reinterpret_cast<uint8_t*>(X_fp8.data_ptr()),
            scale.data_ptr<float>(),
            n_vec8
        );
    }
    return {X_fp8, scale};
}

torch::Tensor hc_mix_fp8(
    torch::Tensor X,
    torch::Tensor W_down,
    torch::Tensor scale_down,
    torch::Tensor W_up,
    torch::Tensor scale_up,
    int hc
) {
    const int M = X.size(0);
    const int K = X.size(1);
    const int R = W_down.size(0);
    const int HS = K / hc;
    auto T = torch::empty({M, R}, X.options());
    auto Out = torch::empty({M, HS}, X.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();

    auto launch = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 g1(R, (M + BM - 1) / BM);
        hc_mix_down_silu_fp8_kernel<BM><<<g1, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
            reinterpret_cast<const uint8_t*>(W_down.data_ptr()),
            scale_down.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(T.data_ptr()),
            M, R, K, 1.0f / float(hc)
        );
        dim3 g2((HS + 7) / 8, (M + BM - 1) / BM);
        hc_mix_up_combine_fp8_kernel<BM, 4><<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(T.data_ptr()),
            reinterpret_cast<const uint8_t*>(W_up.data_ptr()),
            scale_up.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
            M, R, HS
        );
    };
    if (M == 1) launch(std::integral_constant<int, 1>{});
    else if (M <= 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
    return Out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fp8_w8a16_gemv", &fp8_w8a16_gemv, "SM120 W8A16 FP8 GEMV (bf16x2)");
    m.def("fp4_w4a16_gemv", &fp4_w4a16_gemv, "SM120 W4A16 NVFP4 GEMV");
    m.def("fp8_pertensor_quant", &fp8_pertensor_quant, "Fast FP8 per-tensor quant");
    m.def("hc_mix_fp8", &hc_mix_fp8, "Fused SM120 FP8 Hyper-Connections mix");
}
