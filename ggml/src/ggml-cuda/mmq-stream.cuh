#pragma once

#include "common.cuh"

// In-place exact-size tile-repacked streaming MUL_MAT for IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 on Ampere+.
// Weights are repacked in-place (zero extra VRAM) into 16-row x 256-value tiles matching
// mma.m16n8k32 / m16n8k16 lane order. Controlled by GGML_CUDA_NO_STREAM_REPACK=1 (disable),
// GGML_CUDA_NO_STREAM_REPACK_Q8=1 (disable Q8_0), and GGML_CUDA_STREAM_REPACK_ALL=1 (test-backend-ops).

bool ggml_cuda_stream_enabled(int cc);
bool ggml_cuda_stream_is_repacked(const ggml_tensor * src0);
void ggml_cuda_stream_on_buffer_free(ggml_backend_buffer_t buffer);
void ggml_cuda_stream_on_tensor_write(const void * data);
void ggml_cuda_stream_prepare_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

void ggml_cuda_launch_mul_mat_q_stream(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, int ncg, cudaStream_t stream);

void ggml_cuda_launch_mul_mat_id_q_stream(
        const ggml_tensor * src0, ggml_tensor * dst,
        const int4 * src1_q, const int * pairs, int npairs_max, cudaStream_t stream);

// Fused HC up-mix: MUL_MAT(repacked Q6_K [256, 4*n_embd], lo) -> [RESHAPE] -> DSV4_HC_PRE_GATED (+ optional MMQ-few Q8_1 prequant).
bool ggml_cuda_op_mul_mat_q_stream_hc_pre(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up, const ggml_tensor * lo,
        ggml_tensor * hc_pre, bool want_d4, bool want_ds4);

// Fused HC down-inject + scale + silu: MUL_MAT(repacked Q8_0, xn) -> [VIEW(0..n_lo)] -> SCALE -> SILU.
bool ggml_cuda_op_mul_mat_q_stream_hc_down_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_down, const ggml_tensor * xn,
        ggml_tensor * mm_dst, ggml_tensor * silu_dst,
        int n_lo, float lo_scale);

// Fused DFlash2 LM-head + Top-K (k<=16) + unary gather: MUL_MAT(repacked Q6_K, cur) -> TOP_K + GET_ROWS.
bool ggml_cuda_op_mul_mat_q_stream_topk_get_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_out, const ggml_tensor * cur,
        ggml_tensor * topk_dst, ggml_tensor * get_rows_dst);
