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
