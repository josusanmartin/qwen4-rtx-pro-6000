#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
        bool want_d4 = false, bool want_ds4 = false, int64_t prequant_ne0 = 0);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// residual ADD -> RMS_NORM -> MUL in one kernel, the ADD result is written too; false if the shapes are not supported
// want_d4/want_ds4: also write the few-row MMQ q8_1 src1 of the output in that layout (see mmq_few_prequant)
bool ggml_cuda_op_add_rms_norm_mul_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul,
        bool want_d4 = false, bool want_ds4 = false);

// RMS_NORM -> MUL (weight) -> MUL with SILU(z) or SIGMOID(z) in one kernel (gated delta net output norm); false if not supported
bool ggml_cuda_op_rms_norm_mul_silu_gate_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul_w,
        ggml_tensor * silu, ggml_tensor * mul_gate, bool want_d4 = false, bool want_ds4 = false, bool use_sigmoid = false);
