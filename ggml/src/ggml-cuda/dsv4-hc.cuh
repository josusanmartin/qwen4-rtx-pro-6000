#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        bool want_d4 = false, bool want_ds4 = false);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// Fused [SCALE -> SIGMOID -> SCALE ->] DSV4_HC_POST (comb==nullptr) -> RMS_NORM -> MUL (+ optional MMQ-few Q8_1 prequant)
bool ggml_cuda_op_dsv4_hc_post_rms_norm_mul_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * post_dst, const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out,
        ggml_tensor * rms_norm, ggml_tensor * mul_tensor,
        bool want_d4 = false, bool want_ds4 = false, int64_t prequant_ne0 = 0);
