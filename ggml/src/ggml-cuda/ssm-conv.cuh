#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// where the fused conv writes the new conv state(s): window w (the d_conv-1 columns from win_off + w of [state | new])
// goes to slot slot0 - w, element k of channel c at data + k*nb0 + slot*nb1 + c*nb2
struct ggml_cuda_conv_state_store {
    void * data;
    int    n_win;
    int    win_off;
    int    slot0;
    size_t nb0, nb1, nb2;
};

// fused state gather + concat + state store + SSM_CONV + SILU for one sequence, see ggml_cuda_try_fuse_conv_state
void ggml_cuda_op_ssm_conv_state_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * state_gather, const ggml_tensor * xnew,
        const ggml_tensor * conv, ggml_tensor * silu, const ggml_cuda_conv_state_store & store);
