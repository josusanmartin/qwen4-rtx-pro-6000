#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool direct_qsa_mask = false);

bool ggml_cuda_fattn_gqaq_can_use_direct_mask(int device, const ggml_tensor * dst, const ggml_tensor * sel, int & out_T, int & out_max_union);

void ggml_cuda_qsa_build_compact_mask(ggml_backend_cuda_context & ctx, const ggml_tensor * sel, int T, int max_union);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);
