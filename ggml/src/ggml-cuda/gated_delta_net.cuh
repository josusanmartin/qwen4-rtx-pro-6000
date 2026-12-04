#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
    float * base;        // the whole recurrent state tensor (row 0 of plane 0)
    int64_t n_rows;      // its rows: size*K, +1 for the lazy snapshot headers (see ggml_cuda_gdn_lazy)
};

// lazy rollback snapshots: a recurrent state tensor of `size` cells and K planes plus a header row
struct ggml_cuda_gdn_lazy_cache {
    int64_t size;
    int     K;
    int     H;
    int     H_k;
    int     S_v;
};
// the tensors whose snapshots may be lazy, by data pointer (registered by the lazy kernel launch)
bool ggml_cuda_gdn_lazy_lookup(const void * base, ggml_cuda_gdn_lazy_cache & info);

// state gather of the rows ids of a lazy-capable state tensor src (rebuilds lazy snapshots)
void ggml_cuda_gdn_lazy_get_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * ids, ggml_tensor * dst,
                                 const ggml_cuda_gdn_lazy_cache & info);

// make row `row` of a lazy-capable state tensor real (rebuild it in place) and drop the header of its cell; synchronous
void ggml_cuda_gdn_lazy_materialize(int device, float * base, const ggml_cuda_gdn_lazy_cache & info, int64_t row);

// save the 1-element state id of an elided GET_ROWS before later nodes in the same layer overwrite its freed buffer slot
void ggml_cuda_gdn_save_elided_id(ggml_backend_cuda_context & ctx, const ggml_tensor * gr);

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);
