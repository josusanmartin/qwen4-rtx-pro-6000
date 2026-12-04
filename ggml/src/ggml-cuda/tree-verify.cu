#include "tree-verify.cuh"

#include <cstring>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

struct tree_device_state {
    ggml_cuda_spec_tree_meta host_meta = {};
    ggml_cuda_spec_tree_meta * dev_meta = nullptr;
    bool async_pending = false;
};

static std::mutex        g_tree_mtx;
static tree_device_state g_tree_state[GGML_CUDA_MAX_DEVICES];

static tree_device_state & ensure_device_state(int device) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    auto & st = g_tree_state[device];
    if (st.dev_meta == nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc(&st.dev_meta, sizeof(ggml_cuda_spec_tree_meta)));
        CUDA_CHECK(cudaMemset(st.dev_meta, 0, sizeof(ggml_cuda_spec_tree_meta)));
    }
    return st;
}

static void upload_meta_sync(int device, tree_device_state & st) {
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaMemcpyAsync(st.dev_meta, &st.host_meta, sizeof(ggml_cuda_spec_tree_meta), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    st.async_pending = false;
}

struct conv_layer_ptrs {
    float * ptr[64];
    int64_t row_stride; // floats per row (3 * nr)
    int64_t plane_stride; // floats per plane (mem_size * row_stride)
    int     nr;
    int     n_layers;
    int     n_acc;
    int32_t acc[GGML_CUDA_TREE_MAX_DEPTH];
};

// Materializes plane 0 of each recurrent conv state layer from the saved tree inputs in planes 1..6.
// Plane 0 holds starting state xv[0..2]; planes 1..6 hold tree node inputs xv[3 + t] at slot (1 + t/3), offset (t % 3).
static __global__ void k_commit_conv_tree(const conv_layer_ptrs p, const int64_t cell_id) {
    const int il = blockIdx.y;
    const int c  = blockIdx.x * blockDim.x + threadIdx.x;
    if (il >= p.n_layers || c >= p.nr) {
        return;
    }
    float * base = p.ptr[il] + cell_id * p.row_stride + (int64_t) c * 3;
    const float x0_1 = base[1];
    const float x0_2 = base[2];

    auto read_node = [&](const int node_idx) -> float {
        const int slot = 1 + node_idx / 3;
        const int k    = node_idx % 3;
        return base[slot * p.plane_stride + k];
    };

    float out0, out1, out2;
    if (p.n_acc >= 3) {
        out0 = read_node(p.acc[p.n_acc - 3]);
        out1 = read_node(p.acc[p.n_acc - 2]);
        out2 = read_node(p.acc[p.n_acc - 1]);
    } else if (p.n_acc == 2) {
        out0 = x0_2;
        out1 = read_node(p.acc[0]);
        out2 = read_node(p.acc[1]);
    } else {
        out0 = x0_1;
        out1 = x0_2;
        out2 = read_node(p.acc[0]);
    }
    base[0] = out0;
    base[1] = out1;
    base[2] = out2;
    base[p.plane_stride + 0] = out0;
    base[p.plane_stride + 1] = out1;
    base[p.plane_stride + 2] = out2;
}

struct ple_commit_params {
    float * ptr;
    int64_t row_stride;   // floats per row (hist * nr)
    int64_t plane_stride; // floats per plane (mem_size * row_stride)
    int     nr;
    int     hist;
    int     n_acc;
    int32_t acc[GGML_CUDA_TREE_MAX_DEPTH];
};

// Materializes plane 0 and plane 1 of a PLE dilated-conv history buffer from starting history
// (plane 0, [0..hist-1]) and saved tree node inputs (planes 2.., slot = 2 + t/hist, off = t%hist).
static __global__ void k_commit_ple_tree(const ple_commit_params p, const int64_t cell_id) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.nr) {
        return;
    }
    const int hist = p.hist;
    float * base = p.ptr + cell_id * p.row_stride + (int64_t) c * hist;

    // Stage starting history and accepted tree inputs in registers before writing planes 0 & 1
    float orig_h[16];
    for (int j = 0; j < hist; ++j) {
        orig_h[j] = base[j];
    }
    float acc_v[GGML_CUDA_TREE_MAX_DEPTH];
    for (int i = 0; i < p.n_acc; ++i) {
        const int u    = p.acc[i];
        const int slot = 2 + u / hist;
        const int k    = u % hist;
        acc_v[i] = base[slot * p.plane_stride + k];
    }
    for (int j = 0; j < hist; ++j) {
        const int from_end = hist - 1 - j;
        const float v = (from_end < p.n_acc) ? acc_v[p.n_acc - 1 - from_end] : orig_h[j + p.n_acc];
        base[j]                  = v;
        base[p.plane_stride + j] = v;
    }
}

struct kv_compact_ptrs {
    uint8_t * ptr[64]; // k_l and v_l interleaved (up to 32 attn layers = 64 tensors)
    int64_t   nb1[64]; // bytes per KV cell
    int       n_tensors;
    int       n_copies;
    int32_t   dst_off[GGML_CUDA_TREE_MAX_DEPTH];
    int32_t   src_off[GGML_CUDA_TREE_MAX_DEPTH];
};

// Compacts accepted KV cache cells in forward order (dst_off[i] < src_off[i], strictly increasing dst_off).
// One block per tensor so the sequential loop over copies is race-free across all threads in the block.
static __global__ void k_compact_kv_tree(const kv_compact_ptrs p, const int64_t start_cell) {
    const int ti = blockIdx.x;
    if (ti >= p.n_tensors) {
        return;
    }
    uint8_t * base = p.ptr[ti];
    const int64_t nb1 = p.nb1[ti];
    for (int ci = 0; ci < p.n_copies; ++ci) {
        const uint8_t * src = base + (start_cell + p.src_off[ci]) * nb1;
        uint8_t       * dst = base + (start_cell + p.dst_off[ci]) * nb1;
        for (int64_t off = (int64_t) threadIdx.x * 4; off + 4 <= nb1; off += (int64_t) blockDim.x * 4) {
            *(uint32_t *) (dst + off) = *(const uint32_t *) (src + off);
        }
        // tail bytes if nb1 is not a multiple of 4
        for (int64_t off = (nb1 & ~int64_t(3)) + threadIdx.x; off < nb1; off += blockDim.x) {
            dst[off] = src[off];
        }
        __syncthreads();
    }
}

} // namespace

const ggml_cuda_spec_tree_meta * ggml_cuda_tree_get_meta_dev(int device) {
    std::lock_guard<std::mutex> lock(g_tree_mtx);
    return ensure_device_state(device).dev_meta;
}

bool ggml_cuda_tree_is_active(int device) {
    std::lock_guard<std::mutex> lock(g_tree_mtx);
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    return g_tree_state[device].host_meta.active != 0;
}

void ggml_cuda_tree_set(
        int device, int n_nodes,
        const int32_t * parents, const int32_t * load_slot, const int32_t * save_slot) {
    std::lock_guard<std::mutex> lock(g_tree_mtx);
    auto & st = ensure_device_state(device);
    if (n_nodes <= 0) {
        if (st.host_meta.active == 0) {
            if (st.async_pending) {
                ggml_cuda_set_device(device);
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
                st.async_pending = false;
            }
            return;
        }
        st.host_meta.active  = 0;
        st.host_meta.n_nodes = 0;
        upload_meta_sync(device, st);
        return;
    }
    if (st.async_pending) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        st.async_pending = false;
    }
    GGML_ASSERT(n_nodes <= GGML_CUDA_TREE_MAX_N);
    st.host_meta.active  = 1;
    st.host_meta.n_nodes = n_nodes;
    for (int i = 0; i < n_nodes; ++i) {
        st.host_meta.parent[i]    = parents[i];
        st.host_meta.load_slot[i] = load_slot[i];
        st.host_meta.save_slot[i] = save_slot[i];
    }
    upload_meta_sync(device, st);
}

void ggml_cuda_tree_commit_recr(
        int device, int n_layers, ggml_tensor * const * r_l,
        int64_t cell_id, int64_t mem_size, int n_acc, const int32_t * acc_nodes) {
    GGML_ASSERT(n_acc >= 1 && n_acc <= GGML_CUDA_TREE_MAX_DEPTH);
    std::lock_guard<std::mutex> lock(g_tree_mtx);
    auto & st = ensure_device_state(device);
    st.host_meta.active       = 0;
    st.host_meta.n_nodes      = 0;
    st.host_meta.prev_acc_len = n_acc;
    for (int i = 0; i < n_acc; ++i) {
        st.host_meta.prev_acc_nodes[i] = acc_nodes[i];
    }

    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaMemcpyAsync(st.dev_meta, &st.host_meta, sizeof(ggml_cuda_spec_tree_meta), cudaMemcpyHostToDevice, cudaStreamPerThread));

    conv_layer_ptrs cp = {};
    cp.n_acc = n_acc;
    for (int i = 0; i < n_acc; ++i) {
        cp.acc[i] = acc_nodes[i];
    }
    for (int il = 0; il < n_layers; ++il) {
        if (!r_l[il] || !r_l[il]->data) {
            continue;
        }
        if (cp.n_layers == 0) {
            cp.row_stride   = r_l[il]->nb[1] / sizeof(float);
            cp.plane_stride = mem_size * cp.row_stride;
            cp.nr           = (int) (r_l[il]->ne[0] / 3);
        }
        GGML_ASSERT(cp.n_layers < 64);
        cp.ptr[cp.n_layers++] = (float *) r_l[il]->data;
    }
    if (cp.n_layers > 0 && cp.nr > 0) {
        const int threads = 256;
        const dim3 grid((cp.nr + threads - 1) / threads, cp.n_layers, 1);
        k_commit_conv_tree<<<grid, threads, 0, cudaStreamPerThread>>>(cp, cell_id);
        CUDA_CHECK(cudaGetLastError());
    }
    // Leave async on cudaStreamPerThread so it overlaps with ctx_dft process_rows + draft!
    // Next ggml_cuda_tree_set / clear_prev synchronizes before ctx_tgt touches KV or recurrent state.
    st.async_pending = true;
}

void ggml_cuda_tree_commit_ple(
        int device, ggml_tensor * p, int hist,
        int64_t cell_id, int64_t mem_size, int n_acc, const int32_t * acc_nodes) {
    GGML_ASSERT(p && p->data && hist > 0 && hist <= 16);
    GGML_ASSERT(n_acc >= 1 && n_acc <= GGML_CUDA_TREE_MAX_DEPTH);
    ple_commit_params pp = {};
    pp.ptr          = (float *) p->data;
    pp.row_stride   = p->nb[1] / sizeof(float);
    pp.plane_stride = mem_size * pp.row_stride;
    pp.hist         = hist;
    pp.nr           = (int) (p->ne[0] / hist);
    pp.n_acc        = n_acc;
    for (int i = 0; i < n_acc; ++i) {
        pp.acc[i] = acc_nodes[i];
    }
    ggml_cuda_set_device(device);
    const int threads = 256;
    const int blocks  = (pp.nr + threads - 1) / threads;
    k_commit_ple_tree<<<blocks, threads, 0, cudaStreamPerThread>>>(pp, cell_id);
    CUDA_CHECK(cudaGetLastError());
    std::lock_guard<std::mutex> lock(g_tree_mtx);
    ensure_device_state(device).async_pending = true;
}

void ggml_cuda_tree_compact_kv(
        int device, int n_layers, ggml_tensor * const * k_l, ggml_tensor * const * v_l,
        int64_t start_cell, int n_acc, const int32_t * acc_nodes) {
    kv_compact_ptrs kp = {};
    for (int j = 1; j < n_acc; ++j) {
        if (acc_nodes[j] != j) {
            GGML_ASSERT(acc_nodes[j] > j);
            kp.dst_off[kp.n_copies] = j;
            kp.src_off[kp.n_copies] = acc_nodes[j];
            kp.n_copies++;
        }
    }
    if (kp.n_copies == 0) {
        return;
    }
    for (int il = 0; il < n_layers; ++il) {
        if (k_l[il] && k_l[il]->data) {
            GGML_ASSERT(kp.n_tensors < 64);
            kp.ptr[kp.n_tensors] = (uint8_t *) k_l[il]->data;
            kp.nb1[kp.n_tensors] = k_l[il]->nb[1];
            kp.n_tensors++;
        }
        if (v_l[il] && v_l[il]->data) {
            GGML_ASSERT(kp.n_tensors < 64);
            kp.ptr[kp.n_tensors] = (uint8_t *) v_l[il]->data;
            kp.nb1[kp.n_tensors] = v_l[il]->nb[1];
            kp.n_tensors++;
        }
    }
    if (kp.n_tensors == 0) {
        return;
    }
    ggml_cuda_set_device(device);
    k_compact_kv_tree<<<kp.n_tensors, 256, 0, cudaStreamPerThread>>>(kp, start_cell);
    CUDA_CHECK(cudaGetLastError());
    std::lock_guard<std::mutex> lock(g_tree_mtx);
    ensure_device_state(device).async_pending = true;
}

void ggml_cuda_tree_clear_prev(int device) {
    std::lock_guard<std::mutex> lock(g_tree_mtx);
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    auto & st = g_tree_state[device];
    if (st.dev_meta == nullptr) {
        return;
    }
    if (st.host_meta.active == 0 && st.host_meta.prev_acc_len == 0) {
        if (st.async_pending) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            st.async_pending = false;
        }
        return;
    }
    st.host_meta.active       = 0;
    st.host_meta.n_nodes      = 0;
    st.host_meta.prev_acc_len = 0;
    upload_meta_sync(device, st);
}

#else

const ggml_cuda_spec_tree_meta * ggml_cuda_tree_get_meta_dev(int) { return nullptr; }
bool ggml_cuda_tree_is_active(int) { return false; }
void ggml_cuda_tree_set(int, int, const int32_t *, const int32_t *, const int32_t *) {}
void ggml_cuda_tree_commit_recr(int, int, ggml_tensor * const *, int64_t, int64_t, int, const int32_t *) {}
void ggml_cuda_tree_commit_ple(int, ggml_tensor *, int, int64_t, int64_t, int, const int32_t *) {}
void ggml_cuda_tree_compact_kv(int, int, ggml_tensor * const *, ggml_tensor * const *, int64_t, int, const int32_t *) {}
void ggml_cuda_tree_clear_prev(int) {}

#endif
