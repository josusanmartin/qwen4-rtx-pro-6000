#pragma once

#include "common.cuh"
#include <cstdint>

static constexpr int GGML_CUDA_TREE_MAX_N     = 16;
static constexpr int GGML_CUDA_TREE_MAX_DEPTH = 16;
static constexpr int GGML_CUDA_TREE_MAX_SLOTS = 3;

struct ggml_cuda_spec_tree_meta {
    int32_t active;
    int32_t n_nodes;
    int32_t parent[GGML_CUDA_TREE_MAX_N];
    int32_t load_slot[GGML_CUDA_TREE_MAX_N];
    int32_t save_slot[GGML_CUDA_TREE_MAX_N];
    int32_t prev_acc_len;
    int32_t prev_acc_nodes[GGML_CUDA_TREE_MAX_DEPTH];
};

const ggml_cuda_spec_tree_meta * ggml_cuda_tree_get_meta_dev(int device);
bool                             ggml_cuda_tree_is_active(int device);

void ggml_cuda_tree_set(
        int device, int n_nodes,
        const int32_t * parents, const int32_t * load_slot, const int32_t * save_slot);

void ggml_cuda_tree_commit_recr(
        int device, int n_layers, ggml_tensor * const * r_l,
        int64_t cell_id, int64_t mem_size, int n_acc, const int32_t * acc_nodes);

void ggml_cuda_tree_commit_ple(
        int device, ggml_tensor * p, int hist,
        int64_t cell_id, int64_t mem_size, int n_acc, const int32_t * acc_nodes);

void ggml_cuda_tree_compact_kv(
        int device, int n_layers, ggml_tensor * const * k_l, ggml_tensor * const * v_l,
        int64_t start_cell, int n_acc, const int32_t * acc_nodes);

void ggml_cuda_tree_clear_prev(int device);
