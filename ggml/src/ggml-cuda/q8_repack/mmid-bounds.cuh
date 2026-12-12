#pragma once
// gfx906 branch: the expert-bounds form of the MoE id sort used by q8_repack/mul-mat-id.cu
// (from llama-of-vega's mmid.cu, kept separate so upstream's mmid.cu stays untouched).
#include "../common.cuh"

// Sorts the n_tokens x n_expert_used assignments by expert (stable, token-major). Expert e owns compact
// columns [expert_bounds[e], expert_bounds[e+1]). Out-of-range ids are skipped.
void ggml_cuda_launch_mm_ids_helper(
        ggml_cuda_pool & pool,
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream);
