#include "moe-weighted-reduction.cuh"

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    // columns on x: neighbouring workgroups read neighbouring 1 KB pieces of the same expert rows (tokens on x
    // jumped 64 KB between workgroups and read 1 KB pieces 8 KB apart: measured ~100 GB/s on gfx906)
    const int64_t token = blockIdx.y;
    const int64_t col   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    // all expert loads go out before the first add (a runtime-bound loop issued them one per add, latency-bound);
    // the sum keeps its order, so the result is unchanged
    constexpr int MAXE = 16;
    float e_val[MAXE];
#pragma unroll
    for (int expert = 0; expert < MAXE; ++expert) {
        if (expert < n_expert_used) {
            e_val[expert] = experts[(first_row + expert) * n_embd + col];
        }
    }
    if (n_expert_used > MAXE) {
        // not reached through the fusion matcher (MOE_WEIGHTED_REDUCTION_MAX_EXPERTS); kept for completeness
        const float first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
        float       sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];
        for (int expert = 1; expert < n_expert_used; ++expert) {
            const uint64_t row   = first_row + expert;
            const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (experts[row * n_embd + col] * scale) * weights[row];
        }
        dst[token * n_embd + col] = sum;
        return;
    }
    const float first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float       sum         = (e_val[0] * first_scale) * weights[first_row];
#pragma unroll
    for (int expert = 1; expert < MAXE; ++expert) {
        if (expert < n_expert_used) {
            const uint64_t row   = first_row + expert;
            const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (e_val[expert] * scale) * weights[row];
        }
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks((n_embd + threads - 1) / threads, n_tokens, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
