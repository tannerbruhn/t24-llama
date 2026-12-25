#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "topk-moe.cuh"

#include <climits>
#include <cmath>
#include <initializer_list>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/

#if defined(GGML_USE_HIP) && defined(__gfx906__)
// Wave-wide max / min over 64 lanes with DPP: rows of 16 first, then row_bcast into rows 1,3 and 2,3 (masked rows keep
// their value), lane 63 holds the result. Exact: max and min do not round.
static __device__ __forceinline__ float topk_dpp_wave_max(float x) {
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15, 0xa>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31, 0xc>(x));
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), 63));
}
static __device__ __forceinline__ int topk_dpp_wave_min(int x) {
    x = min(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x));
    x = min(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x));
    x = min(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x));
    x = min(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x));
    x = min(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15, 0xa>(x));
    x = min(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31, 0xc>(x));
    return __builtin_amdgcn_readlane(x, 63);
}
#endif

template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + threadIdx.x;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                selection_wt[max_expert / warp_size] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#if defined(GGML_USE_HIP) && defined(__gfx906__)
            if constexpr (warp_size == 64) {
                // gfx906 branch: the same argmax (largest value, lowest expert on ties) with DPP row ops instead of
                // twelve LDS shuffles per round: a wave max, then the lowest expert among lanes holding that max
                const float gmax = topk_dpp_wave_max(max_val);
                const int   gexp = topk_dpp_wave_min(max_val == gmax ? max_expert : INT_MAX);
                max_val    = gmax;
                max_expert = gexp;
            } else
#endif
            {
#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                wt[max_expert / warp_size] = -INFINITY;
            }
        }

        if ((k & (warp_size - 1)) == threadIdx.x) {
            output_weights[k / warp_size] = max_val;
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = denom != nullptr;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}

#if defined(GGML_USE_HIP)
// Fused MoE F32 router mat-vec + softmax/sigmoid + DPP top-K selection + renormalization in ONE launch (n_rows == 1).
// Eliminates the separate topk_moe_cuda launch (~12 us/layer on gfx906) via a last-block atomic L2 handoff.
template <int n_experts>
static __global__ void __launch_bounds__(256) rp_router_topk_moe_k(
        const float * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ logits,
        float       * __restrict__ weights,
        int32_t     * __restrict__ ids,
        int         * __restrict__ done_cnt,
        const int                  ne00,
        const int                  n_expert_used,
        const float                clamp_val,
        const float                scale_val,
        const topk_moe_config      config) {
#if defined(__gfx906__)
    constexpr int warp_size = 64;
    const int row = blockIdx.x;
    const float4 * w4 = reinterpret_cast<const float4 *>(w + (size_t) row * ne00);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const int k4 = ne00 / 4;
    float acc = 0.0f;
#pragma unroll 8
    for (int i = threadIdx.x; i < k4; i += 256) {
        const float4 a  = w4[i];
        const float4 b4 = x4[i];
        acc += a.x * b4.x + a.y * b4.y + a.z * b4.z + a.w * b4.w;
    }
    acc = warp_reduce_sum<warp_size>(acc);
    __shared__ float part[4];
    __shared__ int   s_last;
    if ((threadIdx.x & 63) == 0) {
        part[threadIdx.x >> 6] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float sum = (part[0] + part[1]) + (part[2] + part[3]);
        __scoped_atomic_store_n(&logits[row], sum, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        const int arr = __scoped_atomic_fetch_add(done_cnt, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1;
        s_last = (arr == n_experts) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last || threadIdx.x >= warp_size) {
        return;
    }

    const int lane = threadIdx.x;
    if (lane == 0) {
        __scoped_atomic_store_n(done_cnt, 0, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);
    float wt[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int expert = i * warp_size + lane;
        wt[i] = (n_experts % warp_size == 0 || expert < n_experts)
            ? __scoped_atomic_load_n(&logits[expert], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)
            : -INFINITY;
    }

    if (config.use_sigmoid) {
        sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
    } else if (config.use_sqrt_softplus) {
        sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
    } else {
        softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    float wt_sum = 0.0f;
    float output_weights[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        output_weights[i] = 0.0f;
    }

    for (int k = 0; k < n_expert_used; ++k) {
        float max_val    = wt[0];
        int   max_expert = lane;
#pragma unroll
        for (int i = 1; i < experts_per_thread; ++i) {
            const int expert = lane + i * warp_size;
            if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                max_val    = wt[i];
                max_expert = expert;
            }
        }
        const float gmax = topk_dpp_wave_max(max_val);
        const int   gexp = topk_dpp_wave_min(max_val == gmax ? max_expert : INT_MAX);
        max_val    = gmax;
        max_expert = gexp;

        if ((max_expert & (warp_size - 1)) == lane) {
            wt[max_expert / warp_size] = -INFINITY;
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
        if ((k & (warp_size - 1)) == lane) {
            output_weights[k / warp_size] = max_val;
        }
    }

    if (config.with_norm) {
        wt_sum = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            output_weights[i] *= inv_sum;
        }
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = i * warp_size + lane;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
#else
    GGML_UNUSED_VARS(w, x, logits, weights, ids, done_cnt, ne00, n_expert_used, clamp_val, scale_val, config);
    NO_DEVICE_CODE;
#endif
}

// Multi-token (NC = 2..8) fused F32 router mat-vec + softmax/sigmoid + DPP top-K + renorm in ONE launch.
// Reads each expert weight row ONCE across all NC tokens (up to 8x less HBM traffic on F32 router weights).
template <int n_experts, int NC>
static __global__ void __launch_bounds__(256) rp_router_topk_moe_nc_k(
        const float * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ logits,
        float       * __restrict__ weights,
        int32_t     * __restrict__ ids,
        int         * __restrict__ done_cnt,
        const int                  ne00,
        const int                  n_expert_used,
        const float                clamp_val,
        const float                scale_val,
        const topk_moe_config      config) {
#if defined(__gfx906__)
    constexpr int warp_size = 64;
    const int row = blockIdx.x;
    const float4 * w4 = reinterpret_cast<const float4 *>(w + (size_t) row * ne00);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const int k4 = ne00 / 4;
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = 0.0f;
    }
    for (int i = threadIdx.x; i < k4; i += 256) {
        const float4 a = w4[i];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float4 b4 = x4[(size_t) j * k4 + i];
            acc[j] += a.x * b4.x + a.y * b4.y + a.z * b4.z + a.w * b4.w;
        }
    }
    __shared__ float part[NC][4];
    __shared__ int   s_last;
    const int wid  = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float s = warp_reduce_sum<warp_size>(acc[j]);
        if (lane == 0) {
            part[j][wid] = s;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float sum = (part[j][0] + part[j][1]) + (part[j][2] + part[j][3]);
            __scoped_atomic_store_n(&logits[(size_t) j * n_experts + row], sum, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
        const int arr = __scoped_atomic_fetch_add(done_cnt, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1;
        s_last = (arr == n_experts) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    if (threadIdx.x == 0) {
        __scoped_atomic_store_n(done_cnt, 0, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }

    // All 4 warps cooperate: warp wid processes tokens wid, wid + 4, ...
    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);
    for (int tok = wid; tok < NC; tok += 4) {
        const float * logits_t  = logits  + (size_t) tok * n_experts;
        float       * weights_t = weights + (size_t) tok * n_expert_used;
        int32_t     * ids_t     = ids     + (size_t) tok * n_experts;

        float wt[experts_per_thread];
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            const int expert = i * warp_size + lane;
            wt[i] = (n_experts % warp_size == 0 || expert < n_experts)
                ? __scoped_atomic_load_n(&logits_t[expert], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)
                : -INFINITY;
        }

        if (config.use_sigmoid) {
            sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else if (config.use_sqrt_softplus) {
            sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else {
            softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        }

#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            if (__isnanf(wt[i])) {
                wt[i] = -FLT_MAX;
            }
        }

        float wt_sum = 0.0f;
        float output_weights[experts_per_thread];
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            output_weights[i] = 0.0f;
        }

        for (int k = 0; k < n_expert_used; ++k) {
            float max_val    = wt[0];
            int   max_expert = lane;
#pragma unroll
            for (int i = 1; i < experts_per_thread; ++i) {
                const int expert = lane + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }
            const float gmax = topk_dpp_wave_max(max_val);
            const int   gexp = topk_dpp_wave_min(max_val == gmax ? max_expert : INT_MAX);
            max_val    = gmax;
            max_expert = gexp;

            if ((max_expert & (warp_size - 1)) == lane) {
                wt[max_expert / warp_size] = -INFINITY;
                ids_t[k] = max_expert;
                if (config.with_norm) {
                    wt_sum += max_val;
                }
            }
            if ((k & (warp_size - 1)) == lane) {
                output_weights[k / warp_size] = max_val;
            }
        }

        if (config.with_norm) {
            wt_sum = warp_reduce_sum<warp_size>(wt_sum);
            wt_sum = max(wt_sum, clamp_val) + config.norm_bias;
            const float inv_sum = 1.0f / wt_sum;
#pragma unroll
            for (int i = 0; i < experts_per_thread; ++i) {
                output_weights[i] *= inv_sum;
            }
        }

#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            const int idx = i * warp_size + lane;
            if (idx < n_expert_used) {
                weights_t[idx] = output_weights[i] * scale_val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, x, logits, weights, ids, done_cnt, ne00, n_expert_used, clamp_val, scale_val, config);
    NO_DEVICE_CODE;
#endif
}

static int * rp_router_topk_done_cnt(ggml_backend_cuda_context & ctx) {
    static int * d_done[GGML_CUDA_MAX_DEVICES] = {};
    const int dev = ctx.device;
    if (d_done[dev] == nullptr) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(ctx.stream(), &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) {
            return nullptr;
        }
        if (cudaMalloc((void **) &d_done[dev], sizeof(int)) != cudaSuccess) {
            (void) cudaGetLastError();
            d_done[dev] = nullptr;
            return nullptr;
        }
        CUDA_CHECK(cudaMemset(d_done[dev], 0, sizeof(int)));
    }
    return d_done[dev];
}
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_rp_router_topk_supported(ggml_backend_cuda_context &     ctx,
                                        const ggml_tensor *             w_router,
                                        const ggml_tensor *             x_in,
                                        const ggml_tensor *             logits,
                                        const ggml_tensor *             bias,
                                        const ggml_cuda_topk_moe_args & args) {
#if defined(GGML_USE_HIP)
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_RP_ROUTER_TOPK"); return e == nullptr || atoi(e) != 0; }();
    if (!enabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_GCN(cc)) {
        return false;
    }
    if (bias != nullptr || args.delayed_softmax || args.n_groups > 0) {
        return false;
    }
    const int64_t n_rows = ggml_nrows(x_in);
    if (w_router->type != GGML_TYPE_F32 || x_in->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w_router) || !ggml_is_contiguous(x_in) || !ggml_is_contiguous(logits) ||
            w_router->ne[2] != 1 || w_router->ne[3] != 1 || n_rows < 1 || n_rows > 8 || logits->ne[1] != n_rows ||
            w_router->ne[0] % 4 != 0 || w_router->ne[0] < 512 || w_router->ne[0] > 16384 ||
            ((uintptr_t) w_router->data % 16) != 0 || ((uintptr_t) x_in->data % 16) != 0) {
        return false;
    }
    const int64_t n_exp = w_router->ne[1];
    if (n_exp != 32 && n_exp != 64 && n_exp != 128 && n_exp != 256) {
        return false;
    }
    return rp_router_topk_done_cnt(ctx) != nullptr;
#else
    GGML_UNUSED_VARS(ctx, w_router, x_in, logits, bias, args);
    return false;
#endif
}

void ggml_cuda_op_router_topk_moe(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             w_router,
                                  const ggml_tensor *             x_in,
                                  ggml_tensor *                   logits,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             denom,
                                  const ggml_tensor *             scale,
                                  const ggml_cuda_topk_moe_args & args) {
#if defined(GGML_USE_HIP)
    const int n_experts     = (int) w_router->ne[1];
    const int ne00          = (int) w_router->ne[0];
    const int n_expert_used = (int) weights->ne[1];
    const float scale_val   = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }
    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = denom != nullptr;
    config.delayed_softmax   = false;
    config.n_groups          = 0;
    config.n_group_used      = 0;
    config.norm_bias         = norm_bias;

    int * done_cnt = rp_router_topk_done_cnt(ctx);
    GGML_ASSERT(done_cnt != nullptr);
    const float * wd = (const float *) w_router->data;
    const float * xd = (const float *) x_in->data;
    float       * ld = (float *) logits->data;
    float       * wt = (float *) weights->data;
    int32_t     * id = (int32_t *) ids->data;
    cudaStream_t  st = ctx.stream();
    const int n_rows = (int) ggml_nrows(x_in);
    if (n_rows == 1) {
        switch (n_experts) {
            case 32:  rp_router_topk_moe_k<32> <<< 32, 256, 0, st>>>(wd, xd, ld, wt, id, done_cnt, ne00, n_expert_used, clamp_val, scale_val, config); break;
            case 64:  rp_router_topk_moe_k<64> <<< 64, 256, 0, st>>>(wd, xd, ld, wt, id, done_cnt, ne00, n_expert_used, clamp_val, scale_val, config); break;
            case 128: rp_router_topk_moe_k<128><<<128, 256, 0, st>>>(wd, xd, ld, wt, id, done_cnt, ne00, n_expert_used, clamp_val, scale_val, config); break;
            case 256: rp_router_topk_moe_k<256><<<256, 256, 0, st>>>(wd, xd, ld, wt, id, done_cnt, ne00, n_expert_used, clamp_val, scale_val, config); break;
            default: GGML_ABORT("rp_router_topk_moe: unsupported n_experts %d", n_experts);
        }
    } else {
#define RP_RT_NC(E, C) rp_router_topk_moe_nc_k<E, C><<<E, 256, 0, st>>>(wd, xd, ld, wt, id, done_cnt, ne00, n_expert_used, clamp_val, scale_val, config)
#define RP_RT_E(E) switch (n_rows) { \
            case 2: RP_RT_NC(E, 2); break; case 3: RP_RT_NC(E, 3); break; case 4: RP_RT_NC(E, 4); break; \
            case 5: RP_RT_NC(E, 5); break; case 6: RP_RT_NC(E, 6); break; case 7: RP_RT_NC(E, 7); break; \
            default: RP_RT_NC(E, 8); break; }
        switch (n_experts) {
            case 32:  RP_RT_E(32);  break;
            case 64:  RP_RT_E(64);  break;
            case 128: RP_RT_E(128); break;
            case 256: RP_RT_E(256); break;
            default: GGML_ABORT("rp_router_topk_moe_nc: unsupported n_experts %d", n_experts);
        }
#undef RP_RT_E
#undef RP_RT_NC
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, w_router, x_in, logits, weights, ids, denom, scale, args);
    GGML_ABORT("rp_router_topk_moe requires HIP");
#endif
}
