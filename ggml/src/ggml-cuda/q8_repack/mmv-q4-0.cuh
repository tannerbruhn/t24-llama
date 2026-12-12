#pragma once
// gfx906 branch: single-token mat-vec for repacked Q4_0 / Q8_0 weights, dense and MoE (see mmv-q4-0.cu)
#include "../common.cuh"

#define RP_Q4_MAX_MATS 3

bool ggml_cuda_rp_q4_0_mmv_enabled();
bool ggml_cuda_rp_q4_0_multi_enabled();
bool ggml_cuda_rp_q4_0_mmv_supported(const ggml_tensor * mm);
void ggml_cuda_rp_q4_0_mmv(ggml_backend_cuda_context & ctx, const ggml_tensor * mm);
// n (<= RP_Q4_MAX_MATS) supported MUL_MATs that share src1, ne00 and weight type, in one launch
void ggml_cuda_rp_q4_0_mmv_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, int n);
// MUL_MAT_ID, one token, repacked Q4_0/Q8_0 experts
bool ggml_cuda_rp_q4_0_mmv_id_supported(const ggml_tensor * mm);
void ggml_cuda_rp_q4_0_mmv_id(ggml_backend_cuda_context & ctx, const ggml_tensor * mm);
