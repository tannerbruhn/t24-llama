#pragma once
// gfx906 branch: RMS_NORM + MUL for one row that also fills the rp activation cache (see norm-q.cu)
#include "../common.cuh"

// true when it computed mul = rms_norm(x) * w (and the quantized planes); false: not applicable, caller runs upstream
bool ggml_cuda_rp_try_rms_norm_mul_q(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul);

// true when it computed mul_g = (rms_norm(x) * w) * act(gate) (act = silu or sigmoid) for GDN epilogue + rp_xcache
bool ggml_cuda_rp_try_rms_norm_gated_q(ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms, const ggml_tensor * mul_w, const ggml_tensor * gate_act, ggml_tensor * mul_g,
        bool use_sigmoid);

// true when it computed mul_out = fa_out * sigmoid(strided_gate) + rp_xcache (fusing CONT + SIGMOID + MUL + quantize)
bool ggml_cuda_rp_try_gate_sigmoid_mul_q(ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_view, const ggml_tensor * fa_out, ggml_tensor * mul_out);

// true when it fused [SIGMOID -> SCALE ->] DSV4_HC_POST + RMS_NORM + MUL(w_norm) + rp_xcache(mul) in 1 launch
bool ggml_cuda_rp_try_hc_post_norm_q(ggml_backend_cuda_context & ctx,
        ggml_tensor * hc_post, const ggml_tensor * gate_scale_out,
        const ggml_tensor * rms, ggml_tensor * mul);
