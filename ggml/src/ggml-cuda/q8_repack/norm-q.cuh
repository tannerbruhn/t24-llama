#pragma once
// gfx906 branch: RMS_NORM + MUL for one row that also fills the rp activation cache (see norm-q.cu)
#include "../common.cuh"

// true when it computed mul = rms_norm(x) * w (and the quantized planes); false: not applicable, caller runs upstream
bool ggml_cuda_rp_try_rms_norm_mul_q(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul);

// true when it computed mul_g = (rms_norm(x) * w) * silu(gate) for multi-row single-token GDN epilogue + rp_xcache
bool ggml_cuda_rp_try_rms_norm_gated_silu_q(ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms, const ggml_tensor * mul_w, const ggml_tensor * silu, ggml_tensor * mul_g);

// true when it computed mul_out = fa_out * sigmoid(strided_gate) + rp_xcache (fusing CONT + SIGMOID + MUL + quantize)
bool ggml_cuda_rp_try_gate_sigmoid_mul_q(ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_view, const ggml_tensor * fa_out, ggml_tensor * mul_out);
