#pragma once
// gfx906 branch: RMS_NORM + MUL for one row that also fills the rp activation cache (see norm-q.cu)
#include "../common.cuh"

// true when it computed mul = rms_norm(x) * w (and the quantized planes); false: not applicable, caller runs upstream
bool ggml_cuda_rp_try_rms_norm_mul_q(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul);
