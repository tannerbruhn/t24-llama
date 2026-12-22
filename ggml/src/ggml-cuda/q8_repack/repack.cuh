// Public API for the Q8_0 repacked-weight matmul path.
#pragma once

#include "../common.cuh"

#if defined(GGML_USE_MUSA)

inline bool ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_type_t) {
    return false;
}

inline ggml_backend_buffer_type_t ggml_backend_cuda_repack_buffer_type(int) {
    return nullptr;
}

inline bool ggml_cuda_repack_tensor_supported(const ggml_tensor *) {
    return false;
}

inline bool ggml_cuda_repack_mul_mat_should_fire(const ggml_tensor *) {
    return false;
}

inline bool ggml_cuda_repack_is_rowscale(const ggml_tensor *) {
    return false;
}

struct rp_w3p2_info {
    uint32_t lut_lo     = 0;
    uint32_t lut_hi     = 0;
    uint32_t rs_u4      = 0;   // contiguous row stride in uint4 (16 B) units: 3 * (ne0/128) [+1 de-alias]
    size_t   d_off      = 0;   // byte offset of fp16 scale plane from tensor->data
    uint8_t  scale_mode = 0;   // 0 = per-row (3.00 bpw), 1 = per-64 (3.25 bpw), 2 = per-32 (3.50 bpw)
    uint8_t  valid      = 0;
};

inline bool ggml_cuda_repack_is_w3p2(const ggml_tensor *) {
    return false;
}

inline bool ggml_cuda_repack_get_w3p2(const ggml_tensor *, rp_w3p2_info &) {
    return false;
}

inline bool ggml_cuda_w4row_gemm_enabled() {
    return false;
}

inline bool ggml_cuda_w4row_gemm(ggml_backend_cuda_context &, const ggml_tensor *, const uint8_t *,
        const ggml_tensor *, ggml_tensor *) {
    return false;
}

inline bool ggml_cuda_w3p2_gemm(ggml_backend_cuda_context &, const ggml_tensor *, const uint8_t *,
        const ggml_tensor *, ggml_tensor *) {
    return false;
}

inline void ggml_cuda_w4row_purge(int, const void *, size_t) {
}

inline void ggml_cuda_repack_set_tensor_async(
        int, cudaStream_t, ggml_tensor *, const void *, size_t, size_t) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

inline void ggml_cuda_repack_async_release(int) {
}

inline bool ggml_cuda_repack_try_release_scratch(int) {
    return false;
}

inline bool ggml_cuda_repack_mmv_fusion_supported(const ggml_tensor *) {
    return false;
}

inline bool ggml_cuda_repack_mmv_id_fusion_supported(const ggml_tensor *) {
    return false;
}

inline void ggml_cuda_mul_mat_repacked(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

inline void ggml_cuda_mul_mat_id_repacked(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

inline bool ggml_cuda_repack_mmv_fusion_width_ok(int64_t, bool, ggml_type) {
    return false;
}

inline void ggml_cuda_mul_mat_vec_repacked_fused(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const ggml_cuda_mm_fusion_args_host *) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

inline void ggml_cuda_mul_mat_id_vec_repacked_fused(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const ggml_cuda_mm_fusion_args_host *) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

inline void ggml_cuda_mul_mat_repacked_glu(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        ggml_tensor *, int) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

inline void ggml_cuda_mul_mat_id_repacked_glu(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        const ggml_tensor *, ggml_tensor *, int) {
    GGML_ABORT("repacked weights are unavailable on MUSA");
}

#else

bool ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_type_t buft);

ggml_backend_buffer_type_t ggml_backend_cuda_repack_buffer_type(int device);

bool ggml_cuda_repack_tensor_supported(const ggml_tensor * t);

bool ggml_cuda_repack_mul_mat_should_fire(const ggml_tensor * src0);

// True for a repacked Q4_0 tensor whose blocks share one scale per row (a W4-row file in the Q4_0 container),
// detected from the canonical bytes at upload. Kernels may then read one scale slot per row: same values, so
// results are bit-identical, with ~1/9 fewer weight bytes from memory. GGML_CUDA_RP_ROWSCALE=0 turns it off.
bool ggml_cuda_repack_is_rowscale(const ggml_tensor * t);

// Planar 3-bit format (W3P2): automatically detected on repacked IQ4_NL / Q4_0 tensors whose nibbles use <= 8
// distinct values, repacked in-place inside tensor->data into q2 (2b) + q1 (1b) + compact fp16 scale plane.
// GGML_CUDA_RP_W3P2=0 disables W3P2 detection (falls back to standard IQ4_NL / Q4_0).
struct rp_w3p2_info {
    uint32_t lut_lo     = 0;
    uint32_t lut_hi     = 0;
    uint32_t rs_u4      = 0;   // contiguous row stride in uint4 (16 B) units: 3 * (ne0/128) [+1 de-alias]
    size_t   d_off      = 0;   // byte offset of fp16 scale plane from tensor->data
    uint8_t  scale_mode = 0;   // 0 = per-row (3.00 bpw), 1 = per-64 (3.25 bpw), 2 = per-32 (3.50 bpw)
    uint8_t  valid      = 0;
};

bool ggml_cuda_repack_is_w3p2(const ggml_tensor * t);
bool ggml_cuda_repack_get_w3p2(const ggml_tensor * t, rp_w3p2_info & out);

// W4-row / W3P2 integer GEMM (prefill): true when it ran the product.
bool ggml_cuda_w4row_gemm_enabled();
bool ggml_cuda_w4row_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const uint8_t * w,
    const ggml_tensor * src1, ggml_tensor * dst);
bool ggml_cuda_w3p2_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const uint8_t * w,
    const ggml_tensor * src1, ggml_tensor * dst);
// Frees the W4-row GEMM's weight copies that belong to a freed buffer.
void ggml_cuda_w4row_purge(int device, const void * base, size_t size);

// Async-upload path: canonical chunks stage into per-device scratch and the
// device-side repack kernel runs when the tensor completes. The scratch is
// released on the first graph compute after a load.
void ggml_cuda_repack_set_tensor_async(int device, cudaStream_t stream,
    ggml_tensor * tensor, const void * data, size_t offset, size_t size);
void ggml_cuda_repack_async_release(int device);
// Frees the device scratch early when no tensor upload is in progress, and returns whether any VRAM was released.
bool ggml_cuda_repack_try_release_scratch(int device);

// Dense fused MMV admits Q8_0 and MXFP4 only.
bool ggml_cuda_repack_mmv_fusion_supported(const ggml_tensor * src0);

// The MoE (mul_mat_id) fused MMV admits Q8_0, MXFP4, Q4_K, Q5_K, Q6_K and IQ4_NL expert weights.
bool ggml_cuda_repack_mmv_id_fusion_supported(const ggml_tensor * src0);

void ggml_cuda_mul_mat_repacked(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

void ggml_cuda_mul_mat_id_repacked(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
    ggml_tensor * dst);

// True when a batch of n_tokens is narrow enough that the repacked path runs
// the multi-column mat-vec, which is the only shape the fused FFN entry points
// below can serve. Wider batches fall through to the tiled GEMM.
bool ggml_cuda_repack_mmv_fusion_width_ok(int64_t n_tokens, bool has_ids, ggml_type wt);

void ggml_cuda_mul_mat_vec_repacked_fused(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_mul_mat_id_vec_repacked_fused(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
    ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_mul_mat_repacked_glu(ggml_backend_cuda_context & ctx,
    const ggml_tensor * w_up, const ggml_tensor * w_gate, const ggml_tensor * src1,
    ggml_tensor * dst, int act);

void ggml_cuda_mul_mat_id_repacked_glu(ggml_backend_cuda_context & ctx,
    const ggml_tensor * w_up, const ggml_tensor * w_gate, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst, int act);

#endif
