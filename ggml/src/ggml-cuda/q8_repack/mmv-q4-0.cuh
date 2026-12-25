#pragma once
// gfx906 branch: single-token mat-vec for repacked Q4_0 / Q8_0 weights, dense and MoE (see mmv-q4-0.cu)
#include "../common.cuh"

#define RP_Q4_MAX_MATS 3

bool ggml_cuda_rp_q4_0_mmv_enabled();
bool ggml_cuda_rp_q4_0_multi_enabled();
// most activation columns the dense mat-vec takes (GGML_CUDA_RP_MMV_COLS, 1..8, default 8)
int ggml_cuda_rp_mmv_max_cols();
bool ggml_cuda_rp_q4_0_mmv_supported(const ggml_tensor * mm);
void ggml_cuda_rp_q4_0_mmv(ggml_backend_cuda_context & ctx, const ggml_tensor * mm);
// n (<= RP_Q4_MAX_MATS) supported MUL_MATs that share src1, ne00 and weight type, in one launch
void ggml_cuda_rp_q4_0_mmv_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, int n);
// one supported mat-vec (1..8 cols) followed by ADD(mm, residual): writes mm + residual to out in one launch
bool ggml_cuda_rp_add_enabled();
void ggml_cuda_rp_q4_0_mmv_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * residual,
        ggml_tensor * out);
// one supported mat-vec (1..8 cols) followed by SCALE(mm, s) (bias == 0): writes s * mm to out in one launch
void ggml_cuda_rp_q4_0_mmv_scale(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * scale_out);
// qwen4exp HC mega-fusion: SILU(lo) -> MUL_MAT(w_up, lo) -> DSV4_HC_PRE<gated>(xn, gate, s) + rp_xcache(mixed), 1..8 tokens
bool ggml_cuda_rp_hc_up_pre_q_supported(const ggml_tensor * silu, const ggml_tensor * mm, const ggml_tensor * hc_pre);
void ggml_cuda_rp_hc_up_pre_q(ggml_backend_cuda_context & ctx, const ggml_tensor * silu, const ggml_tensor * mm,
        ggml_tensor * hc_pre);
// qwen4exp/qwen3next shared-expert epilogue: ADD(moe_out, MUL(shexp, SIGMOID(MUL_MAT(w_gate, cur)))) in 1 launch
void ggml_cuda_rp_shexp_gate_mul_add(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * cur,
        const ggml_tensor * shexp, const ggml_tensor * moe_out, ggml_tensor * dst);
// small f16 weight (<= 1024 rows, e.g. Qwen4 indexer q/k) times 1..8 f32 columns
bool ggml_cuda_rp_f16_mmv_small_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_rp_f16_mmv_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);
// MUL_MAT_ID, one or more tokens (1..8), repacked Q4_0/Q8_0/IQ4_NL/Q4_1 experts
bool ggml_cuda_rp_q4_0_mmv_id_supported(const ggml_tensor * mm);
bool ggml_cuda_rp_q4_0_mmv_id_mt_supported(const ggml_tensor * mm);
void ggml_cuda_rp_q4_0_mmv_id(ggml_backend_cuda_context & ctx, const ggml_tensor * mm);
// glu = act(gate) * up in one launch (act 1 = SwiGLU, 2 = GeGLU tanh), 1..8 cols
bool ggml_cuda_rp_glu_enabled();
bool ggml_cuda_rp_glu_nc_enabled();
void ggml_cuda_rp_mmv_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * glu, int act);
// MoE, 1..8 tokens: gate/up expert mat-vecs (same ids, same src1, repacked Q4_0/Q8_0/IQ4_NL) and their GLU in one launch
bool ggml_cuda_rp_glu_id_enabled();
void ggml_cuda_rp_mmv_glu_id(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * glu, int act);
// MoE, one token: down expert mat-vecs (repacked Q4_0, one activation column per used expert) + the router-weighted
// sum over experts (+ optional residual), bit-identical to the unfused nodes; dst is [ne01]
bool ggml_cuda_rp_down_red_enabled();
void ggml_cuda_rp_mmv_down_red(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * weights,
        const ggml_tensor * residual, ggml_tensor * dst);
// SwiGLU (split, one row, f32) that also writes the activation planes for the next repacked mat-vec; false = not done
bool ggml_cuda_rp_swiglu_q_enabled();
bool ggml_cuda_rp_swiglu_q(ggml_backend_cuda_context & ctx, ggml_tensor * glu);
// Fused SwiGLU + block-FWHT (R4 online Hadamard, block size 256/512/1024/2048/4096) + rp_xcache quantize in one launch
bool ggml_cuda_rp_swiglu_fwht_q(ggml_backend_cuda_context & ctx, const ggml_tensor * glu,
        ggml_tensor * fwht_dst, const ggml_tensor * cache_key);
// small f32 weight (<= 1024 rows) times one f32 column, one workgroup per row
bool ggml_cuda_rp_f32_mmv_small_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_rp_f32_mmv_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);
void ggml_cuda_rp_f32_mmv_small_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, int n);
// claim the activation cache for t (ncols columns of ne00; planes written by the caller); nullptr if unavailable
char * ggml_cuda_rp_xcache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * t, int64_t ne00, int64_t ncols = 1,
        const void * avoid_buf = nullptr);
// W3P2 3-bit planar narrow-batch mat-vec (handles 1..16 tokens for mul-mat.cu)
void ggml_cuda_rp_w3p2_mmv_slice(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * src1, ggml_tensor * dst);
