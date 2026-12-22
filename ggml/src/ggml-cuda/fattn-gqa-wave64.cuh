// Single-wave64 decoupled GQA FlashAttention decode kernel for AMD GCN (gfx906).
//
// Design (1 physical wave64 per block = 64 threads, ZERO __syncthreads(), ~1-3 KiB LDS):
// - Q quantized/stored once in LDS (0 Q VGPRs; broadcast ds_read_b128 with zero bank conflicts).
// - Phase 1 (K*Q, batched TPW_K = 16 tokens for D=128 / 8 tokens for D=256):
//   LPD_K = D/32 lanes/token -> 1 lane owns 1 entire 32-element block (100% coalesced 16B/32B loads,
//   zero redundant kd/mask loads, 8x v_dot4_i32_i8 per lane, only 2-3 pure-register DPP ops).
// - Batched online softmax across all TPW_K tokens at once:
//   Wave-uniform SGPR m[g]/l[g], 16x fewer v_exp_f32 calls than per-token online softmax,
//   and wave-uniform vkq rescale at most once per 16 tokens.
// - Phase 2 (V*P, LPD_V = 16 for D=128 / 32 for D=256):
//   4 double-buffered sub-steps of TPW_V tokens reading sP[g][t] via hardware LDS broadcast,
//   overlapping next tile's K load with the final V sub-step.
// - Feeds flash_attn_combine_results directly (preserving rp_fa_q_t and FWHT-64 combine fusions).
#pragma once

#include "common.cuh"
#include "fattn-common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#if defined(GGML_USE_HIP)

namespace {

typedef uint32_t fa_w64_u32_a2 __attribute__((aligned(2)));

static __device__ __forceinline__ void fa_w64_wave_fence() {
#if defined(__gfx906__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ float fa_w64_exp2(const float x) {
#if defined(__gfx906__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

static __device__ __forceinline__ int32_t fa_w64_pack_i8x4(const float4 v, const float idq, int & sum_out) {
    const int q0 = __float2int_rn(v.x * idq);
    const int q1 = __float2int_rn(v.y * idq);
    const int q2 = __float2int_rn(v.z * idq);
    const int q3 = __float2int_rn(v.w * idq);
    sum_out += q0 + q1 + q2 + q3;
    return (int32_t) (
        ((uint32_t) (uint8_t) (int8_t) q0) |
        (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
        (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
        (((uint32_t) (uint8_t) (int8_t) q3) << 24));
}

static __device__ __forceinline__ float fa_w64_dpp_max_quad(float x) {
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x));
    return x;
}

static __device__ __forceinline__ int fa_w64_dpp_sum_quad(int x) {
    x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x);
    return x;
}

// Wave-wide max over TPW_K tokens (LPD_K = 4 lanes/tok for D=128, 8 lanes/tok for D=256).
// Precondition: all LPD_K lanes of each token already hold the identical value.
template <int D>
static __device__ __forceinline__ float fa_w64_wave_max_toks(float x) {
    if constexpr (D == 128) {
        x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x));
    }
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(x));
    x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31>(x));
    return ggml_cuda_shfl(x, 63, 64);
}

// Wave-wide sum over TPW_K tokens (returns exact sum of the TPW_K token values in all lanes).
// Precondition: all LPD_K lanes of each token already hold the identical value.
template <int D>
static __device__ __forceinline__ float fa_w64_wave_sum_toks(float x) {
    if constexpr (D == 128) {
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x);
    }
    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15, 0xf, false>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31, 0xf, false>(x);
    return ggml_cuda_shfl(x, 63, 64);
}

#if defined(__gfx906__)
typedef _Float16 fa_w64_f16x2 __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ float fa_w64_fdot2(const half2 a, const half2 b, const float acc) {
    const fa_w64_f16x2 va = *reinterpret_cast<const fa_w64_f16x2 *>(&a);
    const fa_w64_f16x2 vb = *reinterpret_cast<const fa_w64_f16x2 *>(&b);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
}
#endif

template <ggml_type type_KV>
struct fa_w64_k_stage;

template <>
struct fa_w64_k_stage<GGML_TYPE_Q4_0> {
    uint16_t kd;
    uint16_t mask_h;
    uint32_t k0, k1, k2, k3;
};

template <>
struct fa_w64_k_stage<GGML_TYPE_Q8_0> {
    uint16_t kd;
    uint16_t mask_h;
    uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
};

template <>
struct fa_w64_k_stage<GGML_TYPE_F16> {
    uint16_t mask_h;
    uint4 k0, k1, k2, k3;
};

template <ggml_type type_KV>
struct fa_w64_v_stage;

template <>
struct fa_w64_v_stage<GGML_TYPE_Q4_0> {
    uint16_t vd;
    uint32_t vq0;
};

template <>
struct fa_w64_v_stage<GGML_TYPE_Q8_0> {
    uint16_t vd;
    uint32_t vq0, vq1;
};

template <>
struct fa_w64_v_stage<GGML_TYPE_F16> {
    uint4 v4;
};

template <ggml_type type_KV>
static __device__ __forceinline__ void fa_w64_load_k_ptr(
        fa_w64_k_stage<type_KV> & st,
        const char * __restrict__ kp,
        const uint16_t * __restrict__ mp) {
    st.mask_h = (mp != nullptr) ? *mp : (uint16_t) 0x0000u;
    if constexpr (type_KV == GGML_TYPE_Q4_0) {
        st.kd = *reinterpret_cast<const uint16_t *>(kp);
        const fa_w64_u32_a2 * q = reinterpret_cast<const fa_w64_u32_a2 *>(kp + 2);
        st.k0 = q[0]; st.k1 = q[1]; st.k2 = q[2]; st.k3 = q[3];
    } else if constexpr (type_KV == GGML_TYPE_Q8_0) {
        st.kd = *reinterpret_cast<const uint16_t *>(kp);
        const fa_w64_u32_a2 * q = reinterpret_cast<const fa_w64_u32_a2 *>(kp + 2);
        st.k0 = q[0]; st.k1 = q[1]; st.k2 = q[2]; st.k3 = q[3];
        st.k4 = q[4]; st.k5 = q[5]; st.k6 = q[6]; st.k7 = q[7];
    } else {
        const uint4 * q = reinterpret_cast<const uint4 *>(kp);
        st.k0 = q[0]; st.k1 = q[1]; st.k2 = q[2]; st.k3 = q[3];
    }
}

template <ggml_type type_KV>
static __device__ __forceinline__ void fa_w64_load_v_ptr(
        fa_w64_v_stage<type_KV> & st,
        const char * __restrict__ vp,
        const int sub_off) {
    if constexpr (type_KV == GGML_TYPE_Q4_0) {
        st.vd  = *reinterpret_cast<const uint16_t *>(vp);
        st.vq0 = *reinterpret_cast<const fa_w64_u32_a2 *>(vp + 2 + sub_off);
    } else if constexpr (type_KV == GGML_TYPE_Q8_0) {
        st.vd  = *reinterpret_cast<const uint16_t *>(vp);
        const fa_w64_u32_a2 * q = reinterpret_cast<const fa_w64_u32_a2 *>(vp + 2 + sub_off);
        st.vq0 = q[0];
        st.vq1 = q[1];
    } else {
        st.v4  = *reinterpret_cast<const uint4 *>(vp);
    }
}

template <int D, int G, ggml_type type_KV>
__launch_bounds__(64, 2)
static __global__ void flash_attn_gqa_wave64_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K_base,
        const char  * __restrict__ V_base,
        const half  * __restrict__ mask,
        const float * __restrict__ sinks,
        float       * __restrict__ dst_out,
        float2      * __restrict__ dst_meta,
        const float   scale,
        const int     n_kv,
        const int     gqa_ratio,
        const int     n_gqa_tiles,
        const int     n_head_q,
        const int     n_head_kv,
        const int64_t q_s2,
        const int64_t q_s3,
        const int64_t k_s1,
        const int64_t k_s2,
        const int64_t k_s3,
        const int64_t v_s1,
        const int64_t v_s2,
        const int64_t v_s3,
        const int64_t m_s3,
        const int     mask_ne3,
        int8_t      * __restrict__ rq,
        half2       * __restrict__ rqd,
        const int     fwht_n) {
#if defined(__gfx906__) && defined(FAST_FP16_AVAILABLE)
    constexpr int NBLK    = D / 32;            // 4 for D=128, 8 for D=256
    constexpr int LPD_K   = NBLK;              // 4 lanes/tok for D=128, 8 for D=256
    constexpr int TPW_K   = 64 / LPD_K;        // 16 toks/step for D=128, 8 for D=256
    constexpr int LPD_V   = NBLK * 4;          // 16 lanes/tok for D=128, 32 for D=256
    constexpr int TPW_V   = 64 / LPD_V;        // 4 toks/substep for D=128, 2 for D=256
    constexpr int V_STEPS = TPW_K / TPW_V;     // always 4
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    constexpr float NEG_INF_SENTINEL = -1.0e30f;

    const int lane   = threadIdx.x;
    const int blk_k  = lane & (LPD_K - 1);
    const int tok_k  = lane / LPD_K;
    const int lane_d = lane & (LPD_V - 1);
    const int lane_t = lane / LPD_V;
    const int blk_v  = lane_d >> 2;
    const int sub_v  = lane_d & 3;

    const int split     = blockIdx.y;
    const int n_splits  = gridDim.y;
    const int z_tile    = blockIdx.z % n_gqa_tiles;
    const int z_rem     = blockIdx.z / n_gqa_tiles;
    const int seq       = z_rem / n_head_kv;
    const int z_kv      = z_rem - seq * n_head_kv;
    const int head0     = z_kv * gqa_ratio + z_tile * G;
    const int g_valid   = min(G, gqa_ratio - z_tile * G);

    const int toks_per_split = ((n_kv + n_splits - 1) / n_splits + TPW_K - 1) & ~(TPW_K - 1);
    const int k_begin = split * toks_per_split;
    const int k_end   = min(n_kv, k_begin + toks_per_split);

    // Compact LDS for Q (0 VGPRs!) and batched softmax weights sP[G][TPW_K].
    constexpr int SQ_WORDS = (type_KV == GGML_TYPE_F16) ? 16 : 8;
    __shared__ uint32_t sQ[G][NBLK][SQ_WORDS];
    __shared__ float    sQ_dq2[type_KV != GGML_TYPE_F16 ? G : 1][NBLK];
    __shared__ int32_t  sQ_zp8[type_KV == GGML_TYPE_Q4_0 ? G : 1][NBLK];
    __shared__ half     sP[G][TPW_K];

    const float scale_log2e = scale * LOG2E;

    // Prologue: quantize/pack Q into LDS once using lane_t == 0 (first LPD_V lanes).
    if (lane_t == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = head0 + ((g < g_valid) ? g : 0);
            const float * Qh = Q + seq * q_s3 + (int64_t) h * q_s2;

            if constexpr (type_KV == GGML_TYPE_Q4_0) {
                const float4 ql = *reinterpret_cast<const float4 *>(Qh + blk_v * 32 + sub_v * 4);
                const float4 qh = *reinterpret_cast<const float4 *>(Qh + blk_v * 32 + 16 + sub_v * 4);
                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(ql.x), fabsf(ql.y)), fmaxf(fabsf(ql.z), fabsf(ql.w))),
                    fmaxf(fmaxf(fabsf(qh.x), fabsf(qh.y)), fmaxf(fabsf(qh.z), fabsf(qh.w))));
                amax = fa_w64_dpp_max_quad(amax);
                const float dq  = amax / 127.0f;
                const float idq = dq > 0.0f ? 1.0f / dq : 0.0f;
                int qsum = 0;
                sQ[g][blk_v][sub_v]     = (uint32_t) fa_w64_pack_i8x4(ql, idq, qsum);
                sQ[g][blk_v][4 + sub_v] = (uint32_t) fa_w64_pack_i8x4(qh, idq, qsum);
                qsum = fa_w64_dpp_sum_quad(qsum);
                if (sub_v == 0) {
                    sQ_dq2[g][blk_v] = dq * scale_log2e;
                    sQ_zp8[g][blk_v] = 8 * qsum;
                }
            } else if constexpr (type_KV == GGML_TYPE_Q8_0) {
                const float4 q0 = *reinterpret_cast<const float4 *>(Qh + blk_v * 32 + sub_v * 8);
                const float4 q1 = *reinterpret_cast<const float4 *>(Qh + blk_v * 32 + sub_v * 8 + 4);
                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                    fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
                amax = fa_w64_dpp_max_quad(amax);
                const float dq  = amax / 127.0f;
                const float idq = dq > 0.0f ? 1.0f / dq : 0.0f;
                int qsum_unused = 0;
                sQ[g][blk_v][sub_v * 2 + 0] = (uint32_t) fa_w64_pack_i8x4(q0, idq, qsum_unused);
                sQ[g][blk_v][sub_v * 2 + 1] = (uint32_t) fa_w64_pack_i8x4(q1, idq, qsum_unused);
                if (sub_v == 0) {
                    sQ_dq2[g][blk_v] = dq * scale_log2e;
                }
            } else {
                const float4 q0 = *reinterpret_cast<const float4 *>(Qh + blk_v * 32 + sub_v * 8);
                const float4 q1 = *reinterpret_cast<const float4 *>(Qh + blk_v * 32 + sub_v * 8 + 4);
                half2 * dst_h = reinterpret_cast<half2 *>(&sQ[g][blk_v][sub_v * 4]);
                dst_h[0] = make_half2(q0.x, q0.y);
                dst_h[1] = make_half2(q0.z, q0.w);
                dst_h[2] = make_half2(q1.x, q1.y);
                dst_h[3] = make_half2(q1.z, q1.w);
            }
        }
    }
    fa_w64_wave_fence();

    // Wave-uniform online softmax state (SGPR-eligible!) + per-lane V accumulators.
    float m[G];
    float l[G];
    half2 vkq[G][4];
    const half2 h2_zero = make_half2(0.0f, 0.0f);
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = NEG_INF_SENTINEL;
        l[g] = 0.0f;
        vkq[g][0] = h2_zero;
        vkq[g][1] = h2_zero;
        vkq[g][2] = h2_zero;
        vkq[g][3] = h2_zero;
    }

    const int k_blk_off =
        (type_KV == GGML_TYPE_Q4_0) ? (blk_k * (int) sizeof(block_q4_0)) :
        (type_KV == GGML_TYPE_Q8_0) ? (blk_k * (int) sizeof(block_q8_0)) :
                                      (blk_k * 64);
    const int v_blk_off =
        (type_KV == GGML_TYPE_Q4_0) ? (blk_v * (int) sizeof(block_q4_0)) :
        (type_KV == GGML_TYPE_Q8_0) ? (blk_v * (int) sizeof(block_q8_0)) :
                                      ((blk_v * 4 + sub_v) * 16);
    const int v_sub_off =
        (type_KV == GGML_TYPE_Q4_0) ? (sub_v * 4) :
        (type_KV == GGML_TYPE_Q8_0) ? (sub_v * 8) : 0;

    const char     * K_head_blk = K_base + (int64_t) seq * k_s3 + (int64_t) z_kv * k_s2 + k_blk_off;
    const char     * V_head_blk = V_base + (int64_t) seq * v_s3 + (int64_t) z_kv * v_s2 + v_blk_off;
    const uint16_t * mask_u16   = mask ? reinterpret_cast<const uint16_t *>(mask + (int64_t) (seq % mask_ne3) * m_s3) : nullptr;

    auto process_kq_and_softmax = [&](const fa_w64_k_stage<type_KV> & ks) -> bool {
        const float mask_f = __half2float(*reinterpret_cast<const half *>(&ks.mask_h));
        const bool  masked = mask_f <= -1.0e20f;
        if (__all(masked)) {
            return false;
        }
        const float mask2 = masked ? 0.0f : (mask_f * LOG2E);

        float dot[G];
        if constexpr (type_KV == GGML_TYPE_Q4_0) {
            const float dk = __half2float(*reinterpret_cast<const half *>(&ks.kd));
            const uint32_t kl0 = ks.k0 & 0x0F0F0F0Fu, kh0 = (ks.k0 >> 4) & 0x0F0F0F0Fu;
            const uint32_t kl1 = ks.k1 & 0x0F0F0F0Fu, kh1 = (ks.k1 >> 4) & 0x0F0F0F0Fu;
            const uint32_t kl2 = ks.k2 & 0x0F0F0F0Fu, kh2 = (ks.k2 >> 4) & 0x0F0F0F0Fu;
            const uint32_t kl3 = ks.k3 & 0x0F0F0F0Fu, kh3 = (ks.k3 >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const uint4 ql = *reinterpret_cast<const uint4 *>(&sQ[g][blk_k][0]);
                const uint4 qh = *reinterpret_cast<const uint4 *>(&sQ[g][blk_k][4]);
                int s = 0;
                s = ggml_cuda_dp4a((int) kl0, (int) ql.x, s);
                s = ggml_cuda_dp4a((int) kl1, (int) ql.y, s);
                s = ggml_cuda_dp4a((int) kl2, (int) ql.z, s);
                s = ggml_cuda_dp4a((int) kl3, (int) ql.w, s);
                s = ggml_cuda_dp4a((int) kh0, (int) qh.x, s);
                s = ggml_cuda_dp4a((int) kh1, (int) qh.y, s);
                s = ggml_cuda_dp4a((int) kh2, (int) qh.z, s);
                s = ggml_cuda_dp4a((int) kh3, (int) qh.w, s);
                dot[g] = (float) (s - sQ_zp8[g][blk_k]) * (dk * sQ_dq2[g][blk_k]);
            }
        } else if constexpr (type_KV == GGML_TYPE_Q8_0) {
            const float dk = __half2float(*reinterpret_cast<const half *>(&ks.kd));
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const uint4 q0 = *reinterpret_cast<const uint4 *>(&sQ[g][blk_k][0]);
                const uint4 q1 = *reinterpret_cast<const uint4 *>(&sQ[g][blk_k][4]);
                int s = 0;
                s = ggml_cuda_dp4a((int) ks.k0, (int) q0.x, s);
                s = ggml_cuda_dp4a((int) ks.k1, (int) q0.y, s);
                s = ggml_cuda_dp4a((int) ks.k2, (int) q0.z, s);
                s = ggml_cuda_dp4a((int) ks.k3, (int) q0.w, s);
                s = ggml_cuda_dp4a((int) ks.k4, (int) q1.x, s);
                s = ggml_cuda_dp4a((int) ks.k5, (int) q1.y, s);
                s = ggml_cuda_dp4a((int) ks.k6, (int) q1.z, s);
                s = ggml_cuda_dp4a((int) ks.k7, (int) q1.w, s);
                dot[g] = (float) s * (dk * sQ_dq2[g][blk_k]);
            }
        } else {
            const half2 * k_h = reinterpret_cast<const half2 *>(&ks.k0);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const half2 * q_h = reinterpret_cast<const half2 *>(&sQ[g][blk_k][0]);
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc = fa_w64_fdot2(k_h[i], q_h[i], acc);
                }
                dot[g] = acc * scale_log2e;
            }
        }

        // Interleaved DPP reduction across LPD_K lanes (2 ops for D=128, 3 ops for D=256).
#pragma unroll
        for (int g = 0; g < G; ++g) {
            dot[g] += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(dot[g]);
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            dot[g] += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(dot[g]);
        }
        if constexpr (D == 256) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                dot[g] += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(dot[g]);
            }
        }

        // Batched online softmax across all TPW_K tokens (wave-uniform m[g], l[g], 1 rescale/tile).
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float score = masked ? NEG_INF_SENTINEL : (dot[g] + mask2);
            const float m_tile = fa_w64_wave_max_toks<D>(score);
            const float m_old  = m[g];
            const float m_new  = fmaxf(m_old, m_tile);
            if (m_new > m_old) {
                const float rsc = fa_w64_exp2(m_old - m_new);
                l[g] *= rsc;
                const half2 rsc_h = __float2half2_rn(rsc);
                vkq[g][0] = __hmul2(vkq[g][0], rsc_h);
                vkq[g][1] = __hmul2(vkq[g][1], rsc_h);
                vkq[g][2] = __hmul2(vkq[g][2], rsc_h);
                vkq[g][3] = __hmul2(vkq[g][3], rsc_h);
                m[g] = m_new;
            }
            const float pg = masked ? 0.0f : fa_w64_exp2(score - m[g]);
            if (blk_k == 0) {
                sP[g][tok_k] = __float2half(pg);
            }
            l[g] += fa_w64_wave_sum_toks<D>(pg);
        }
        fa_w64_wave_fence();
        return true;
    };

    auto accum_v_substep = [&](const fa_w64_v_stage<type_KV> & vs, const int s_idx) {
        half2 vh[4];
        if constexpr (type_KV == GGML_TYPE_Q4_0) {
            const half2 bias = make_half2(-1032.0f, -1032.0f);
            const half2 dh2  = __half2half2(*reinterpret_cast<const half *>(&vs.vd));
            const uint32_t vlo = vs.vq0 & 0x0F0F0F0Fu;
            const uint32_t vhi = (vs.vq0 >> 4) & 0x0F0F0F0Fu;
            vh[0] = fattn_q8_u32_to_h2_lo(vlo, bias, dh2);
            vh[1] = fattn_q8_u32_to_h2_hi(vlo, bias, dh2);
            vh[2] = fattn_q8_u32_to_h2_lo(vhi, bias, dh2);
            vh[3] = fattn_q8_u32_to_h2_hi(vhi, bias, dh2);
        } else if constexpr (type_KV == GGML_TYPE_Q8_0) {
            const half2 bias = make_half2(-1152.0f, -1152.0f);
            const half2 dh2  = __half2half2(*reinterpret_cast<const half *>(&vs.vd));
            const uint32_t u0 = vs.vq0 ^ 0x80808080u;
            const uint32_t u1 = vs.vq1 ^ 0x80808080u;
            vh[0] = fattn_q8_u32_to_h2_lo(u0, bias, dh2);
            vh[1] = fattn_q8_u32_to_h2_hi(u0, bias, dh2);
            vh[2] = fattn_q8_u32_to_h2_lo(u1, bias, dh2);
            vh[3] = fattn_q8_u32_to_h2_hi(u1, bias, dh2);
        } else {
            vh[0] = *reinterpret_cast<const half2 *>(&vs.v4.x);
            vh[1] = *reinterpret_cast<const half2 *>(&vs.v4.y);
            vh[2] = *reinterpret_cast<const half2 *>(&vs.v4.z);
            vh[3] = *reinterpret_cast<const half2 *>(&vs.v4.w);
        }

        const int p_idx = s_idx * TPW_V + lane_t;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const half2 pg_h = __half2half2(sP[g][p_idx]);
            vkq[g][0] = __hfma2(pg_h, vh[0], vkq[g][0]);
            vkq[g][1] = __hfma2(pg_h, vh[1], vkq[g][1]);
            vkq[g][2] = __hfma2(pg_h, vh[2], vkq[g][2]);
            vkq[g][3] = __hfma2(pg_h, vh[3], vkq[g][3]);
        }
    };

    const int k_full_end = k_begin + ((max(0, k_end - k_begin)) & ~(TPW_K - 1));
    if (k_begin < k_full_end) {
        const char     * kp = K_head_blk + (int64_t) (k_begin + tok_k) * k_s1;
        const char     * vp = V_head_blk + (int64_t) (k_begin + lane_t) * v_s1;
        const uint16_t * mp = mask_u16 ? (mask_u16 + (k_begin + tok_k)) : nullptr;
        const int64_t k_step = (int64_t) TPW_K * k_s1;
        const int64_t v_sub_step = (int64_t) TPW_V * v_s1;

        fa_w64_k_stage<type_KV> k_cur;
        fa_w64_load_k_ptr<type_KV>(k_cur, kp, mp);

        for (int k = k_begin; k < k_full_end; k += TPW_K) {
            const bool has_next = (k + TPW_K) < k_full_end;

            // Issue V loads BEFORE K*Q+softmax so V HBM2 latency overlaps with K*Q VALU/DPP.
            // Because k_cur was issued earlier in the FIFO, s_waitcnt vmcnt(N) waits ONLY for
            // k_cur without stalling on v0..v3.
            fa_w64_v_stage<type_KV> v0, v1, v2, v3;
            fa_w64_load_v_ptr<type_KV>(v0, vp,                  v_sub_off);
            fa_w64_load_v_ptr<type_KV>(v1, vp +     v_sub_step, v_sub_off);
            if constexpr (type_KV != GGML_TYPE_F16) {
                fa_w64_load_v_ptr<type_KV>(v2, vp + 2 * v_sub_step, v_sub_off);
                fa_w64_load_v_ptr<type_KV>(v3, vp + 3 * v_sub_step, v_sub_off);
            }

            const bool active = process_kq_and_softmax(k_cur);

            // Issue NEXT tile's K load BEFORE V*P so next K HBM2 latency overlaps with all 4 V sub-steps.
            if (has_next) {
                kp += k_step;
                if (mp != nullptr) { mp += TPW_K; }
                fa_w64_load_k_ptr<type_KV>(k_cur, kp, mp);
            }

            if (active) {
                if constexpr (type_KV == GGML_TYPE_F16) {
                    fa_w64_load_v_ptr<type_KV>(v2, vp + 2 * v_sub_step, v_sub_off);
                    fa_w64_load_v_ptr<type_KV>(v3, vp + 3 * v_sub_step, v_sub_off);
                }
                accum_v_substep(v0, 0);
                accum_v_substep(v1, 1);
                accum_v_substep(v2, 2);
                accum_v_substep(v3, 3);
            }

            vp += (int64_t) TPW_K * v_s1;
        }
    }

    // Tail (< TPW_K tokens, only on the final split when n_kv is not a multiple of TPW_K).
    if (k_full_end < k_end) {
        const int tok = k_full_end + tok_k;
        const bool ok = tok < k_end;
        const int t_safe = ok ? tok : 0;
        fa_w64_k_stage<type_KV> k_tail;
        fa_w64_load_k_ptr<type_KV>(
            k_tail,
            K_head_blk + (int64_t) t_safe * k_s1,
            mask_u16 ? (mask_u16 + t_safe) : nullptr);
        if (!ok) {
            k_tail.mask_h = 0xFC00u; // FP16 -inf
        }
        if (process_kq_and_softmax(k_tail)) {
#pragma unroll
            for (int s = 0; s < V_STEPS; ++s) {
                const int tv = k_full_end + s * TPW_V + lane_t;
                const int tv_safe = (tv < k_end) ? tv : (k_end - 1);
                fa_w64_v_stage<type_KV> vt;
                fa_w64_load_v_ptr<type_KV>(vt, V_head_blk + (int64_t) tv_safe * v_s1, v_sub_off);
                accum_v_substep(vt, s);
            }
        }
    }

    // Epilogue: m[g] and l[g] are already wave-uniform, so just add vkq across lane_t!
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= g_valid) {
            break;
        }
        const float mg = m[g];
        float       lg = l[g];
        const float2 f0 = __half22float2(vkq[g][0]);
        const float2 f1 = __half22float2(vkq[g][1]);
        const float2 f2 = __half22float2(vkq[g][2]);
        const float2 f3 = __half22float2(vkq[g][3]);
        float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
        float v4 = f2.x, v5 = f2.y, v6 = f3.x, v7 = f3.y;

        auto sum_xor = [&](const int delta) {
            v0 += __shfl_xor(v0, delta, 64);
            v1 += __shfl_xor(v1, delta, 64);
            v2 += __shfl_xor(v2, delta, 64);
            v3 += __shfl_xor(v3, delta, 64);
            v4 += __shfl_xor(v4, delta, 64);
            v5 += __shfl_xor(v5, delta, 64);
            v6 += __shfl_xor(v6, delta, 64);
            v7 += __shfl_xor(v7, delta, 64);
        };

        if constexpr (TPW_V == 4) {
            sum_xor(16);
            sum_xor(32);
        } else {
            sum_xor(32);
        }

        if (lane_t == 0) {
            const int head = head0 + g;
            float m_e = (lg > 0.0f) ? (mg * LN2) : NEG_INF_SENTINEL;
            if (sinks != nullptr && split == 0) {
                const float sink_e = sinks[head];
                const float m_new  = fmaxf(m_e, sink_e);
                const float s_vkq  = (lg > 0.0f) ? expf(m_e - m_new) : 0.0f;
                const float s_snk  = expf(sink_e - m_new);
                lg = lg * s_vkq + s_snk;
                v0 *= s_vkq; v1 *= s_vkq; v2 *= s_vkq; v3 *= s_vkq;
                v4 *= s_vkq; v5 *= s_vkq; v6 *= s_vkq; v7 *= s_vkq;
                m_e = m_new;
            }

            const int j_dst = seq * n_head_q + head;
            float * out_head;
            if (n_splits > 1) {
                out_head = dst_out + ((int64_t) j_dst * n_splits + split) * D;
                if (lane_d == 0) {
                    dst_meta[(int64_t) j_dst * n_splits + split] = make_float2(m_e, lg);
                }
            } else {
                out_head = dst_out + (int64_t) j_dst * D;
                v0 = fattn_normalize(v0, lg); v1 = fattn_normalize(v1, lg);
                v2 = fattn_normalize(v2, lg); v3 = fattn_normalize(v3, lg);
                v4 = fattn_normalize(v4, lg); v5 = fattn_normalize(v5, lg);
                v6 = fattn_normalize(v6, lg); v7 = fattn_normalize(v7, lg);
            }

            // Reuse dead sQ LDS buffer when 1-pass epilogue also needs FWHT-64 and/or rp_xcache quantization.
            float * write_ptr = (n_splits == 1 && (rq != nullptr || fwht_n == 64))
                ? reinterpret_cast<float *>(sQ) : out_head;
            if constexpr (type_KV == GGML_TYPE_Q4_0) {
                *reinterpret_cast<float4 *>(write_ptr + blk_v * 32 + sub_v * 4)      = make_float4(v0, v1, v2, v3);
                *reinterpret_cast<float4 *>(write_ptr + blk_v * 32 + 16 + sub_v * 4) = make_float4(v4, v5, v6, v7);
            } else {
                *reinterpret_cast<float4 *>(write_ptr + blk_v * 32 + sub_v * 8)     = make_float4(v0, v1, v2, v3);
                *reinterpret_cast<float4 *>(write_ptr + blk_v * 32 + sub_v * 8 + 4) = make_float4(v4, v5, v6, v7);
            }
        }

        if (n_splits == 1 && (rq != nullptr || fwht_n == 64)) {
            fa_w64_wave_fence();
            const int head  = head0 + g;
            const int j_dst = seq * n_head_q + head;
            float * out_head = dst_out + (int64_t) j_dst * D;
            const float * s_ep = reinterpret_cast<const float *>(sQ);
#pragma unroll
            for (int c = 0; c < D / 64; ++c) {
                const int d_idx = c * 64 + lane;
                float val = s_ep[d_idx];
                if (fwht_n == 64) {
                    val *= 0.125f;
#pragma unroll
                    for (int h = 1; h < 64; h *= 2) {
                        const float v2 = __shfl_xor(val, h, 64);
                        val = (lane & h) == 0 ? (val + v2) : (v2 - val);
                    }
                }
                out_head[d_idx] = val;
                if (rq != nullptr) {
                    const int gi = j_dst * D + d_idx;
                    float amax = fabsf(val);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor(amax, o, 32));
                    }
                    const float dq = amax / 127.0f;
                    const int   qv = amax == 0.0f ? 0 : (int) roundf(val / dq);
                    int sq = qv;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        sq += __shfl_xor(sq, o, 32);
                    }
                    rq[gi] = (int8_t) qv;
                    if ((lane & 31) == 0) {
                        half2 o;
                        *reinterpret_cast<__half *>(&o) = __float2half(dq);
                        *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
                        rqd[gi >> 5] = o;
                    }
                }
            }
            fa_w64_wave_fence();
        }
    }
#else
    GGML_UNUSED_VARS(Q, K_base, V_base, mask, sinks, dst_out, dst_meta, scale, n_kv, gqa_ratio,
        n_head_q, n_head_kv, q_s2, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, m_s3, mask_ne3, rq, rqd, fwht_n);
    NO_DEVICE_CODE;
#endif
}

template <int D, int G, ggml_type type_KV>
static void launch_fattn_gqa_wave64(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool force_pb1 = false) {
    const ggml_tensor * rp_fa_q_t      = ctx.rp_fa_q_t;
    const int           rp_fa_fwht_n   = ctx.rp_fa_fwht_n;
    ggml_tensor *       rp_fa_fwht_dst = ctx.rp_fa_fwht_dst;
    ctx.rp_fa_q_t           = nullptr;
    ctx.rp_fa_fwht_n        = 0;
    ctx.rp_fa_fwht_dst      = nullptr;
    ctx.rp_fa_fwht_consumed = false;

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int n_kv      = (int) K->ne[1];
    const int n_head_q  = (int) Q->ne[2];
    const int n_head_kv = (int) K->ne[2];
    const int n_seq     = (int) Q->ne[3];
    const int gqa_ratio = n_head_q / n_head_kv;

    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int n_gqa_tiles = (gqa_ratio + G - 1) / G;
    const int n_kv_groups = n_head_kv * n_seq * n_gqa_tiles;

    int max_blocks_per_sm = 8;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks_per_sm, flash_attn_gqa_wave64_kernel<D, G, type_KV>, 64, 0));

    static const int max_splits_env = [] { const char * e = getenv("GGML_CUDA_FA_WAVE64_MAX_SPLITS"); return e ? atoi(e) : 0; }();
    static const int min_toks_env   = [] { const char * e = getenv("GGML_CUDA_FA_WAVE64_MIN_TOKS");   return e ? atoi(e) : 0; }();
    static const int wpcu_env       = [] { const char * e = getenv("GGML_CUDA_FA_WAVE64_WPCU");       return e ? atoi(e) : 0; }();
    const int target_wpcu = wpcu_env > 0 ? wpcu_env : std::min(max_blocks_per_sm, (n_kv >= 16384 ? 8 : (n_kv >= 4096 ? 4 : 4)));
    const int max_splits  = max_splits_env > 0 ? max_splits_env : (n_kv >= 16384 ? 120 : 64);
    const int min_toks    = min_toks_env > 0 ? min_toks_env : 128;
    const int max_by_kv   = std::max(1, (n_kv + min_toks - 1) / min_toks);
    const int target_splits = std::max(1, (nsm * std::max(4, target_wpcu) + n_kv_groups - 1) / n_kv_groups);
    int parallel_blocks   = force_pb1 ? 1 : std::min(max_splits, std::min(max_by_kv, target_splits));

    int8_t * rq  = nullptr;
    half2  * rqd = nullptr;
    float  * final_dst = (float *) dst->data;
    int      final_fwht_n = 0;
    if (rp_fa_fwht_n == 64 && rp_fa_fwht_dst != nullptr &&
            D % 64 == 0 && Q->ne[1] == 1 && Q->ne[3] == 1 &&
            ggml_is_contiguous(dst) && ggml_is_contiguous(rp_fa_fwht_dst) &&
            ggml_nelements(rp_fa_fwht_dst) == ggml_nelements(dst)) {
        final_dst = (float *) rp_fa_fwht_dst->data;
        final_fwht_n = 64;
        ctx.rp_fa_fwht_consumed = true;
    }
    const ggml_tensor * q_owner = final_fwht_n != 0 ? rp_fa_fwht_dst : dst;
    if (rp_fa_q_t != nullptr && D % 32 == 0 && Q->ne[1] == 1 && Q->ne[3] == 1 && rp_fa_q_t->data == q_owner->data &&
            ggml_nelements(rp_fa_q_t) == ggml_nelements(q_owner) && ggml_is_contiguous(q_owner)) {
        char * xb = ggml_cuda_rp_xcache_claim(ctx, rp_fa_q_t, ggml_nelements(rp_fa_q_t));
        if (xb != nullptr) {
            rq  = (int8_t *) xb;
            rqd = (half2 *) (xb + ggml_nelements(rp_fa_q_t));
        }
    }

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream   = ctx.stream();
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);
    if (parallel_blocks > 1) {
        dst_tmp.alloc((size_t) parallel_blocks * ggml_nelements(dst));
        dst_tmp_meta.alloc((size_t) parallel_blocks * ggml_nrows(dst));
    }

    const dim3 grid(1, (unsigned) parallel_blocks, (unsigned) n_kv_groups);
    const dim3 block(64, 1, 1);

    flash_attn_gqa_wave64_kernel<D, G, type_KV><<<grid, block, 0, stream>>>(
        (const float *) Q->data,
        (const char  *) K->data,
        (const char  *) V->data,
        mask  ? (const half  *) mask->data  : nullptr,
        sinks ? (const float *) sinks->data : nullptr,
        parallel_blocks > 1 ? dst_tmp.ptr : final_dst,
        dst_tmp_meta.ptr,
        scale, n_kv, gqa_ratio, n_gqa_tiles, n_head_q, n_head_kv,
        (int64_t) (Q->nb[2] / sizeof(float)),
        (int64_t) (Q->nb[3] / sizeof(float)),
        (int64_t) K->nb[1], (int64_t) K->nb[2], (int64_t) K->nb[3],
        (int64_t) V->nb[1], (int64_t) V->nb[2], (int64_t) V->nb[3],
        mask ? (int64_t) (mask->nb[3] / sizeof(half)) : 0,
        mask ? (int) mask->ne[3] : 1,
        parallel_blocks == 1 ? rq : nullptr,
        parallel_blocks == 1 ? rqd : nullptr,
        parallel_blocks == 1 ? final_fwht_n : 0);
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1) {
        const dim3 block_combine(D, 1, 1);
        const dim3 grid_combine(1, (unsigned) n_head_q, (unsigned) n_seq);
        const size_t shmem_combine = (size_t) parallel_blocks * sizeof(float2);
        flash_attn_combine_results<D><<<grid_combine, block_combine, shmem_combine, stream>>>(
            dst_tmp.ptr, dst_tmp_meta.ptr, final_dst, parallel_blocks, rq, rqd, final_fwht_n);
        CUDA_CHECK(cudaGetLastError());
    }
}

static bool ggml_cuda_fattn_gqa_wave64_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_FA_WAVE64"); return e == nullptr || atoi(e) != 0; }();
    if (!enabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_GCN(cc)) {
        return false;
    }

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || Q->ne[1] != 1 ||
            K->ne[0] != V->ne[0] || K->type != V->type ||
            kv_rows != nullptr || ggml_flash_attn_ext_bias_is_indexed(dst) ||
            ggml_get_op_params_i32(dst, 4) != 0) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->nb[0] != sizeof(half))) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || (Q->nb[2] % 16) != 0 || (Q->nb[3] % 16) != 0 ||
            ((uintptr_t) Q->data % 16) != 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    if (K->type == GGML_TYPE_F16 && (((uintptr_t) K->data % 16) != 0 || ((uintptr_t) V->data % 16) != 0 ||
            (K->nb[1] % 16) != 0 || (V->nb[1] % 16) != 0)) {
        return false;
    }

    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const int D         = (int) K->ne[0];
    const int gqa_ratio = (int) (Q->ne[2] / K->ne[2]);
    if ((D != 128 && D != 256) || gqa_ratio < 1 || gqa_ratio > 8) {
        return false;
    }
    if (K->type != GGML_TYPE_Q4_0 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_F16) {
        return false;
    }
    static const int min_kv_env   = [] { const char * e = getenv("GGML_CUDA_FA_WAVE64_MIN_KV");   return e ? atoi(e) : -1; }();
    static const int short_kv_env = [] { const char * e = getenv("GGML_CUDA_FA_WAVE64_SHORT_KV"); return e ? atoi(e) : 0; }();
    // 1-pass short-context path: eliminates the separate flash_attn_combine_results launch (~9-10 us/layer)
    // and runs optional FWHT-64 + rp_xcache quantization directly in the wave64 epilogue.
    const bool use_short_pb1 = (short_kv_env > 0 && Q->ne[3] == 1 && K->ne[1] <= short_kv_env);
    if (!use_short_pb1) {
        // Empirically measured on MI50 (gfx906):
        // - Q4_0/Q8_0 with G<=4 (e.g. Qwen3-8B): wins from d4k+ (d8k 100.7 vs 99.7, d32k 71.6 vs 60.7, +18.0%).
        // - Q4_0 with G>4 (30B-A3B G=8, 27B G=6) or D=256 Q8_0 (27B): wins from d16k+.
        // - Q8_0 with G==8 (30B-A3B): fattn-tile wins at d8k-d32k (2xG4 Q8_0 KV footprint exceeds L2 reuse).
        if (min_kv_env < 0 && K->type == GGML_TYPE_Q8_0 && gqa_ratio == 8) {
            return false;
        }
        const int min_kv = (min_kv_env >= 0) ? min_kv_env :
            ((K->type != GGML_TYPE_F16 && gqa_ratio <= 4) ? 4096 : 16384);
        if (K->ne[1] < min_kv) {
            return false;
        }
    }

    // G=8 splits cleanly into 2 x G=4 blocks sharing the same KV split hot in L2 cache,
    // halving per-wave VALU work and cutting flash_attn_combine_results splits in half.
#define FA_W64_DISPATCH(DD, TT) \
    if (gqa_ratio <= 4 || gqa_ratio == 8) { launch_fattn_gqa_wave64<DD, 4, TT>(ctx, dst, use_short_pb1); return true; } \
    else                                  { launch_fattn_gqa_wave64<DD, 6, TT>(ctx, dst, use_short_pb1); return true; }

    if (D == 128) {
        if (K->type == GGML_TYPE_Q4_0) { FA_W64_DISPATCH(128, GGML_TYPE_Q4_0) }
        if (K->type == GGML_TYPE_Q8_0) { FA_W64_DISPATCH(128, GGML_TYPE_Q8_0) }
        if (K->type == GGML_TYPE_F16)  { FA_W64_DISPATCH(128, GGML_TYPE_F16)  }
    } else {
        if (K->type == GGML_TYPE_Q4_0) { FA_W64_DISPATCH(256, GGML_TYPE_Q4_0) }
        if (K->type == GGML_TYPE_Q8_0) { FA_W64_DISPATCH(256, GGML_TYPE_Q8_0) }
        if (K->type == GGML_TYPE_F16)  { FA_W64_DISPATCH(256, GGML_TYPE_F16)  }
    }
#undef FA_W64_DISPATCH
    return false;
}

} // anonymous namespace
#endif // defined(GGML_USE_HIP)
