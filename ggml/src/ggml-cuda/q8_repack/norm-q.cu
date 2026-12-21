// gfx906 branch: RMS_NORM + MUL for one row that also writes the quantized activation planes of mmv-q4-0.cu
// (int8 [ncols] + {half d, int16 sum(q)} [ncols/32]) and claims the activation cache for the MUL output, so the mat-vecs
// that read it skip their quantize launch. Same block size / values-per-thread choice and the same block_reduce as
// upstream's rms_norm_f32, so the float output is the same.
#include "norm-q.cuh"
#include "mmv-q4-0.cuh"

#include <cstdlib>

template <int BS, int VPT>
static __global__ void __launch_bounds__(BS) rp_rms_norm_mul_q(const float * __restrict__ x, const float * __restrict__ mul,
        float * __restrict__ dst, int8_t * __restrict__ q, half2 * __restrict__ ds, const int ncols, const float eps) {
    __shared__ float s_sum[32];
    const int    tid    = threadIdx.x;
    const size_t row    = (size_t) blockIdx.x;
    const int    ncols4 = ncols / 4;
    const float4 * x4   = (const float4 *) (x + row * (size_t) ncols);
    const float4 * mul4 = (const float4 *) mul;
    float4 *       dst4 = (float4 *) (dst + row * (size_t) ncols);
    char4 *        q4   = (char4 *) (q + row * (size_t) ncols);
    half2 *        dsr  = ds + row * (size_t) (ncols / 32);

    float4 xs[VPT];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < VPT; k++) {
        const int i = tid + k*BS;
        if (i < ncols4) {
            xs[k] = x4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, BS>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
    for (int k = 0; k < VPT; k++) {
        const int  i      = tid + k*BS;
        const bool active = i < ncols4;   // ncols % 32 == 0: an 8-lane group is wholly active or wholly idle
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = mul4[i];
            r.x *= m.x;
            r.y *= m.y;
            r.z *= m.z;
            r.w *= m.w;
            dst4[i] = r;
        }
        // quantize exactly as rp_q4_0_quantize_x: d = amax/127, q = round(v/d), integer sum of q (int16)
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
#ifdef GGML_USE_HIP
            amax = fmaxf(amax, __shfl_xor(amax, o, 8));
#else
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o, 8));
#endif
        }
        const float d = amax / 127.0f;
        char4 qv;
        qv.x = (int8_t) (amax == 0.0f ? 0 : (int) roundf(r.x / d));
        qv.y = (int8_t) (amax == 0.0f ? 0 : (int) roundf(r.y / d));
        qv.z = (int8_t) (amax == 0.0f ? 0 : (int) roundf(r.z / d));
        qv.w = (int8_t) (amax == 0.0f ? 0 : (int) roundf(r.w / d));
        int sq = (int) qv.x + (int) qv.y + (int) qv.z + (int) qv.w;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
#ifdef GGML_USE_HIP
            sq += __shfl_xor(sq, o, 8);
#else
            sq += __shfl_xor_sync(0xffffffff, sq, o, 8);
#endif
        }
        if (active) {
            q4[i] = qv;
            if ((tid & 7) == 0) {
                half2 o;
                *reinterpret_cast<__half *>(&o) = __float2half(d);
                *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
                dsr[i >> 3] = o;
            }
        }
    }
}

bool ggml_cuda_rp_try_rms_norm_mul_q(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_RP_NORM_Q"); return !e || atoi(e) != 0; }();
    if (!on || !ggml_cuda_rp_q4_0_mmv_enabled()) {
        return false;
    }
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[1] == rms ? mul->src[0] : nullptr;
    if (w == nullptr || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ncols = x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    if (nrows < 1 || nrows > ggml_cuda_rp_mmv_max_cols() || ggml_nrows(w) != 1 || w->ne[0] != ncols || ncols % 32 != 0 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(mul) || ggml_nrows(mul) != nrows ||
            (uintptr_t) x->data % 16 != 0 || (uintptr_t) w->data % 16 != 0 || (uintptr_t) mul->data % 16 != 0) {
        return false;
    }
    const int n4 = (int) (ncols / 4);
    if (n4 > 4096) {
        return false;   // upstream's non-vectorized path; not mirrored
    }
    char * xb = ggml_cuda_rp_xcache_claim(ctx, mul, ncols, nrows);
    if (xb == nullptr) {
        return false;
    }
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    int8_t * q  = (int8_t *) xb;
    half2  * ds = (half2 *) (xb + nrows * ncols);
    cudaStream_t st = ctx.stream();
    const float * xd = (const float *) x->data;
    const float * wd = (const float *) w->data;
    float *       dd = (float *) mul->data;
    const unsigned grid = (unsigned) nrows;
    if (n4 <= 32) {
        rp_rms_norm_mul_q<32,   1><<<grid, 32,   0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else if (n4 <= 128) {
        rp_rms_norm_mul_q<128,  1><<<grid, 128,  0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else if (n4 <= 256) {
        rp_rms_norm_mul_q<256,  1><<<grid, 256,  0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else if (n4 <= 512) {
        rp_rms_norm_mul_q<512,  1><<<grid, 512,  0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else if (n4 <= 1024) {
        rp_rms_norm_mul_q<1024, 1><<<grid, 1024, 0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else {
        rp_rms_norm_mul_q<1024, 4><<<grid, 1024, 0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <int D>
static __global__ void __launch_bounds__(D) rp_rms_norm_gated_silu_q_k(
        const float * __restrict__ x,
        const float * __restrict__ w,
        const float * __restrict__ gate,
        float * __restrict__ dst,
        int8_t * __restrict__ q,
        half2 * __restrict__ ds,
        const float eps) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int idx = row * D + tid;

    const float xi    = x[idx];
    const float ss    = block_reduce<block_reduce_method::SUM, D>(xi * xi, s_sum);
    const float scale = rsqrtf(ss / D + eps);
    const float g     = gate[idx];
    const float v     = (scale * xi * w[tid]) * (g / (1.0f + expf(-g)));

    dst[idx] = v;

    if (q != nullptr) {
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#ifdef GGML_USE_HIP
            amax = fmaxf(amax, __shfl_xor(amax, o, 32));
#else
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o, 32));
#endif
        }
        const float d  = amax / 127.0f;
        const int   qv = amax == 0.0f ? 0 : (int) roundf(v / d);
        int sq = qv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#ifdef GGML_USE_HIP
            sq += __shfl_xor(sq, o, 32);
#else
            sq += __shfl_xor_sync(0xffffffff, sq, o, 32);
#endif
        }
        q[idx] = (int8_t) qv;
        if ((tid & 31) == 0) {
            half2 o;
            *reinterpret_cast<__half *>(&o) = __float2half(d);
            *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
            ds[idx >> 5] = o;
        }
    }
}

bool ggml_cuda_rp_try_rms_norm_gated_silu_q(ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms, const ggml_tensor * mul_w, const ggml_tensor * silu, ggml_tensor * mul_g) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_RP_GDN_NORM_Q"); return !e || atoi(e) != 0; }();
    if (!on || !ggml_cuda_rp_q4_0_mmv_enabled()) {
        return false;
    }
    const ggml_tensor * x    = rms->src[0];
    const ggml_tensor * w    = mul_w->src[0] == rms ? mul_w->src[1] : mul_w->src[0];
    const ggml_tensor * gate = silu->src[0];
    const int64_t D = x->ne[0];
    if ((D != 128 && D != 256) || x->ne[2] != 1 || x->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
            mul_g->type != GGML_TYPE_F32 || ggml_nelements(w) != D ||
            !ggml_are_same_shape(x, gate) || !ggml_are_same_shape(x, mul_g) ||
            !ggml_is_contiguous_2(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous_2(gate) || !ggml_is_contiguous_2(mul_g)) {
        return false;
    }
    const int64_t nrows = x->ne[1];
    const int64_t ne    = D * nrows;
    char * xb = ggml_cuda_rp_xcache_claim(ctx, mul_g, ne);
    int8_t * q  = xb ? (int8_t *) xb : nullptr;
    half2  * ds = xb ? (half2 *) (xb + ne) : nullptr;

    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    cudaStream_t st = ctx.stream();
    if (D == 128) {
        rp_rms_norm_gated_silu_q_k<128><<<(unsigned) nrows, 128, 0, st>>>(
            (const float *) x->data, (const float *) w->data, (const float *) gate->data,
            (float *) mul_g->data, q, ds, eps);
    } else {
        rp_rms_norm_gated_silu_q_k<256><<<(unsigned) nrows, 256, 0, st>>>(
            (const float *) x->data, (const float *) w->data, (const float *) gate->data,
            (float *) mul_g->data, q, ds, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <int D>
static __global__ void __launch_bounds__(D) rp_gate_sigmoid_mul_q_k(
        const float * __restrict__ fa,
        const float * __restrict__ gate,
        float * __restrict__ dst,
        int8_t * __restrict__ q,
        half2 * __restrict__ ds,
        const int64_t gate_s1) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    const int idx = h * D + tid;

    const float g = gate[h * gate_s1 + tid];
    const float v = fa[idx] * (1.0f / (1.0f + expf(-g)));
    dst[idx] = v;

    if (q != nullptr) {
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#ifdef GGML_USE_HIP
            amax = fmaxf(amax, __shfl_xor(amax, o, 32));
#else
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o, 32));
#endif
        }
        const float d  = amax / 127.0f;
        const int   qv = amax == 0.0f ? 0 : (int) roundf(v / d);
        int sq = qv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#ifdef GGML_USE_HIP
            sq += __shfl_xor(sq, o, 32);
#else
            sq += __shfl_xor_sync(0xffffffff, sq, o, 32);
#endif
        }
        q[idx] = (int8_t) qv;
        if ((tid & 31) == 0) {
            half2 o;
            *reinterpret_cast<__half *>(&o) = __float2half(d);
            *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
            ds[idx >> 5] = o;
        }
    }
}

bool ggml_cuda_rp_try_gate_sigmoid_mul_q(ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_view, const ggml_tensor * fa_out, ggml_tensor * mul_out) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_RP_FA_GATE_Q"); return !e || atoi(e) != 0; }();
    if (!on || !ggml_cuda_rp_q4_0_mmv_enabled()) {
        return false;
    }
    const int64_t D     = gate_view->ne[0];
    const int64_t nhead = gate_view->ne[1];
    const int64_t ne    = D * nhead;
    if ((D != 128 && D != 256) || gate_view->ne[2] != 1 || gate_view->ne[3] != 1 ||
            gate_view->type != GGML_TYPE_F32 || fa_out->type != GGML_TYPE_F32 || mul_out->type != GGML_TYPE_F32 ||
            gate_view->nb[0] != sizeof(float) || (gate_view->nb[1] % sizeof(float)) != 0 ||
            !ggml_is_contiguous(fa_out) || !ggml_is_contiguous(mul_out) ||
            ggml_nelements(fa_out) != ne || ggml_nelements(mul_out) != ne) {
        return false;
    }
    char * xb = ggml_cuda_rp_xcache_claim(ctx, mul_out, ne);
    int8_t * q  = xb ? (int8_t *) xb : nullptr;
    half2  * ds = xb ? (half2 *) (xb + ne) : nullptr;
    const int64_t gate_s1 = gate_view->nb[1] / sizeof(float);
    cudaStream_t st = ctx.stream();
    if (D == 128) {
        rp_gate_sigmoid_mul_q_k<128><<<(unsigned) nhead, 128, 0, st>>>(
            (const float *) fa_out->data, (const float *) gate_view->data, (float *) mul_out->data, q, ds, gate_s1);
    } else {
        rp_gate_sigmoid_mul_q_k<256><<<(unsigned) nhead, 256, 0, st>>>(
            (const float *) fa_out->data, (const float *) gate_view->data, (float *) mul_out->data, q, ds, gate_s1);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
