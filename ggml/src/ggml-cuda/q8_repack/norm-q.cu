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
    const int tid    = threadIdx.x;
    const int ncols4 = ncols / 4;
    const float4 * x4   = (const float4 *) x;
    const float4 * mul4 = (const float4 *) mul;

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
            ((float4 *) dst)[i] = r;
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
            ((char4 *) q)[i] = qv;
            if ((tid & 7) == 0) {
                half2 o;
                *reinterpret_cast<__half *>(&o) = __float2half(d);
                *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
                ds[i >> 3] = o;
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
    if (ggml_nrows(x) != 1 || ggml_nrows(w) != 1 || w->ne[0] != ncols || ncols % 32 != 0 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(mul) || ggml_nrows(mul) != 1 ||
            (uintptr_t) x->data % 16 != 0 || (uintptr_t) w->data % 16 != 0 || (uintptr_t) mul->data % 16 != 0) {
        return false;
    }
    const int n4 = (int) (ncols / 4);
    if (n4 > 4096) {
        return false;   // upstream's non-vectorized path; not mirrored
    }
    char * xb = ggml_cuda_rp_xcache_claim(ctx, mul, ncols);
    if (xb == nullptr) {
        return false;
    }
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    int8_t * q  = (int8_t *) xb;
    half2  * ds = (half2 *) (xb + ncols);
    cudaStream_t st = ctx.stream();
    const float * xd = (const float *) x->data;
    const float * wd = (const float *) w->data;
    float *       dd = (float *) mul->data;
    if (n4 <= 32) {
        rp_rms_norm_mul_q<32,   1><<<1, 32,   0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else if (n4 <= 128) {
        rp_rms_norm_mul_q<128,  1><<<1, 128,  0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else if (n4 <= 256) {
        rp_rms_norm_mul_q<256,  1><<<1, 256,  0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else if (n4 <= 512) {
        rp_rms_norm_mul_q<512,  1><<<1, 512,  0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else if (n4 <= 1024) {
        rp_rms_norm_mul_q<1024, 1><<<1, 1024, 0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    } else {
        rp_rms_norm_mul_q<1024, 4><<<1, 1024, 0, st>>>(xd, wd, dd, q, ds, (int) ncols, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
