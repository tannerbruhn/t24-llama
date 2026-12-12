// gfx906 branch: single-token mat-vec for Q4_0 and Q8_0 weights in the repacked layout.
//
// The repacked Q4_0 matrix is a nibble plane [ne01 x rs] (one aligned 16-byte chunk per 32-value block:
// low nibbles = values 0..15, high nibbles = values 16..31) followed by an f16 scale plane [ne01 x n_sub].
// Every lane of a wave streams consecutive 16-byte chunks of one row, so each weight byte is fetched with
// a full-width aligned load - what the canonical 18-byte GGUF blocks cannot do.
//
// The activation is quantized to an aligned plane too: int8 [ne00] + half2 {d, sum} [ne00/32]. The block
// dot is d_w * (d_x * sum(n * q) - 8 * sum_x), so the nibbles go to sdot4 unsigned (0..15) with no -8 pass.
//
// One launch can cover up to RP_Q4_MAX_MATS matrices that share the activation (q/k/v, gate/up): waves are
// assigned to matrices by global wave index, so small matrices stop paying a launch and a ramp each.

#include "mmv-q4-0.cuh"
#include "repack.cuh"
#include "repack-common.cuh"

#include <cstdlib>

static int rp_q4_env(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

static __global__ void rp_q4_0_quantize_x(const float * __restrict__ x, int8_t * __restrict__ q,
        half2 * __restrict__ ds, const int ne) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < ne ? x[i] : 0.0f;
    float amax = fabsf(v);
    float sum  = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        sum += __shfl_xor(sum, o, 32);
    }
    const float d  = amax / 127.0f;
    const int   qv = amax == 0.0f ? 0 : (int) roundf(v / d);
    if (i < ne) {
        q[i] = (int8_t) qv;
        if ((threadIdx.x & 31) == 0) {
            ds[i >> 5] = make_half2(__float2half(d), __float2half(sum));
        }
    }
}

struct rp_q4_mats {
    const uint8_t * w[RP_Q4_MAX_MATS];
    float *         dst[RP_Q4_MAX_MATS];
    uint32_t        ne01[RP_Q4_MAX_MATS];
    uint32_t        wave_end[RP_Q4_MAX_MATS];   // inclusive prefix sum of waves per matrix
    int             n;
};

// WT = Q4_0 (one 16-byte nibble chunk per block, value n - 8) or Q8_0 (two 16-byte chunks, signed values).
// R rows per wave, U block-columns of loads in flight per lane before any arithmetic.
template <ggml_type WT, int R, int U>
static __global__ void __launch_bounds__(256) rp_q4_0_mmv(
        const rp_q4_mats mats, const int8_t * __restrict__ xq, const half2 * __restrict__ xds, const uint32_t ne00) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    // wave-uniform: readfirstlane keeps the matrix index (and every pointer picked by it) in scalar registers
    const uint32_t wave = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
    int m = 0;
#pragma unroll
    for (int k = 0; k < RP_Q4_MAX_MATS - 1; ++k) {
        m += (k < mats.n - 1 && wave >= mats.wave_end[k]) ? 1 : 0;
    }
    if (wave >= mats.wave_end[m]) {
        return;
    }
    const uint32_t ne01 = mats.ne01[m];
    const uint32_t row0 = (wave - (m > 0 ? mats.wave_end[m - 1] : 0)) * R;

    const typename rp_traits<WT>::geom g(ne00, ne01);
    constexpr int CH = WT == GGML_TYPE_Q8_0 ? 2 : 1;   // 16-byte chunks per 32-value block
    const uint32_t lane = threadIdx.x;

    const uint4    * qsp = reinterpret_cast<const uint4 *>(mats.w[m]);
    const uint16_t * dp  = reinterpret_cast<const uint16_t *>(mats.w[m] + g.dplane_off);
    const uint4    * x4  = reinterpret_cast<const uint4 *>(xq);

    size_t rq[R];
    size_t rd[R];
    float  acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        rq[r]  = (size_t) row * g.rs_u4;
        rd[r]  = (size_t) row * g.n_sub;
        acc[r] = 0.0f;
    }

    for (uint32_t sb0 = lane; sb0 < g.n_sub; sb0 += 64 * U) {
        // all U x R weight loads go out before any arithmetic; out-of-range columns re-read sb0 and are skipped
        uint4    q[U][R][CH];
        uint16_t d[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t sb = sb0 + 64 * u < g.n_sub ? sb0 + 64 * u : sb0;
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int c = 0; c < CH; ++c) {
                    q[u][r][c] = qsp[rq[r] + CH * sb + c];
                }
                d[u][r] = dp[rd[r] + sb];
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t sb = sb0 + 64 * u;
            if (u > 0 && sb >= g.n_sub) {
                break;
            }
            const uint4  x0 = x4[2 * sb];
            const uint4  x1 = x4[2 * sb + 1];
            const float2 ds = __half22float2(xds[sb]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float dw = __half2float(*reinterpret_cast<const __half *>(&d[u][r]));
                int s = 0;
                if constexpr (WT == GGML_TYPE_Q8_0) {
                    s = ggml_cuda_dp4a((int) q[u][r][0].x, (int) x0.x, s);
                    s = ggml_cuda_dp4a((int) q[u][r][0].y, (int) x0.y, s);
                    s = ggml_cuda_dp4a((int) q[u][r][0].z, (int) x0.z, s);
                    s = ggml_cuda_dp4a((int) q[u][r][0].w, (int) x0.w, s);
                    s = ggml_cuda_dp4a((int) q[u][r][1].x, (int) x1.x, s);
                    s = ggml_cuda_dp4a((int) q[u][r][1].y, (int) x1.y, s);
                    s = ggml_cuda_dp4a((int) q[u][r][1].z, (int) x1.z, s);
                    s = ggml_cuda_dp4a((int) q[u][r][1].w, (int) x1.w, s);
                    acc[r] += dw * ds.x * (float) s;
                } else {
                    const uint32_t mk = 0x0F0F0F0Fu;
                    s = ggml_cuda_dp4a((int) (q[u][r][0].x & mk),        (int) x0.x, s);
                    s = ggml_cuda_dp4a((int) (q[u][r][0].y & mk),        (int) x0.y, s);
                    s = ggml_cuda_dp4a((int) (q[u][r][0].z & mk),        (int) x0.z, s);
                    s = ggml_cuda_dp4a((int) (q[u][r][0].w & mk),        (int) x0.w, s);
                    s = ggml_cuda_dp4a((int) ((q[u][r][0].x >> 4) & mk), (int) x1.x, s);
                    s = ggml_cuda_dp4a((int) ((q[u][r][0].y >> 4) & mk), (int) x1.y, s);
                    s = ggml_cuda_dp4a((int) ((q[u][r][0].z >> 4) & mk), (int) x1.z, s);
                    s = ggml_cuda_dp4a((int) ((q[u][r][0].w >> 4) & mk), (int) x1.w, s);
                    acc[r] += dw * (ds.x * (float) s - 8.0f * ds.y);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = warp_reduce_sum<64>(acc[r]);
    }
    if (lane == 0) {
        float * dst = mats.dst[m];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < ne01) {
                dst[row0 + r] = acc[r];
            }
        }
    }
#else
    GGML_UNUSED_VARS(mats, xq, xds, ne00);
    NO_DEVICE_CODE;
#endif
}

// Q8_0: one lane per 16-byte CHUNK (half a block), so consecutive lanes read consecutive bytes exactly as in
// the Q4_0 path; lanes 2k and 2k+1 share block k's scale. Same matrix grouping as rp_q4_0_mmv.
template <int R, int U>
static __global__ void __launch_bounds__(256) rp_q8_0_mmv(
        const rp_q4_mats mats, const int8_t * __restrict__ xq, const half2 * __restrict__ xds, const uint32_t ne00) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    const uint32_t wave = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
    int m = 0;
#pragma unroll
    for (int k = 0; k < RP_Q4_MAX_MATS - 1; ++k) {
        m += (k < mats.n - 1 && wave >= mats.wave_end[k]) ? 1 : 0;
    }
    if (wave >= mats.wave_end[m]) {
        return;
    }
    const uint32_t ne01 = mats.ne01[m];
    const uint32_t row0 = (wave - (m > 0 ? mats.wave_end[m - 1] : 0)) * R;

    const rp_traits<GGML_TYPE_Q8_0>::geom g(ne00, ne01);
    const uint32_t n_ch = 2 * g.n_sub;
    const uint32_t lane = threadIdx.x;

    const uint4    * qsp = reinterpret_cast<const uint4 *>(mats.w[m]);
    const uint16_t * dp  = reinterpret_cast<const uint16_t *>(mats.w[m] + g.dplane_off);
    const uint4    * x4  = reinterpret_cast<const uint4 *>(xq);

    size_t rq[R];
    size_t rd[R];
    float  acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        rq[r]  = (size_t) row * g.rs_u4;
        rd[r]  = (size_t) row * g.n_sub;
        acc[r] = 0.0f;
    }

    for (uint32_t c0 = lane; c0 < n_ch; c0 += 64 * U) {
        uint4    q[U][R];
        uint16_t d[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t c = c0 + 64 * u < n_ch ? c0 + 64 * u : c0;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q[u][r] = qsp[rq[r] + c];
                d[u][r] = dp[rd[r] + (c >> 1)];
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t c = c0 + 64 * u;
            if (u > 0 && c >= n_ch) {
                break;
            }
            const uint4 x  = x4[c];
            const float dx = __low2float(xds[c >> 1]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int s = 0;
                s = ggml_cuda_dp4a((int) q[u][r].x, (int) x.x, s);
                s = ggml_cuda_dp4a((int) q[u][r].y, (int) x.y, s);
                s = ggml_cuda_dp4a((int) q[u][r].z, (int) x.z, s);
                s = ggml_cuda_dp4a((int) q[u][r].w, (int) x.w, s);
                acc[r] += __half2float(*reinterpret_cast<const __half *>(&d[u][r])) * dx * (float) s;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = warp_reduce_sum<64>(acc[r]);
    }
    if (lane == 0) {
        float * dst = mats.dst[m];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < ne01) {
                dst[row0 + r] = acc[r];
            }
        }
    }
#else
    GGML_UNUSED_VARS(mats, xq, xds, ne00);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_rp_q4_0_mmv_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_Q4_MMV", 1) != 0;
    return on;
}

bool ggml_cuda_rp_q4_0_multi_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_Q4_MULTI", 1) != 0;
    return on && ggml_cuda_rp_q4_0_mmv_enabled();
}

// a repacked Q4_0/Q8_0 weight times a single F32 token: what rp_q4_0_mmv computes
bool ggml_cuda_rp_q4_0_mmv_supported(const ggml_tensor * mm) {
    if (mm->op != GGML_OP_MUL_MAT || !ggml_cuda_rp_q4_0_mmv_enabled()) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    static const bool q8 = rp_q4_env("GGML_CUDA_RP_Q8_MMV", 1) != 0;
    return (src0->type == GGML_TYPE_Q4_0 || (q8 && src0->type == GGML_TYPE_Q8_0)) &&
           src0->view_src == nullptr && src0->ne[2] == 1 && src0->ne[3] == 1 &&
           ggml_cuda_repack_mul_mat_should_fire(src0) &&
           src1->type == GGML_TYPE_F32 && src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           src1->nb[0] == sizeof(float) && mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm);
}

// Single-entry cache of the quantized activation, valid within one graph pass: q/k/v and gate/up read the same
// src1, so it is quantized once. The buffer is allocated once outside stream capture and never moved, so a
// captured HIP graph keeps pointing at valid memory. Keyed like the mmvq q8_1 cache (same pass counter).
uint64_t ggml_cuda_mmvq_q8_cache_gen(int device);
struct rp_q4_xcache {
    const ggml_tensor * t = nullptr; const void * data = nullptr; int64_t ne0 = 0; uint64_t gen = 0;
    char * buf = nullptr; size_t cap = 0;
};
static rp_q4_xcache g_rp_q4_xcache[GGML_CUDA_MAX_DEVICES];

static bool rp_q4_capturing(cudaStream_t stream) {
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(stream, &st) == hipSuccess && st != hipStreamCaptureStatusNone;
}

void ggml_cuda_rp_q4_0_mmv_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, const int n) {
    GGML_ASSERT(n >= 1 && n <= RP_Q4_MAX_MATS);
    const ggml_tensor * src1 = mms[0]->src[1];
    const int64_t       ne00 = mms[0]->src[0]->ne[0];
    cudaStream_t stream = ctx.stream();

    // quantize the activation once (or reuse it from an earlier call in this pass)
    static const bool use_cache = rp_q4_env("GGML_CUDA_RP_Q4_XCACHE", 1) != 0;
    const size_t xbytes = ne00 + (ne00 / 32) * sizeof(half2);
    rp_q4_xcache & c = g_rp_q4_xcache[ctx.device];
    if (use_cache && c.buf == nullptr && !rp_q4_capturing(stream)) {
        c.cap = (size_t) 4 << 20;
        if (cudaMalloc((void **) &c.buf, c.cap) != cudaSuccess) {
            (void) cudaGetLastError();
            c.buf = nullptr;
            c.cap = 0;
        }
    }
    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb;
    bool   hit = false;
    if (use_cache && c.buf != nullptr && xbytes <= c.cap) {
        const uint64_t gen = ggml_cuda_mmvq_q8_cache_gen(ctx.device);
        hit = c.t == src1 && c.data == src1->data && c.ne0 == ne00 && c.gen == gen;
        c.t = src1; c.data = src1->data; c.ne0 = ne00; c.gen = gen;
        xb = c.buf;
    } else {
        xb = xown.alloc(xbytes);
    }
    int8_t * xq  = (int8_t *) xb;
    half2  * xds = (half2 *) (xb + ne00);
    if (!hit) {
        rp_q4_0_quantize_x<<<(ne00 + 255) / 256, 256, 0, stream>>>((const float *) src1->data, xq, xds, (int) ne00);
    }

    constexpr int R = 2;
    constexpr int W = 4;   // waves per workgroup
    static const int U = rp_q4_env("GGML_CUDA_RP_Q4_UNROLL", 2);
    rp_q4_mats mats = {};
    uint32_t waves = 0;
    for (int k = 0; k < n; ++k) {
        GGML_ASSERT(mms[k]->src[0]->ne[0] == ne00 && mms[k]->src[1] == src1 && mms[k]->src[0]->type == mms[0]->src[0]->type);
        mats.w[k]    = (const uint8_t *) mms[k]->src[0]->data;
        mats.dst[k]  = (float *) mms[k]->data;
        mats.ne01[k] = (uint32_t) mms[k]->src[0]->ne[1];
        waves       += (mats.ne01[k] + R - 1) / R;
        mats.wave_end[k] = waves;
    }
    mats.n = n;
    const dim3 grid((waves + W - 1) / W, 1, 1);
    if (mms[0]->src[0]->type == GGML_TYPE_Q8_0) {
        static const int U8 = rp_q4_env("GGML_CUDA_RP_Q8_UNROLL", 4);
        if (U8 == 8) {
            rp_q8_0_mmv<R, 8><<<grid, dim3(64, W, 1), 0, stream>>>(mats, xq, xds, (uint32_t) ne00);
        } else if (U8 == 4) {
            rp_q8_0_mmv<R, 4><<<grid, dim3(64, W, 1), 0, stream>>>(mats, xq, xds, (uint32_t) ne00);
        } else if (U8 == 2) {
            rp_q8_0_mmv<R, 2><<<grid, dim3(64, W, 1), 0, stream>>>(mats, xq, xds, (uint32_t) ne00);
        } else {
            rp_q8_0_mmv<R, 1><<<grid, dim3(64, W, 1), 0, stream>>>(mats, xq, xds, (uint32_t) ne00);
        }
    } else if (U == 2) {
        rp_q4_0_mmv<GGML_TYPE_Q4_0, R, 2><<<grid, dim3(64, W, 1), 0, stream>>>(mats, xq, xds, (uint32_t) ne00);
    } else {
        rp_q4_0_mmv<GGML_TYPE_Q4_0, R, 1><<<grid, dim3(64, W, 1), 0, stream>>>(mats, xq, xds, (uint32_t) ne00);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_rp_q4_0_mmv(ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
    ggml_cuda_rp_q4_0_mmv_multi(ctx, &mm, 1);
}
