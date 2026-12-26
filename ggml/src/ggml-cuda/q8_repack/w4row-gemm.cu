// W4-row integer GEMM for gfx906 prefill.
//
// A W4-row file (rotated GPTQ weights, one scale per row, stored in the Q4_0 container) needs no per-32 float
// rescale: with one scale per activation token as well, y[t][n] = d_n * s_t * sum_k q_w * q_a and the int32 sum
// runs over the whole row. Activations are quantized per token to int8 (A8) or, opt-in, int4 (A4, v_dot8).
//
// Layouts:
//   weights : the repacked Q4_0 nibble plane, one row per lane (row n reads its own 16-byte sub-blocks in order);
//             byte m of a sub-block holds element m (low nibble) and m + 16 (high nibble), unsigned with offset 8
//   A8      : dwords [(tile * K/4 + kw) * TJ + j], natural element order, token t = tile * TJ + j
//   A4      : dwords [(tile * K/8 + kw) * TJ + j]; dword kw = 4 * sb + x packs elements 32 sb + 4 x + i (nibble 2 i)
//             and 32 sb + 16 + 4 x + i (nibble 2 i + 1), i = 0..3: the same nibble order as weight dword x of
//             sub-block sb, so a weight dword XOR 0x88888888 (q - 8 as signed nibbles) feeds v_dot8 directly
//   as      : per-token float scale
// Activations are wave-uniform (scalar loads); each lane accumulates RI rows x TJ tokens in registers.
//
// Env: GGML_CUDA_W4ROW_GEMM (default 1) runs W4-row tensors through the A8 path; 0 = the per-32 MMQ path.
// GGML_CUDA_A4 (opt-in, costs quality): 1 = A4 on the FFN gate/up projections, 2 = A4 on everything but ffn_down.
// GGML_CUDA_A4_KEEP overrides which tensors stay A8: a comma list of name substrings (level 1 default
// "ffn_down,attn_", level 2 "ffn_down"; empty = none). GGML_CUDA_A4_CLIP (default 0.7) scales the per-token A4 range: s = clip * max|x| / 7.
// GGML_CUDA_W4ROW_MIN_TOK (default 32): smaller batches keep the old path. GGML_CUDA_W4ROW_TILE: see the dispatch.
#include "repack.cuh"
#include "repack-common.cuh"
#include "../mmq.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <map>
#include <string>
#include <tuple>
#include <vector>

struct w4row_cfg {
    int   gemm;
    int   a4;
    std::vector<std::string> a8_keep;
    float clip;
    int   min_tok;
};

static const w4row_cfg & w4row_get() {
    static const w4row_cfg c = [] {
        auto ei = [](const char * n, int d) { const char * e = getenv(n); return e ? atoi(e) : d; };
        auto ef = [](const char * n, float d) { const char * e = getenv(n); return e ? (float) atof(e) : d; };
        w4row_cfg r;
        r.a4      = ei("GGML_CUDA_A4", 0);
        r.gemm    = ei("GGML_CUDA_W4ROW_GEMM", 1) || r.a4;
        {
            const char * e = getenv("GGML_CUDA_A4_KEEP");
            std::string v = e ? e : (r.a4 >= 2 ? "ffn_down" : "ffn_down,attn_");
            size_t p = 0;
            while (p <= v.size()) {
                const size_t q = v.find(',', p);
                const std::string tok = v.substr(p, q == std::string::npos ? std::string::npos : q - p);
                if (!tok.empty()) {
                    r.a8_keep.push_back(tok);
                }
                if (q == std::string::npos) {
                    break;
                }
                p = q + 1;
            }
        }
        r.clip    = ef("GGML_CUDA_A4_CLIP", 0.7f);
        r.min_tok = ei("GGML_CUDA_W4ROW_MIN_TOK", 32);
        return r;
    }();
    return c;
}

// One 256-thread block per token column (padded tokens get zeros).
template <int BITS, int TJQ>
static __global__ void __launch_bounds__(256) w4row_quant(const float * __restrict__ x, const int64_t s1,
        const int K, const int T, uint32_t * __restrict__ A, float * __restrict__ as, const float clip) {
    constexpr int EPD  = BITS == 8 ? 4 : 8;
    constexpr int QMAX = BITS == 8 ? 127 : 7;
    const int t    = blockIdx.x;
    const int tile = t / TJQ;
    const int j    = t % TJQ;
    const int KW   = K / EPD;
    uint32_t * __restrict__ ab = A + (size_t) tile * KW * TJQ + j;
    if (t >= T) {
        for (int kw = threadIdx.x; kw < KW; kw += 256) {
            ab[(size_t) kw * TJQ] = 0;
        }
        if (threadIdx.x == 0) {
            as[t] = 0.0f;
        }
        return;
    }
    const float * __restrict__ xr = x + (size_t) t * s1;

    float m = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        m = fmaxf(m, fabsf(xr[k]));
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor(m, o, 64));
    }
    __shared__ float sm[4];
    if ((threadIdx.x & 63) == 0) {
        sm[threadIdx.x >> 6] = m;
    }
    __syncthreads();
    m = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));

    const float s = m * clip / QMAX;
    if (threadIdx.x == 0) {
        as[t] = s;
    }
    auto q = [&](const float v) -> int {
        return s > 0.0f ? (int) fminf(fmaxf(rintf(v / s), (float) (-QMAX - 1)), (float) QMAX) : 0;
    };
    for (int kw = threadIdx.x; kw < KW; kw += 256) {
        uint32_t d = 0;
        if (BITS == 8) {
            const float4 v = reinterpret_cast<const float4 *>(xr)[kw];
            d = (uint32_t) (q(v.x) & 0xFF) | ((uint32_t) (q(v.y) & 0xFF) << 8) |
                ((uint32_t) (q(v.z) & 0xFF) << 16) | ((uint32_t) (q(v.w) & 0xFF) << 24);
        } else {
            const int sb = kw >> 2;
            const int xx = kw & 3;
            const float4 lo = reinterpret_cast<const float4 *>(xr + 32 * sb + 4 * xx)[0];
            const float4 hi = reinterpret_cast<const float4 *>(xr + 32 * sb + 16 + 4 * xx)[0];
            d = (uint32_t) (q(lo.x) & 0xF)         | ((uint32_t) (q(hi.x) & 0xF) << 4)  |
                ((uint32_t) (q(lo.y) & 0xF) << 8)  | ((uint32_t) (q(hi.y) & 0xF) << 12) |
                ((uint32_t) (q(lo.z) & 0xF) << 16) | ((uint32_t) (q(hi.z) & 0xF) << 20) |
                ((uint32_t) (q(lo.w) & 0xF) << 24) | ((uint32_t) (q(hi.w) & 0xF) << 28);
        }
        ab[(size_t) kw * TJQ] = d;
    }
}

static __device__ __forceinline__ uint32_t w4r_comp(const uint4 & v, const int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Grid: x = token tiles (fastest, so co-resident waves share weight rows in L2), y = row blocks of RI * 64.
template <int BITS, int RI, int TJ, bool IL>
static __global__ void __launch_bounds__(64) w4row_gemm_k(const uint8_t * __restrict__ w, const uint4 * __restrict__ wil,
        const uint32_t * __restrict__ A, const float * __restrict__ as, float * __restrict__ y,
        const uint32_t ne0, const uint32_t ne1, const uint32_t T, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int DPS = BITS == 8 ? 8 : 4;   // activation dwords per 32-element sub-block and token
    const uint32_t lane = threadIdx.x;
    const uint32_t tile = blockIdx.x;
    const uint32_t rblk = blockIdx.y;
    const typename rp_traits<GGML_TYPE_Q4_0>::geom g(ne0, ne1);
    const uint32_t n_sub = g.n_sub;
    const uint32_t * __restrict__ ab = A + (size_t) tile * n_sub * DPS * TJ;

    // IL: interleaved copy [((rblk * n_sub + sb) * RI + r) * 64 + lane], one coalesced 1 KiB load per row group
    const uint4 * __restrict__ qp[RI];
    const uint4 * __restrict__ ilb = wil + (size_t) rblk * n_sub * RI * 64 + lane;
#pragma unroll
    for (int r = 0; r < RI; ++r) {
        const uint32_t row  = (rblk * RI + r) * 64 + lane;
        const uint32_t wrow = row < ne1 ? row : ne1 - 1;
        qp[r] = reinterpret_cast<const uint4 *>(w) + (size_t) wrow * g.rs_u4;
    }
    auto ldw = [&](const int r, const uint32_t sb) -> uint4 {
        return IL ? ilb[((size_t) sb * RI + r) * 64] : qp[r][sb];
    };

    int acc[RI][TJ];
#pragma unroll
    for (int r = 0; r < RI; ++r) {
#pragma unroll
        for (int j = 0; j < TJ; ++j) {
            acc[r][j] = 0;
        }
    }

    uint4 wn[RI];
#pragma unroll
    for (int r = 0; r < RI; ++r) {
        wn[r] = ldw(r, 0);
    }
    for (uint32_t sb = 0; sb < n_sub; ++sb) {
        const uint32_t sn = sb + 1 < n_sub ? sb + 1 : sb;
        uint4 wv[RI];
#pragma unroll
        for (int r = 0; r < RI; ++r) {
            wv[r] = wn[r];
            wn[r] = ldw(r, sn);
        }
        if (BITS == 4) {
#pragma unroll
            for (int r = 0; r < RI; ++r) {
                wv[r].x ^= 0x88888888u; wv[r].y ^= 0x88888888u; wv[r].z ^= 0x88888888u; wv[r].w ^= 0x88888888u;
            }
#pragma unroll
            for (int qd = 0; qd < 4; ++qd) {
                const uint32_t * __restrict__ aq = ab + ((size_t) sb * 4 + qd) * TJ;
                uint32_t av[TJ];
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    av[j] = aq[j];
                }
#pragma unroll
                for (int r = 0; r < RI; ++r) {
                    const uint32_t wd = w4r_comp(wv[r], qd);
#pragma unroll
                    for (int j = 0; j < TJ; ++j) {
                        acc[r][j] = __builtin_amdgcn_sdot8((int) wd, (int) av[j], acc[r][j], false);
                    }
                }
            }
        } else {
            uint4 lo[RI], hi[RI];
#pragma unroll
            for (int r = 0; r < RI; ++r) {
                rp_q40_expand(wv[r], lo[r], hi[r]);
            }
#pragma unroll
            for (int qd = 0; qd < 8; ++qd) {
                const uint32_t * __restrict__ aq = ab + ((size_t) sb * 8 + qd) * TJ;
                uint32_t av[TJ];
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    av[j] = aq[j];
                }
#pragma unroll
                for (int r = 0; r < RI; ++r) {
                    const uint32_t wd = qd < 4 ? w4r_comp(lo[r], qd) : w4r_comp(hi[r], qd - 4);
#pragma unroll
                    for (int j = 0; j < TJ; ++j) {
                        acc[r][j] = __builtin_amdgcn_sdot4((int) wd, (int) av[j], acc[r][j], false);
                    }
                }
            }
        }
    }

    const uint16_t * __restrict__ dp = reinterpret_cast<const uint16_t *>(w + g.dplane_off);
#pragma unroll
    for (int r = 0; r < RI; ++r) {
        const uint32_t row = (rblk * RI + r) * 64 + lane;
        if (row < ne1) {
            const float d = rp_traits<GGML_TYPE_Q4_0>::scale(dp[(size_t) row * n_sub]);
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                const uint32_t t = tile * TJ + j;
                if (t < T) {
                    y[(size_t) t * dst_s1 + row] = (float) acc[r][j] * (d * as[t]);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, wil, A, as, y, ne0, ne1, T, dst_s1);
    NO_DEVICE_CODE;
#endif
}

template <int RI>
static __global__ void w4row_interleave(const uint8_t * __restrict__ w, uint4 * __restrict__ dst,
        const uint32_t ne0, const uint32_t ne1, const size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const typename rp_traits<GGML_TYPE_Q4_0>::geom g(ne0, ne1);
    const uint32_t lane = i % 64;
    const uint32_t r    = (i / 64) % RI;
    const size_t   q    = i / (64 * RI);
    const uint32_t sb   = q % g.n_sub;
    const uint32_t rblk = q / g.n_sub;
    const uint32_t row  = (rblk * RI + r) * 64 + lane;
    dst[i] = row < ne1 ? reinterpret_cast<const uint4 *>(w)[(size_t) row * g.rs_u4 + sb] : make_uint4(0, 0, 0, 0);
}

// Interleaved weight copies (one per weight tensor and row grouping RI), made on first use: about the size of the
// tensor's nibbles again. Freed with the weight buffer (ggml_cuda_w4row_purge), so a later model at the same
// address never sees a stale copy.
static std::mutex                                              s_il_mutex;
static std::map<std::tuple<int, const void *, int>, uint4 *>   s_il_cache;

void ggml_cuda_w4row_purge(int device, const void * base, size_t size) {
    std::lock_guard<std::mutex> lock(s_il_mutex);
    const char * lo = (const char *) base;
    for (auto it = s_il_cache.begin(); it != s_il_cache.end();) {
        const char * a = (const char *) std::get<1>(it->first);
        if (std::get<0>(it->first) == device && a >= lo && a < lo + size) {
            CUDA_CHECK(cudaFree(it->second));
            it = s_il_cache.erase(it);
        } else {
            ++it;
        }
    }
}
static const uint4 * w4row_il_get(int device, const uint8_t * w, const int ri, const int64_t ne0, const int64_t ne1, cudaStream_t stream) {
    static const bool il_en = [] { const char * e = getenv("GGML_CUDA_W4ROW_IL"); return e == nullptr || atoi(e) != 0; }();
    if (!il_en) {
        return nullptr;
    }
    static const size_t reserve_bytes = [] {
        const char * e = getenv("GGML_CUDA_W4ROW_RESERVE_MB");
        const long mb = e ? atol(e) : 4096;
        return (size_t) (mb > 0 ? mb : 0) << 20;
    }();
    std::lock_guard<std::mutex> lock(s_il_mutex);
    auto & cache = s_il_cache;
    const auto key = std::make_tuple(device, (const void *) w, ri);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    const size_t n = (size_t) ((ne1 + 64 * ri - 1) / (64 * ri)) * (ne0 / 32) * ri * 64;
    const size_t bytes = n * sizeof(uint4);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < bytes + reserve_bytes) {
        static bool s_res_said = false;
        if (!s_res_said) {
            s_res_said = true;
            GGML_LOG_WARN("w4row: preserving %zu MiB free VRAM (need %zu MiB, free %zu MiB), using zero-copy path\n",
                reserve_bytes >> 20, bytes >> 20, free_b >> 20);
        }
        return nullptr;
    }
    uint4 * d = nullptr;
    if (cudaMalloc(&d, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        static bool s_said = false;
        if (!s_said) {
            s_said = true;
            GGML_LOG_WARN("w4row: no VRAM for the interleaved weight copy (%zu MiB), using zero-copy path\n",
                bytes >> 20);
        }
        return nullptr;
    }
    const unsigned nb = (unsigned) ((n + 255) / 256);
    switch (ri) {
        case 1: w4row_interleave<1><<<nb, 256, 0, stream>>>(w, d, (uint32_t) ne0, (uint32_t) ne1, n); break;
        case 2: w4row_interleave<2><<<nb, 256, 0, stream>>>(w, d, (uint32_t) ne0, (uint32_t) ne1, n); break;
        case 4: w4row_interleave<4><<<nb, 256, 0, stream>>>(w, d, (uint32_t) ne0, (uint32_t) ne1, n); break;
        default: GGML_ABORT("w4row: bad RI");
    }
    CUDA_CHECK(cudaGetLastError());
    cache[key] = d;
    return d;
}

template <int BITS, int RI, int TJ>
static bool w4row_launch(ggml_backend_cuda_context & ctx, const uint8_t * w, const ggml_tensor * src1,
        const float * x, const int64_t s11,
        float * y, const int64_t ne00, const int64_t ne01, const int64_t ne11, const uint32_t dst_s1, const float clip) {
    cudaStream_t stream = ctx.stream();
    const uint4 * wil = w4row_il_get(ctx.device, w, RI, ne00, ne01, stream);
    const int64_t T_pad = (ne11 + TJ - 1) / TJ * TJ;
    const size_t  bytes_A  = (size_t) T_pad * (size_t) (ne00 / (BITS == 8 ? 4 : 8)) * sizeof(uint32_t);
    const size_t  bytes_as = (size_t) T_pad * sizeof(float);
    const size_t  bytes    = bytes_A + bytes_as;

    ggml_cuda_pool_alloc<char> own;
    bool hit = false;
    const int variant = (BITS == 8 ? 103 : 104) * 64 + TJ;
    const int64_t clip_key = (int64_t) (clip * 10000.0f + 0.5f);
    char * buf = ggml_cuda_q8_1_cache_acquire(ctx, src1, variant, ne00, s11, ne11, clip_key, bytes, hit);
    if (buf == nullptr) {
        buf = own.alloc(ctx.pool(), bytes);
    }
    uint32_t * A  = reinterpret_cast<uint32_t *>(buf);
    float    * as = reinterpret_cast<float *>(buf + bytes_A);
    if (!hit) {
        w4row_quant<BITS, TJ><<<(unsigned) T_pad, 256, 0, stream>>>(x, s11, (int) ne00, (int) ne11, A, as, clip);
    }
    const dim3 grid((unsigned) (T_pad / TJ), (unsigned) ((ne01 + 64 * RI - 1) / (64 * RI)), 1);
    if (wil != nullptr) {
        w4row_gemm_k<BITS, RI, TJ, true><<<grid, 64, 0, stream>>>(w, wil, A, as, y,
            (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, dst_s1);
    } else {
        w4row_gemm_k<BITS, RI, TJ, false><<<grid, 64, 0, stream>>>(w, nullptr, A, as, y,
            (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, dst_s1);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_w4row_gemm_enabled() {
    return w4row_get().gemm != 0;
}

bool ggml_cuda_w4row_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const uint8_t * w,
        const ggml_tensor * src1, ggml_tensor * dst) {
    const w4row_cfg & c = w4row_get();
    if (!c.gemm || src0->type != GGML_TYPE_Q4_0 || src0->ne[2] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (ne11 < c.min_tok || ne00 % 32 != 0 || !ggml_cuda_repack_is_rowscale(src0)) {
        return false;
    }
    static std::once_flag s_said;
    std::call_once(s_said, [&] {
        std::string keep;
        for (const auto & k : c.a8_keep) {
            keep += (keep.empty() ? "" : ",") + k;
        }
        GGML_LOG_WARN("w4row: integer GEMM for W4-row tensors (A%d, clip %.2f, A8 kept for [%s], from %d tokens)\n",
            c.a4 ? 4 : 8, c.clip, c.a4 ? keep.c_str() : "all", c.min_tok);
    });
    bool a4 = c.a4 != 0;
    for (const auto & k : c.a8_keep) {
        if (a4 && strstr(src0->name, k.c_str()) != nullptr) {
            a4 = false;
        }
    }
    // GGML_CUDA_W4ROW_TILE = RI * 100 + TJ (rows per lane x 64, tokens per tile)
    static const int tile = [] { const char * e = getenv("GGML_CUDA_W4ROW_TILE"); return e ? atoi(e) : 216; }();
    const int64_t  s11    = src1->nb[1] / sizeof(float);
    const uint32_t dst_s1 = dst->nb[1] / sizeof(float);
    const float  * x      = (const float *) src1->data;
    float        * y      = (float *) dst->data;
#define W4R_CASE(RI_, TJ_) case RI_ * 100 + TJ_: \
        return a4 ? w4row_launch<4, RI_, TJ_>(ctx, w, src1, x, s11, y, ne00, ne01, ne11, dst_s1, c.clip) \
                  : w4row_launch<8, RI_, TJ_>(ctx, w, src1, x, s11, y, ne00, ne01, ne11, dst_s1, 1.0f);
    switch (tile) {
        W4R_CASE(1, 16)
        W4R_CASE(1, 32)
        W4R_CASE(2, 8)
        W4R_CASE(2, 32)
        W4R_CASE(4, 8)
        W4R_CASE(4, 16)
        default: W4R_CASE(2, 16)
    }
#undef W4R_CASE
}

// ---- W3P2 (Planar 3-bit, 8-entry LUT via v_perm_b32) prefill GEMM -----------
// Row-local 128-weight chunks (3 x uint4 = 48 B) + cached per-token A8 activations.
// Supports scale_mode 0 (per-row, whole-row int32 acc), 1 (per-64), and 2 (per-32), all at RI=2, TJ=16.
template <int RI, int TJ, bool IL, int SM>
static __global__ void __launch_bounds__(64) w3p2_gemm_k(
        const uint8_t * __restrict__ w, const uint4 * __restrict__ wil,
        const rp_w3p2_info info, const uint32_t * __restrict__ A, const float * __restrict__ as,
        float * __restrict__ y, const uint32_t ne0, const uint32_t ne1, const uint32_t T, const uint32_t dst_s1) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    const uint32_t lane    = threadIdx.x;
    const uint32_t tile    = blockIdx.x;
    const uint32_t rblk    = blockIdx.y;
    const uint32_t n_ch128 = ne0 >> 7;   // 128 weights = 32 A8 dwords
    const uint32_t * __restrict__ ab = A + (size_t) tile * n_ch128 * 32 * TJ;

    const uint4    * __restrict__ qp[RI];
    const uint16_t * __restrict__ dp16 = reinterpret_cast<const uint16_t *>(w + info.d_off);
    const uint32_t * __restrict__ dp32 = reinterpret_cast<const uint32_t *>(w + info.d_off);
    const uint2    * __restrict__ dp64 = reinterpret_cast<const uint2 *>(w + info.d_off);
    // IL layout: 3 contiguous uint4 planes per (c, r): [(((rblk * n_ch128 + c) * RI + r) * 3 + p) * 64 + lane]
    const uint4    * __restrict__ ilb = wil + (size_t) rblk * n_ch128 * RI * 3 * 64 + lane;
    uint32_t rows[RI];
#pragma unroll
    for (int r = 0; r < RI; ++r) {
        const uint32_t row  = (rblk * RI + r) * 64 + lane;
        const uint32_t wrow = row < ne1 ? row : ne1 - 1;
        rows[r] = wrow;
        qp[r]   = reinterpret_cast<const uint4 *>(w) + (size_t) wrow * info.rs_u4;
    }
    auto ldu = [&](const int r, const uint32_t c, const int p) -> uint4 {
        return IL ? ilb[(((size_t) c * RI + r) * 3 + p) * 64] : qp[r][c + (size_t) p * n_ch128];
    };

    int   iacc[SM == 0 ? RI : 1][SM == 0 ? TJ : 1];
    float facc[SM != 0 ? RI : 1][SM != 0 ? TJ : 1];
    if constexpr (SM == 0) {
#pragma unroll
        for (int r = 0; r < RI; ++r) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) { iacc[r][j] = 0; }
        }
    } else {
#pragma unroll
        for (int r = 0; r < RI; ++r) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) { facc[r][j] = 0.0f; }
        }
    }

    auto dot_quarter = [&](const uint32_t c, const int qid, const uint32_t qa[RI], const uint32_t qb[RI],
            const uint32_t qh[RI], const float dw[RI]) {
        uint4 lo[RI], hi[RI];
#pragma unroll
        for (int r = 0; r < RI; ++r) {
            rp_w3p2_expand32(qa[r], qb[r], qh[r], info.lut_hi, info.lut_lo, lo[r], hi[r]);
        }
        if constexpr (SM == 0) {
#pragma unroll
            for (int qd = 0; qd < 8; ++qd) {
                const uint32_t * __restrict__ aq = ab + ((size_t) c * 32 + qid * 8 + qd) * TJ;
                uint32_t av[TJ];
#pragma unroll
                for (int j = 0; j < TJ; ++j) { av[j] = aq[j]; }
#pragma unroll
                for (int r = 0; r < RI; ++r) {
                    const uint32_t wd = qd < 4 ? w4r_comp(lo[r], qd) : w4r_comp(hi[r], qd - 4);
#pragma unroll
                    for (int j = 0; j < TJ; ++j) {
                        iacc[r][j] = __builtin_amdgcn_sdot4((int) wd, (int) av[j], iacc[r][j], false);
                    }
                }
            }
        } else {
            int sq[RI][TJ];
#pragma unroll
            for (int r = 0; r < RI; ++r) {
#pragma unroll
                for (int j = 0; j < TJ; ++j) { sq[r][j] = 0; }
            }
#pragma unroll
            for (int qd = 0; qd < 8; ++qd) {
                const uint32_t * __restrict__ aq = ab + ((size_t) c * 32 + qid * 8 + qd) * TJ;
                uint32_t av[TJ];
#pragma unroll
                for (int j = 0; j < TJ; ++j) { av[j] = aq[j]; }
#pragma unroll
                for (int r = 0; r < RI; ++r) {
                    const uint32_t wd = qd < 4 ? w4r_comp(lo[r], qd) : w4r_comp(hi[r], qd - 4);
#pragma unroll
                    for (int j = 0; j < TJ; ++j) {
                        sq[r][j] = __builtin_amdgcn_sdot4((int) wd, (int) av[j], sq[r][j], false);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RI; ++r) {
#pragma unroll
                for (int j = 0; j < TJ; ++j) { facc[r][j] += dw[r] * (float) sq[r][j]; }
            }
        }
    };

    for (uint32_t c = 0; c < n_ch128; ++c) {
        uint4 u0[RI], u1[RI], u2[RI];
        uint32_t dh2[RI];
        uint2    dh4[RI];
#pragma unroll
        for (int r = 0; r < RI; ++r) {
            u0[r] = ldu(r, c, 0);
            u1[r] = ldu(r, c, 1);
            u2[r] = ldu(r, c, 2);
            if constexpr (SM == 1) { dh2[r] = dp32[(size_t) rows[r] * n_ch128 + c]; }
            else if constexpr (SM == 2) { dh4[r] = dp64[(size_t) rows[r] * n_ch128 + c]; }
        }
        uint32_t qa[RI], qb[RI], qh[RI];
        float    dw[RI];
#pragma unroll
        for (int r = 0; r < RI; ++r) {
            qa[r] = u0[r].x; qb[r] = u0[r].y; qh[r] = u2[r].x;
            dw[r] = SM == 1 ? __low2float(*reinterpret_cast<const half2 *>(&dh2[r]))
                  : SM == 2 ? __low2float(*reinterpret_cast<const half2 *>(&dh4[r].x)) : 1.0f;
        }
        dot_quarter(c, 0, qa, qb, qh, dw);
#pragma unroll
        for (int r = 0; r < RI; ++r) {
            qa[r] = u0[r].z; qb[r] = u0[r].w; qh[r] = u2[r].y;
            dw[r] = SM == 1 ? __low2float(*reinterpret_cast<const half2 *>(&dh2[r]))
                  : SM == 2 ? __high2float(*reinterpret_cast<const half2 *>(&dh4[r].x)) : 1.0f;
        }
        dot_quarter(c, 1, qa, qb, qh, dw);
#pragma unroll
        for (int r = 0; r < RI; ++r) {
            qa[r] = u1[r].x; qb[r] = u1[r].y; qh[r] = u2[r].z;
            dw[r] = SM == 1 ? __high2float(*reinterpret_cast<const half2 *>(&dh2[r]))
                  : SM == 2 ? __low2float(*reinterpret_cast<const half2 *>(&dh4[r].y)) : 1.0f;
        }
        dot_quarter(c, 2, qa, qb, qh, dw);
#pragma unroll
        for (int r = 0; r < RI; ++r) {
            qa[r] = u1[r].z; qb[r] = u1[r].w; qh[r] = u2[r].w;
            dw[r] = SM == 1 ? __high2float(*reinterpret_cast<const half2 *>(&dh2[r]))
                  : SM == 2 ? __high2float(*reinterpret_cast<const half2 *>(&dh4[r].y)) : 1.0f;
        }
        dot_quarter(c, 3, qa, qb, qh, dw);
    }

#pragma unroll
    for (int r = 0; r < RI; ++r) {
        const uint32_t row = (rblk * RI + r) * 64 + lane;
        if (row < ne1) {
            const float d = SM == 0 ? __half2float(*reinterpret_cast<const __half *>(&dp16[row])) : 1.0f;
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                const uint32_t t = tile * TJ + j;
                if (t < T) {
                    const float val = SM == 0 ? ((float) iacc[r][j] * (d * as[t])) : (facc[r][j] * as[t]);
                    y[(size_t) t * dst_s1 + row] = val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, wil, info, A, as, y, ne0, ne1, T, dst_s1);
    NO_DEVICE_CODE;
#endif
}

template <int RI>
static __global__ void w3p2_interleave(const uint8_t * __restrict__ w, uint4 * __restrict__ dst,
        const rp_w3p2_info info, const uint32_t ne0, const uint32_t ne1, const size_t n_u4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_u4) { return; }
    const uint32_t n_ch128 = ne0 >> 7;
    const uint32_t lane    = i % 64;
    const size_t   q0      = i / 64;
    const uint32_t p       = q0 % 3;
    const size_t   q1      = q0 / 3;
    const uint32_t r       = q1 % RI;
    const size_t   q2      = q1 / RI;
    const uint32_t c       = q2 % n_ch128;
    const uint32_t rblk    = q2 / n_ch128;
    const uint32_t row     = (rblk * RI + r) * 64 + lane;
    dst[i] = row < ne1 ? reinterpret_cast<const uint4 *>(w)[(size_t) row * info.rs_u4 + (size_t) p * n_ch128 + c]
                       : make_uint4(0, 0, 0, 0);
}

static const uint4 * w3p2_il_get(int device, const uint8_t * w, const rp_w3p2_info & info, const int ri,
        const int64_t ne0, const int64_t ne1, cudaStream_t stream) {
    static const bool il_en = [] { const char * e = getenv("GGML_CUDA_W4ROW_IL"); return e == nullptr || atoi(e) != 0; }();
    if (!il_en) { return nullptr; }
    static const size_t reserve_bytes = [] {
        const char * e = getenv("GGML_CUDA_W4ROW_RESERVE_MB");
        const long mb = e ? atol(e) : 4096;
        return (size_t) (mb > 0 ? mb : 0) << 20;
    }();
    const size_t n_u4  = (size_t) ((ne1 + 64 * ri - 1) / (64 * ri)) * (ne0 / 128) * ri * 3 * 64;
    const size_t bytes = n_u4 * sizeof(uint4);

    std::lock_guard<std::mutex> lock(s_il_mutex);
    const auto key = std::make_tuple(device, (const void *) w, ri + 100);
    auto it = s_il_cache.find(key);
    if (it != s_il_cache.end()) {
        return it->second;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < bytes + reserve_bytes) {
        return nullptr;
    }
    uint4 * d = nullptr;
    if (cudaMalloc(&d, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    const unsigned nb = (unsigned) ((n_u4 + 255) / 256);
    if (ri == 1) {
        w3p2_interleave<1><<<nb, 256, 0, stream>>>(w, d, info, (uint32_t) ne0, (uint32_t) ne1, n_u4);
    } else {
        w3p2_interleave<2><<<nb, 256, 0, stream>>>(w, d, info, (uint32_t) ne0, (uint32_t) ne1, n_u4);
    }
    CUDA_CHECK(cudaGetLastError());
    s_il_cache[key] = d;
    return d;
}

template <int RI, int TJ, int SM>
static bool w3p2_launch(ggml_backend_cuda_context & ctx, const uint8_t * w, const rp_w3p2_info & info,
        const ggml_tensor * src1, const float * x, const int64_t s11,
        float * y, const int64_t ne00, const int64_t ne01, const int64_t ne11, const uint32_t dst_s1) {
    cudaStream_t stream = ctx.stream();
    const uint4 * wil = w3p2_il_get(ctx.device, w, info, RI, ne00, ne01, stream);

    const int64_t T_pad    = (ne11 + TJ - 1) / TJ * TJ;
    const size_t  bytes_A  = (size_t) T_pad * (size_t) (ne00 / 4) * sizeof(uint32_t);
    const size_t  bytes_as = (size_t) T_pad * sizeof(float);
    const size_t  bytes    = bytes_A + bytes_as;

    ggml_cuda_pool_alloc<char> own;
    bool hit = false;
    const int variant = 103 * 64 + TJ;
    const int64_t clip_key = 10000;
    char * buf = ggml_cuda_q8_1_cache_acquire(ctx, src1, variant, ne00, s11, ne11, clip_key, bytes, hit);
    if (buf == nullptr) {
        buf = own.alloc(ctx.pool(), bytes);
    }
    uint32_t * A  = reinterpret_cast<uint32_t *>(buf);
    float    * as = reinterpret_cast<float *>(buf + bytes_A);
    if (!hit) {
        w4row_quant<8, TJ><<<(unsigned) T_pad, 256, 0, stream>>>(x, s11, (int) ne00, (int) ne11, A, as, 1.0f);
    }
    const dim3 grid((unsigned) (T_pad / TJ), (unsigned) ((ne01 + 64 * RI - 1) / (64 * RI)), 1);
    if (wil != nullptr) {
        w3p2_gemm_k<RI, TJ, true, SM><<<grid, 64, 0, stream>>>(w, wil, info, A, as, y,
            (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, dst_s1);
    } else {
        w3p2_gemm_k<RI, TJ, false, SM><<<grid, 64, 0, stream>>>(w, nullptr, info, A, as, y,
            (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11, dst_s1);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_w3p2_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const uint8_t * w,
        const ggml_tensor * src1, ggml_tensor * dst) {
    rp_w3p2_info info = {};
    if (!ggml_cuda_repack_get_w3p2(src0, info) || src0->ne[2] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t  ne00   = src0->ne[0];
    const int64_t  ne01   = src0->ne[1];
    const int64_t  ne11   = src1->ne[1];
    const int64_t  s11    = src1->nb[1] / sizeof(float);
    const uint32_t dst_s1 = dst->nb[1] / sizeof(float);
    const float  * x      = (const float *) src1->data;
    float        * y      = (float *) dst->data;
    if (info.scale_mode == 0) {
        return w3p2_launch<2, 16, 0>(ctx, w, info, src1, x, s11, y, ne00, ne01, ne11, dst_s1);
    } else if (info.scale_mode == 1) {
        return w3p2_launch<1, 16, 1>(ctx, w, info, src1, x, s11, y, ne00, ne01, ne11, dst_s1);
    } else {
        return w3p2_launch<1, 16, 2>(ctx, w, info, src1, x, s11, y, ne00, ne01, ne11, dst_s1);
    }
}

// ---- W3P2 MoE prefill GEMM (handles n_tokens > 8 routed by expert_bounds) ----
struct w3p2_id_tile {
    int32_t expert;
    int32_t t0;
    int32_t t1;
};

static __global__ void w3p2_id_build_tiles(
        const int32_t * __restrict__ expert_bounds,
        int32_t       * __restrict__ n_tiles_out,
        w3p2_id_tile  * __restrict__ tiles,
        const int                    ne02,
        const int                    tj) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int cur = 0;
    for (int e = 0; e < ne02; ++e) {
        const int b0 = expert_bounds[e];
        const int b1 = expert_bounds[e + 1];
        for (int t = b0; t < b1; t += tj) {
            tiles[cur++] = { e, t, t + tj < b1 ? t + tj : b1 };
        }
    }
    *n_tiles_out = cur;
}

// Quantize n_cols independent F32 activation rows [ne00] into contiguous per-column A8 dwords [n_cols, ne00/4] + scales [n_cols].
static __global__ void __launch_bounds__(256) w3p2_id_quant_cols(
        const float * __restrict__ x, const int64_t s11, const int K, const int n_cols,
        uint32_t * __restrict__ A, float * __restrict__ as) {
    const int col = blockIdx.x;
    if (col >= n_cols) { return; }
    const int tid = threadIdx.x;
    const float * row = x + (size_t) col * s11;
    float mx = 0.0f;
    for (int k = tid; k < K; k += 256) {
        mx = fmaxf(mx, fabsf(row[k]));
    }
    mx = warp_reduce_max(mx);
    __shared__ float sm[4];
    if ((tid & 63) == 0) { sm[tid >> 6] = mx; }
    __syncthreads();
    if (tid < 4) { mx = sm[tid]; }
    if (tid == 0) {
        float m = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        const float s = m > 0.0f ? m / 127.0f : 1.0f;
        sm[0] = s;
        as[col] = s;
    }
    __syncthreads();
    const float inv = 1.0f / sm[0];
    uint32_t * dst = A + (size_t) col * (K / 4);
    for (int kw = tid; kw < K / 4; kw += 256) {
        const float4 v = *reinterpret_cast<const float4 *>(row + 4 * kw);
        const uint32_t b0 = (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v.x * inv)));
        const uint32_t b1 = (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v.y * inv)));
        const uint32_t b2 = (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v.z * inv)));
        const uint32_t b3 = (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(v.w * inv)));
        dst[kw] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

template <int TJ, int SM>
static __global__ void __launch_bounds__(64) w3p2_gemm_id_k(
        const uint8_t      * __restrict__ w0,
        const size_t                      expert_stride,
        const rp_w3p2_info                info,
        const uint32_t     * __restrict__ A,
        const float        * __restrict__ as,
        const int32_t      * __restrict__ ids_src1,
        const int32_t      * __restrict__ ids_dst,
        const int32_t      * __restrict__ n_tiles_ptr,
        const w3p2_id_tile * __restrict__ tiles,
        float              * __restrict__ y,
        const uint32_t                    ne0,
        const uint32_t                    ne1,
        const uint32_t                    dst_s1) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) {
        return;
    }
    const w3p2_id_tile tm = tiles[tile_idx];
    const int e  = __builtin_amdgcn_readfirstlane(tm.expert);
    const int t0 = __builtin_amdgcn_readfirstlane(tm.t0);
    const int tc = __builtin_amdgcn_readfirstlane(tm.t1 - tm.t0);

    const uint32_t lane    = threadIdx.x;
    const uint32_t row     = blockIdx.x * 64u + lane;
    const uint32_t wrow    = row < ne1 ? row : ne1 - 1u;
    const uint32_t n_ch128 = ne0 >> 7;
    const uint32_t k4_s    = ne0 >> 2;

    const uint8_t  * w    = w0 + (size_t) e * expert_stride;
    const uint4    * qp   = reinterpret_cast<const uint4 *>(w) + (size_t) wrow * info.rs_u4;
    const uint16_t * dp16 = reinterpret_cast<const uint16_t *>(w + info.d_off);
    const uint32_t * dp32 = reinterpret_cast<const uint32_t *>(w + info.d_off);
    const uint2    * dp64 = reinterpret_cast<const uint2 *>(w + info.d_off);

    int32_t cols[TJ];
    float   asc[TJ];
#pragma unroll
    for (int j = 0; j < TJ; ++j) {
        const int c = j < tc ? __builtin_amdgcn_readfirstlane(ids_src1[t0 + j]) : 0;
        cols[j] = c;
        asc[j]  = j < tc ? as[c] : 0.0f;
    }

    int   iacc[SM == 0 ? TJ : 1];
    float facc[SM != 0 ? TJ : 1];
    if constexpr (SM == 0) {
#pragma unroll
        for (int j = 0; j < TJ; ++j) { iacc[j] = 0; }
    } else {
#pragma unroll
        for (int j = 0; j < TJ; ++j) { facc[j] = 0.0f; }
    }

    auto dot_quarter = [&](const uint32_t c, const int qid, const uint32_t qa, const uint32_t qb,
            const uint32_t qh, const float dw) {
        uint4 lo, hi;
        rp_w3p2_expand32(qa, qb, qh, info.lut_hi, info.lut_lo, lo, hi);
        const uint32_t kw_base = c * 32u + (uint32_t) qid * 8u;
        if constexpr (SM == 0) {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                if (j < tc) {
                    const uint32_t * aq = A + (size_t) cols[j] * k4_s + kw_base;
                    int s = iacc[j];
                    s = __builtin_amdgcn_sdot4((int) lo.x, (int) aq[0], s, false);
                    s = __builtin_amdgcn_sdot4((int) lo.y, (int) aq[1], s, false);
                    s = __builtin_amdgcn_sdot4((int) lo.z, (int) aq[2], s, false);
                    s = __builtin_amdgcn_sdot4((int) lo.w, (int) aq[3], s, false);
                    s = __builtin_amdgcn_sdot4((int) hi.x, (int) aq[4], s, false);
                    s = __builtin_amdgcn_sdot4((int) hi.y, (int) aq[5], s, false);
                    s = __builtin_amdgcn_sdot4((int) hi.z, (int) aq[6], s, false);
                    s = __builtin_amdgcn_sdot4((int) hi.w, (int) aq[7], s, false);
                    iacc[j] = s;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                if (j < tc) {
                    const uint32_t * aq = A + (size_t) cols[j] * k4_s + kw_base;
                    int s = 0;
                    s = __builtin_amdgcn_sdot4((int) lo.x, (int) aq[0], s, false);
                    s = __builtin_amdgcn_sdot4((int) lo.y, (int) aq[1], s, false);
                    s = __builtin_amdgcn_sdot4((int) lo.z, (int) aq[2], s, false);
                    s = __builtin_amdgcn_sdot4((int) lo.w, (int) aq[3], s, false);
                    s = __builtin_amdgcn_sdot4((int) hi.x, (int) aq[4], s, false);
                    s = __builtin_amdgcn_sdot4((int) hi.y, (int) aq[5], s, false);
                    s = __builtin_amdgcn_sdot4((int) hi.z, (int) aq[6], s, false);
                    s = __builtin_amdgcn_sdot4((int) hi.w, (int) aq[7], s, false);
                    facc[j] += dw * (float) s;
                }
            }
        }
    };

    for (uint32_t c = 0; c < n_ch128; ++c) {
        const uint4 u0 = qp[c];
        const uint4 u1 = qp[c + n_ch128];
        const uint4 u2 = qp[c + 2u * n_ch128];
        uint32_t dh2 = 0;
        uint2    dh4 = { 0, 0 };
        if constexpr (SM == 1) { dh2 = dp32[(size_t) wrow * n_ch128 + c]; }
        else if constexpr (SM == 2) { dh4 = dp64[(size_t) wrow * n_ch128 + c]; }

        const float dw0 = SM == 1 ? __low2float(*reinterpret_cast<const half2 *>(&dh2))
                        : SM == 2 ? __low2float(*reinterpret_cast<const half2 *>(&dh4.x)) : 1.0f;
        const float dw1 = SM == 1 ? __low2float(*reinterpret_cast<const half2 *>(&dh2))
                        : SM == 2 ? __high2float(*reinterpret_cast<const half2 *>(&dh4.x)) : 1.0f;
        const float dw2 = SM == 1 ? __high2float(*reinterpret_cast<const half2 *>(&dh2))
                        : SM == 2 ? __low2float(*reinterpret_cast<const half2 *>(&dh4.y)) : 1.0f;
        const float dw3 = SM == 1 ? __high2float(*reinterpret_cast<const half2 *>(&dh2))
                        : SM == 2 ? __high2float(*reinterpret_cast<const half2 *>(&dh4.y)) : 1.0f;

        dot_quarter(c, 0, u0.x, u0.y, u2.x, dw0);
        dot_quarter(c, 1, u0.z, u0.w, u2.y, dw1);
        dot_quarter(c, 2, u1.x, u1.y, u2.z, dw2);
        dot_quarter(c, 3, u1.z, u1.w, u2.w, dw3);
    }

    if (row < ne1) {
        const float d = SM == 0 ? __half2float(*reinterpret_cast<const __half *>(&dp16[row])) : 1.0f;
#pragma unroll
        for (int j = 0; j < TJ; ++j) {
            if (j < tc) {
                const int32_t ds = __builtin_amdgcn_readfirstlane(ids_dst[t0 + j]);
                const float val = SM == 0 ? ((float) iacc[j] * (d * asc[j])) : (facc[j] * asc[j]);
                y[(size_t) ds * dst_s1 + row] = val;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w0, expert_stride, info, A, as, ids_src1, ids_dst, n_tiles_ptr, tiles, y, ne0, ne1, dst_s1);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_w3p2_gemm_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const uint8_t * w0,
        const size_t expert_stride, const ggml_tensor * src1, const int32_t * ids_src1, const int32_t * ids_dst,
        const int32_t * expert_bounds, const int64_t n_assign, ggml_tensor * dst) {
    rp_w3p2_info info = {};
    const bool ok = ggml_cuda_repack_get_w3p2(src0, info);
    GGML_ASSERT(ok);
    const int64_t  ne00   = src0->ne[0];
    const int64_t  ne01   = src0->ne[1];
    const int64_t  ne02   = src0->ne[2];
    const int64_t  n_cols = src1->ne[1] * src1->ne[2];
    const int64_t  s11    = src1->nb[1] / sizeof(float);
    const uint32_t dst_s1 = (uint32_t) (dst->nb[1] / sizeof(float));
    cudaStream_t   stream = ctx.stream();

    const size_t bytes_A  = (size_t) n_cols * (size_t) (ne00 / 4) * sizeof(uint32_t);
    const size_t bytes_as = (size_t) n_cols * sizeof(float);
    const size_t bytes    = bytes_A + bytes_as;

    ggml_cuda_pool_alloc<char> own;
    bool hit = false;
    const int variant = 104 * 64 + 1;
    char * buf = ggml_cuda_q8_1_cache_acquire(ctx, src1, variant, ne00, s11, n_cols, 10000, bytes, hit);
    if (buf == nullptr) {
        buf = own.alloc(ctx.pool(), bytes);
    }
    uint32_t * A  = reinterpret_cast<uint32_t *>(buf);
    float    * as = reinterpret_cast<float *>(buf + bytes_A);
    if (!hit) {
        w3p2_id_quant_cols<<<(unsigned) n_cols, 256, 0, stream>>>(
            (const float *) src1->data, s11, (int) ne00, (int) n_cols, A, as);
    }

    constexpr int TJ = 16;
    const int64_t max_tiles = n_assign / TJ + ne02;
    ggml_cuda_pool_alloc<int32_t>      n_tiles_d(ctx.pool(), 1);
    ggml_cuda_pool_alloc<w3p2_id_tile> tiles_d  (ctx.pool(), max_tiles);
    w3p2_id_build_tiles<<<1, 1, 0, stream>>>(expert_bounds, n_tiles_d.get(), tiles_d.get(), (int) ne02, TJ);

    const dim3 grid((unsigned) ((ne01 + 63) / 64), (unsigned) max_tiles, 1);
    if (info.scale_mode == 0) {
        w3p2_gemm_id_k<TJ, 0><<<grid, 64, 0, stream>>>(w0, expert_stride, info, A, as,
            ids_src1, ids_dst, n_tiles_d.get(), tiles_d.get(), (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01, dst_s1);
    } else if (info.scale_mode == 1) {
        w3p2_gemm_id_k<TJ, 1><<<grid, 64, 0, stream>>>(w0, expert_stride, info, A, as,
            ids_src1, ids_dst, n_tiles_d.get(), tiles_d.get(), (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01, dst_s1);
    } else {
        w3p2_gemm_id_k<TJ, 2><<<grid, 64, 0, stream>>>(w0, expert_stride, info, A, as,
            ids_src1, ids_dst, n_tiles_d.get(), tiles_d.get(), (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01, dst_s1);
    }
    CUDA_CHECK(cudaGetLastError());
}
