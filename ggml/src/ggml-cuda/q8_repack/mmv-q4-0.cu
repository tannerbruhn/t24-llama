// gfx906 branch: single-token mat-vec for Q4_0 and Q8_0 weights in the repacked layout (dense and MoE experts).
//
// A repacked matrix is a quant plane [ne01 x rs] followed by an f16 scale plane [ne01 x n_sub]. The plane is read
// in aligned 16-byte CHUNKS: one chunk is a whole Q4_0 block (low nibbles = values 0..15, high = 16..31) or half a
// Q8_0 block. Consecutive lanes of a lane group read consecutive chunks of one row, so every weight byte comes in
// through a full-width aligned load - what the canonical 18/34-byte GGUF blocks cannot do.
//
// The activation is quantized to an aligned plane too: int8 [ne00] + {half d, int16 sum(q)} [ne00/32]. Q4_0's block
// dot is d_w * d_x * (sum(n * q) - 8 * sum(q)), exact in integers, so the nibbles go to sdot4 unsigned (0..15)
// with no -8 pass.
//
// LPR lanes work on one row (8..64), so a wave covers (64/LPR) x R rows; short rows (MoE down: 22 blocks) use small
// lane groups instead of idling most of the wave. U chunk-columns of loads are in flight per lane before any math.
//
// Dense: one launch covers up to RP_Q4_MAX_MATS matrices that share the activation (k/v, gate/up), waves assigned to
// matrices by global wave index. MoE: blockIdx.y is the expert slot; the expert id is read on the device.

#include "mmv-q4-0.cuh"
#include "ggml-cuda.h"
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
    if (i < ne) {
        q[i] = (int8_t) qv;
        if ((threadIdx.x & 31) == 0) {
            // {d (half), integer sum of the 32 q (int16, |sum| <= 4064)}: see the Q4_0 dot in rp_mmv
            half2 o;
            *reinterpret_cast<__half *>(&o) = __float2half(d);
            *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
            ds[i >> 5] = o;
        }
    }
}

struct rp_q4_mats {
    const uint8_t * w[RP_Q4_MAX_MATS];
    float *         dst[RP_Q4_MAX_MATS];
    uint32_t        ne01[RP_Q4_MAX_MATS];
    uint32_t        wave_end[RP_Q4_MAX_MATS];   // inclusive prefix sum of waves per matrix
    int             n;
    uint32_t        rs_mask;                    // bit k: matrix k is Q4_0 with one scale per row (W4-row)
    uint32_t        rs_late;                    // RS kernel: row scale after the lane reduction (1) or per term (0)
    const float *   res[RP_Q4_MAX_MATS];        // plain single-token mode: dst = W x + res (a fused residual ADD), or nullptr
    float           out_scale;                  // plain mode: optional scalar output scale (1.0f = none)
};

struct rp_q4_ids {
    const uint8_t * w;              // expert 0
    const uint8_t * w2;             // GLU mode: expert 0 of the up matrix (w is the gate)
    size_t          expert_stride;  // bytes per expert matrix
    const int32_t * ids;            // [n_used] for the single token
    float *         dst;            // dst column of slot k at dst + k * dst_s1
    uint32_t        dst_s1;
    uint32_t        ne11;           // activation columns per token: 1 (shared) or n_used (one per slot)
    uint32_t        ne01;
    uint32_t        n_used;         // slots per token: grid y = n_used * tokens, token = slot / n_used
    uint32_t        ids_s1;         // ids row stride in elements (top-k ids are a view of the argsort rows)
};

// GLU = 0: plain mat-vec. GLU = 1 (SwiGLU) / 2 (GeGLU, tanh form): mats.w[0] = gate, mats.w[1] = up, same shape;
// each wave computes the same rows of both and writes act(gate) * up to mats.dst[0] (formulas as in unary.cuh).
// NC > 1 (dense only): NC activation columns (small-batch decode, e.g. 2 server slots); each weight chunk is loaded
// once and dotted with every column. Column j of the planes at xq + j*ne00, xds + j*ne00/32; dst column j at + j*ne01.
// RS (Q4_0, every matrix of the launch W4-row): one scale per row, read once and applied after the reduction.
template <ggml_type WT, int LPR, int R, int U, bool ID, int GLU = 0, int NC = 1, bool RS = false>
static __global__ void __launch_bounds__(256) rp_mmv(
        const rp_q4_mats mats, const rp_q4_ids idp, const int8_t * __restrict__ xq, const half2 * __restrict__ xds,
        const uint32_t ne00) {
    static_assert(NC == 1 || (!ID && GLU == 0), "multi-column only for plain dense mat-vec");
    static_assert(!RS || (WT == GGML_TYPE_Q4_0 && !ID), "row scale: dense Q4_0 only");
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int G  = 64 / LPR;                          // row groups per wave
    constexpr int SH = WT == GGML_TYPE_Q8_0 ? 1 : 0;      // chunks per block = 1 << SH
    constexpr int NM = GLU ? 2 : 1;                       // matrices per wave
    // canonical K-quants: Q4_K 144 B = 9 x 16 (header, qs), Q5_K 176 B = 11 x 16 (header, qh[32], qs)
    constexpr bool KQ  = WT == GGML_TYPE_Q4_K || WT == GGML_TYPE_Q5_K;
    constexpr bool K5  = WT == GGML_TYPE_Q5_K;
    constexpr bool Q6  = WT == GGML_TYPE_Q6_K;
    constexpr bool Q41 = WT == GGML_TYPE_Q4_1;
    constexpr bool IQ4 = WT == GGML_TYPE_IQ4_NL;
    constexpr uint32_t KBS = K5 ? 176 : 144;
    constexpr uint32_t KQO = K5 ? 48 : 16;

    const uint8_t * w;
    const uint8_t * w1 = mats.w[1];   // GLU: the up matrix (per expert in ID mode)
    const float *   res = nullptr;    // fused residual ADD (plain dense mode)
    float *         dst;
    uint32_t        ne01;
    uint32_t        wave_local;
    const int8_t  * xqm  = xq;
    const half2   * xdsm = xds;
    if constexpr (ID) {
        const uint32_t slot = blockIdx.y;
        const uint32_t tok  = slot / idp.n_used;
        const int32_t  e    = idp.ids[tok * idp.ids_s1 + (slot - tok * idp.n_used)];
        if (e < 0) {
            return;
        }
        w          = idp.w + (size_t) e * idp.expert_stride;
        if constexpr (GLU != 0) {
            w1 = idp.w2 + (size_t) e * idp.expert_stride;
        }
        dst        = idp.dst + (size_t) slot * idp.dst_s1;
        ne01       = idp.ne01;
        wave_local = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
        const uint32_t col = idp.ne11 == 1 ? tok : slot;
        xqm  = xq  + (size_t) col * ne00;
        xdsm = xds + (size_t) col * (ne00 / 32);
    } else if constexpr (GLU != 0) {
        w          = mats.w[0];
        dst        = mats.dst[0];
        ne01       = mats.ne01[0];
        wave_local = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
        if (wave_local >= mats.wave_end[0]) {
            return;
        }
    } else {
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
        w          = mats.w[m];
        dst        = mats.dst[m];
        res        = mats.res[m];
        ne01       = mats.ne01[m];
        wave_local = wave - (m > 0 ? mats.wave_end[m - 1] : 0);
    }

    const typename rp_traits<WT>::geom g(ne00, ne01);
    const uint32_t n_ch = g.n_sub << SH;
    const uint32_t li   = threadIdx.x % LPR;               // lane within the row group
    const uint32_t row0 = (wave_local * G + threadIdx.x / LPR) * R;
    if (wave_local * G * R >= ne01) {
        return;
    }

    const uint4    * qsp[NM];
    const uint16_t * dp[NM];
    const uint32_t * dp32[NM];
    const uint2    * hp6[NM];
    const uint16_t * sp6[NM];
    const uint8_t  * wb[NM];
#pragma unroll
    for (int mm = 0; mm < NM; ++mm) {
        const uint8_t * wm = mm == 0 ? w : w1;
        wb[mm]   = wm;
        qsp[mm]  = reinterpret_cast<const uint4 *>(wm);
        dp[mm]   = nullptr;
        dp32[mm] = nullptr;
        hp6[mm]  = nullptr;
        sp6[mm]  = nullptr;
        if constexpr (Q6) {
            hp6[mm] = reinterpret_cast<const uint2 *>(wm + g.hoff);
            sp6[mm] = reinterpret_cast<const uint16_t *>(wm + g.soff);
            dp[mm]  = reinterpret_cast<const uint16_t *>(wm + g.doff);
        } else if constexpr (Q41) {
            dp32[mm] = reinterpret_cast<const uint32_t *>(wm + g.dplane_off);
        } else if constexpr (!KQ) {
            dp[mm] = reinterpret_cast<const uint16_t *>(wm + g.dplane_off);
        }
    }
    const uint4 * x4 = reinterpret_cast<const uint4 *>(xqm);

    size_t   rq[R];
    size_t   rd[R];
    uint32_t rrow[R];
    float  acc[NC][NM][R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        rq[r]   = (size_t) row * g.rs_u4;
        rd[r]   = (size_t) row * g.n_sub;
        rrow[r] = row;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
                acc[j][mm][r] = 0.0f;
            }
        }
    }

    float dws[NM][R];
    if constexpr (RS) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
                dws[mm][r] = __half2float(*reinterpret_cast<const __half *>(&dp[mm][rd[r]]));
            }
        }
    }

    for (uint32_t c0 = li; c0 < n_ch; c0 += LPR * U) {
        // all U x R (x NM) weight loads go out before any arithmetic; out-of-range chunks re-read c0 and are skipped
        uint4    q[NM][U][R];
        uint16_t d[NM][U][R];
        uint32_t d41[NM][U][R];  // Q4_1: half2 {d, m} per 32-value block
        uint2    qh6[NM][U][R];  // Q6_K: 8-byte highs plane per 32-value sub-block
        uint16_t sc6[NM][U][R];  // Q6_K: {int8 sc_lo, int8 sc_hi} per 32-value sub-block
        uint32_t ks[NM][U][R];   // Q4_K: the three dwords of the 12-byte scale/min record are reduced to sc | m << 8
        uint32_t kd[NM][U][R];   // Q4_K: half2 {d, dmin} of the super-block
        uint4    qh[NM][U][R];   // Q5_K: the 16 qh bytes of this chunk's value positions
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t c = c0 + LPR * u < n_ch ? c0 + LPR * u : c0;
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int mm = 0; mm < NM; ++mm) {
                    if constexpr (!KQ) {
                        q[mm][u][r] = qsp[mm][rq[r] + c];
                    }
                    if constexpr (KQ) {
                        // canonical block_q4_K (144 B = 9 aligned 16-byte chunks): header {d, dmin, scales[12]}, then
                        // qs[128]; chunk k = bytes 16k..16k+15 of qs = values 16(k&1).. of sub-blocks 2(k>>1) (low
                        // nibbles) and 2(k>>1)+1 (high). The header is shared by the 8 lanes of a super-block.
                        const uint8_t * sbp = wb[mm] + (size_t) rrow[r] * ((ne00 / 256) * KBS) + (size_t) (c >> 3) * KBS;
                        uint4 hdr;
                        if constexpr (LPR >= 8) {
                            if ((threadIdx.x & 7) == 0) {
                                hdr = *reinterpret_cast<const uint4 *>(sbp);
                            }
                            const int src_lane = (int) (threadIdx.x & ~7u);
                            hdr.x = __shfl(hdr.x, src_lane, 64);
                            hdr.y = __shfl(hdr.y, src_lane, 64);
                            hdr.z = __shfl(hdr.z, src_lane, 64);
                            hdr.w = __shfl(hdr.w, src_lane, 64);
                        } else {
                            hdr = *reinterpret_cast<const uint4 *>(sbp);
                        }
                        q[mm][u][r]     = *reinterpret_cast<const uint4 *>(sbp + KQO + (c & 7) * 16);
                        if constexpr (K5) {
                            // qh byte l holds bit 2p (sub-block 2p) and 2p+1 (2p+1) of value l; this chunk is l = 16(c&1)..
                            qh[mm][u][r] = *reinterpret_cast<const uint4 *>(sbp + 16 + (c & 1) * 16);
                        }
                        const uint32_t p = (c & 7) >> 1;      // sub-blocks 2p, 2p+1 (6-bit scale/min as get_scale_min_k4)
                        uint32_t sc0, m0, sc1, m1;
                        if (p < 2) {
                            const uint32_t b0 = 16 * p, b1 = 16 * p + 8;
                            sc0 = (hdr.y >> b0) & 63u; m0 = (hdr.z >> b0) & 63u;
                            sc1 = (hdr.y >> b1) & 63u; m1 = (hdr.z >> b1) & 63u;
                        } else {
                            const uint32_t b0 = 16 * (p - 2), b1 = 16 * (p - 2) + 8;
                            sc0 = ((hdr.w >> b0) & 0xFu)       | (((hdr.y >> (b0 + 6)) & 3u) << 4);
                            m0  = ((hdr.w >> (b0 + 4)) & 0xFu) | (((hdr.z >> (b0 + 6)) & 3u) << 4);
                            sc1 = ((hdr.w >> b1) & 0xFu)       | (((hdr.y >> (b1 + 6)) & 3u) << 4);
                            m1  = ((hdr.w >> (b1 + 4)) & 0xFu) | (((hdr.z >> (b1 + 6)) & 3u) << 4);
                        }
                        ks[mm][u][r] = sc0 | (m0 << 8) | (sc1 << 16) | (m1 << 24);
                        kd[mm][u][r] = hdr.x;
                    } else if constexpr (Q6) {
                        qh6[mm][u][r] = hp6[mm][rd[r] + c];
                        sc6[mm][u][r] = sp6[mm][rd[r] + c];
                        d[mm][u][r]   = dp[mm][(size_t) rrow[r] * g.nds + (c >> 3)];
                    } else if constexpr (Q41) {
                        d41[mm][u][r] = dp32[mm][rd[r] + c];
                    } else if constexpr (!RS) {
                        d[mm][u][r] = dp[mm][rd[r] + (c >> SH)];
                    }
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t c = c0 + LPR * u;
            if (u > 0 && c >= n_ch) {
                break;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
            const half2  dsh = xdsm[(size_t) j * (ne00 / 32) + (c >> SH)];
            const float2 ds  = make_float2(__low2float(dsh), 0.0f);
            const int    sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
            const uint4 * x4j = x4 + (size_t) j * (ne00 / 16);
            if constexpr (WT == GGML_TYPE_Q8_0) {
                const uint4 x = x4j[c];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        int s = 0;
                        s = ggml_cuda_dp4a((int) q[mm][u][r].x, (int) x.x, s);
                        s = ggml_cuda_dp4a((int) q[mm][u][r].y, (int) x.y, s);
                        s = ggml_cuda_dp4a((int) q[mm][u][r].z, (int) x.z, s);
                        s = ggml_cuda_dp4a((int) q[mm][u][r].w, (int) x.w, s);
                        acc[j][mm][r] += __half2float(*reinterpret_cast<const __half *>(&d[mm][u][r])) * ds.x * (float) s;
                    }
                }
            } else if constexpr (KQ) {
                const uint32_t g0 = (c >> 3) * 8 + 2 * ((c & 7) >> 1);   // first of the two sub-blocks
                const uint32_t h  = c & 1;                               // which 16 values of each
                const uint4 xa = x4j[2 * g0 + h];
                const uint4 xb = x4j[2 * (g0 + 1) + h];
                const float dxa = __low2float(xdsm[(size_t) j * (ne00 / 32) + g0]);
                const float dxb = __low2float(xdsm[(size_t) j * (ne00 / 32) + g0 + 1]);
                const int ones = 0x01010101;
                int sa = 0, sb = 0;   // activation sums of the two 16-value halves (exact)
                sa = ggml_cuda_dp4a((int) xa.x, ones, sa); sa = ggml_cuda_dp4a((int) xa.y, ones, sa);
                sa = ggml_cuda_dp4a((int) xa.z, ones, sa); sa = ggml_cuda_dp4a((int) xa.w, ones, sa);
                sb = ggml_cuda_dp4a((int) xb.x, ones, sb); sb = ggml_cuda_dp4a((int) xb.y, ones, sb);
                sb = ggml_cuda_dp4a((int) xb.z, ones, sb); sb = ggml_cuda_dp4a((int) xb.w, ones, sb);
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        const uint32_t mk = 0x0F0F0F0Fu;
                        const uint4 & qq = q[mm][u][r];
                        uint32_t lo[4] = { qq.x & mk, qq.y & mk, qq.z & mk, qq.w & mk };
                        uint32_t hi[4] = { (qq.x >> 4) & mk, (qq.y >> 4) & mk, (qq.z >> 4) & mk, (qq.w >> 4) & mk };
                        if constexpr (K5) {
                            const uint32_t sp = 2 * ((c & 7) >> 1);
                            const uint4 & hb = qh[mm][u][r];
                            const uint32_t hw[4] = { hb.x, hb.y, hb.z, hb.w };
#pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                lo[t] |= ((hw[t] >> sp) & 0x01010101u) << 4;
                                hi[t] |= ((hw[t] >> (sp + 1)) & 0x01010101u) << 4;
                            }
                        }
                        int da = 0, db = 0;
                        da = ggml_cuda_dp4a((int) lo[0], (int) xa.x, da);
                        da = ggml_cuda_dp4a((int) lo[1], (int) xa.y, da);
                        da = ggml_cuda_dp4a((int) lo[2], (int) xa.z, da);
                        da = ggml_cuda_dp4a((int) lo[3], (int) xa.w, da);
                        db = ggml_cuda_dp4a((int) hi[0], (int) xb.x, db);
                        db = ggml_cuda_dp4a((int) hi[1], (int) xb.y, db);
                        db = ggml_cuda_dp4a((int) hi[2], (int) xb.z, db);
                        db = ggml_cuda_dp4a((int) hi[3], (int) xb.w, db);
                        // x = d*sc*n - dmin*m per sub-block: d*sum(sc*n*x) - dmin*sum(m*x), integer sums exact
                        const uint32_t k  = ks[mm][u][r];
                        const float2   dm = __half22float2(*reinterpret_cast<const half2 *>(&kd[mm][u][r]));
                        acc[j][mm][r] += dm.x * (dxa * (float) ((int) (k & 0xFFu) * da) + dxb * (float) ((int) ((k >> 16) & 0xFFu) * db))
                                       - dm.y * (dxa * (float) ((int) ((k >> 8) & 0xFFu) * sa) + dxb * (float) ((int) (k >> 24) * sb));
                    }
                }
            } else if constexpr (Q6) {
                const uint4 x0 = x4j[2 * c];
                const uint4 x1 = x4j[2 * c + 1];
                const uint32_t * px0 = reinterpret_cast<const uint32_t *>(&x0);
                const uint32_t * px1 = reinterpret_cast<const uint32_t *>(&x1);
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        const uint4 & pk = q[mm][u][r];
                        const uint2 & hq = qh6[mm][u][r];
                        const uint32_t * pq = reinterpret_cast<const uint32_t *>(&pk);
                        int s_lo = 0, s_hi = 0;
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const uint32_t hl = (hq.x >> (8 * t)) & 0xFFu;
                            const uint32_t hh = (hq.y >> (8 * t)) & 0xFFu;
                            const uint32_t vl = (pq[t] & 0x0F0F0F0Fu)        | (rp_spread2(hl) << 4);
                            const uint32_t vh = ((pq[t] >> 4) & 0x0F0F0F0Fu) | (rp_spread2(hh) << 4);
                            const uint32_t il = ((vl << 2) & 0xFCFCFCFCu) ^ 0x80808080u;
                            const uint32_t ih = ((vh << 2) & 0xFCFCFCFCu) ^ 0x80808080u;
                            s_lo = ggml_cuda_dp4a((int) il, (int) px0[t], s_lo);
                            s_hi = ggml_cuda_dp4a((int) ih, (int) px1[t], s_hi);
                        }
                        const uint32_t sc = sc6[mm][u][r];
                        const float d_eff = __half2float(*reinterpret_cast<const __half *>(&d[mm][u][r])) * 0.25f * ds.x;
                        acc[j][mm][r] += d_eff * ((float) (int8_t) (sc & 0xFFu) * (float) s_lo +
                                                  (float) (int8_t) ((sc >> 8) & 0xFFu) * (float) s_hi);
                    }
                }
            } else if constexpr (IQ4) {
                const uint4 x0 = x4j[2 * c];
                const uint4 x1 = x4j[2 * c + 1];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        uint4 lo, hi;
                        rp_iq4nl_expand(q[mm][u][r], lo, hi);
                        int s = 0;
                        s = ggml_cuda_dp4a((int) lo.x, (int) x0.x, s);
                        s = ggml_cuda_dp4a((int) lo.y, (int) x0.y, s);
                        s = ggml_cuda_dp4a((int) lo.z, (int) x0.z, s);
                        s = ggml_cuda_dp4a((int) lo.w, (int) x0.w, s);
                        s = ggml_cuda_dp4a((int) hi.x, (int) x1.x, s);
                        s = ggml_cuda_dp4a((int) hi.y, (int) x1.y, s);
                        s = ggml_cuda_dp4a((int) hi.z, (int) x1.z, s);
                        s = ggml_cuda_dp4a((int) hi.w, (int) x1.w, s);
                        const float dw = __half2float(*reinterpret_cast<const __half *>(&d[mm][u][r]));
                        acc[j][mm][r] += dw * ds.x * (float) s;
                    }
                }
            } else if constexpr (Q41) {
                const uint4 x0 = x4j[2 * c];
                const uint4 x1 = x4j[2 * c + 1];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        const uint32_t mk = 0x0F0F0F0Fu;
                        const uint4 & qq = q[mm][u][r];
                        int s = 0;
                        s = ggml_cuda_dp4a((int) (qq.x & mk),        (int) x0.x, s);
                        s = ggml_cuda_dp4a((int) (qq.y & mk),        (int) x0.y, s);
                        s = ggml_cuda_dp4a((int) (qq.z & mk),        (int) x0.z, s);
                        s = ggml_cuda_dp4a((int) (qq.w & mk),        (int) x0.w, s);
                        s = ggml_cuda_dp4a((int) ((qq.x >> 4) & mk), (int) x1.x, s);
                        s = ggml_cuda_dp4a((int) ((qq.y >> 4) & mk), (int) x1.y, s);
                        s = ggml_cuda_dp4a((int) ((qq.z >> 4) & mk), (int) x1.z, s);
                        s = ggml_cuda_dp4a((int) ((qq.w >> 4) & mk), (int) x1.w, s);
                        const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(&d41[mm][u][r]));
                        acc[j][mm][r] += ds.x * (dm.x * (float) s + dm.y * (float) sq);
                    }
                }
            } else {
                const uint4 x0 = x4j[2 * c];
                const uint4 x1 = x4j[2 * c + 1];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        const uint32_t mk = 0x0F0F0F0Fu;
                        const uint4 & qq = q[mm][u][r];
                        int s = 0;
                        s = ggml_cuda_dp4a((int) (qq.x & mk),        (int) x0.x, s);
                        s = ggml_cuda_dp4a((int) (qq.y & mk),        (int) x0.y, s);
                        s = ggml_cuda_dp4a((int) (qq.z & mk),        (int) x0.z, s);
                        s = ggml_cuda_dp4a((int) (qq.w & mk),        (int) x0.w, s);
                        s = ggml_cuda_dp4a((int) ((qq.x >> 4) & mk), (int) x1.x, s);
                        s = ggml_cuda_dp4a((int) ((qq.y >> 4) & mk), (int) x1.y, s);
                        s = ggml_cuda_dp4a((int) ((qq.z >> 4) & mk), (int) x1.z, s);
                        s = ggml_cuda_dp4a((int) ((qq.w >> 4) & mk), (int) x1.w, s);
                        // sum(n * q) - 8 * sum(q) = sum((n - 8) * q), exact in integers: the block's integer sum of q
                        // sits in the high half of the {d, sum} slot (a float sum in half precision nearly cancels
                        // against d * sum(n * q) and cost KLD 0.0040 vs 0.00075 on Qwen3-8B Q4_0)
                        if constexpr (RS) {
                            acc[j][mm][r] += (mats.rs_late ? 1.0f : dws[mm][r]) * ds.x * (float) (s - 8 * sq);
                        } else {
                            const float dw = __half2float(*reinterpret_cast<const __half *>(&d[mm][u][r]));
                            acc[j][mm][r] += dw * ds.x * (float) (s - 8 * sq);
                        }
                    }
                }
            }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < NC; ++j) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
                acc[j][mm][r] = rp_warp_reduce_sum<LPR>(acc[j][mm][r]);
                if constexpr (RS) {
                    if (mats.rs_late) {
                        acc[j][mm][r] *= dws[mm][r];
                    }
                }
            }
        }
    }
    if constexpr (NC > 1) {
        if (li == 0) {
            const float os = mats.out_scale;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < ne01) {
                        dst[(size_t) j * ne01 + row0 + r] = os != 1.0f ? acc[j][0][r] * os : acc[j][0][r];
                    }
                }
            }
        }
        return;
    }
    if (li == 0) {
        const float os = mats.out_scale;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < ne01) {
                if constexpr (GLU == 1) {
                    const float gt = acc[0][0][r];
                    dst[row0 + r] = gt / (1.0f + expf(-gt)) * acc[0][NM - 1][r];
                } else if constexpr (GLU == 2) {
                    const float gt = acc[0][0][r];
                    const float GELU_COEF_A    = 0.044715f;
                    const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                    dst[row0 + r] = 0.5f * gt * (1.0f + tanhf(SQRT_2_OVER_PI * gt * (1.0f + GELU_COEF_A * gt * gt))) * acc[0][NM - 1][r];
                } else {
                    // ADD(mm, residual) in either operand order: IEEE addition is commutative
                    const float v = os != 1.0f ? acc[0][0][r] * os : acc[0][0][r];
                    dst[row0 + r] = res != nullptr ? v + res[row0 + r] : v;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(mats, idp, xq, xds, ne00);
    NO_DEVICE_CODE;
#endif
}

// Multi-column dense mat-vec (NC = 2..8) for planar repacked types (Q4_0, IQ4_NL, Q4_1, Q8_0).
// Stages activation chunks for all NC columns in LDS once per workgroup (256 threads = 4 waves, 9 KiB LDS),
// unpacks each weight chunk ONCE across all NC columns, and supports multi-mat (QKV), fused residual ADD,
// and fused SwiGLU/GeGLU (GLU = 1/2, R = 1, NM = 2).
template <ggml_type WT, int LPR, int R, int GLU, int NC, bool RS = false>
static __global__ void __launch_bounds__(256, NC <= 3 ? 4 : 3) rp_mmv_nc(
        const rp_q4_mats mats, const int8_t * __restrict__ xq, const half2 * __restrict__ xds,
        const uint32_t ne00) {
    static_assert(NC >= 2 && NC <= 8, "rp_mmv_nc: NC must be 2..8");
    static_assert(WT == GGML_TYPE_Q4_0 || WT == GGML_TYPE_IQ4_NL || WT == GGML_TYPE_Q4_1 || WT == GGML_TYPE_Q8_0,
                  "rp_mmv_nc: planar types only");
    static_assert(!RS || WT == GGML_TYPE_Q4_0, "rp_mmv_nc: row scale only for Q4_0");
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int  G     = 64 / LPR;
    constexpr int  SH    = WT == GGML_TYPE_Q8_0 ? 1 : 0;
    constexpr int  NM    = GLU != 0 ? 2 : 1;
    constexpr bool Q8    = WT == GGML_TYPE_Q8_0;
    constexpr bool Q41   = WT == GGML_TYPE_Q4_1;
    constexpr bool IQ4   = WT == GGML_TYPE_IQ4_NL;
    constexpr int  TK    = Q8 ? 64 : 32;
    constexpr int  STEPS = TK / LPR;
    static_assert(TK % LPR == 0 && STEPS >= 1, "rp_mmv_nc: LPR must divide TK");

    __shared__ uint4 s_x0[NC][TK];
    __shared__ uint4 s_x1[Q8 ? 1 : NC][Q8 ? 1 : TK];
    __shared__ half2 s_ds[NC][32];

    const uint32_t tid = threadIdx.y * 64 + threadIdx.x;
    const uint32_t li  = threadIdx.x % LPR;
    const uint32_t grp = threadIdx.x / LPR;

    const uint8_t * w  = mats.w[0];
    const uint8_t * w1 = mats.w[1];
    const float   * res = nullptr;
    float         * dst = mats.dst[0];
    uint32_t        ne01 = mats.ne01[0];
    uint32_t        wave_local = 0;
    bool            wave_active = false;

    if constexpr (GLU != 0) {
        wave_local  = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
        wave_active = (wave_local < mats.wave_end[0]) && (wave_local * G * R < ne01);
    } else {
        const uint32_t wave = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
        int m = 0;
#pragma unroll
        for (int k = 0; k < RP_Q4_MAX_MATS - 1; ++k) {
            m += (k < mats.n - 1 && wave >= mats.wave_end[k]) ? 1 : 0;
        }
        w           = mats.w[m];
        dst         = mats.dst[m];
        res         = mats.res[m];
        ne01        = mats.ne01[m];
        wave_local  = wave - (m > 0 ? mats.wave_end[m - 1] : 0);
        wave_active = (wave < mats.wave_end[m]) && (wave_local * G * R < ne01);
    }

    const typename rp_traits<WT>::geom g(ne00, ne01);
    const uint32_t n_ch  = g.n_sub << SH;
    const uint32_t row0  = (wave_local * G + grp) * R;
    const uint4  * x4    = reinterpret_cast<const uint4 *>(xq);
    const uint32_t x4_s  = ne00 / 16;
    const uint32_t ds_s  = ne00 / 32;

    const uint4    * qsp[NM];
    const uint16_t * dp[NM];
    const uint32_t * dp32[NM];
#pragma unroll
    for (int mm = 0; mm < NM; ++mm) {
        const uint8_t * wm = mm == 0 ? w : w1;
        qsp[mm]  = reinterpret_cast<const uint4 *>(wm);
        dp[mm]   = nullptr;
        dp32[mm] = nullptr;
        if constexpr (Q41) {
            dp32[mm] = reinterpret_cast<const uint32_t *>(wm + g.dplane_off);
        } else {
            dp[mm] = reinterpret_cast<const uint16_t *>(wm + g.dplane_off);
        }
    }

    size_t rq[R];
    size_t rd[R];
    float  acc[NC][NM][R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        rq[r] = (size_t) row * g.rs_u4;
        rd[r] = (size_t) row * g.n_sub;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
                acc[j][mm][r] = 0.0f;
            }
        }
    }

    float dws[NM][R];
    if constexpr (RS) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
                dws[mm][r] = wave_active ? __half2float(*reinterpret_cast<const __half *>(&dp[mm][rd[r]])) : 0.0f;
            }
        }
    }

    for (uint32_t c_base = 0; c_base < n_ch; c_base += TK) {
        // Cooperative load of NC activation columns for this TK-chunk tile into LDS
        if constexpr (Q8) {
#pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t) (NC * 64); idx += 256) {
                const uint32_t col = idx >> 6;
                const uint32_t ck  = idx & 63;
                if (c_base + ck < n_ch) {
                    s_x0[col][ck] = x4[(size_t) col * x4_s + c_base + ck];
                }
            }
            const uint32_t col = tid >> 5;
            const uint32_t bk  = tid & 31;
            if (col < (uint32_t) NC && (c_base >> 1) + bk < g.n_sub) {
                s_ds[col][bk] = xds[(size_t) col * ds_s + (c_base >> 1) + bk];
            }
        } else {
            const uint32_t col = tid >> 5;
            const uint32_t ck  = tid & 31;
            if (col < (uint32_t) NC && c_base + ck < n_ch) {
                const uint32_t cg = c_base + ck;
                s_x0[col][ck] = x4[(size_t) col * x4_s + 2 * cg];
                s_x1[col][ck] = x4[(size_t) col * x4_s + 2 * cg + 1];
                s_ds[col][ck] = xds[(size_t) col * ds_s + cg];
            }
        }

        // When STEPS == 1 (LPR == TK), prefetch HBM2 weights BEFORE __syncthreads so latency overlaps LDS fill!
        uint4    qp[NM][R];
        uint16_t dp_r[NM][R];
        uint32_t d41_r[NM][R];
        if constexpr (STEPS == 1) {
            const uint32_t c = c_base + li;
            if (wave_active && c < n_ch) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        qp[mm][r] = qsp[mm][rq[r] + c];
                        if constexpr (Q41) {
                            d41_r[mm][r] = dp32[mm][rd[r] + c];
                        } else if constexpr (!RS) {
                            dp_r[mm][r] = dp[mm][rd[r] + (c >> SH)];
                        }
                    }
                }
            }
        }

        __syncthreads();

#pragma unroll
        for (int st = 0; st < STEPS; ++st) {
            const uint32_t ck = li + (uint32_t) (st * LPR);
            const uint32_t c  = c_base + ck;
            if (wave_active && c < n_ch) {
                uint4    q[NM][R];
                uint16_t d[NM][R];
                uint32_t d41[NM][R];
                if constexpr (STEPS == 1) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int mm = 0; mm < NM; ++mm) {
                            q[mm][r]   = qp[mm][r];
                            d[mm][r]   = dp_r[mm][r];
                            d41[mm][r] = d41_r[mm][r];
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int mm = 0; mm < NM; ++mm) {
                            q[mm][r] = qsp[mm][rq[r] + c];
                            if constexpr (Q41) {
                                d41[mm][r] = dp32[mm][rd[r] + c];
                            } else if constexpr (!RS) {
                                d[mm][r] = dp[mm][rd[r] + (c >> SH)];
                            }
                        }
                    }
                }

                // Unpack weights & scales ONCE across all NC activation columns!
                if constexpr (Q8) {
                    float dw[NM][R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int mm = 0; mm < NM; ++mm) {
                            dw[mm][r] = __half2float(*reinterpret_cast<const __half *>(&d[mm][r]));
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const uint4 x  = s_x0[j][ck];
                        const float dx = __low2float(s_ds[j][ck >> 1]);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
#pragma unroll
                            for (int mm = 0; mm < NM; ++mm) {
                                int s = 0;
                                s = ggml_cuda_dp4a((int) q[mm][r].x, (int) x.x, s);
                                s = ggml_cuda_dp4a((int) q[mm][r].y, (int) x.y, s);
                                s = ggml_cuda_dp4a((int) q[mm][r].z, (int) x.z, s);
                                s = ggml_cuda_dp4a((int) q[mm][r].w, (int) x.w, s);
                                acc[j][mm][r] += dw[mm][r] * dx * (float) s;
                            }
                        }
                    }
                } else if constexpr (IQ4) {
                    uint4 lo[NM][R], hi[NM][R];
                    float dw[NM][R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int mm = 0; mm < NM; ++mm) {
                            rp_iq4nl_expand(q[mm][r], lo[mm][r], hi[mm][r]);
                            dw[mm][r] = __half2float(*reinterpret_cast<const __half *>(&d[mm][r]));
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const uint4 x0 = s_x0[j][ck];
                        const uint4 x1 = s_x1[j][ck];
                        const float dx = __low2float(s_ds[j][ck]);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
#pragma unroll
                            for (int mm = 0; mm < NM; ++mm) {
                                int s = 0;
                                s = ggml_cuda_dp4a((int) lo[mm][r].x, (int) x0.x, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].y, (int) x0.y, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].z, (int) x0.z, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].w, (int) x0.w, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].x, (int) x1.x, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].y, (int) x1.y, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].z, (int) x1.z, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].w, (int) x1.w, s);
                                acc[j][mm][r] += dw[mm][r] * dx * (float) s;
                            }
                        }
                    }
                } else if constexpr (Q41) {
                    const uint32_t mk = 0x0F0F0F0Fu;
                    uint4  lo[NM][R], hi[NM][R];
                    float2 dm[NM][R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int mm = 0; mm < NM; ++mm) {
                            const uint4 & qq = q[mm][r];
                            lo[mm][r] = make_uint4(qq.x & mk, qq.y & mk, qq.z & mk, qq.w & mk);
                            hi[mm][r] = make_uint4((qq.x >> 4) & mk, (qq.y >> 4) & mk, (qq.z >> 4) & mk, (qq.w >> 4) & mk);
                            dm[mm][r] = __half22float2(*reinterpret_cast<const half2 *>(&d41[mm][r]));
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const uint4 x0  = s_x0[j][ck];
                        const uint4 x1  = s_x1[j][ck];
                        const half2 dsh = s_ds[j][ck];
                        const float dx  = __low2float(dsh);
                        const int   sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
#pragma unroll
                            for (int mm = 0; mm < NM; ++mm) {
                                int s = 0;
                                s = ggml_cuda_dp4a((int) lo[mm][r].x, (int) x0.x, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].y, (int) x0.y, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].z, (int) x0.z, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].w, (int) x0.w, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].x, (int) x1.x, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].y, (int) x1.y, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].z, (int) x1.z, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].w, (int) x1.w, s);
                                acc[j][mm][r] += dx * (dm[mm][r].x * (float) s + dm[mm][r].y * (float) sq);
                            }
                        }
                    }
                } else {
                    const uint32_t mk = 0x0F0F0F0Fu;
                    uint4 lo[NM][R], hi[NM][R];
                    float dw[NM][R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int mm = 0; mm < NM; ++mm) {
                            const uint4 & qq = q[mm][r];
                            lo[mm][r] = make_uint4(qq.x & mk, qq.y & mk, qq.z & mk, qq.w & mk);
                            hi[mm][r] = make_uint4((qq.x >> 4) & mk, (qq.y >> 4) & mk, (qq.z >> 4) & mk, (qq.w >> 4) & mk);
                            if constexpr (RS) {
                                dw[mm][r] = mats.rs_late ? 1.0f : dws[mm][r];
                            } else {
                                dw[mm][r] = __half2float(*reinterpret_cast<const __half *>(&d[mm][r]));
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const uint4 x0  = s_x0[j][ck];
                        const uint4 x1  = s_x1[j][ck];
                        const half2 dsh = s_ds[j][ck];
                        const float dx  = __low2float(dsh);
                        const int   sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
#pragma unroll
                            for (int mm = 0; mm < NM; ++mm) {
                                int s = 0;
                                s = ggml_cuda_dp4a((int) lo[mm][r].x, (int) x0.x, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].y, (int) x0.y, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].z, (int) x0.z, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].w, (int) x0.w, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].x, (int) x1.x, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].y, (int) x1.y, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].z, (int) x1.z, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].w, (int) x1.w, s);
                                acc[j][mm][r] += dw[mm][r] * dx * (float) (s - 8 * sq);
                            }
                        }
                    }
                }
            }
        }

        __syncthreads();
    }

    if (!wave_active) {
        return;
    }

#pragma unroll
    for (int j = 0; j < NC; ++j) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
                acc[j][mm][r] = rp_warp_reduce_sum<LPR>(acc[j][mm][r]);
                if constexpr (RS) {
                    if (mats.rs_late) {
                        acc[j][mm][r] *= dws[mm][r];
                    }
                }
            }
        }
    }

    if (li == 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t row = row0 + r;
                if (row < ne01) {
                    const size_t idx = (size_t) j * ne01 + row;
                    if constexpr (GLU == 1) {
                        const float gt = acc[j][0][r];
                        dst[idx] = gt / (1.0f + expf(-gt)) * acc[j][NM - 1][r];
                    } else if constexpr (GLU == 2) {
                        const float gt = acc[j][0][r];
                        const float GELU_COEF_A    = 0.044715f;
                        const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                        dst[idx] = 0.5f * gt * (1.0f + tanhf(SQRT_2_OVER_PI * gt * (1.0f + GELU_COEF_A * gt * gt))) * acc[j][NM - 1][r];
                    } else {
                        const float v = mats.out_scale != 1.0f ? acc[j][0][r] * mats.out_scale : acc[j][0][r];
                        dst[idx] = res != nullptr ? v + res[idx] : v;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(mats, xq, xds, ne00);
    NO_DEVICE_CODE;
#endif
}

// Wave64-ballot MoE expert compactor for multi-token verify (n_tok = 2..8, n_used * n_tok <= 64, n_expert <= 512).
// Deduplicates repeated expert assignments across tokens in ~1.5 us with zero host sync (HIP-graph safe).
struct rp_moe_dedup_meta {
    uint32_t n_unique;
    int32_t  exp[64];
    uint64_t mask[64];
};

static __global__ void __launch_bounds__(64) rp_compact_moe_ids_k(
        const int32_t * __restrict__ ids, const uint32_t n_used, const uint32_t n_assign,
        const uint32_t ids_s1, const uint32_t n_expert, rp_moe_dedup_meta * __restrict__ meta) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    __shared__ uint32_t s_lo[512];
    __shared__ uint32_t s_hi[512];
    const uint32_t t = threadIdx.x;
    for (uint32_t i = t; i < n_expert; i += 64) {
        s_lo[i] = 0u;
        s_hi[i] = 0u;
    }
    __syncthreads();

    int32_t e = -1;
    if (t < n_assign) {
        const uint32_t tok  = t / n_used;
        const uint32_t slot = t - tok * n_used;
        const int32_t  ev   = ids[tok * ids_s1 + slot];
        if (ev >= 0 && (uint32_t) ev < n_expert) {
            e = ev;
            if (t < 32u) {
                atomicOr(&s_lo[ev], 1u << t);
            } else {
                atomicOr(&s_hi[ev], 1u << (t - 32u));
            }
        }
    }
    __syncthreads();

    const uint64_t m          = e >= 0 ? ((uint64_t) s_lo[e] | ((uint64_t) s_hi[e] << 32)) : 0ULL;
    const uint64_t lower_mask = t == 0u ? 0ULL : ((1ULL << t) - 1ULL);
    const bool     is_first   = (e >= 0) && ((m & lower_mask) == 0ULL);
    const uint64_t ballot     = __ballot64(is_first);
    if (is_first) {
        const uint32_t uid = (uint32_t) __popcll(ballot & lower_mask);
        meta->exp[uid]  = e;
        meta->mask[uid] = m;
    }
    if (t == 0u) {
        meta->n_unique = (uint32_t) __popcll(ballot);
    }
#else
    GGML_UNUSED_VARS(ids, n_used, n_assign, ids_s1, n_expert, meta);
    NO_DEVICE_CODE;
#endif
}

// Deduplicated MoE mat-vec (plain or fused gate+up+GLU) for n_tok = 2..8:
// loads each unique expert's weights ONCE from HBM2 and accumulates across all (tok, slot) hits in meta->mask[uid].
template <ggml_type WT, int LPR, int R, int GLU = 0>
static __global__ void __launch_bounds__(256) rp_mmv_id_dedup(
        const rp_q4_ids idp, const rp_moe_dedup_meta * __restrict__ meta,
        const int8_t * __restrict__ xq, const half2 * __restrict__ xds, const uint32_t ne00) {
    static_assert(WT == GGML_TYPE_Q4_0 || WT == GGML_TYPE_IQ4_NL || WT == GGML_TYPE_Q4_1 || WT == GGML_TYPE_Q8_0,
                  "rp_mmv_id_dedup: planar types only");
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    const uint32_t uid = blockIdx.y;
    if (uid >= meta->n_unique) {
        return;
    }
    constexpr int  G   = 64 / LPR;
    constexpr int  SH  = WT == GGML_TYPE_Q8_0 ? 1 : 0;
    constexpr int  NM  = GLU != 0 ? 2 : 1;
    constexpr bool Q8  = WT == GGML_TYPE_Q8_0;
    constexpr bool Q41 = WT == GGML_TYPE_Q4_1;
    constexpr bool IQ4 = WT == GGML_TYPE_IQ4_NL;

    const uint32_t wave_local = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
    const uint32_t ne01       = idp.ne01;
    if (wave_local * G * R >= ne01) {
        return;
    }

    const int32_t  e    = __builtin_amdgcn_readfirstlane(meta->exp[uid]);
    const uint64_t mraw = meta->mask[uid];
    const uint32_t mlo  = __builtin_amdgcn_readfirstlane((uint32_t) mraw);
    const uint32_t mhi  = __builtin_amdgcn_readfirstlane((uint32_t) (mraw >> 32));
    uint64_t       mask = (uint64_t) mlo | ((uint64_t) mhi << 32);

    const uint8_t * w  = idp.w + (size_t) e * idp.expert_stride;
    const uint8_t * w1 = GLU != 0 ? (idp.w2 + (size_t) e * idp.expert_stride) : w;

    const typename rp_traits<WT>::geom g(ne00, ne01);
    const uint32_t n_ch = g.n_sub << SH;
    const uint32_t li   = threadIdx.x % LPR;
    const uint32_t row0 = (wave_local * G + threadIdx.x / LPR) * R;
    const uint4  * x4   = reinterpret_cast<const uint4 *>(xq);
    const uint32_t x4_s = ne00 / 16;
    const uint32_t ds_s = ne00 / 32;

    const uint4    * qsp[NM];
    const uint16_t * dp[NM];
    const uint32_t * dp32[NM];
#pragma unroll
    for (int mm = 0; mm < NM; ++mm) {
        const uint8_t * wm = mm == 0 ? w : w1;
        qsp[mm]  = reinterpret_cast<const uint4 *>(wm);
        dp[mm]   = nullptr;
        dp32[mm] = nullptr;
        if constexpr (Q41) {
            dp32[mm] = reinterpret_cast<const uint32_t *>(wm + g.dplane_off);
        } else {
            dp[mm] = reinterpret_cast<const uint16_t *>(wm + g.dplane_off);
        }
    }

    size_t rq[R];
    size_t rd[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        rq[r] = (size_t) row * g.rs_u4;
        rd[r] = (size_t) row * g.n_sub;
    }

    while (mask != 0ULL) {
        uint32_t dslot[8];
        uint32_t xcol[8];
        int      cnt = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (mask != 0ULL) {
                const uint32_t s = (uint32_t) (__ffsll((long long) mask) - 1);
                mask &= mask - 1ULL;
                dslot[k] = __builtin_amdgcn_readfirstlane(s);
                xcol[k]  = __builtin_amdgcn_readfirstlane(idp.ne11 == 1 ? (s / idp.n_used) : s);
                ++cnt;
            } else {
                dslot[k] = 0;
                xcol[k]  = 0;
            }
        }
        cnt = __builtin_amdgcn_readfirstlane(cnt);

        float acc[8][NM][R];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[k][mm][r] = 0.0f;
                }
            }
        }

        for (uint32_t c = li; c < n_ch; c += LPR) {
            uint4    q[NM][R];
            uint16_t d[NM][R];
            uint32_t d41[NM][R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int mm = 0; mm < NM; ++mm) {
                    q[mm][r] = qsp[mm][rq[r] + c];
                    if constexpr (Q41) {
                        d41[mm][r] = dp32[mm][rd[r] + c];
                    } else {
                        d[mm][r] = dp[mm][rd[r] + (c >> SH)];
                    }
                }
            }

            if constexpr (Q8) {
                float dw[NM][R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        dw[mm][r] = __half2float(*reinterpret_cast<const __half *>(&d[mm][r]));
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < cnt) {
                        const uint4 x  = x4[(size_t) xcol[k] * x4_s + c];
                        const float dx = __low2float(xds[(size_t) xcol[k] * ds_s + (c >> 1)]);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
#pragma unroll
                            for (int mm = 0; mm < NM; ++mm) {
                                int s = 0;
                                s = ggml_cuda_dp4a((int) q[mm][r].x, (int) x.x, s);
                                s = ggml_cuda_dp4a((int) q[mm][r].y, (int) x.y, s);
                                s = ggml_cuda_dp4a((int) q[mm][r].z, (int) x.z, s);
                                s = ggml_cuda_dp4a((int) q[mm][r].w, (int) x.w, s);
                                acc[k][mm][r] += dw[mm][r] * dx * (float) s;
                            }
                        }
                    }
                }
            } else if constexpr (IQ4) {
                uint4 lo[NM][R], hi[NM][R];
                float dw[NM][R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        rp_iq4nl_expand(q[mm][r], lo[mm][r], hi[mm][r]);
                        dw[mm][r] = __half2float(*reinterpret_cast<const __half *>(&d[mm][r]));
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < cnt) {
                        const uint4 * x4k = x4 + (size_t) xcol[k] * x4_s;
                        const uint4   x0  = x4k[2 * c];
                        const uint4   x1  = x4k[2 * c + 1];
                        const float   dx  = __low2float(xds[(size_t) xcol[k] * ds_s + c]);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
#pragma unroll
                            for (int mm = 0; mm < NM; ++mm) {
                                int s = 0;
                                s = ggml_cuda_dp4a((int) lo[mm][r].x, (int) x0.x, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].y, (int) x0.y, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].z, (int) x0.z, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].w, (int) x0.w, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].x, (int) x1.x, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].y, (int) x1.y, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].z, (int) x1.z, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].w, (int) x1.w, s);
                                acc[k][mm][r] += dw[mm][r] * dx * (float) s;
                            }
                        }
                    }
                }
            } else if constexpr (Q41) {
                const uint32_t mk = 0x0F0F0F0Fu;
                uint4  lo[NM][R], hi[NM][R];
                float2 dm[NM][R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        const uint4 & qq = q[mm][r];
                        lo[mm][r] = make_uint4(qq.x & mk, qq.y & mk, qq.z & mk, qq.w & mk);
                        hi[mm][r] = make_uint4((qq.x >> 4) & mk, (qq.y >> 4) & mk, (qq.z >> 4) & mk, (qq.w >> 4) & mk);
                        dm[mm][r] = __half22float2(*reinterpret_cast<const half2 *>(&d41[mm][r]));
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < cnt) {
                        const uint4 * x4k = x4 + (size_t) xcol[k] * x4_s;
                        const uint4   x0  = x4k[2 * c];
                        const uint4   x1  = x4k[2 * c + 1];
                        const half2   dsh = xds[(size_t) xcol[k] * ds_s + c];
                        const float   dx  = __low2float(dsh);
                        const int     sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
#pragma unroll
                            for (int mm = 0; mm < NM; ++mm) {
                                int s = 0;
                                s = ggml_cuda_dp4a((int) lo[mm][r].x, (int) x0.x, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].y, (int) x0.y, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].z, (int) x0.z, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].w, (int) x0.w, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].x, (int) x1.x, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].y, (int) x1.y, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].z, (int) x1.z, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].w, (int) x1.w, s);
                                acc[k][mm][r] += dx * (dm[mm][r].x * (float) s + dm[mm][r].y * (float) sq);
                            }
                        }
                    }
                }
            } else {
                const uint32_t mk = 0x0F0F0F0Fu;
                uint4 lo[NM][R], hi[NM][R];
                float dw[NM][R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        const uint4 & qq = q[mm][r];
                        lo[mm][r] = make_uint4(qq.x & mk, qq.y & mk, qq.z & mk, qq.w & mk);
                        hi[mm][r] = make_uint4((qq.x >> 4) & mk, (qq.y >> 4) & mk, (qq.z >> 4) & mk, (qq.w >> 4) & mk);
                        dw[mm][r] = __half2float(*reinterpret_cast<const __half *>(&d[mm][r]));
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < cnt) {
                        const uint4 * x4k = x4 + (size_t) xcol[k] * x4_s;
                        const uint4   x0  = x4k[2 * c];
                        const uint4   x1  = x4k[2 * c + 1];
                        const half2   dsh = xds[(size_t) xcol[k] * ds_s + c];
                        const float   dx  = __low2float(dsh);
                        const int     sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
#pragma unroll
                            for (int mm = 0; mm < NM; ++mm) {
                                int s = 0;
                                s = ggml_cuda_dp4a((int) lo[mm][r].x, (int) x0.x, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].y, (int) x0.y, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].z, (int) x0.z, s);
                                s = ggml_cuda_dp4a((int) lo[mm][r].w, (int) x0.w, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].x, (int) x1.x, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].y, (int) x1.y, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].z, (int) x1.z, s);
                                s = ggml_cuda_dp4a((int) hi[mm][r].w, (int) x1.w, s);
                                acc[k][mm][r] += dw[mm][r] * dx * (float) (s - 8 * sq);
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < cnt) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        acc[k][mm][r] = rp_warp_reduce_sum<LPR>(acc[k][mm][r]);
                    }
                }
                if (li == 0) {
                    float * dstk = idp.dst + (size_t) dslot[k] * idp.dst_s1;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t row = row0 + r;
                        if (row < ne01) {
                            if constexpr (GLU == 1) {
                                const float gt = acc[k][0][r];
                                dstk[row] = gt / (1.0f + expf(-gt)) * acc[k][NM - 1][r];
                            } else if constexpr (GLU == 2) {
                                const float gt = acc[k][0][r];
                                const float GELU_COEF_A    = 0.044715f;
                                const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                                dstk[row] = 0.5f * gt * (1.0f + tanhf(SQRT_2_OVER_PI * gt * (1.0f + GELU_COEF_A * gt * gt))) * acc[k][NM - 1][r];
                            } else {
                                dstk[row] = acc[k][0][r];
                            }
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(idp, meta, xq, xds, ne00);
    NO_DEVICE_CODE;
#endif
}

// GGML_CUDA_RP_ROWSCALE_LATE: 0 (default) applies the W4-row scale per term (bit-identical
// to the per-block path), 1 after the reduction (same speed, not bit-identical)
static uint32_t rp_rowscale_late() {
    static const uint32_t v = rp_q4_env("GGML_CUDA_RP_ROWSCALE_LATE", 0) != 0 ? 1u : 0u;
    return v;
}

bool ggml_cuda_rp_q4_0_mmv_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_Q4_MMV", 1) != 0;
    return on;
}

int ggml_cuda_rp_mmv_max_cols() {
    static const int n = rp_q4_env("GGML_CUDA_RP_MMV_COLS", 8);
    return n < 1 ? 1 : n > 8 ? 8 : n;
}

bool ggml_cuda_rp_q4_0_multi_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_Q4_MULTI", 1) != 0;
    return on && ggml_cuda_rp_q4_0_mmv_enabled();
}

static bool rp_mmv_type_ok(const ggml_type t) {
    static const bool q8    = rp_q4_env("GGML_CUDA_RP_Q8_MMV", 1) != 0;
    static const bool q41   = rp_q4_env("GGML_CUDA_RP_Q41_MMV", 1) != 0;
    static const bool iq4nl = rp_q4_env("GGML_CUDA_RP_IQ4NL_MMV", 1) != 0;
    static const bool q6k   = rp_q4_env("GGML_CUDA_RP_Q6K_MMV", 0) != 0;
    static const bool q4k   = rp_q4_env("GGML_CUDA_RP_Q4K_MMV", 1) != 0;
    static const bool q5k   = rp_q4_env("GGML_CUDA_RP_Q5K_MMV", 1) != 0;
    return t == GGML_TYPE_Q4_0 || (q8 && t == GGML_TYPE_Q8_0) || (q41 && t == GGML_TYPE_Q4_1) ||
           (iq4nl && t == GGML_TYPE_IQ4_NL) || (q6k && t == GGML_TYPE_Q6_K) ||
           (q4k && t == GGML_TYPE_Q4_K) || (q5k && t == GGML_TYPE_Q5_K);
}

// Q4_K is read in its canonical layout (no repack, so upstream's prefill GEMM keeps it): a contiguous weight in a
// plain per-device buffer (not repacked, not split, not host). Q4_0 / Q8_0 must be repacked.
static bool rp_weight_ok(const ggml_tensor * src0) {
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K) {
        return ggml_cuda_repack_mul_mat_should_fire(src0);
    }
    if (src0->buffer == nullptr || src0->ne[0] % 256 != 0 || !ggml_is_contiguous(src0) ||
            ggml_cuda_repack_mul_mat_should_fire(src0)) {
        return false;
    }
    const ggml_backend_buffer_type_t bt = ggml_backend_buffer_get_type(src0->buffer);
    if (ggml_backend_buft_is_cuda_repack(bt)) {
        return !ggml_cuda_repack_tensor_supported(src0);   // left canonical by the repack buffer
    }
    for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
        if (bt == ggml_backend_cuda_buffer_type(i)) {
            return true;
        }
    }
    return false;
}

static bool rp_mmv_planar_nc_ok(const ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q8_0;
}

// a repacked Q4_0/Q8_0 (or canonical Q4_K) weight times 1..8 F32 tokens: what rp_mmv / rp_mmv_nc computes
bool ggml_cuda_rp_q4_0_mmv_supported(const ggml_tensor * mm) {
    if (mm->op != GGML_OP_MUL_MAT || !ggml_cuda_rp_q4_0_mmv_enabled()) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t max_c = rp_mmv_planar_nc_ok(src0->type) ? ggml_cuda_rp_mmv_max_cols()
                                                           : std::min(ggml_cuda_rp_mmv_max_cols(), 4);
    return rp_mmv_type_ok(src0->type) &&
           src0->view_src == nullptr && src0->ne[2] == 1 && src0->ne[3] == 1 &&
           rp_weight_ok(src0) &&
           src1->type == GGML_TYPE_F32 && src1->ne[1] >= 1 && src1->ne[1] <= max_c &&
           src1->ne[2] == 1 && src1->ne[3] == 1 &&
           src1->nb[0] == sizeof(float) && (src1->ne[1] == 1 || src1->nb[1] == src1->ne[0] * sizeof(float)) &&
           mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm);
}

// MUL_MAT_ID for one token on repacked Q4_0/Q8_0 experts
bool ggml_cuda_rp_glu_id_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_GLU_ID", 1) != 0;
    return on;
}

// max_tok 1: the fused GLU / down-reduction launches (one token). The plain launch takes up to 8 tokens
// (parallel decode), one grid row per (token, slot).
static bool rp_mmv_id_ok(const ggml_tensor * mm, const int64_t max_tok) {
    static const bool on = rp_q4_env("GGML_CUDA_RP_MMV_ID", 1) != 0;
    if (!on || mm->op != GGML_OP_MUL_MAT_ID || !ggml_cuda_rp_q4_0_mmv_enabled()) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    return rp_mmv_type_ok(src0->type) && src0->view_src == nullptr && src0->ne[3] == 1 &&
           rp_weight_ok(src0) &&
           src1->type == GGML_TYPE_F32 && src1->ne[2] == n_tok && src1->ne[3] == 1 &&
           (src1->ne[1] == 1 || src1->ne[1] == n_used) && ggml_is_contiguous(src1) &&
           n_tok >= 1 && n_tok <= max_tok && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
           mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) && mm->ne[1] == n_used && mm->ne[2] == n_tok;
}

bool ggml_cuda_rp_q4_0_mmv_id_supported(const ggml_tensor * mm) {
    return rp_mmv_id_ok(mm, 1);
}

bool ggml_cuda_rp_q4_0_mmv_id_mt_supported(const ggml_tensor * mm) {
    static const int64_t max_tok = rp_q4_env("GGML_CUDA_RP_MMV_ID_MT", 8);
    return rp_mmv_id_ok(mm, max_tok < 1 ? 1 : max_tok);
}

// 4-slot ring cache of quantized activations, valid within one graph pass: keeps multi-consumer activations
// (e.g. MoE hidden state shared by routed experts and shared expert) alive across intermediate claims.
// Buffers are allocated once outside stream capture and never moved, so captured HIP graphs stay valid.
uint64_t ggml_cuda_mmvq_q8_cache_gen(int device);
static constexpr int RP_XCACHE_SLOTS = 4;
struct rp_q4_xcache_slot {
    const ggml_tensor * t    = nullptr;
    const void        * data = nullptr;
    int64_t             ne0  = 0;
    int64_t             ne1  = 0;
    uint64_t            gen  = 0;
    char              * buf  = nullptr;
};
struct rp_q4_xcache {
    rp_q4_xcache_slot slots[RP_XCACHE_SLOTS];
    int               cur    = 0;
    size_t            cap    = 0;
    bool              inited = false;
};
static rp_q4_xcache g_rp_q4_xcache[GGML_CUDA_MAX_DEVICES];

static const ggml_tensor * rp_xcache_root(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr &&
            (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE)) {
        t = t->view_src;
    }
    return t;
}

static bool rp_q4_capturing(cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(stream, &st) == hipSuccess && st != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
#endif
}

static void rp_xcache_ensure_init(rp_q4_xcache & c, cudaStream_t stream) {
    if (c.inited || rp_q4_capturing(stream)) {
        return;
    }
    c.inited = true;
    c.cap = (size_t) 2 << 20;   // 2 MiB per slot x 4 = 8 MiB total
    for (int s = 0; s < RP_XCACHE_SLOTS; ++s) {
        if (cudaMalloc((void **) &c.slots[s].buf, c.cap) != cudaSuccess) {
            (void) cudaGetLastError();
            c.slots[s].buf = nullptr;
            if (s == 0) {
                c.cap = 0;
            }
            break;
        }
    }
}

// quantize ncols contiguous columns of src1 (or reuse them from earlier in this pass); returns the plane base:
// the int8 plane of all columns first (column k at + k*ne00), then the half2 plane (column k at + k*ne00/32)
static char * rp_quantize_src1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int64_t ne00,
        const int64_t ncols, ggml_cuda_pool_alloc<char> & own) {
    cudaStream_t stream = ctx.stream();
    static const bool use_cache = rp_q4_env("GGML_CUDA_RP_Q4_XCACHE", 1) != 0;
    const size_t xbytes = ncols * (ne00 + (ne00 / 32) * sizeof(half2));
    rp_q4_xcache & c = g_rp_q4_xcache[ctx.device];
    if (use_cache) {
        rp_xcache_ensure_init(c, stream);
    }
    char * xb = nullptr;
    bool   hit = false;
    if (use_cache && c.slots[0].buf != nullptr && xbytes <= c.cap) {
        const uint64_t gen = ggml_cuda_mmvq_q8_cache_gen(ctx.device);
        static const bool view_ok = rp_q4_env("GGML_CUDA_RP_XCACHE_VIEW", 1) != 0;
        const ggml_tensor * key = view_ok ? rp_xcache_root(src1) : src1;
        for (int s = 0; s < RP_XCACHE_SLOTS; ++s) {
            const rp_q4_xcache_slot & sl = c.slots[s];
            if (sl.buf != nullptr && sl.gen == gen && sl.data == src1->data &&
                    sl.ne0 == ne00 && sl.ne1 == ncols &&
                    (sl.t == key || sl.t == src1)) {
                hit = true;
                xb  = sl.buf;
                break;
            }
        }
        if (!hit) {
            int n_avail = 0;
            while (n_avail < RP_XCACHE_SLOTS && c.slots[n_avail].buf != nullptr) {
                ++n_avail;
            }
            c.cur = (c.cur + 1) % n_avail;
            rp_q4_xcache_slot & sl = c.slots[c.cur];
            sl.t = key; sl.data = src1->data; sl.ne0 = ne00; sl.ne1 = ncols; sl.gen = gen;
            xb = sl.buf;
        }
    } else {
        xb = own.alloc(xbytes);
    }
    if (!hit) {
        rp_q4_0_quantize_x<<<(ne00 * ncols + 255) / 256, 256, 0, stream>>>(
            (const float *) src1->data, (int8_t *) xb, (half2 *) (xb + ncols * ne00), (int) (ne00 * ncols));
    }
    return xb;
}

// Claim an activation cache slot for t (ncols columns of ne00) without quantizing: the caller writes the planes itself
// (norm-q.cu, fattn, glu_id_q, hc_up_pre_q). 4-slot ring keeps live producers and consumers from colliding;
// avoid_buf ensures a fused producer never overwrites the input slot it is currently reading.
char * ggml_cuda_rp_xcache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * t, const int64_t ne00,
        const int64_t ncols, const void * avoid_buf) {
    static const bool use_cache = rp_q4_env("GGML_CUDA_RP_Q4_XCACHE", 1) != 0;
    rp_q4_xcache & c = g_rp_q4_xcache[ctx.device];
    if (use_cache) {
        rp_xcache_ensure_init(c, ctx.stream());
    }
    const size_t xbytes = (size_t) ncols * (size_t) (ne00 + (ne00 / 32) * sizeof(half2));
    if (!use_cache || c.slots[0].buf == nullptr || xbytes > c.cap) {
        return nullptr;
    }
    int n_avail = 0;
    while (n_avail < RP_XCACHE_SLOTS && c.slots[n_avail].buf != nullptr) {
        ++n_avail;
    }
    if (avoid_buf != nullptr && n_avail < 2) {
        return nullptr;
    }
    const uint64_t gen = ggml_cuda_mmvq_q8_cache_gen(ctx.device);
    const ggml_tensor * key = rp_xcache_root(t);
    // Invalidate any stale entry pointing at the same overwritten buffer address (in-place compute reuse)
    for (int s = 0; s < n_avail; ++s) {
        if (c.slots[s].data == t->data) {
            c.slots[s].gen = 0;
        }
    }
    int next = (c.cur + 1) % n_avail;
    if (avoid_buf != nullptr && c.slots[next].buf == avoid_buf) {
        next = (next + 1) % n_avail;
    }
    c.cur = next;
    rp_q4_xcache_slot & sl = c.slots[c.cur];
    sl.t = key; sl.data = t->data; sl.ne0 = ne00; sl.ne1 = ncols; sl.gen = gen;
    return sl.buf;
}

struct rp_moe_dedup_cache {
    const ggml_tensor * ids_t    = nullptr;
    const void        * ids_data = nullptr;
    int64_t             n_used   = 0;
    int64_t             n_tok    = 0;
    int64_t             ids_s1   = 0;
    uint64_t            gen      = 0;
    rp_moe_dedup_meta * buf      = nullptr;
};
static rp_moe_dedup_cache g_rp_moe_dedup[GGML_CUDA_MAX_DEVICES];

static rp_moe_dedup_meta * rp_moe_dedup_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * ids,
        const int64_t n_expert, ggml_cuda_pool_alloc<rp_moe_dedup_meta> & own) {
    static const bool on = rp_q4_env("GGML_CUDA_RP_MOE_DEDUP", 1) != 0;
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t n_assign = n_used * n_tok;
    if (!on || n_tok < 2 || n_tok > 8 || n_assign > 64 || n_expert <= 0 || n_expert > 512) {
        return nullptr;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t ids_s1 = ids->nb[1] / sizeof(int32_t);
    rp_moe_dedup_cache & c = g_rp_moe_dedup[ctx.device];
    if (c.buf == nullptr && !rp_q4_capturing(stream)) {
        if (cudaMalloc((void **) &c.buf, sizeof(rp_moe_dedup_meta)) != cudaSuccess) {
            (void) cudaGetLastError();
            c.buf = nullptr;
        }
    }
    rp_moe_dedup_meta * meta = nullptr;
    bool hit = false;
    if (c.buf != nullptr) {
        const uint64_t gen = ggml_cuda_mmvq_q8_cache_gen(ctx.device);
        hit = (c.ids_t == ids && c.ids_data == ids->data && c.n_used == n_used && c.n_tok == n_tok &&
               c.ids_s1 == ids_s1 && c.gen == gen);
        c.ids_t = ids; c.ids_data = ids->data; c.n_used = n_used; c.n_tok = n_tok; c.ids_s1 = ids_s1; c.gen = gen;
        meta = c.buf;
    } else {
        meta = own.alloc(1);
    }
    if (!hit) {
        rp_compact_moe_ids_k<<<1, 64, 0, stream>>>(
            (const int32_t *) ids->data, (uint32_t) n_used, (uint32_t) n_assign,
            (uint32_t) ids_s1, (uint32_t) n_expert, meta);
    }
    return meta;
}

template <ggml_type WT, int GLU, int NC>
static void rp_mmv_nc_launch(const rp_q4_mats & mats, const int8_t * xq, const half2 * xds,
        const int64_t ne00, const uint32_t waves, const int lpr, cudaStream_t stream) {
    constexpr int  R     = GLU != 0 ? 1 : 2;
    constexpr int  W     = 4;
    const dim3     grid((waves + W - 1) / W, 1, 1);
    const dim3     block(64, W, 1);
    constexpr bool RS_OK = WT == GGML_TYPE_Q4_0;
    static const bool rs_kernel = rp_q4_env("GGML_CUDA_RP_ROWSCALE_KERNEL", 1) != 0;
    const bool rs = RS_OK && rs_kernel && mats.n > 0 && mats.rs_mask == (1u << mats.n) - 1;
#define RP_NC_L(L) \
    if (lpr == L) { \
        if constexpr (RS_OK) { \
            if (rs) { rp_mmv_nc<WT, L, R, GLU, NC, true><<<grid, block, 0, stream>>>(mats, xq, xds, (uint32_t) ne00); return; } \
        } \
        rp_mmv_nc<WT, L, R, GLU, NC, false><<<grid, block, 0, stream>>>(mats, xq, xds, (uint32_t) ne00); return; \
    }
    if constexpr (WT == GGML_TYPE_Q8_0) {
        RP_NC_L(64) RP_NC_L(32) RP_NC_L(16)
    } else {
        RP_NC_L(32) RP_NC_L(16)
    }
#undef RP_NC_L
    GGML_ABORT("rp_mmv_nc: unsupported lpr %d", lpr);
}

template <ggml_type WT, int GLU = 0>
static void rp_mmv_id_dedup_launch(const rp_q4_ids & idp, const rp_moe_dedup_meta * meta,
        const int8_t * xq, const half2 * xds, const int64_t ne00, const uint32_t waves,
        const uint32_t max_slots, const int lpr, cudaStream_t stream) {
    constexpr int R = GLU != 0 ? 1 : 2;
    constexpr int W = 4;
    const dim3 grid((waves + W - 1) / W, max_slots, 1);
    const dim3 block(64, W, 1);
    if (lpr == 64) {
        rp_mmv_id_dedup<WT, 64, R, GLU><<<grid, block, 0, stream>>>(idp, meta, xq, xds, (uint32_t) ne00);
    } else if (lpr == 32) {
        rp_mmv_id_dedup<WT, 32, R, GLU><<<grid, block, 0, stream>>>(idp, meta, xq, xds, (uint32_t) ne00);
    } else {
        rp_mmv_id_dedup<WT, 16, R, GLU><<<grid, block, 0, stream>>>(idp, meta, xq, xds, (uint32_t) ne00);
    }
}

// lanes per row and chunk-columns in flight. Measured on Gemma 4 / Qwen3 (tg128, 150 W): more lanes per row (more
// loads in flight) beats fewer idle lanes: 64 lanes from 128 chunks up, 32 below (Gemma 4: 106.5 with 16 lanes for
// the 704-wide MoE down rows, 107.2 with 32; 102.6 with a rule that minimised idle lanes).
template <ggml_type WT>
static void rp_pick_shape(const int64_t ne00, const bool moe, int & lpr, int & u) {
    const int64_t n_ch = (ne00 / 32) << (WT == GGML_TYPE_Q8_0 ? 1 : 0);
    static const int u_q8 = rp_q4_env("GGML_CUDA_RP_Q8_UNROLL", 4);
    static const int u_q4 = rp_q4_env("GGML_CUDA_RP_Q4_UNROLL", 2);
    static const int lpr_dense = rp_q4_env("GGML_CUDA_RP_LPR_DENSE", 0);
    static const int lpr_moe   = rp_q4_env("GGML_CUDA_RP_LPR_MOE", 0);
    const int forced = moe ? lpr_moe : lpr_dense;
    // Q4_K (canonical, a header load per chunk): one chunk-column in flight and 32 lanes per dense row measured best,
    // Qwen3-8B Q4_K_M tg128: 84.4 (64 lanes, U=2), 88.0 (64, U=1), 88.2-88.8 (32, U=1), 86.7 (16, U=1)
    static const int u_q4k = rp_q4_env("GGML_CUDA_RP_Q4K_UNROLL", 1);
    // IQ4_NL LUT expand: U=2 measured +4.5% over U=1 on Qwen3-8B IQ4_NL (101.2 vs 96.8 t/s).
    static const int u_iq4   = rp_q4_env("GGML_CUDA_RP_IQ4_UNROLL", 2);
    static const int lpr_iq4 = rp_q4_env("GGML_CUDA_RP_IQ4_LPR", 0);
    constexpr bool KQ = WT == GGML_TYPE_Q4_K || WT == GGML_TYPE_Q5_K || WT == GGML_TYPE_Q6_K;
    const int auto_lpr = KQ && !moe ? 32 : n_ch >= 128 ? 64 : (!moe && n_ch <= 16 ? 8 : 32);
    const int eff_forced = (WT == GGML_TYPE_IQ4_NL && lpr_iq4 != 0) ? lpr_iq4 : forced;
    lpr = eff_forced == 64 || eff_forced == 32 || eff_forced == 16 || eff_forced == 8 ? eff_forced : auto_lpr;
    u   = WT == GGML_TYPE_Q8_0 ? u_q8 : KQ ? u_q4k : WT == GGML_TYPE_IQ4_NL ? u_iq4 : u_q4;
    // a second (or fourth) chunk-column that no lane of the group ever reaches only costs registers
    while (u > 1 && (int64_t) lpr * (u / 2) >= n_ch) {
        u /= 2;
    }
}

template <ggml_type WT, bool ID, int GLU = 0, int NC = 1, int R_OV = 0>
static void rp_mmv_launch(const rp_q4_mats & mats, const rp_q4_ids & idp, const int8_t * xq, const half2 * xds,
        const int64_t ne00, const uint32_t waves, const uint32_t slots, const int lpr, const int u, cudaStream_t stream) {
    // GLU mode loads gate and up together: one row per wave keeps its registers at the plain kernel's 2 rows
    constexpr int R = R_OV > 0 ? R_OV : (GLU ? 1 : 2);
    static const int r1_w = rp_q4_env("GGML_CUDA_RP_R1_W", 1);
    const uint32_t W = (R_OV == 1) ? (uint32_t) (r1_w == 2 ? 2 : r1_w == 4 ? 4 : 1) : 4u;
    const dim3 grid((waves + W - 1) / W, slots, 1);
    const dim3 block(64, W, 1);
    constexpr bool RS_OK = WT == GGML_TYPE_Q4_0 && !ID;
    static const bool rs_kernel = rp_q4_env("GGML_CUDA_RP_ROWSCALE_KERNEL", 1) != 0;
    const bool rs = RS_OK && rs_kernel && mats.n > 0 && mats.rs_mask == (1u << mats.n) - 1;
#define RP_MMV_CASE(L, UU) \
    if (lpr == L && u == UU) { \
        if constexpr (RS_OK) { \
            if (rs) { rp_mmv<WT, L, R, UU, ID, GLU, NC, true><<<grid, block, 0, stream>>>(mats, idp, xq, xds, (uint32_t) ne00); return; } \
        } \
        rp_mmv<WT, L, R, UU, ID, GLU, NC><<<grid, block, 0, stream>>>(mats, idp, xq, xds, (uint32_t) ne00); return; }
    if constexpr (GLU != 0) {
        if constexpr (WT == GGML_TYPE_Q8_0) {
            RP_MMV_CASE(64, 4) RP_MMV_CASE(32, 4) RP_MMV_CASE(64, 2) RP_MMV_CASE(32, 2)
        } else {
            RP_MMV_CASE(64, 2) RP_MMV_CASE(32, 2)
        }
        RP_MMV_CASE(64, 1) RP_MMV_CASE(32, 1)
    } else {
        if constexpr (WT == GGML_TYPE_Q8_0) {
            RP_MMV_CASE(64, 4) RP_MMV_CASE(32, 4) RP_MMV_CASE(16, 4) RP_MMV_CASE(8, 4)
            RP_MMV_CASE(64, 2) RP_MMV_CASE(32, 2) RP_MMV_CASE(16, 2) RP_MMV_CASE(8, 2)
        } else {
            RP_MMV_CASE(64, 2) RP_MMV_CASE(32, 2) RP_MMV_CASE(16, 2) RP_MMV_CASE(8, 2)
        }
        RP_MMV_CASE(64, 1) RP_MMV_CASE(32, 1) RP_MMV_CASE(16, 1) RP_MMV_CASE(8, 1)
    }
#undef RP_MMV_CASE
    GGML_ABORT("rp_mmv: no instance for lpr %d u %d", lpr, u);
}

static void rp_mmv_multi_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, const int n,
        ggml_tensor * out0, const ggml_tensor * res0, float out_scale = 1.0f);

void ggml_cuda_rp_q4_0_mmv_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, const int n) {
    rp_mmv_multi_impl(ctx, mms, n, nullptr, nullptr, 1.0f);
}

// one mat-vec (1..8 cols) whose result feeds a residual ADD: writes mm + residual to out (the ADD node)
void ggml_cuda_rp_q4_0_mmv_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * residual,
        ggml_tensor * out) {
    GGML_ASSERT(residual->type == GGML_TYPE_F32 && ggml_nelements(residual) == ggml_nelements(mm));
    rp_mmv_multi_impl(ctx, &mm, 1, out, residual, 1.0f);
}

// one mat-vec (1..8 cols) followed by SCALE(mm, s) (bias == 0): writes s * mm to scale_out in one launch
void ggml_cuda_rp_q4_0_mmv_scale(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * scale_out) {
    const float s = ggml_get_op_params_f32(scale_out, 0);
    rp_mmv_multi_impl(ctx, &mm, 1, scale_out, nullptr, s);
}

static int rp_pick_nc_lpr(const ggml_type wt, const int64_t ne00, const int64_t total_rows, const int64_t ncols) {
    static const int env_lpr = rp_q4_env("GGML_CUDA_RP_NC_LPR", 0);
    if (env_lpr == 16 || env_lpr == 32 || (env_lpr == 64 && wt == GGML_TYPE_Q8_0)) {
        return env_lpr;
    }
    if (wt == GGML_TYPE_Q8_0) {
        return (ne00 / 32) >= 64 ? 64 : 32;
    }
    // For Q4_0/IQ4_NL/Q4_1: wide rows + wide batch (NC >= 6, K >= 4096, M >= 4096) prefer LPR=16 (32 rows/block,
    // half the LDS barriers and half the L2 activation traffic); narrower shapes prefer LPR=32 (16 rows/block, STEPS=1).
    if (ncols >= 6 && ne00 >= 4096 && total_rows >= 4096) {
        return 16;
    }
    return 32;
}

// ---- W3P2 (Planar 3-bit, 8-entry LUT via v_perm_b32) dense mat-vec kernels ----
// Row-local contiguous layout inside tensor->data (128 weights = 48 B = 3 x uint4):
//   qrow[0 * n_ch128 + c] = q2 of weights 0..63   (uint4, unit-stride coalesced)
//   qrow[1 * n_ch128 + c] = q2 of weights 64..127 (uint4, unit-stride coalesced)
//   qrow[2 * n_ch128 + c] = {q1_0.x, q1_0.y, q1_1.x, q1_1.y} (uint4, unit-stride coalesced)
//   d plane at +d_off: SM=0 per-row [ne1], SM=1 per-64 [ne1 x 2*n_ch128], SM=2 per-32 [ne1 x 4*n_ch128]
struct rp_w3p2_mats {
    const uint8_t * w[RP_Q4_MAX_MATS];
    float *         dst[RP_Q4_MAX_MATS];
    const float *   res[RP_Q4_MAX_MATS];
    uint32_t        ne01[RP_Q4_MAX_MATS];
    uint32_t        wave_end[RP_Q4_MAX_MATS];
    uint32_t        lut_lo[RP_Q4_MAX_MATS];
    uint32_t        lut_hi[RP_Q4_MAX_MATS];
    uint32_t        rs_u4[RP_Q4_MAX_MATS];
    size_t          d_off[RP_Q4_MAX_MATS];
    uint32_t        q4_mask;   // bit k: matrix k is plain repacked Q4_0 (mixed W3P2+Q4_0 multi-mat, GLU==0)
    int             n;
};

// Quarter-per-lane single-token W3P2 mat-vec: each lane handles 32 weights (uint2 q2 + uint32 q1 = 12 B,
// 25% less traffic than W4-row's 16 B) with R=2 activation reuse and U=1..2 latency-hiding chunks in flight.
template <int LPR, int R, int U, int GLU, int SM>
static __global__ void __launch_bounds__(256) rp_mmv_w3p2(
        const rp_w3p2_mats mats, const int8_t * __restrict__ xq, const half2 * __restrict__ xds,
        const uint32_t ne00) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int G  = 64 / LPR;
    constexpr int NM = GLU != 0 ? 2 : 1;

    const uint32_t n_sub   = ne00 >> 5;   // 32-weight quarters
    const uint32_t n_ch128 = ne00 >> 7;
    const uint32_t li      = threadIdx.x % LPR;
    const uint32_t grp     = threadIdx.x / LPR;
    const uint32_t lq      = li & 3u;     // constant across iterations since LPR % 4 == 0!

    const uint8_t * wb[NM];
    uint32_t        lut_lo[NM], lut_hi[NM], rs_u4[NM];
    size_t          d_off[NM];
    float         * dst;
    const float   * res = nullptr;
    uint32_t        ne01;
    uint32_t        wave_local;

    if constexpr (GLU != 0) {
        wave_local = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
        if (wave_local >= mats.wave_end[0]) { return; }
        dst  = mats.dst[0];
        ne01 = mats.ne01[0];
#pragma unroll
        for (int mm = 0; mm < 2; ++mm) {
            wb[mm]     = mats.w[mm];
            lut_lo[mm] = mats.lut_lo[mm];
            lut_hi[mm] = mats.lut_hi[mm];
            rs_u4[mm]  = mats.rs_u4[mm];
            d_off[mm]  = mats.d_off[mm];
        }
    } else {
        const uint32_t wave = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
        int m = 0;
#pragma unroll
        for (int k = 0; k < RP_Q4_MAX_MATS - 1; ++k) {
            m += (k < mats.n - 1 && wave >= mats.wave_end[k]) ? 1 : 0;
        }
        if (wave >= mats.wave_end[m]) { return; }
        wb[0]      = mats.w[m];
        lut_lo[0]  = mats.lut_lo[m];
        lut_hi[0]  = mats.lut_hi[m];
        rs_u4[0]   = mats.rs_u4[m];
        d_off[0]   = mats.d_off[m];
        dst        = mats.dst[m];
        res        = mats.res[m];
        ne01       = mats.ne01[m];
        wave_local = wave - (m > 0 ? mats.wave_end[m - 1] : 0);
        if ((mats.q4_mask >> m) & 1u) {
            const uint32_t row0 = (wave_local * G + grp) * R;
            if (wave_local * G * R >= ne01) { return; }
            const typename rp_traits<GGML_TYPE_Q4_0>::geom g(ne00, ne01);
            const uint4    * qsp = reinterpret_cast<const uint4 *>(wb[0]);
            const uint16_t * dp  = reinterpret_cast<const uint16_t *>(wb[0] + g.dplane_off);
            const uint4    * x4  = reinterpret_cast<const uint4 *>(xq);
            float acc_q[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { acc_q[r] = 0.0f; }
            constexpr uint32_t mk = 0x0F0F0F0Fu;
            for (uint32_t sb = li; sb < n_sub; sb += LPR) {
                const uint4 x0  = x4[2u * sb];
                const uint4 x1  = x4[2u * sb + 1u];
                const half2 dsh = xds[sb];
                const float dx  = __low2float(dsh);
                const int   sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t row = min(row0 + r, ne01 - 1);
                    const uint4    q   = qsp[(size_t) row * g.rs_u4 + sb];
                    const float    dw  = __half2float(*reinterpret_cast<const __half *>(&dp[(size_t) row * n_sub + sb]));
                    int s = 0;
                    s = ggml_cuda_dp4a((int) (q.x & mk),        (int) x0.x, s);
                    s = ggml_cuda_dp4a((int) (q.y & mk),        (int) x0.y, s);
                    s = ggml_cuda_dp4a((int) (q.z & mk),        (int) x0.z, s);
                    s = ggml_cuda_dp4a((int) (q.w & mk),        (int) x0.w, s);
                    s = ggml_cuda_dp4a((int) ((q.x >> 4) & mk), (int) x1.x, s);
                    s = ggml_cuda_dp4a((int) ((q.y >> 4) & mk), (int) x1.y, s);
                    s = ggml_cuda_dp4a((int) ((q.z >> 4) & mk), (int) x1.z, s);
                    s = ggml_cuda_dp4a((int) ((q.w >> 4) & mk), (int) x1.w, s);
                    acc_q[r] += dw * dx * (float) (s - 8 * sq);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc_q[r] = rp_warp_reduce_sum<LPR>(acc_q[r]);
            }
            if (li == 0) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < ne01) {
                        dst[row0 + r] = res != nullptr ? acc_q[r] + res[row0 + r] : acc_q[r];
                    }
                }
            }
            return;
        }
    }

    const uint32_t row0 = (wave_local * G + grp) * R;
    if (wave_local * G * R >= ne01) { return; }

    const uint2    * qp2[NM];
    const uint32_t * qp1[NM];
    const uint16_t * dp16[NM];
#pragma unroll
    for (int mm = 0; mm < NM; ++mm) {
        qp2[mm]  = reinterpret_cast<const uint2 *>(wb[mm]);
        qp1[mm]  = reinterpret_cast<const uint32_t *>(wb[mm]);
        dp16[mm] = reinterpret_cast<const uint16_t *>(wb[mm] + d_off[mm]);
    }
    const uint4 * x4 = reinterpret_cast<const uint4 *>(xq);

    size_t rq2_base[NM][R], rq1_base[NM][R], rd[R];
    float  acc[NM][R];
    float  drow[NM][R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        rd[r] = (size_t) row * (SM == 1 ? (n_sub >> 1) : n_sub);
#pragma unroll
        for (int mm = 0; mm < NM; ++mm) {
            const size_t row_u4 = (size_t) row * rs_u4[mm];
            rq2_base[mm][r] = 2 * (row_u4 + (size_t) (lq >> 1) * n_ch128) + (lq & 1u);
            rq1_base[mm][r] = 4 * (row_u4 + (size_t) 2 * n_ch128) + lq;
            acc[mm][r] = 0.0f;
            if constexpr (SM == 0) {
                drow[mm][r] = __half2float(*reinterpret_cast<const __half *>(&dp16[mm][row]));
            }
        }
    }

    for (uint32_t sb0 = li; sb0 < n_sub; sb0 += LPR * U) {
        uint2    q2[NM][U][R];
        uint32_t q1[NM][U][R];
        uint16_t d16[NM][U][R];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t sb = sb0 + LPR * u < n_sub ? sb0 + LPR * u : sb0;
            const uint32_t c  = sb >> 2;
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int mm = 0; mm < NM; ++mm) {
                    q2[mm][u][r] = qp2[mm][rq2_base[mm][r] + 2 * c];
                    q1[mm][u][r] = qp1[mm][rq1_base[mm][r] + 4 * c];
                    if constexpr (SM == 1) {
                        d16[mm][u][r] = dp16[mm][rd[r] + (sb >> 1)];
                    } else if constexpr (SM == 2) {
                        d16[mm][u][r] = dp16[mm][rd[r] + sb];
                    }
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint32_t sb = sb0 + LPR * u;
            if (u > 0 && sb >= n_sub) { break; }
            const float dx = __low2float(xds[sb]);
            const uint4 x0 = x4[2 * sb + 0];
            const uint4 x1 = x4[2 * sb + 1];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int mm = 0; mm < NM; ++mm) {
                    const int s = rp_w3p2_dot32(q2[mm][u][r].x, q2[mm][u][r].y, q1[mm][u][r],
                        lut_hi[mm], lut_lo[mm], x0, x1);
                    if constexpr (SM == 0) {
                        acc[mm][r] += dx * (float) s;
                    } else {
                        const float dw = __half2float(*reinterpret_cast<const __half *>(&d16[mm][u][r]));
                        acc[mm][r] += dw * dx * (float) s;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int mm = 0; mm < NM; ++mm) {
            acc[mm][r] = rp_warp_reduce_sum<LPR>(acc[mm][r]);
            if constexpr (SM == 0) {
                acc[mm][r] *= drow[mm][r];
            }
        }
    }
    if (li == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < ne01) {
                if constexpr (GLU == 1) {
                    const float gt = acc[0][r];
                    dst[row0 + r] = gt / (1.0f + expf(-gt)) * acc[NM - 1][r];
                } else if constexpr (GLU == 2) {
                    const float gt = acc[0][r];
                    const float GELU_COEF_A    = 0.044715f;
                    const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                    dst[row0 + r] = 0.5f * gt * (1.0f + tanhf(SQRT_2_OVER_PI * gt * (1.0f + GELU_COEF_A * gt * gt))) * acc[NM - 1][r];
                } else {
                    dst[row0 + r] = res != nullptr ? acc[0][r] + res[row0 + r] : acc[0][r];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(mats, xq, xds, ne00);
    NO_DEVICE_CODE;
#endif
}

// Multi-column (NC = 2..8) LDS-tiled W3P2 mat-vec: quarter-per-lane LPR=32 (G=2 groups/wave, R=2 -> 16 rows/block),
// TK=8 chunks of 128w = 32 quarters = 1024 weights/tile (9 KiB LDS). Each lane unpacks ONE 32-weight quarter
// (3 weight VGPRs!) and dots across all NC columns with 100% coalesced cache-line reads and zero double LDS reads.
template <int R, int GLU, int NC, int SM>
static __global__ void __launch_bounds__(256) rp_mmv_w3p2_nc(
        const rp_w3p2_mats mats, const int8_t * __restrict__ xq, const half2 * __restrict__ xds,
        const uint32_t ne00) {
    static_assert(NC >= 2 && NC <= 8, "rp_mmv_w3p2_nc: NC must be 2..8");
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int LPR = 32;
    constexpr int G   = 64 / LPR;   // 2 row groups/wave
    constexpr int NM  = GLU != 0 ? 2 : 1;
    constexpr int TK  = 8;          // 8 chunks of 128w = 32 quarters = 1024 weights/tile

    __shared__ uint4 s_x[NC][64];
    __shared__ half2 s_ds[NC][32];

    const uint32_t tid = threadIdx.y * 64 + threadIdx.x;
    const uint32_t li  = threadIdx.x & 31u;   // quarter 0..31 within the 1024-weight tile
    const uint32_t grp = threadIdx.x >> 5;
    const uint32_t lc  = li >> 2;             // chunk 0..7 within tile
    const uint32_t lq  = li & 3u;             // quarter 0..3 within 128-weight chunk

    const uint8_t * wb[NM];
    uint32_t        lut_lo[NM], lut_hi[NM], rs_u4[NM];
    size_t          d_off[NM];
    float         * dst = mats.dst[0];
    const float   * res = nullptr;
    uint32_t        ne01 = mats.ne01[0];
    uint32_t        wave_local = 0;
    bool            wave_active = false;

    if constexpr (GLU != 0) {
        wave_local  = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
        wave_active = (wave_local < mats.wave_end[0]) && (wave_local * G * R < ne01);
#pragma unroll
        for (int mm = 0; mm < 2; ++mm) {
            wb[mm]     = mats.w[mm];
            lut_lo[mm] = mats.lut_lo[mm];
            lut_hi[mm] = mats.lut_hi[mm];
            rs_u4[mm]  = mats.rs_u4[mm];
            d_off[mm]  = mats.d_off[mm];
        }
    } else {
        const uint32_t wave = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
        int m = 0;
#pragma unroll
        for (int k = 0; k < RP_Q4_MAX_MATS - 1; ++k) {
            m += (k < mats.n - 1 && wave >= mats.wave_end[k]) ? 1 : 0;
        }
        wb[0]       = mats.w[m];
        lut_lo[0]   = mats.lut_lo[m];
        lut_hi[0]   = mats.lut_hi[m];
        rs_u4[0]    = mats.rs_u4[m];
        d_off[0]    = mats.d_off[m];
        dst         = mats.dst[m];
        res         = mats.res[m];
        ne01        = mats.ne01[m];
        wave_local  = wave - (m > 0 ? mats.wave_end[m - 1] : 0);
        wave_active = (wave < mats.wave_end[m]) && (wave_local * G * R < ne01);
    }

    const uint32_t n_ch128 = ne00 >> 7;
    const uint32_t row0    = (wave_local * G + grp) * R;
    const uint4  * x4      = reinterpret_cast<const uint4 *>(xq);
    const uint32_t x4_s    = ne00 / 16;
    const uint32_t ds_s    = ne00 / 32;

    const uint2    * qp2[NM];
    const uint32_t * qp1[NM];
    const uint16_t * dp16[NM];
    size_t rq2_base[NM][R], rq1_base[NM][R], rd[R];
    float  acc[NC][NM][R];
    float  drow[NM][R];
#pragma unroll
    for (int mm = 0; mm < NM; ++mm) {
        qp2[mm]  = reinterpret_cast<const uint2 *>(wb[mm]);
        qp1[mm]  = reinterpret_cast<const uint32_t *>(wb[mm]);
        dp16[mm] = reinterpret_cast<const uint16_t *>(wb[mm] + d_off[mm]);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        rd[r] = (size_t) row * (SM == 1 ? (2 * n_ch128) : (4 * n_ch128));
#pragma unroll
        for (int mm = 0; mm < NM; ++mm) {
            const size_t row_u4 = (size_t) row * rs_u4[mm];
            // Plane 0 (q2_lo, half=0) at row_u4 + 0*n_ch128; Plane 1 (q2_hi, half=1) at row_u4 + 1*n_ch128
            // In uint2 units: 2 * (row_u4 + (lq>>1)*n_ch128) + (lq & 1)
            rq2_base[mm][r] = 2 * (row_u4 + (size_t) (lq >> 1) * n_ch128) + (lq & 1u);
            // Plane 2 (q1) at row_u4 + 2*n_ch128, in uint32 units: 4 * (row_u4 + 2*n_ch128) + lq
            rq1_base[mm][r] = 4 * (row_u4 + (size_t) 2 * n_ch128) + lq;
            if constexpr (SM == 0) {
                drow[mm][r] = wave_active ? __half2float(*reinterpret_cast<const __half *>(&dp16[mm][row])) : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                acc[j][mm][r] = 0.0f;
            }
        }
    }

    for (uint32_t c_base = 0; c_base < n_ch128; c_base += TK) {
#pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t) (NC * 64); idx += 256) {
            const uint32_t col = idx >> 6;
            const uint32_t k4  = idx & 63;
            const uint32_t g4  = 8 * c_base + k4;
            if (g4 < x4_s) {
                s_x[col][k4] = x4[(size_t) col * x4_s + g4];
            }
        }
        const uint32_t col = tid >> 5;
        const uint32_t b32 = tid & 31;
        if (col < (uint32_t) NC && 4 * c_base + b32 < ds_s) {
            s_ds[col][b32] = xds[(size_t) col * ds_s + 4 * c_base + b32];
        }

        // Prefetch 12 B (uint2 q2 + uint32 q1) per (mm, r) BEFORE __syncthreads!
        uint2    q2v[NM][R];
        uint32_t q1v[NM][R];
        uint16_t d16[NM][R];
        const uint32_t c = c_base + lc;
        if (wave_active && c < n_ch128) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int mm = 0; mm < NM; ++mm) {
                    q2v[mm][r] = qp2[mm][rq2_base[mm][r] + 2 * c];
                    q1v[mm][r] = qp1[mm][rq1_base[mm][r] + 4 * c];
                    if constexpr (SM == 1) {
                        d16[mm][r] = dp16[mm][rd[r] + 2 * c + (lq >> 1)];
                    } else if constexpr (SM == 2) {
                        d16[mm][r] = dp16[mm][rd[r] + 4 * c + lq];
                    }
                }
            }
        }

        __syncthreads();

        if (wave_active && c < n_ch128) {
            uint4 lo[NM][R], hi[NM][R];
            float dw[NM][R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int mm = 0; mm < NM; ++mm) {
                    rp_w3p2_expand32(q2v[mm][r].x, q2v[mm][r].y, q1v[mm][r], lut_hi[mm], lut_lo[mm], lo[mm][r], hi[mm][r]);
                    if constexpr (SM != 0) {
                        dw[mm][r] = __half2float(*reinterpret_cast<const __half *>(&d16[mm][r]));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const uint4 x0 = s_x[j][2 * li + 0];
                const uint4 x1 = s_x[j][2 * li + 1];
                const float dx = __low2float(s_ds[j][li]);
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        int s = 0;
                        s = ggml_cuda_dp4a((int) lo[mm][r].x, (int) x0.x, s);
                        s = ggml_cuda_dp4a((int) lo[mm][r].y, (int) x0.y, s);
                        s = ggml_cuda_dp4a((int) lo[mm][r].z, (int) x0.z, s);
                        s = ggml_cuda_dp4a((int) lo[mm][r].w, (int) x0.w, s);
                        s = ggml_cuda_dp4a((int) hi[mm][r].x, (int) x1.x, s);
                        s = ggml_cuda_dp4a((int) hi[mm][r].y, (int) x1.y, s);
                        s = ggml_cuda_dp4a((int) hi[mm][r].z, (int) x1.z, s);
                        s = ggml_cuda_dp4a((int) hi[mm][r].w, (int) x1.w, s);
                        if constexpr (SM == 0) {
                            acc[j][mm][r] += dx * (float) s;
                        } else {
                            acc[j][mm][r] += dw[mm][r] * dx * (float) s;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!wave_active) { return; }

#pragma unroll
    for (int j = 0; j < NC; ++j) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
                acc[j][mm][r] = rp_warp_reduce_sum<LPR>(acc[j][mm][r]);
                if constexpr (SM == 0) {
                    acc[j][mm][r] *= drow[mm][r];
                }
            }
        }
    }

    if (li == 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t out_row = row0 + r;
                if (out_row < ne01) {
                    const size_t idx = (size_t) j * ne01 + out_row;
                    if constexpr (GLU == 1) {
                        const float gt = acc[j][0][r];
                        dst[idx] = gt / (1.0f + expf(-gt)) * acc[j][NM - 1][r];
                    } else if constexpr (GLU == 2) {
                        const float gt = acc[j][0][r];
                        const float GELU_COEF_A    = 0.044715f;
                        const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                        dst[idx] = 0.5f * gt * (1.0f + tanhf(SQRT_2_OVER_PI * gt * (1.0f + GELU_COEF_A * gt * gt))) * acc[j][NM - 1][r];
                    } else {
                        dst[idx] = res != nullptr ? acc[j][0][r] + res[idx] : acc[j][0][r];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(mats, xq, xds, ne00);
    NO_DEVICE_CODE;
#endif
}

template <int GLU, int SM>
static void rp_mmv_w3p2_launch_1(const rp_w3p2_mats & mats, const int8_t * xq, const half2 * xds,
        const int64_t ne00, const uint32_t waves, const int lpr, const int u, cudaStream_t stream) {
    constexpr int R = GLU != 0 ? 1 : 2;
    constexpr int W = 4;
    const dim3 grid((waves + W - 1) / W, 1, 1);
    const dim3 block(64, W, 1);
#define W3_L1(L, UU) if (lpr == L && u == UU) { rp_mmv_w3p2<L, R, UU, GLU, SM><<<grid, block, 0, stream>>>(mats, xq, xds, (uint32_t) ne00); return; }
    W3_L1(64, 2) W3_L1(32, 2) W3_L1(16, 2)
    W3_L1(64, 1) W3_L1(32, 1) W3_L1(16, 1)
#undef W3_L1
    GGML_ABORT("rp_mmv_w3p2: unsupported lpr %d u %d", lpr, u);
}

template <int GLU, int NC, int SM>
static void rp_mmv_w3p2_launch_nc(const rp_w3p2_mats & mats, const int8_t * xq, const half2 * xds,
        const int64_t ne00, const uint32_t waves, cudaStream_t stream) {
    constexpr int R = GLU != 0 ? 1 : 2;
    constexpr int W = 4;
    const dim3 grid((waves + W - 1) / W, 1, 1);
    const dim3 block(64, W, 1);
    rp_mmv_w3p2_nc<R, GLU, NC, SM><<<grid, block, 0, stream>>>(mats, xq, xds, (uint32_t) ne00);
}

static void rp_w3p2_pick_shape_1(const int64_t ne00, const uint8_t sm, int & lpr, int & u) {
    const int64_t n_sub = ne00 / 32;
    static const int env_lpr = rp_q4_env("GGML_CUDA_RP_W3P2_LPR", 0);
    static const int env_u   = rp_q4_env("GGML_CUDA_RP_W3P2_UNROLL", 0);
    lpr = (env_lpr == 64 || env_lpr == 32 || env_lpr == 16) ? env_lpr
        : (n_sub >= 128 ? 64 : 32);
    u = env_u > 0 ? (env_u >= 2 ? 2 : 1) : (sm == 0 ? 1 : 2);
    while (u > 1 && (int64_t) lpr * (u / 2) >= n_sub) {
        u /= 2;
    }
}

static void rp_w3p2_dispatch(ggml_backend_cuda_context & ctx,
        const ggml_tensor * const * src0s, float * const * dsts, const float * const * ress,
        const int n, const ggml_tensor * src1, const int64_t ncols, const int glu_act,
        const char * xb_override = nullptr) {
    const int64_t ne00 = src0s[0]->ne[0];
    rp_w3p2_info infos[RP_Q4_MAX_MATS] = {};
    uint32_t q4_mask = 0;
    uint8_t  sm = 0;
    bool     sm_set = false;
    for (int k = 0; k < n; ++k) {
        if (ggml_cuda_repack_get_w3p2(src0s[k], infos[k])) {
            if (!sm_set) {
                sm = infos[k].scale_mode;
                sm_set = true;
            }
            GGML_ASSERT(infos[k].scale_mode == sm);
        } else {
            GGML_ASSERT(ncols == 1 && glu_act == 0 && src0s[k]->type == GGML_TYPE_Q4_0 && !ggml_cuda_repack_is_rowscale(src0s[k]));
            q4_mask |= 1u << k;
        }
    }
    GGML_ASSERT(sm_set);
    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    const char * xb = xb_override ? xb_override : rp_quantize_src1(ctx, src1, ne00, ncols, xown);
    const int8_t * xq  = (const int8_t *) xb;
    const half2  * xds = (const half2 *) (xb + ncols * ne00);
    cudaStream_t stream = ctx.stream();

    int lpr = 32, u = 2;
    if (ncols == 1) {
        rp_w3p2_pick_shape_1(ne00, sm, lpr, u);
    }
    const uint32_t R = glu_act != 0 ? 1u : 2u;
    const uint32_t rows_per_wave = (64u / (uint32_t) lpr) * R;

    rp_w3p2_mats mats = {};
    uint32_t waves = 0;
    for (int k = 0; k < n; ++k) {
        mats.w[k]      = (const uint8_t *) src0s[k]->data;
        mats.dst[k]    = dsts[k];
        mats.res[k]    = ress ? ress[k] : nullptr;
        mats.ne01[k]   = (uint32_t) src0s[k]->ne[1];
        mats.lut_lo[k] = infos[k].lut_lo;
        mats.lut_hi[k] = infos[k].lut_hi;
        mats.rs_u4[k]  = infos[k].rs_u4;
        mats.d_off[k]  = infos[k].d_off;
        if (glu_act == 0 || k == 0) {
            waves += (mats.ne01[k] + rows_per_wave - 1) / rows_per_wave;
        }
        mats.wave_end[k] = waves;
    }
    mats.q4_mask = q4_mask;
    mats.n = n;

    if (ncols == 1) {
#define W3_D1(G_, S_) rp_mmv_w3p2_launch_1<G_, S_>(mats, xq, xds, ne00, waves, lpr, u, stream)
#define W3_D1_G(G_) if (sm == 0) W3_D1(G_, 0); else if (sm == 1) W3_D1(G_, 1); else W3_D1(G_, 2);
        if (glu_act == 1)      { W3_D1_G(1) }
        else if (glu_act == 2) { W3_D1_G(2) }
        else                   { W3_D1_G(0) }
#undef W3_D1_G
#undef W3_D1
    } else {
#define W3_DN(G_, N_, S_) rp_mmv_w3p2_launch_nc<G_, N_, S_>(mats, xq, xds, ne00, waves, stream)
#define W3_DN_S(G_, N_) if (sm == 0) W3_DN(G_, N_, 0); else if (sm == 1) W3_DN(G_, N_, 1); else W3_DN(G_, N_, 2);
#define W3_DN_N(G_) switch (ncols) { \
            case 2: W3_DN_S(G_, 2) break; case 3: W3_DN_S(G_, 3) break; case 4: W3_DN_S(G_, 4) break; \
            case 5: W3_DN_S(G_, 5) break; case 6: W3_DN_S(G_, 6) break; case 7: W3_DN_S(G_, 7) break; \
            default: W3_DN_S(G_, 8) break; }
        if (glu_act == 1)      { W3_DN_N(1) }
        else if (glu_act == 2) { W3_DN_N(2) }
        else                   { W3_DN_N(0) }
#undef W3_DN_N
#undef W3_DN_S
#undef W3_DN
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_rp_w3p2_mmv_slice(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    const int64_t s11  = src1->nb[1] / sizeof(float);
    const size_t  ds1  = dst->nb[1] / sizeof(float);
    GGML_ASSERT(ne11 >= 1 && ne11 <= 16 && src1->ne[2] == 1 && src1->ne[3] == 1);

    // Quantize all ne11 columns into one contiguous [xq | xds] plane
    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    const size_t xbytes = (size_t) ne11 * (size_t) (ne00 + (ne00 / 32) * sizeof(half2));
    char * xb = nullptr;
    if (s11 == ne00) {
        xb = rp_quantize_src1(ctx, src1, ne00, ne11, xown);
    } else {
        xb = xown.alloc(xbytes);
        for (int64_t col = 0; col < ne11; ++col) {
            rp_q4_0_quantize_x<<<(ne00 + 255) / 256, 256, 0, ctx.stream()>>>(
                (const float *) src1->data + col * s11,
                (int8_t *) (xb + col * ne00),
                (half2 *) (xb + ne11 * ne00) + col * (ne00 / 32),
                (int) ne00);
        }
    }

    const int64_t n_chunks = (ne11 + 7) / 8;
    for (int64_t ch = 0; ch < n_chunks; ++ch) {
        const int64_t c0 = ne11 * ch / n_chunks;
        const int64_t nc = ne11 * (ch + 1) / n_chunks - c0;
        // Build a tight [nc * ne00 | nc * ne00/32] view when chunked
        const char * x_chunk = xb;
        ggml_cuda_pool_alloc<char> cown(ctx.pool());
        if (n_chunks > 1) {
            char * cb = cown.alloc((size_t) nc * (size_t) (ne00 + (ne00 / 32) * sizeof(half2)));
            CUDA_CHECK(cudaMemcpyAsync(cb, xb + c0 * ne00, (size_t) nc * (size_t) ne00,
                cudaMemcpyDeviceToDevice, ctx.stream()));
            CUDA_CHECK(cudaMemcpyAsync(cb + nc * ne00,
                xb + ne11 * ne00 + c0 * (ne00 / 32) * sizeof(half2),
                (size_t) nc * (size_t) (ne00 / 32) * sizeof(half2),
                cudaMemcpyDeviceToDevice, ctx.stream()));
            x_chunk = cb;
        }
        float * dst_c = (float *) dst->data + c0 * ds1;
        const ggml_tensor * s0s[1] = { src0 };
        float *             ds[1]  = { dst_c };
        rp_w3p2_dispatch(ctx, s0s, ds, nullptr, 1, src1, nc, 0, x_chunk);
    }
}

static void rp_mmv_multi_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, const int n,
        ggml_tensor * out0, const ggml_tensor * res0, const float out_scale) {
    GGML_ASSERT(n >= 1 && n <= RP_Q4_MAX_MATS);
    const ggml_tensor * src1 = mms[0]->src[1];
    const int64_t       ne00 = mms[0]->src[0]->ne[0];
    const ggml_type     wt   = mms[0]->src[0]->type;

    const int64_t ncols = src1->ne[1];
    GGML_ASSERT(ncols >= 1 && ncols <= 8);

    bool any_w3p2 = false;
    for (int k = 0; k < n; ++k) {
        if (ggml_cuda_repack_is_w3p2(mms[k]->src[0])) {
            any_w3p2 = true;
            break;
        }
    }
    if (any_w3p2) {
        GGML_ASSERT(out_scale == 1.0f);
        const ggml_tensor * src0s[RP_Q4_MAX_MATS];
        float             * dsts[RP_Q4_MAX_MATS];
        const float       * ress[RP_Q4_MAX_MATS] = {};
        for (int k = 0; k < n; ++k) {
            src0s[k] = mms[k]->src[0];
            dsts[k]  = (float *) mms[k]->data;
        }
        if (out0 != nullptr) {
            GGML_ASSERT(n == 1);
            dsts[0] = (float *) out0->data;
            ress[0] = (const float *) res0->data;
        }
        rp_w3p2_dispatch(ctx, src0s, dsts, out0 ? ress : nullptr, n, src1, ncols, 0);
        return;
    }
    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb = rp_quantize_src1(ctx, src1, ne00, ncols, xown);

    const bool use_nc = ncols > 1 && rp_mmv_planar_nc_ok(wt) && rp_q4_env("GGML_CUDA_RP_NC_LDS", 1) != 0;
    int lpr = 32, u = 1;
    if (use_nc) {
        int64_t total_rows = 0;
        for (int k = 0; k < n; ++k) {
            total_rows += mms[k]->src[0]->ne[1];
        }
        lpr = rp_pick_nc_lpr(wt, ne00, total_rows, ncols);
    } else if (wt == GGML_TYPE_Q8_0) {
        rp_pick_shape<GGML_TYPE_Q8_0>(ne00, false, lpr, u);
    } else if (wt == GGML_TYPE_Q4_1) {
        rp_pick_shape<GGML_TYPE_Q4_1>(ne00, false, lpr, u);
    } else if (wt == GGML_TYPE_IQ4_NL) {
        rp_pick_shape<GGML_TYPE_IQ4_NL>(ne00, false, lpr, u);
    } else if (wt == GGML_TYPE_Q6_K) {
        rp_pick_shape<GGML_TYPE_Q6_K>(ne00, false, lpr, u);
    } else if (wt == GGML_TYPE_Q4_K) {
        rp_pick_shape<GGML_TYPE_Q4_K>(ne00, false, lpr, u);
    } else if (wt == GGML_TYPE_Q5_K) {
        rp_pick_shape<GGML_TYPE_Q5_K>(ne00, false, lpr, u);
    } else {
        rp_pick_shape<GGML_TYPE_Q4_0>(ne00, false, lpr, u);
    }
    // For thin wide Q4_0 mat-vecs (e.g. Qwen4 hc_down_inject [8192, 260]: n==1, ncols==1, LPR==64, ne01<=512),
    // R=1 doubles CU occupancy (65 WGs instead of 33 WGs across MI50's 60 CUs).
    const bool use_r1 = (ncols == 1 && n == 1 && wt == GGML_TYPE_Q4_0 && lpr == 64 && mms[0]->src[0]->ne[1] <= 512);
    const uint32_t rows_per_wave = (64 / lpr) * (use_r1 ? 1u : 2u);
    rp_q4_mats mats = {};
    uint32_t waves = 0;
    for (int k = 0; k < n; ++k) {
        GGML_ASSERT(mms[k]->src[0]->ne[0] == ne00 && mms[k]->src[1] == src1 && mms[k]->src[0]->type == wt &&
                    mms[k]->ne[1] == ncols);
        mats.w[k]    = (const uint8_t *) mms[k]->src[0]->data;
        mats.dst[k]  = (float *) mms[k]->data;
        mats.ne01[k] = (uint32_t) mms[k]->src[0]->ne[1];
        waves       += (mats.ne01[k] + rows_per_wave - 1) / rows_per_wave;
        mats.wave_end[k] = waves;
        if (ggml_cuda_repack_is_rowscale(mms[k]->src[0])) {
            mats.rs_mask |= 1u << k;
        }
    }
    mats.n = n;
    mats.rs_late = rp_rowscale_late();
    mats.out_scale = out_scale;
    if (out0 != nullptr) {
        GGML_ASSERT(n == 1);
        mats.dst[0] = (float *) out0->data;
        mats.res[0] = res0 != nullptr ? (const float *) res0->data : nullptr;
    }
    const rp_q4_ids idp = {};
    const int8_t * xq  = (const int8_t *) xb;
    const half2  * xds = (const half2 *) (xb + ncols * ne00);
    cudaStream_t stream = ctx.stream();
    if (use_r1) {
        rp_mmv_launch<GGML_TYPE_Q4_0, false, 0, 1, 1>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (use_nc) {
#define RP_NC_DISPATCH(N) \
        if (ncols == N) { \
            if (wt == GGML_TYPE_Q8_0)        rp_mmv_nc_launch<GGML_TYPE_Q8_0, 0, N>(mats, xq, xds, ne00, waves, lpr, stream); \
            else if (wt == GGML_TYPE_Q4_1)   rp_mmv_nc_launch<GGML_TYPE_Q4_1, 0, N>(mats, xq, xds, ne00, waves, lpr, stream); \
            else if (wt == GGML_TYPE_IQ4_NL) rp_mmv_nc_launch<GGML_TYPE_IQ4_NL, 0, N>(mats, xq, xds, ne00, waves, lpr, stream); \
            else                             rp_mmv_nc_launch<GGML_TYPE_Q4_0, 0, N>(mats, xq, xds, ne00, waves, lpr, stream); \
        }
        RP_NC_DISPATCH(2) RP_NC_DISPATCH(3) RP_NC_DISPATCH(4)
        RP_NC_DISPATCH(5) RP_NC_DISPATCH(6) RP_NC_DISPATCH(7) RP_NC_DISPATCH(8)
#undef RP_NC_DISPATCH
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#define RP_MULTI_NC(N) \
    if (ncols == N) { \
        if (wt == GGML_TYPE_Q8_0)        rp_mmv_launch<GGML_TYPE_Q8_0, false, 0, N>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream); \
        else if (wt == GGML_TYPE_Q4_1)   rp_mmv_launch<GGML_TYPE_Q4_1, false, 0, N>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream); \
        else if (wt == GGML_TYPE_IQ4_NL) rp_mmv_launch<GGML_TYPE_IQ4_NL, false, 0, N>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream); \
        else if (wt == GGML_TYPE_Q6_K)   rp_mmv_launch<GGML_TYPE_Q6_K, false, 0, N>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream); \
        else if (wt == GGML_TYPE_Q4_K)   rp_mmv_launch<GGML_TYPE_Q4_K, false, 0, N>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream); \
        else if (wt == GGML_TYPE_Q5_K)   rp_mmv_launch<GGML_TYPE_Q5_K, false, 0, N>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream); \
        else                             rp_mmv_launch<GGML_TYPE_Q4_0, false, 0, N>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream); \
    }
    RP_MULTI_NC(1) RP_MULTI_NC(2) RP_MULTI_NC(3) RP_MULTI_NC(4)
#undef RP_MULTI_NC
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_rp_q4_0_mmv(ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
    ggml_cuda_rp_q4_0_mmv_multi(ctx, &mm, 1);
}

// ---- W3P2 MoE (MUL_MAT_ID) kernels: fused gate+up+GLU[+FWHT64]+xcache, down_red2, and dedup/plain ----
template <int GLU, int SM, int FWHT_N>
static __global__ void __launch_bounds__(512) rp_mmv_glu_id_w3p2_q_k(
        const rp_q4_ids    idp,
        const rp_w3p2_info ig,
        const rp_w3p2_info iu,
        const int8_t  * __restrict__ xq,
        const half2   * __restrict__ xds,
        int8_t        * __restrict__ out_xq,
        half2         * __restrict__ out_xds,
        int32_t       * __restrict__ fwht_flags,
        const uint32_t               ne00) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr uint32_t BLOCK_ROWS = 32u;
    constexpr uint32_t N_PASSES   = 4u;
    const uint32_t slot     = blockIdx.y;
    const uint32_t row_base = blockIdx.x * BLOCK_ROWS;
    const uint32_t lane     = threadIdx.x;
    const uint32_t wave     = threadIdx.y;
    const uint32_t ne01     = idp.ne01;
    const uint32_t n_sub    = ne00 >> 5;
    const uint32_t n_ch128  = ne00 >> 7;

    const int32_t expert = __builtin_amdgcn_readfirstlane(idp.ids != nullptr ? idp.ids[slot] : 0);
    const uint8_t * wg = idp.w  + (size_t) expert * idp.expert_stride;
    const uint8_t * wu = idp.w2 + (size_t) expert * idp.expert_stride;

    const uint32_t xcol = idp.ne11 > 1 ? slot : 0u;
    const uint4 * x4  = reinterpret_cast<const uint4 *>(xq + (size_t) xcol * ne00);
    const half2 * xdm = xds + (size_t) xcol * n_sub;

    const uint2    * qg2 = reinterpret_cast<const uint2 *>(wg);
    const uint32_t * qg1 = reinterpret_cast<const uint32_t *>(wg);
    const uint16_t * dg  = reinterpret_cast<const uint16_t *>(wg + ig.d_off);
    const uint2    * qu2 = reinterpret_cast<const uint2 *>(wu);
    const uint32_t * qu1 = reinterpret_cast<const uint32_t *>(wu);
    const uint16_t * du  = reinterpret_cast<const uint16_t *>(wu + iu.d_off);

    __shared__ float s_out[BLOCK_ROWS];

    auto apply_glu = [](const float gt, const float up) -> float {
        if constexpr (GLU == 1) {
            return (gt / (1.0f + expf(-gt))) * up;
        } else {
            constexpr float GELU_COEF_A    = 0.044715f;
            constexpr float SQRT_2_OVER_PI = 0.7978845608889634f;
            return 0.5f * gt * (1.0f + tanhf(SQRT_2_OVER_PI * gt * (1.0f + GELU_COEF_A * gt * gt))) * up;
        }
    };

    if (n_sub <= 64u) {
        const bool     active = lane < n_sub;
        const uint32_t lc     = lane >> 2;
        const uint32_t lq     = lane & 3u;
        const size_t   q2_off = 2u * ((size_t) (lq >> 1) * n_ch128 + lc) + (lq & 1u);
        const size_t   q1_off = 4u * ((size_t) 2u * n_ch128 + lc) + lq;
        const size_t   d_off_l = (SM == 1) ? (lane >> 1) : lane;
        const size_t   d_str   = (SM == 1) ? (n_sub >> 1) : n_sub;

        uint4 x0 = {}, x1 = {};
        float dx = 0.0f;
        if (active) {
            dx = __low2float(xdm[lane]);
            x0 = x4[2u * lane];
            x1 = x4[2u * lane + 1u];
        }

        uint2    q2g_n = {}, q2u_n = {};
        uint32_t q1g_n = 0,  q1u_n = 0;
        uint16_t dg_n  = 0,  du_n  = 0;
        if (active && row_base + wave < ne01) {
            const uint32_t r0 = row_base + wave;
            const size_t g_u4 = (size_t) r0 * ig.rs_u4;
            const size_t u_u4 = (size_t) r0 * iu.rs_u4;
            q2g_n = qg2[2u * g_u4 + q2_off];
            q1g_n = qg1[4u * g_u4 + q1_off];
            q2u_n = qu2[2u * u_u4 + q2_off];
            q1u_n = qu1[4u * u_u4 + q1_off];
            if constexpr (SM == 0) {
                dg_n = dg[r0];
                du_n = du[r0];
            } else {
                const size_t rd0 = (size_t) r0 * d_str + d_off_l;
                dg_n = dg[rd0];
                du_n = du[rd0];
            }
        }

#pragma unroll
        for (uint32_t p = 0; p < N_PASSES; ++p) {
            const uint32_t r_off = p * 8u + wave;
            const uint32_t row   = row_base + r_off;
            const uint2    q2g = q2g_n, q2u = q2u_n;
            const uint32_t q1g = q1g_n, q1u = q1u_n;
            const uint16_t dgh = dg_n,  duh = du_n;
            if (p + 1u < N_PASSES) {
                const uint32_t rn = row + 8u;
                if (active && rn < ne01) {
                    const size_t g_u4 = (size_t) rn * ig.rs_u4;
                    const size_t u_u4 = (size_t) rn * iu.rs_u4;
                    q2g_n = qg2[2u * g_u4 + q2_off];
                    q1g_n = qg1[4u * g_u4 + q1_off];
                    q2u_n = qu2[2u * u_u4 + q2_off];
                    q1u_n = qu1[4u * u_u4 + q1_off];
                    if constexpr (SM == 0) {
                        dg_n = dg[rn];
                        du_n = du[rn];
                    } else {
                        const size_t rdn = (size_t) rn * d_str + d_off_l;
                        dg_n = dg[rdn];
                        du_n = du[rdn];
                    }
                }
            }
            float ag = 0.0f, au = 0.0f;
            if (active && row < ne01) {
                const int sg = rp_w3p2_dot32(q2g.x, q2g.y, q1g, ig.lut_hi, ig.lut_lo, x0, x1);
                const int su = rp_w3p2_dot32(q2u.x, q2u.y, q1u, iu.lut_hi, iu.lut_lo, x0, x1);
                if constexpr (SM == 0) {
                    ag = dx * (float) sg;
                    au = dx * (float) su;
                } else {
                    const float dwg = __half2float(*reinterpret_cast<const __half *>(&dgh));
                    const float dwu = __half2float(*reinterpret_cast<const __half *>(&duh));
                    ag = dwg * dx * (float) sg;
                    au = dwu * dx * (float) su;
                }
            }
            ag = rp_warp_reduce_sum<64>(ag);
            au = rp_warp_reduce_sum<64>(au);
            if (lane == 0u) {
                if constexpr (SM == 0) {
                    ag *= __half2float(*reinterpret_cast<const __half *>(&dgh));
                    au *= __half2float(*reinterpret_cast<const __half *>(&duh));
                }
                s_out[r_off] = row < ne01 ? apply_glu(ag, au) : 0.0f;
            }
        }
    } else {
        const size_t d_str = (SM == 1) ? (n_sub >> 1) : n_sub;
        for (uint32_t p = 0; p < N_PASSES; ++p) {
            const uint32_t r_off = p * 8u + wave;
            const uint32_t row   = row_base + r_off;
            float ag = 0.0f, au = 0.0f;
            if (row < ne01) {
                const size_t g_u4 = (size_t) row * ig.rs_u4;
                const size_t u_u4 = (size_t) row * iu.rs_u4;
                const size_t rd   = (size_t) row * d_str;
                for (uint32_t sb = lane; sb < n_sub; sb += 64u) {
                    const uint32_t lc = sb >> 2;
                    const uint32_t lq = sb & 3u;
                    const size_t q2_off = 2u * ((size_t) (lq >> 1) * n_ch128 + lc) + (lq & 1u);
                    const size_t q1_off = 4u * ((size_t) 2u * n_ch128 + lc) + lq;
                    const uint2    q2g = qg2[2u * g_u4 + q2_off];
                    const uint32_t q1g = qg1[4u * g_u4 + q1_off];
                    const uint2    q2u = qu2[2u * u_u4 + q2_off];
                    const uint32_t q1u = qu1[4u * u_u4 + q1_off];
                    const float dx = __low2float(xdm[sb]);
                    const uint4 x0 = x4[2u * sb];
                    const uint4 x1 = x4[2u * sb + 1u];
                    const int sg = rp_w3p2_dot32(q2g.x, q2g.y, q1g, ig.lut_hi, ig.lut_lo, x0, x1);
                    const int su = rp_w3p2_dot32(q2u.x, q2u.y, q1u, iu.lut_hi, iu.lut_lo, x0, x1);
                    if constexpr (SM == 0) {
                        ag += dx * (float) sg;
                        au += dx * (float) su;
                    } else {
                        const size_t di = (SM == 1) ? (sb >> 1) : sb;
                        const float dwg = __half2float(*reinterpret_cast<const __half *>(&dg[rd + di]));
                        const float dwu = __half2float(*reinterpret_cast<const __half *>(&du[rd + di]));
                        ag += dwg * dx * (float) sg;
                        au += dwu * dx * (float) su;
                    }
                }
            }
            ag = rp_warp_reduce_sum<64>(ag);
            au = rp_warp_reduce_sum<64>(au);
            if (lane == 0u) {
                if constexpr (SM == 0) {
                    if (row < ne01) {
                        ag *= __half2float(*reinterpret_cast<const __half *>(&dg[row]));
                        au *= __half2float(*reinterpret_cast<const __half *>(&du[row]));
                    }
                }
                s_out[r_off] = row < ne01 ? apply_glu(ag, au) : 0.0f;
            }
        }
    }

    __syncthreads();
    if constexpr (FWHT_N == 64) {
        if (wave == 0) {
            const uint32_t pair_x    = blockIdx.x >> 1;
            const uint32_t half_id   = blockIdx.x & 1u;
            const uint32_t pair_base = pair_x * 64u;
            const uint32_t pair_id   = slot * (ne01 >> 6) + pair_x;
            if (lane < 32u) {
                __scoped_atomic_store_n(&idp.dst[(size_t) slot * ne01 + row_base + lane], s_out[lane],
                    __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            __threadfence();
            int prev = 0;
            if (lane == 0u) {
                prev = __scoped_atomic_fetch_add(&fwht_flags[pair_id], 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            }
            prev = __shfl(prev, 0, 64);
            if (prev == 1) {
                if (lane == 0u) {
                    __scoped_atomic_store_n(&fwht_flags[pair_id], 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
                const size_t gi = (size_t) slot * ne01 + pair_base + lane;
                float v = ((lane >> 5) == half_id)
                    ? s_out[lane & 31u]
                    : __scoped_atomic_load_n(&idp.dst[gi], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                v *= 0.125f;
#pragma unroll
                for (int h = 1; h < 64; h <<= 1) {
                    const float v2 = __shfl_xor(v, h, 64);
                    v = (lane & h) == 0 ? (v + v2) : (v2 - v);
                }
                idp.dst[gi] = v;
                if (out_xq != nullptr) {
                    float amax = fabsf(v);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor(amax, o, 32));
                    }
                    const float d  = amax / 127.0f;
                    const int   qv = amax == 0.0f ? 0 : (int) roundf(v / d);
                    int sq = qv;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        sq += __shfl_xor(sq, o, 32);
                    }
                    out_xq[gi] = (int8_t) qv;
                    if ((lane & 31u) == 0u) {
                        half2 o;
                        *reinterpret_cast<__half *>(&o) = __float2half(d);
                        *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
                        out_xds[(size_t) slot * (ne01 >> 5) + pair_x * 2u + (lane >> 5)] = o;
                    }
                }
            }
        }
    } else if (wave == 0 && lane < 32u) {
        const float v = s_out[lane];
        const size_t gi = (size_t) slot * ne01 + row_base + lane;
        idp.dst[gi] = v;
        if (out_xq != nullptr) {
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            }
            const float d  = amax / 127.0f;
            const int   qv = amax == 0.0f ? 0 : (int) roundf(v / d);
            int sq = qv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor(sq, o, 32);
            }
            out_xq[gi] = (int8_t) qv;
            if (lane == 0u) {
                half2 o;
                *reinterpret_cast<__half *>(&o) = __float2half(d);
                *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
                out_xds[(size_t) slot * (ne01 >> 5) + blockIdx.x] = o;
            }
        }
    }
#else
    GGML_UNUSED_VARS(idp, ig, iu, xq, xds, out_xq, out_xds, fwht_flags, ne00);
    NO_DEVICE_CODE;
#endif
}

// W3P2 single-token MoE down + router-weighted reduction (+ optional residual) in 1 launch.
template <int LPR, int R, int SM>
static __global__ void __launch_bounds__(256) rp_mmv_down_red2_w3p2(
        const uint8_t * __restrict__ w0, const size_t expert_stride, const rp_w3p2_info info,
        const int32_t * __restrict__ ids, const float * __restrict__ weights,
        const int8_t  * __restrict__ xq, const half2 * __restrict__ xds,
        const float   * __restrict__ residual, float * __restrict__ dst,
        const uint32_t ne00, const uint32_t ne01, const int n_used) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int G = 64 / LPR;
    const uint32_t li      = threadIdx.x % LPR;
    const uint32_t grp     = threadIdx.x / LPR;
    const uint32_t row0    = ((blockIdx.x * blockDim.y + threadIdx.y) * G + grp) * R;
    const uint32_t n_sub   = ne00 >> 5;
    const uint32_t n_ch128 = ne00 >> 7;
    const uint32_t lq      = li & 3u;
    const size_t   d_str   = (SM == 1) ? (n_sub >> 1) : n_sub;

    size_t rq2_base[R], rq1_base[R], rd[R];
    float  acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        const size_t row_u4 = (size_t) row * info.rs_u4;
        rq2_base[r] = 2u * (row_u4 + (size_t) (lq >> 1) * n_ch128) + (lq & 1u);
        rq1_base[r] = 4u * (row_u4 + (size_t) 2u * n_ch128) + lq;
        rd[r]       = (size_t) row * d_str;
        acc[r]      = 0.0f;
    }

    for (uint32_t sb = li; sb < n_sub; sb += LPR) {
        const uint32_t c  = sb >> 2;
        const size_t   di = (SM == 1) ? (sb >> 1) : sb;
        // 2-stage software-pipelined expert loop: prefetch expert k+1 while dotting expert k.
        // ids[k]/weights[k] load straight from scalar/L1 cache to avoid 16-VGPR dynamic-indexed arrays.
        uint2    q2_c[R], q2_n[R];
        uint32_t q1_c[R], q1_n[R];
        uint16_t d_c[R],  d_n[R];
        uint4    x0_c = {}, x1_c = {}, x0_n = {}, x1_n = {};
        float    wdx_c = 0.0f, wdx_n = 0.0f;

        if (n_used > 0) {
            const int32_t    e0  = __builtin_amdgcn_readfirstlane(ids[0]);
            const uint8_t  * wb  = w0 + (size_t) e0 * expert_stride;
            const uint2    * qp2 = reinterpret_cast<const uint2 *>(wb);
            const uint32_t * qp1 = reinterpret_cast<const uint32_t *>(wb);
            const uint16_t * dp  = reinterpret_cast<const uint16_t *>(wb + info.d_off);
            const uint4    * x4  = reinterpret_cast<const uint4 *>(xq);
            x0_c  = x4[2u * sb];
            x1_c  = x4[2u * sb + 1u];
            wdx_c = weights[0] * __low2float(xds[sb]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q2_c[r] = qp2[rq2_base[r] + 2u * c];
                q1_c[r] = qp1[rq1_base[r] + 4u * c];
                if constexpr (SM == 0) {
                    d_c[r] = dp[min(row0 + r, ne01 - 1)];
                } else {
                    d_c[r] = dp[rd[r] + di];
                }
            }
        }
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            if (k + 1 < n_used) {
                const int32_t    en  = __builtin_amdgcn_readfirstlane(ids[k + 1]);
                const uint8_t  * wb  = w0 + (size_t) en * expert_stride;
                const uint2    * qp2 = reinterpret_cast<const uint2 *>(wb);
                const uint32_t * qp1 = reinterpret_cast<const uint32_t *>(wb);
                const uint16_t * dp  = reinterpret_cast<const uint16_t *>(wb + info.d_off);
                const uint4    * x4  = reinterpret_cast<const uint4 *>(xq + (size_t) (k + 1) * ne00);
                x0_n  = x4[2u * sb];
                x1_n  = x4[2u * sb + 1u];
                wdx_n = weights[k + 1] * __low2float(xds[(size_t) (k + 1) * n_sub + sb]);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    q2_n[r] = qp2[rq2_base[r] + 2u * c];
                    q1_n[r] = qp1[rq1_base[r] + 4u * c];
                    if constexpr (SM == 0) {
                        d_n[r] = dp[min(row0 + r, ne01 - 1)];
                    } else {
                        d_n[r] = dp[rd[r] + di];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int   s  = rp_w3p2_dot32(q2_c[r].x, q2_c[r].y, q1_c[r], info.lut_hi, info.lut_lo, x0_c, x1_c);
                const float dw = __half2float(*reinterpret_cast<const __half *>(&d_c[r]));
                acc[r] += dw * wdx_c * (float) s;
            }
            x0_c  = x0_n;
            x1_c  = x1_n;
            wdx_c = wdx_n;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q2_c[r] = q2_n[r];
                q1_c[r] = q1_n[r];
                d_c[r]  = d_n[r];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = rp_warp_reduce_sum<LPR>(acc[r]);
    }
    if (li == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t row = row0 + r;
            if (row < ne01) {
                dst[row] = residual != nullptr ? acc[r] + residual[row] : acc[r];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w0, expert_stride, info, ids, weights, xq, xds, residual, dst, ne00, ne01, n_used);
    NO_DEVICE_CODE;
#endif
}

// W3P2 multi-token (ub = 2..8) deduped MoE mat-vec (plain & fused gate+up+SwiGLU/GeGLU).
template <int LPR, int R, int GLU, int SM>
static __global__ void __launch_bounds__(256) rp_mmv_id_dedup_w3p2(
        const rp_q4_ids          idp,
        const rp_w3p2_info       i0,
        const rp_w3p2_info       i1,
        const rp_moe_dedup_meta * __restrict__ meta,
        const int8_t            * __restrict__ xq,
        const half2             * __restrict__ xds,
        const uint32_t                         ne00) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    const uint32_t uid = blockIdx.y;
    if (uid >= meta->n_unique) {
        return;
    }
    constexpr int G  = 64 / LPR;
    constexpr int NM = GLU != 0 ? 2 : 1;

    const uint32_t wave_local = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
    const uint32_t ne01       = idp.ne01;
    if (wave_local * G * R >= ne01) {
        return;
    }

    const int32_t  e    = __builtin_amdgcn_readfirstlane(meta->exp[uid]);
    const uint64_t mraw = meta->mask[uid];
    const uint32_t mlo  = __builtin_amdgcn_readfirstlane((uint32_t) mraw);
    const uint32_t mhi  = __builtin_amdgcn_readfirstlane((uint32_t) (mraw >> 32));
    uint64_t       mask = (uint64_t) mlo | ((uint64_t) mhi << 32);

    const uint32_t n_sub   = ne00 >> 5;
    const uint32_t n_ch128 = ne00 >> 7;
    const uint32_t li      = threadIdx.x % LPR;
    const uint32_t lq      = li & 3u;
    const uint32_t row0    = (wave_local * G + threadIdx.x / LPR) * R;
    const uint4  * x4      = reinterpret_cast<const uint4 *>(xq);
    const uint32_t x4_s    = ne00 >> 4;
    const uint32_t ds_s    = n_sub;
    const size_t   d_str   = (SM == 1) ? (n_sub >> 1) : n_sub;

    const uint2    * qp2[NM];
    const uint32_t * qp1[NM];
    const uint16_t * dp[NM];
    uint32_t lut_lo[NM], lut_hi[NM], rs_u4[NM];
    size_t rq2_base[NM][R], rq1_base[NM][R], rd[R];
    float drow[NM][R];
#pragma unroll
    for (int mm = 0; mm < NM; ++mm) {
        const uint8_t * wm = (mm == 0 ? idp.w : idp.w2) + (size_t) e * idp.expert_stride;
        const rp_w3p2_info & inf = (mm == 0) ? i0 : i1;
        qp2[mm]    = reinterpret_cast<const uint2 *>(wm);
        qp1[mm]    = reinterpret_cast<const uint32_t *>(wm);
        dp[mm]     = reinterpret_cast<const uint16_t *>(wm + inf.d_off);
        lut_lo[mm] = inf.lut_lo;
        lut_hi[mm] = inf.lut_hi;
        rs_u4[mm]  = inf.rs_u4;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        rd[r] = (size_t) row * d_str;
#pragma unroll
        for (int mm = 0; mm < NM; ++mm) {
            const size_t row_u4 = (size_t) row * rs_u4[mm];
            rq2_base[mm][r] = 2u * (row_u4 + (size_t) (lq >> 1) * n_ch128) + (lq & 1u);
            rq1_base[mm][r] = 4u * (row_u4 + (size_t) 2u * n_ch128) + lq;
            if constexpr (SM == 0) {
                drow[mm][r] = __half2float(*reinterpret_cast<const __half *>(&dp[mm][row]));
            }
        }
    }

    while (mask != 0ULL) {
        uint32_t dslot[8];
        uint32_t xcol[8];
        int      cnt = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (mask != 0ULL) {
                const uint32_t s = (uint32_t) (__ffsll((long long) mask) - 1);
                mask &= mask - 1ULL;
                dslot[k] = __builtin_amdgcn_readfirstlane(s);
                xcol[k]  = __builtin_amdgcn_readfirstlane(idp.ne11 == 1 ? (s / idp.n_used) : s);
                ++cnt;
            } else {
                dslot[k] = 0;
                xcol[k]  = 0;
            }
        }
        cnt = __builtin_amdgcn_readfirstlane(cnt);

        float acc[8][NM][R];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[k][mm][r] = 0.0f;
                }
            }
        }

        for (uint32_t sb = li; sb < n_sub; sb += LPR) {
            const uint32_t c = sb >> 2;
            uint4 lo[NM][R], hi[NM][R];
            float dw[NM][R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int mm = 0; mm < NM; ++mm) {
                    const uint2    q2 = qp2[mm][rq2_base[mm][r] + 2u * c];
                    const uint32_t q1 = qp1[mm][rq1_base[mm][r] + 4u * c];
                    rp_w3p2_expand32(q2.x, q2.y, q1, lut_hi[mm], lut_lo[mm], lo[mm][r], hi[mm][r]);
                    if constexpr (SM != 0) {
                        const size_t di = (SM == 1) ? (sb >> 1) : sb;
                        dw[mm][r] = __half2float(*reinterpret_cast<const __half *>(&dp[mm][rd[r] + di]));
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < cnt) {
                    const uint4 * x4k = x4 + (size_t) xcol[k] * x4_s;
                    const uint4   x0  = x4k[2u * sb];
                    const uint4   x1  = x4k[2u * sb + 1u];
                    const float   dx  = __low2float(xds[(size_t) xcol[k] * ds_s + sb]);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int mm = 0; mm < NM; ++mm) {
                            int s = 0;
                            s = ggml_cuda_dp4a((int) lo[mm][r].x, (int) x0.x, s);
                            s = ggml_cuda_dp4a((int) lo[mm][r].y, (int) x0.y, s);
                            s = ggml_cuda_dp4a((int) lo[mm][r].z, (int) x0.z, s);
                            s = ggml_cuda_dp4a((int) lo[mm][r].w, (int) x0.w, s);
                            s = ggml_cuda_dp4a((int) hi[mm][r].x, (int) x1.x, s);
                            s = ggml_cuda_dp4a((int) hi[mm][r].y, (int) x1.y, s);
                            s = ggml_cuda_dp4a((int) hi[mm][r].z, (int) x1.z, s);
                            s = ggml_cuda_dp4a((int) hi[mm][r].w, (int) x1.w, s);
                            if constexpr (SM == 0) {
                                acc[k][mm][r] += dx * (float) s;
                            } else {
                                acc[k][mm][r] += dw[mm][r] * dx * (float) s;
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < cnt) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int mm = 0; mm < NM; ++mm) {
                        acc[k][mm][r] = rp_warp_reduce_sum<LPR>(acc[k][mm][r]);
                        if constexpr (SM == 0) {
                            acc[k][mm][r] *= drow[mm][r];
                        }
                    }
                }
                if (li == 0) {
                    float * dstk = idp.dst + (size_t) dslot[k] * idp.dst_s1;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t row = row0 + r;
                        if (row < ne01) {
                            if constexpr (GLU == 1) {
                                const float gt = acc[k][0][r];
                                dstk[row] = gt / (1.0f + expf(-gt)) * acc[k][NM - 1][r];
                            } else if constexpr (GLU == 2) {
                                const float gt = acc[k][0][r];
                                const float GELU_COEF_A    = 0.044715f;
                                const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                                dstk[row] = 0.5f * gt * (1.0f + tanhf(SQRT_2_OVER_PI * gt * (1.0f + GELU_COEF_A * gt * gt))) * acc[k][NM - 1][r];
                            } else {
                                dstk[row] = acc[k][0][r];
                            }
                        }
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(idp, i0, i1, meta, xq, xds, ne00);
    NO_DEVICE_CODE;
#endif
}

// W3P2 non-deduped MoE mat-vec fallback (n_tok == 1 standalone or n_assign > 64).
template <int LPR, int R, int GLU, int SM>
static __global__ void __launch_bounds__(256) rp_mmv_id_w3p2(
        const rp_q4_ids    idp,
        const rp_w3p2_info i0,
        const rp_w3p2_info i1,
        const int8_t * __restrict__ xq,
        const half2  * __restrict__ xds,
        const uint32_t              ne00) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int G  = 64 / LPR;
    constexpr int NM = GLU != 0 ? 2 : 1;
    const uint32_t slot       = blockIdx.y;
    const uint32_t wave_local = __builtin_amdgcn_readfirstlane(blockIdx.x * blockDim.y + threadIdx.y);
    const uint32_t ne01       = idp.ne01;
    if (wave_local * G * R >= ne01) { return; }

    const uint32_t tok = slot / idp.n_used;
    const uint32_t idx = slot % idp.n_used;
    const int32_t  e   = __builtin_amdgcn_readfirstlane(idp.ids[(size_t) tok * idp.ids_s1 + idx]);
    const uint32_t xcol = idp.ne11 == 1 ? tok : slot;

    const uint32_t n_sub   = ne00 >> 5;
    const uint32_t n_ch128 = ne00 >> 7;
    const uint32_t li      = threadIdx.x % LPR;
    const uint32_t lq      = li & 3u;
    const uint32_t row0    = (wave_local * G + threadIdx.x / LPR) * R;
    const uint4  * x4      = reinterpret_cast<const uint4 *>(xq + (size_t) xcol * ne00);
    const half2  * xdm     = xds + (size_t) xcol * n_sub;
    const size_t   d_str   = (SM == 1) ? (n_sub >> 1) : n_sub;

    const uint2    * qp2[NM];
    const uint32_t * qp1[NM];
    const uint16_t * dp[NM];
    uint32_t lut_lo[NM], lut_hi[NM], rs_u4[NM];
    size_t rq2_base[NM][R], rq1_base[NM][R], rd[R];
    float acc[NM][R], drow[NM][R];
#pragma unroll
    for (int mm = 0; mm < NM; ++mm) {
        const uint8_t * wm = (mm == 0 ? idp.w : idp.w2) + (size_t) e * idp.expert_stride;
        const rp_w3p2_info & inf = (mm == 0) ? i0 : i1;
        qp2[mm]    = reinterpret_cast<const uint2 *>(wm);
        qp1[mm]    = reinterpret_cast<const uint32_t *>(wm);
        dp[mm]     = reinterpret_cast<const uint16_t *>(wm + inf.d_off);
        lut_lo[mm] = inf.lut_lo;
        lut_hi[mm] = inf.lut_hi;
        rs_u4[mm]  = inf.rs_u4;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = min(row0 + r, ne01 - 1);
        rd[r] = (size_t) row * d_str;
#pragma unroll
        for (int mm = 0; mm < NM; ++mm) {
            const size_t row_u4 = (size_t) row * rs_u4[mm];
            rq2_base[mm][r] = 2u * (row_u4 + (size_t) (lq >> 1) * n_ch128) + (lq & 1u);
            rq1_base[mm][r] = 4u * (row_u4 + (size_t) 2u * n_ch128) + lq;
            acc[mm][r] = 0.0f;
            if constexpr (SM == 0) {
                drow[mm][r] = __half2float(*reinterpret_cast<const __half *>(&dp[mm][row]));
            }
        }
    }

    for (uint32_t sb = li; sb < n_sub; sb += LPR) {
        const uint32_t c = sb >> 2;
        const uint4 x0 = x4[2u * sb];
        const uint4 x1 = x4[2u * sb + 1u];
        const float dx = __low2float(xdm[sb]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int mm = 0; mm < NM; ++mm) {
                const uint2    q2 = qp2[mm][rq2_base[mm][r] + 2u * c];
                const uint32_t q1 = qp1[mm][rq1_base[mm][r] + 4u * c];
                const int s = rp_w3p2_dot32(q2.x, q2.y, q1, lut_hi[mm], lut_lo[mm], x0, x1);
                if constexpr (SM == 0) {
                    acc[mm][r] += dx * (float) s;
                } else {
                    const size_t di = (SM == 1) ? (sb >> 1) : sb;
                    const float dw = __half2float(*reinterpret_cast<const __half *>(&dp[mm][rd[r] + di]));
                    acc[mm][r] += dw * dx * (float) s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int mm = 0; mm < NM; ++mm) {
            acc[mm][r] = rp_warp_reduce_sum<LPR>(acc[mm][r]);
            if constexpr (SM == 0) { acc[mm][r] *= drow[mm][r]; }
        }
    }
    if (li == 0) {
        float * dstk = idp.dst + (size_t) slot * idp.dst_s1;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t row = row0 + r;
            if (row < ne01) {
                if constexpr (GLU == 1) {
                    const float gt = acc[0][r];
                    dstk[row] = gt / (1.0f + expf(-gt)) * acc[NM - 1][r];
                } else if constexpr (GLU == 2) {
                    const float gt = acc[0][r];
                    const float GELU_COEF_A    = 0.044715f;
                    const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
                    dstk[row] = 0.5f * gt * (1.0f + tanhf(SQRT_2_OVER_PI * gt * (1.0f + GELU_COEF_A * gt * gt))) * acc[NM - 1][r];
                } else {
                    dstk[row] = acc[0][r];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(idp, i0, i1, xq, xds, ne00);
    NO_DEVICE_CODE;
#endif
}

template <int GLU>
static void rp_w3p2_id_dedup_launch(const rp_q4_ids & idp, const rp_w3p2_info & i0, const rp_w3p2_info & i1,
        const rp_moe_dedup_meta * meta, const int8_t * xq, const half2 * xds, const int64_t ne00,
        const uint32_t max_slots, const int lpr, cudaStream_t stream) {
    constexpr int R = GLU != 0 ? 1 : 2;
    constexpr int W = 4;
    const uint32_t rpw   = (64 / lpr) * R;
    const uint32_t waves = (idp.ne01 + rpw - 1) / rpw;
    const dim3 grid((waves + W - 1) / W, max_slots, 1);
    const dim3 block(64, W, 1);
    const uint8_t sm = i0.scale_mode;
#define W3_DD(L_, S_) rp_mmv_id_dedup_w3p2<L_, R, GLU, S_><<<grid, block, 0, stream>>>(idp, i0, i1, meta, xq, xds, (uint32_t) ne00)
#define W3_DD_S(L_) if (sm == 0) W3_DD(L_, 0); else if (sm == 1) W3_DD(L_, 1); else W3_DD(L_, 2);
    if (lpr == 64)      { W3_DD_S(64) }
    else if (lpr == 32) { W3_DD_S(32) }
    else                { W3_DD_S(16) }
#undef W3_DD_S
#undef W3_DD
}

template <int GLU>
static void rp_w3p2_id_plain_launch(const rp_q4_ids & idp, const rp_w3p2_info & i0, const rp_w3p2_info & i1,
        const int8_t * xq, const half2 * xds, const int64_t ne00, const uint32_t slots, const int lpr, cudaStream_t stream) {
    constexpr int R = GLU != 0 ? 1 : 2;
    constexpr int W = 4;
    const uint32_t rpw   = (64 / lpr) * R;
    const uint32_t waves = (idp.ne01 + rpw - 1) / rpw;
    const dim3 grid((waves + W - 1) / W, slots, 1);
    const dim3 block(64, W, 1);
    const uint8_t sm = i0.scale_mode;
#define W3_PL(L_, S_) rp_mmv_id_w3p2<L_, R, GLU, S_><<<grid, block, 0, stream>>>(idp, i0, i1, xq, xds, (uint32_t) ne00)
#define W3_PL_S(L_) if (sm == 0) W3_PL(L_, 0); else if (sm == 1) W3_PL(L_, 1); else W3_PL(L_, 2);
    if (lpr == 64)      { W3_PL_S(64) }
    else if (lpr == 32) { W3_PL_S(32) }
    else                { W3_PL_S(16) }
#undef W3_PL_S
#undef W3_PL
}

void ggml_cuda_rp_q4_0_mmv_id(ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];
    const int64_t ne00   = src0->ne[0];
    const int64_t ne01   = src0->ne[1];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    const int64_t ncols  = src1->ne[1] * n_tok;
    const ggml_type wt   = src0->type;

    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb = rp_quantize_src1(ctx, src1, ne00, ncols, xown);

    int lpr, u;
    if (wt == GGML_TYPE_Q8_0) {
        rp_pick_shape<GGML_TYPE_Q8_0>(ne00, true, lpr, u);
    } else if (wt == GGML_TYPE_Q4_1) {
        rp_pick_shape<GGML_TYPE_Q4_1>(ne00, true, lpr, u);
    } else if (wt == GGML_TYPE_IQ4_NL) {
        rp_pick_shape<GGML_TYPE_IQ4_NL>(ne00, true, lpr, u);
    } else if (wt == GGML_TYPE_Q6_K) {
        rp_pick_shape<GGML_TYPE_Q6_K>(ne00, true, lpr, u);
    } else if (wt == GGML_TYPE_Q4_K) {
        rp_pick_shape<GGML_TYPE_Q4_K>(ne00, true, lpr, u);
    } else if (wt == GGML_TYPE_Q5_K) {
        rp_pick_shape<GGML_TYPE_Q5_K>(ne00, true, lpr, u);
    } else {
        rp_pick_shape<GGML_TYPE_Q4_0>(ne00, true, lpr, u);
    }
    const uint32_t rows_per_wave = (64 / lpr) * 2;
    rp_q4_ids idp;
    idp.w             = (const uint8_t *) src0->data;
    idp.w2            = nullptr;
    idp.expert_stride = wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K ? (size_t) src0->nb[2] : repack_gcn_nbytes(wt, ne00, ne01);
    idp.ids           = (const int32_t *) ids->data;
    idp.dst           = (float *) mm->data;
    idp.dst_s1        = (uint32_t) (mm->nb[1] / sizeof(float));
    idp.ne11          = (uint32_t) src1->ne[1];
    idp.ne01          = (uint32_t) ne01;
    idp.n_used        = (uint32_t) ids->ne[0];
    idp.ids_s1        = (uint32_t) (ids->nb[1] / sizeof(int32_t));
    const rp_q4_mats mats = {};
    const uint32_t waves = (ne01 + rows_per_wave - 1) / rows_per_wave;
    const int8_t * xq  = (const int8_t *) xb;
    const half2  * xds = (const half2 *) (xb + ncols * ne00);

    rp_w3p2_info w3_info = {};
    if (ggml_cuda_repack_get_w3p2(src0, w3_info)) {
        const int64_t n_sub = ne00 / 32;
        const int wlpr = n_sub <= 16 ? 16 : (n_sub <= 32 ? 32 : 64);
        if (n_tok >= 2) {
            ggml_cuda_pool_alloc<rp_moe_dedup_meta> meta_own(ctx.pool());
            rp_moe_dedup_meta * meta = rp_moe_dedup_prepare(ctx, ids, src0->ne[2], meta_own);
            if (meta != nullptr) {
                rp_w3p2_id_dedup_launch<0>(idp, w3_info, w3_info, meta, xq, xds, ne00, (uint32_t) (n_used * n_tok), wlpr, ctx.stream());
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        rp_w3p2_id_plain_launch<0>(idp, w3_info, w3_info, xq, xds, ne00, (uint32_t) (n_used * n_tok), wlpr, ctx.stream());
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (n_tok >= 2 && rp_mmv_planar_nc_ok(wt)) {
        ggml_cuda_pool_alloc<rp_moe_dedup_meta> meta_own(ctx.pool());
        rp_moe_dedup_meta * meta = rp_moe_dedup_prepare(ctx, ids, src0->ne[2], meta_own);
        if (meta != nullptr) {
            const int dlpr = lpr < 16 ? 16 : lpr;
            const uint32_t drpw   = (64 / dlpr) * 2;
            const uint32_t dwaves = (ne01 + drpw - 1) / drpw;
            if (wt == GGML_TYPE_Q8_0)        rp_mmv_id_dedup_launch<GGML_TYPE_Q8_0, 0>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, ctx.stream());
            else if (wt == GGML_TYPE_Q4_1)   rp_mmv_id_dedup_launch<GGML_TYPE_Q4_1, 0>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, ctx.stream());
            else if (wt == GGML_TYPE_IQ4_NL) rp_mmv_id_dedup_launch<GGML_TYPE_IQ4_NL, 0>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, ctx.stream());
            else                             rp_mmv_id_dedup_launch<GGML_TYPE_Q4_0, 0>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, ctx.stream());
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    if (wt == GGML_TYPE_Q8_0) {
        rp_mmv_launch<GGML_TYPE_Q8_0, true>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, ctx.stream());
    } else if (wt == GGML_TYPE_Q4_1) {
        rp_mmv_launch<GGML_TYPE_Q4_1, true>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, ctx.stream());
    } else if (wt == GGML_TYPE_IQ4_NL) {
        rp_mmv_launch<GGML_TYPE_IQ4_NL, true>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, ctx.stream());
    } else if (wt == GGML_TYPE_Q6_K) {
        rp_mmv_launch<GGML_TYPE_Q6_K, true>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, ctx.stream());
    } else if (wt == GGML_TYPE_Q4_K) {
        rp_mmv_launch<GGML_TYPE_Q4_K, true>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, ctx.stream());
    } else if (wt == GGML_TYPE_Q5_K) {
        rp_mmv_launch<GGML_TYPE_Q5_K, true>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, ctx.stream());
    } else {
        rp_mmv_launch<GGML_TYPE_Q4_0, true>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_rp_glu_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_GLU", 0) != 0;
    return on && ggml_cuda_rp_q4_0_mmv_enabled();
}

bool ggml_cuda_rp_glu_nc_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_GLU_NC", 1) != 0;
    return on && ggml_cuda_rp_q4_0_mmv_enabled();
}

template <ggml_type WT, int GLU>
static __global__ void __launch_bounds__(512) rp_mmv_glu_id_q_k(
        const rp_q4_ids idp, const int8_t * __restrict__ xq, const half2 * __restrict__ xds,
        int8_t * __restrict__ out_xq, half2 * __restrict__ out_xds, const uint32_t ne00);

// glu = act(gate) * up for 1..8 tokens, gate/up repacked Q4_0/Q8_0/IQ4_NL of the same shape sharing src1; act: 1 SwiGLU, 2 GeGLU
void ggml_cuda_rp_mmv_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * glu, const int act) {
    const ggml_tensor * src1  = gate->src[1];
    const int64_t       ne00  = gate->src[0]->ne[0];
    const int64_t       ne01  = gate->src[0]->ne[1];
    const int64_t       ncols = src1->ne[1];
    const ggml_type     wt    = gate->src[0]->type;
    GGML_ASSERT(up->src[1] == src1 && up->src[0]->type == wt && up->src[0]->ne[0] == ne00 && up->src[0]->ne[1] == ne01);
    GGML_ASSERT(act == 1 || act == 2);
    GGML_ASSERT(ncols >= 1 && ncols <= 8);
    GGML_ASSERT(wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_Q8_0 || wt == GGML_TYPE_IQ4_NL);   // the fusion matcher keeps other types out

    if (ggml_cuda_repack_is_w3p2(gate->src[0]) && ggml_cuda_repack_is_w3p2(up->src[0])) {
        const ggml_tensor * src0s[2] = { gate->src[0], up->src[0] };
        float             * dsts[2]  = { (float *) glu->data, (float *) glu->data };
        rp_w3p2_dispatch(ctx, src0s, dsts, nullptr, 2, src1, ncols, act);
        return;
    }

    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb = rp_quantize_src1(ctx, src1, ne00, ncols, xown);

    rp_q4_mats mats = {};
    mats.w[0]   = (const uint8_t *) gate->src[0]->data;
    mats.w[1]   = (const uint8_t *) up->src[0]->data;
    mats.dst[0] = (float *) glu->data;
    mats.ne01[0] = mats.ne01[1] = (uint32_t) ne01;
    mats.n = 2;
    mats.rs_mask = (ggml_cuda_repack_is_rowscale(gate->src[0]) ? 1u : 0u) | (ggml_cuda_repack_is_rowscale(up->src[0]) ? 2u : 0u);
    mats.rs_late = rp_rowscale_late();
    const int8_t * xq  = (const int8_t *) xb;
    const half2  * xds = (const half2 *) (xb + ncols * ne00);
    cudaStream_t stream = ctx.stream();

    if (ncols > 1) {
        const int lpr = rp_pick_nc_lpr(wt, ne00, ne01, ncols);
        const uint32_t rows_per_wave = (64 / lpr) * 1;
        const uint32_t waves = (ne01 + rows_per_wave - 1) / rows_per_wave;
        mats.wave_end[0] = waves;
#define RP_GLU_NC_DISPATCH(N) \
        if (ncols == N) { \
            if (wt == GGML_TYPE_Q8_0) { \
                if (act == 1) rp_mmv_nc_launch<GGML_TYPE_Q8_0, 1, N>(mats, xq, xds, ne00, waves, lpr, stream); \
                else          rp_mmv_nc_launch<GGML_TYPE_Q8_0, 2, N>(mats, xq, xds, ne00, waves, lpr, stream); \
            } else if (wt == GGML_TYPE_IQ4_NL) { \
                if (act == 1) rp_mmv_nc_launch<GGML_TYPE_IQ4_NL, 1, N>(mats, xq, xds, ne00, waves, lpr, stream); \
                else          rp_mmv_nc_launch<GGML_TYPE_IQ4_NL, 2, N>(mats, xq, xds, ne00, waves, lpr, stream); \
            } else { \
                if (act == 1) rp_mmv_nc_launch<GGML_TYPE_Q4_0, 1, N>(mats, xq, xds, ne00, waves, lpr, stream); \
                else          rp_mmv_nc_launch<GGML_TYPE_Q4_0, 2, N>(mats, xq, xds, ne00, waves, lpr, stream); \
            } \
        }
        RP_GLU_NC_DISPATCH(2) RP_GLU_NC_DISPATCH(3) RP_GLU_NC_DISPATCH(4)
        RP_GLU_NC_DISPATCH(5) RP_GLU_NC_DISPATCH(6) RP_GLU_NC_DISPATCH(7) RP_GLU_NC_DISPATCH(8)
#undef RP_GLU_NC_DISPATCH
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (ncols == 1 && ne01 % 32 == 0 && mats.rs_mask == 0) {
        static const bool glu_dense_q = rp_q4_env("GGML_CUDA_RP_GLU_DENSE_Q", 1) != 0;
        if (glu_dense_q) {
            char * xb_out = ggml_cuda_rp_xcache_claim(ctx, glu, ne01, 1, xb);
            if (xb_out != nullptr && xb_out != xb) {
                rp_q4_ids idp = {};
                idp.w             = mats.w[0];
                idp.w2            = mats.w[1];
                idp.expert_stride = 0;
                idp.ids           = nullptr;
                idp.dst           = (float *) glu->data;
                idp.dst_s1        = (uint32_t) ne01;
                idp.ne11          = 1;
                idp.ne01          = (uint32_t) ne01;
                idp.n_used        = 1;
                idp.ids_s1        = 0;
                const dim3 grid((unsigned) (ne01 / 32), 1, 1);
                const dim3 block(64, 8, 1);
                int8_t * o_xq  = (int8_t *) xb_out;
                half2  * o_xds = (half2 *) (xb_out + ne01);
                if (wt == GGML_TYPE_Q8_0) {
                    if (act == 1) rp_mmv_glu_id_q_k<GGML_TYPE_Q8_0, 1><<<grid, block, 0, stream>>>(idp, xq, xds, o_xq, o_xds, (uint32_t) ne00);
                    else          rp_mmv_glu_id_q_k<GGML_TYPE_Q8_0, 2><<<grid, block, 0, stream>>>(idp, xq, xds, o_xq, o_xds, (uint32_t) ne00);
                } else if (wt == GGML_TYPE_IQ4_NL) {
                    if (act == 1) rp_mmv_glu_id_q_k<GGML_TYPE_IQ4_NL, 1><<<grid, block, 0, stream>>>(idp, xq, xds, o_xq, o_xds, (uint32_t) ne00);
                    else          rp_mmv_glu_id_q_k<GGML_TYPE_IQ4_NL, 2><<<grid, block, 0, stream>>>(idp, xq, xds, o_xq, o_xds, (uint32_t) ne00);
                } else {
                    if (act == 1) rp_mmv_glu_id_q_k<GGML_TYPE_Q4_0, 1><<<grid, block, 0, stream>>>(idp, xq, xds, o_xq, o_xds, (uint32_t) ne00);
                    else          rp_mmv_glu_id_q_k<GGML_TYPE_Q4_0, 2><<<grid, block, 0, stream>>>(idp, xq, xds, o_xq, o_xds, (uint32_t) ne00);
                }
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
    }

    int lpr, u;
    if (wt == GGML_TYPE_Q8_0) {
        rp_pick_shape<GGML_TYPE_Q8_0>(ne00, false, lpr, u);
    } else if (wt == GGML_TYPE_IQ4_NL) {
        rp_pick_shape<GGML_TYPE_IQ4_NL>(ne00, false, lpr, u);
    } else {
        rp_pick_shape<GGML_TYPE_Q4_0>(ne00, false, lpr, u);
    }
    if (lpr < 32) {
        lpr = 32;   // GLU instances exist for 64/32 lanes only
    }
    const uint32_t rows_per_wave = (64 / lpr) * 1;   // R = 1 in GLU mode
    const uint32_t waves = (ne01 + rows_per_wave - 1) / rows_per_wave;
    mats.wave_end[0] = waves;
    const rp_q4_ids idp = {};
    if (wt == GGML_TYPE_Q8_0) {
        if (act == 1) rp_mmv_launch<GGML_TYPE_Q8_0, false, 1>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream);
        else          rp_mmv_launch<GGML_TYPE_Q8_0, false, 2>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream);
    } else if (wt == GGML_TYPE_IQ4_NL) {
        if (act == 1) rp_mmv_launch<GGML_TYPE_IQ4_NL, false, 1>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream);
        else          rp_mmv_launch<GGML_TYPE_IQ4_NL, false, 2>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream);
    } else {
        if (act == 1) rp_mmv_launch<GGML_TYPE_Q4_0, false, 1>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream);
        else          rp_mmv_launch<GGML_TYPE_Q4_0, false, 2>(mats, idp, xq, xds, ne00, waves, 1, lpr, u, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Fused MoE single-token gate+up+SwiGLU/GeGLU + rp_xcache activation quantize in ONE launch.
// Each 512-thread block (8 waves of 64 lanes) computes 32 consecutive output rows (4 software-pipelined passes of
// 8 rows) for one active expert slot, pins activation chunks in VGPRs across all 4 passes when n_ch <= 64
// (e.g. K=2048 Q4_0), and quantizes the 32-element output block directly into double-buffered rp_xcache.
template <ggml_type WT, int GLU>
static __global__ void __launch_bounds__(512) rp_mmv_glu_id_q_k(
        const rp_q4_ids idp,
        const int8_t * __restrict__ xq,
        const half2  * __restrict__ xds,
        int8_t       * __restrict__ out_xq,
        half2        * __restrict__ out_xds,
        const uint32_t ne00) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr bool Q8  = WT == GGML_TYPE_Q8_0;
    constexpr bool IQ4 = WT == GGML_TYPE_IQ4_NL;
    constexpr uint32_t SH = Q8 ? 1u : 0u;

    const uint32_t slot     = blockIdx.y;
    const uint32_t row_base = blockIdx.x * 32u;
    const uint32_t lane     = threadIdx.x;
    const uint32_t wave     = threadIdx.y;
    const uint32_t ne01     = idp.ne01;

    const int32_t expert = __builtin_amdgcn_readfirstlane(idp.ids != nullptr ? idp.ids[slot] : 0);
    const uint8_t * wg = idp.w  + (size_t) expert * idp.expert_stride;
    const uint8_t * wu = idp.w2 + (size_t) expert * idp.expert_stride;

    const uint32_t xcol = idp.ne11 > 1 ? slot : 0u;
    const uint4 * x4  = reinterpret_cast<const uint4 *>(xq + (size_t) xcol * ne00);
    const half2 * xdm = xds + (size_t) xcol * (ne00 / 32);

    const typename rp_traits<WT>::geom g(ne00, ne01);
    const uint32_t n_ch = g.n_sub << SH;
    const uint4    * qg = reinterpret_cast<const uint4 *>(wg);
    const uint4    * qu = reinterpret_cast<const uint4 *>(wu);
    const uint16_t * dg = reinterpret_cast<const uint16_t *>(wg + g.dplane_off);
    const uint16_t * du = reinterpret_cast<const uint16_t *>(wu + g.dplane_off);

    __shared__ float s_out[32];

    auto apply_glu = [](const float gt, const float up) -> float {
        if constexpr (GLU == 1) {
            return (gt / (1.0f + expf(-gt))) * up;
        } else {
            constexpr float GELU_COEF_A    = 0.044715f;
            constexpr float SQRT_2_OVER_PI = 0.7978845608889634f;
            return 0.5f * gt * (1.0f + tanhf(SQRT_2_OVER_PI * gt * (1.0f + GELU_COEF_A * gt * gt))) * up;
        }
    };

    if (n_ch <= 64u) {
        // Fast path: 1 chunk per lane pinned in VGPRs across all 4 passes, with 1-pass software-pipelined prefetch
        // so pass p+1 HBM2 weight loads overlap pass p dot-products, warp reduction, and SwiGLU expf.
        const bool active = lane < n_ch;
        uint4 x0 = {}, x1 = {};
        float dx = 0.0f;
        int   sq = 0;
        if (active) {
            const half2 dsh = xdm[lane >> SH];
            dx = __low2float(dsh);
            sq = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
            if constexpr (Q8) {
                x0 = x4[lane];
            } else {
                x0 = x4[2u * lane];
                x1 = x4[2u * lane + 1u];
            }
        }
        uint4 qgv_n = {}, quv_n = {};
        uint16_t dgw_n = 0, duw_n = 0;
        if (active && row_base + wave < ne01) {
            const uint32_t r0 = row_base + wave;
            const size_t rq0 = (size_t) r0 * g.rs_u4 + lane;
            const size_t rd0 = (size_t) r0 * g.n_sub + (lane >> SH);
            qgv_n = qg[rq0];
            quv_n = qu[rq0];
            dgw_n = dg[rd0];
            duw_n = du[rd0];
        }
#pragma unroll
        for (uint32_t p = 0; p < 4u; ++p) {
            const uint32_t r_off = p * 8u + wave;
            const uint32_t row   = row_base + r_off;
            const uint4    qgv   = qgv_n;
            const uint4    quv   = quv_n;
            const uint16_t dgw_h = dgw_n;
            const uint16_t duw_h = duw_n;
            if constexpr (true) {
                if (p < 3u) {
                    const uint32_t rn = row + 8u;
                    if (active && rn < ne01) {
                        const size_t rqn = (size_t) rn * g.rs_u4 + lane;
                        const size_t rdn = (size_t) rn * g.n_sub + (lane >> SH);
                        qgv_n = qg[rqn];
                        quv_n = qu[rqn];
                        dgw_n = dg[rdn];
                        duw_n = du[rdn];
                    }
                }
            }
            float ag = 0.0f, au = 0.0f;
            if (active && row < ne01) {
                const float dgw = __half2float(*reinterpret_cast<const __half *>(&dgw_h));
                const float duw = __half2float(*reinterpret_cast<const __half *>(&duw_h));
                if constexpr (Q8) {
                    int sg = 0, su = 0;
                    sg = ggml_cuda_dp4a((int) qgv.x, (int) x0.x, sg);
                    sg = ggml_cuda_dp4a((int) qgv.y, (int) x0.y, sg);
                    sg = ggml_cuda_dp4a((int) qgv.z, (int) x0.z, sg);
                    sg = ggml_cuda_dp4a((int) qgv.w, (int) x0.w, sg);
                    su = ggml_cuda_dp4a((int) quv.x, (int) x0.x, su);
                    su = ggml_cuda_dp4a((int) quv.y, (int) x0.y, su);
                    su = ggml_cuda_dp4a((int) quv.z, (int) x0.z, su);
                    su = ggml_cuda_dp4a((int) quv.w, (int) x0.w, su);
                    ag = dgw * dx * (float) sg;
                    au = duw * dx * (float) su;
                } else if constexpr (IQ4) {
                    uint4 glo, ghi, ulo, uhi;
                    rp_iq4nl_expand(qgv, glo, ghi);
                    rp_iq4nl_expand(quv, ulo, uhi);
                    int sg = 0, su = 0;
                    sg = ggml_cuda_dp4a((int) glo.x, (int) x0.x, sg);
                    sg = ggml_cuda_dp4a((int) glo.y, (int) x0.y, sg);
                    sg = ggml_cuda_dp4a((int) glo.z, (int) x0.z, sg);
                    sg = ggml_cuda_dp4a((int) glo.w, (int) x0.w, sg);
                    sg = ggml_cuda_dp4a((int) ghi.x, (int) x1.x, sg);
                    sg = ggml_cuda_dp4a((int) ghi.y, (int) x1.y, sg);
                    sg = ggml_cuda_dp4a((int) ghi.z, (int) x1.z, sg);
                    sg = ggml_cuda_dp4a((int) ghi.w, (int) x1.w, sg);
                    su = ggml_cuda_dp4a((int) ulo.x, (int) x0.x, su);
                    su = ggml_cuda_dp4a((int) ulo.y, (int) x0.y, su);
                    su = ggml_cuda_dp4a((int) ulo.z, (int) x0.z, su);
                    su = ggml_cuda_dp4a((int) ulo.w, (int) x0.w, su);
                    su = ggml_cuda_dp4a((int) uhi.x, (int) x1.x, su);
                    su = ggml_cuda_dp4a((int) uhi.y, (int) x1.y, su);
                    su = ggml_cuda_dp4a((int) uhi.z, (int) x1.z, su);
                    su = ggml_cuda_dp4a((int) uhi.w, (int) x1.w, su);
                    ag = dgw * dx * (float) sg;
                    au = duw * dx * (float) su;
                } else {
                    constexpr uint32_t mk = 0x0F0F0F0Fu;
                    int sg = 0, su = 0;
                    sg = ggml_cuda_dp4a((int) (qgv.x & mk),        (int) x0.x, sg);
                    sg = ggml_cuda_dp4a((int) (qgv.y & mk),        (int) x0.y, sg);
                    sg = ggml_cuda_dp4a((int) (qgv.z & mk),        (int) x0.z, sg);
                    sg = ggml_cuda_dp4a((int) (qgv.w & mk),        (int) x0.w, sg);
                    sg = ggml_cuda_dp4a((int) ((qgv.x >> 4) & mk), (int) x1.x, sg);
                    sg = ggml_cuda_dp4a((int) ((qgv.y >> 4) & mk), (int) x1.y, sg);
                    sg = ggml_cuda_dp4a((int) ((qgv.z >> 4) & mk), (int) x1.z, sg);
                    sg = ggml_cuda_dp4a((int) ((qgv.w >> 4) & mk), (int) x1.w, sg);
                    su = ggml_cuda_dp4a((int) (quv.x & mk),        (int) x0.x, su);
                    su = ggml_cuda_dp4a((int) (quv.y & mk),        (int) x0.y, su);
                    su = ggml_cuda_dp4a((int) (quv.z & mk),        (int) x0.z, su);
                    su = ggml_cuda_dp4a((int) (quv.w & mk),        (int) x0.w, su);
                    su = ggml_cuda_dp4a((int) ((quv.x >> 4) & mk), (int) x1.x, su);
                    su = ggml_cuda_dp4a((int) ((quv.y >> 4) & mk), (int) x1.y, su);
                    su = ggml_cuda_dp4a((int) ((quv.z >> 4) & mk), (int) x1.z, su);
                    su = ggml_cuda_dp4a((int) ((quv.w >> 4) & mk), (int) x1.w, su);
                    ag = dgw * dx * (float) (sg - 8 * sq);
                    au = duw * dx * (float) (su - 8 * sq);
                }
            }
            ag = rp_warp_reduce_sum<64>(ag);
            au = rp_warp_reduce_sum<64>(au);
            if (lane == 0) {
                s_out[r_off] = apply_glu(ag, au);
            }
        }
    } else {
        for (uint32_t p = 0; p < 4u; ++p) {
            const uint32_t r_off = p * 8u + wave;
            const uint32_t row   = row_base + r_off;
            float ag = 0.0f, au = 0.0f;
            if (row < ne01) {
                const size_t rq_base = (size_t) row * g.rs_u4;
                const size_t rd_base = (size_t) row * g.n_sub;
                for (uint32_t c = lane; c < n_ch; c += 64u) {
                    const half2 dsh = xdm[c >> SH];
                    const float dx  = __low2float(dsh);
                    const int   sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
                    const uint4 qgv = qg[rq_base + c];
                    const uint4 quv = qu[rq_base + c];
                    const float dgw = __half2float(*reinterpret_cast<const __half *>(&dg[rd_base + (c >> SH)]));
                    const float duw = __half2float(*reinterpret_cast<const __half *>(&du[rd_base + (c >> SH)]));
                    if constexpr (Q8) {
                        const uint4 x0 = x4[c];
                        int sg = 0, su = 0;
                        sg = ggml_cuda_dp4a((int) qgv.x, (int) x0.x, sg);
                        sg = ggml_cuda_dp4a((int) qgv.y, (int) x0.y, sg);
                        sg = ggml_cuda_dp4a((int) qgv.z, (int) x0.z, sg);
                        sg = ggml_cuda_dp4a((int) qgv.w, (int) x0.w, sg);
                        su = ggml_cuda_dp4a((int) quv.x, (int) x0.x, su);
                        su = ggml_cuda_dp4a((int) quv.y, (int) x0.y, su);
                        su = ggml_cuda_dp4a((int) quv.z, (int) x0.z, su);
                        su = ggml_cuda_dp4a((int) quv.w, (int) x0.w, su);
                        ag += dgw * dx * (float) sg;
                        au += duw * dx * (float) su;
                    } else if constexpr (IQ4) {
                        const uint4 x0 = x4[2u * c];
                        const uint4 x1 = x4[2u * c + 1u];
                        uint4 glo, ghi, ulo, uhi;
                        rp_iq4nl_expand(qgv, glo, ghi);
                        rp_iq4nl_expand(quv, ulo, uhi);
                        int sg = 0, su = 0;
                        sg = ggml_cuda_dp4a((int) glo.x, (int) x0.x, sg);
                        sg = ggml_cuda_dp4a((int) glo.y, (int) x0.y, sg);
                        sg = ggml_cuda_dp4a((int) glo.z, (int) x0.z, sg);
                        sg = ggml_cuda_dp4a((int) glo.w, (int) x0.w, sg);
                        sg = ggml_cuda_dp4a((int) ghi.x, (int) x1.x, sg);
                        sg = ggml_cuda_dp4a((int) ghi.y, (int) x1.y, sg);
                        sg = ggml_cuda_dp4a((int) ghi.z, (int) x1.z, sg);
                        sg = ggml_cuda_dp4a((int) ghi.w, (int) x1.w, sg);
                        su = ggml_cuda_dp4a((int) ulo.x, (int) x0.x, su);
                        su = ggml_cuda_dp4a((int) ulo.y, (int) x0.y, su);
                        su = ggml_cuda_dp4a((int) ulo.z, (int) x0.z, su);
                        su = ggml_cuda_dp4a((int) ulo.w, (int) x0.w, su);
                        su = ggml_cuda_dp4a((int) uhi.x, (int) x1.x, su);
                        su = ggml_cuda_dp4a((int) uhi.y, (int) x1.y, su);
                        su = ggml_cuda_dp4a((int) uhi.z, (int) x1.z, su);
                        su = ggml_cuda_dp4a((int) uhi.w, (int) x1.w, su);
                        ag += dgw * dx * (float) sg;
                        au += duw * dx * (float) su;
                    } else {
                        const uint4 x0 = x4[2u * c];
                        const uint4 x1 = x4[2u * c + 1u];
                        constexpr uint32_t mk = 0x0F0F0F0Fu;
                        int sg = 0, su = 0;
                        sg = ggml_cuda_dp4a((int) (qgv.x & mk),        (int) x0.x, sg);
                        sg = ggml_cuda_dp4a((int) (qgv.y & mk),        (int) x0.y, sg);
                        sg = ggml_cuda_dp4a((int) (qgv.z & mk),        (int) x0.z, sg);
                        sg = ggml_cuda_dp4a((int) (qgv.w & mk),        (int) x0.w, sg);
                        sg = ggml_cuda_dp4a((int) ((qgv.x >> 4) & mk), (int) x1.x, sg);
                        sg = ggml_cuda_dp4a((int) ((qgv.y >> 4) & mk), (int) x1.y, sg);
                        sg = ggml_cuda_dp4a((int) ((qgv.z >> 4) & mk), (int) x1.z, sg);
                        sg = ggml_cuda_dp4a((int) ((qgv.w >> 4) & mk), (int) x1.w, sg);
                        su = ggml_cuda_dp4a((int) (quv.x & mk),        (int) x0.x, su);
                        su = ggml_cuda_dp4a((int) (quv.y & mk),        (int) x0.y, su);
                        su = ggml_cuda_dp4a((int) (quv.z & mk),        (int) x0.z, su);
                        su = ggml_cuda_dp4a((int) (quv.w & mk),        (int) x0.w, su);
                        su = ggml_cuda_dp4a((int) ((quv.x >> 4) & mk), (int) x1.x, su);
                        su = ggml_cuda_dp4a((int) ((quv.y >> 4) & mk), (int) x1.y, su);
                        su = ggml_cuda_dp4a((int) ((quv.z >> 4) & mk), (int) x1.z, su);
                        su = ggml_cuda_dp4a((int) ((quv.w >> 4) & mk), (int) x1.w, su);
                        ag += dgw * dx * (float) (sg - 8 * sq);
                        au += duw * dx * (float) (su - 8 * sq);
                    }
                }
            }
            ag = rp_warp_reduce_sum<64>(ag);
            au = rp_warp_reduce_sum<64>(au);
            if (lane == 0) {
                s_out[r_off] = apply_glu(ag, au);
            }
        }
    }

    __syncthreads();
    if (wave == 0 && lane < 32u) {
        const float v = s_out[lane];
        const size_t gi = (size_t) slot * ne01 + row_base + lane;
        idp.dst[gi] = v;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        }
        const float d  = amax / 127.0f;
        const int   qv = amax == 0.0f ? 0 : (int) roundf(v / d);
        int sq = qv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor(sq, o, 32);
        }
        out_xq[gi] = (int8_t) qv;
        if (lane == 0) {
            half2 o;
            *reinterpret_cast<__half *>(&o) = __float2half(d);
            *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
            out_xds[(size_t) slot * (ne01 / 32u) + blockIdx.x] = o;
        }
    }
#else
    GGML_UNUSED_VARS(idp, xq, xds, out_xq, out_xds, ne00);
    NO_DEVICE_CODE;
#endif
}

static void rp_mmv_glu_id_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * dst_out, const int act, const int fwht_n) {
    const ggml_tensor * src0 = gate->src[0];
    const ggml_tensor * src1 = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];
    const int64_t ne00   = src0->ne[0];
    const int64_t ne01   = src0->ne[1];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    const int64_t ncols  = src1->ne[1] * n_tok;
    const ggml_type wt   = src0->type;
    GGML_ASSERT(up->src[1] == src1 && up->src[2] == ids && up->src[0]->type == wt && ggml_are_same_shape(up->src[0], src0));
    GGML_ASSERT(wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_Q8_0 || wt == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(act == 1 || act == 2);

    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb = rp_quantize_src1(ctx, src1, ne00, ncols, xown);

    rp_w3p2_info ig = {}, iu = {};
    if (ggml_cuda_repack_get_w3p2(src0, ig) && ggml_cuda_repack_get_w3p2(up->src[0], iu) && ig.scale_mode == iu.scale_mode) {
        const int8_t * in_xq  = (const int8_t *) xb;
        const half2  * in_xds = (const half2 *) (xb + ncols * ne00);
        cudaStream_t   st     = ctx.stream();
        rp_q4_ids idp;
        idp.w             = (const uint8_t *) src0->data;
        idp.w2            = (const uint8_t *) up->src[0]->data;
        idp.expert_stride = repack_gcn_nbytes(wt, ne00, ne01);
        idp.ids           = (const int32_t *) ids->data;
        idp.dst           = (float *) dst_out->data;
        idp.dst_s1        = (uint32_t) (dst_out->nb[1] / sizeof(float));
        idp.ne11          = (uint32_t) src1->ne[1];
        idp.ne01          = (uint32_t) ne01;
        idp.n_used        = (uint32_t) n_used;
        idp.ids_s1        = (uint32_t) (ids->nb[1] / sizeof(int32_t));
        const uint8_t sm  = ig.scale_mode;

        static const bool glu_id_q_on = rp_q4_env("GGML_CUDA_RP_GLU_ID_Q", 1) != 0;
        const int64_t align_rows = (fwht_n == 64) ? 64 : 32;
        const bool dst_ok = ggml_is_contiguous(dst_out) && ggml_nelements(dst_out) == ne01 * n_used;
        if (glu_id_q_on && n_tok == 1 && (ne01 % align_rows) == 0 && dst_ok) {
            char * xb_out = ggml_cuda_rp_xcache_claim(ctx, dst_out, ne01, n_used, xb);
            int8_t * o_xq  = (xb_out != nullptr && xb_out != xb) ? (int8_t *) xb_out : nullptr;
            half2  * o_xds = (xb_out != nullptr && xb_out != xb) ? (half2 *) (xb_out + n_used * ne01) : nullptr;
            int32_t * fwht_flags = nullptr;
            if (fwht_n == 64) {
                static int32_t * s_fwht_flags[GGML_CUDA_MAX_DEVICES] = {};
                static size_t    s_fwht_cap[GGML_CUDA_MAX_DEVICES]   = {};
                const size_t need_pairs = (size_t) (ne01 / 64) * (size_t) n_used;
                const int dev = ctx.device;
                if (s_fwht_cap[dev] < need_pairs) {
                    if (s_fwht_flags[dev] != nullptr) { CUDA_CHECK(cudaFree(s_fwht_flags[dev])); }
                    const size_t cap = std::max<size_t>(need_pairs, 256);
                    CUDA_CHECK(cudaMalloc(&s_fwht_flags[dev], cap * sizeof(int32_t)));
                    CUDA_CHECK(cudaMemset(s_fwht_flags[dev], 0, cap * sizeof(int32_t)));
                    s_fwht_cap[dev] = cap;
                }
                fwht_flags = s_fwht_flags[dev];
            }
            const dim3 grid((unsigned) (ne01 / 32), (unsigned) n_used, 1);
            const dim3 block(64, 8, 1);
#define W3_GIQ(G_, S_, F_) rp_mmv_glu_id_w3p2_q_k<G_, S_, F_><<<grid, block, 0, st>>>(idp, ig, iu, in_xq, in_xds, o_xq, o_xds, fwht_flags, (uint32_t) ne00)
#define W3_GIQ_S(G_, F_) if (sm == 0) W3_GIQ(G_, 0, F_); else if (sm == 1) W3_GIQ(G_, 1, F_); else W3_GIQ(G_, 2, F_);
            if (fwht_n == 64) {
                if (act == 1) { W3_GIQ_S(1, 64) } else { W3_GIQ_S(2, 64) }
            } else {
                if (act == 1) { W3_GIQ_S(1, 0) }  else { W3_GIQ_S(2, 0) }
            }
#undef W3_GIQ_S
#undef W3_GIQ
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        GGML_ASSERT(fwht_n == 0);
        const int wlpr = (ne00 / 32) <= 64 ? 32 : 64;
        if (n_tok >= 2) {
            ggml_cuda_pool_alloc<rp_moe_dedup_meta> meta_own(ctx.pool());
            rp_moe_dedup_meta * meta = rp_moe_dedup_prepare(ctx, ids, src0->ne[2], meta_own);
            if (meta != nullptr) {
                if (act == 1) rp_w3p2_id_dedup_launch<1>(idp, ig, iu, meta, in_xq, in_xds, ne00, (uint32_t) (n_used * n_tok), wlpr, st);
                else          rp_w3p2_id_dedup_launch<2>(idp, ig, iu, meta, in_xq, in_xds, ne00, (uint32_t) (n_used * n_tok), wlpr, st);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        if (act == 1) rp_w3p2_id_plain_launch<1>(idp, ig, iu, in_xq, in_xds, ne00, (uint32_t) (n_used * n_tok), wlpr, st);
        else          rp_w3p2_id_plain_launch<2>(idp, ig, iu, in_xq, in_xds, ne00, (uint32_t) (n_used * n_tok), wlpr, st);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    GGML_ASSERT(fwht_n == 0);
    ggml_tensor * glu = dst_out;

    static const bool glu_id_q_on = rp_q4_env("GGML_CUDA_RP_GLU_ID_Q", 1) != 0;
    if (glu_id_q_on && n_tok == 1 && ne01 % 32 == 0 && (glu->nb[1] / sizeof(float)) == (size_t) ne01) {
        char * xb_out = ggml_cuda_rp_xcache_claim(ctx, glu, ne01, n_used, xb);
        if (xb_out != nullptr && xb_out != xb) {
            rp_q4_ids idp;
            idp.w             = (const uint8_t *) src0->data;
            idp.w2            = (const uint8_t *) up->src[0]->data;
            idp.expert_stride = repack_gcn_nbytes(wt, ne00, ne01);
            idp.ids           = (const int32_t *) ids->data;
            idp.dst           = (float *) glu->data;
            idp.dst_s1        = (uint32_t) ne01;
            idp.ne11          = (uint32_t) src1->ne[1];
            idp.ne01          = (uint32_t) ne01;
            idp.n_used        = (uint32_t) n_used;
            idp.ids_s1        = (uint32_t) (ids->nb[1] / sizeof(int32_t));
            const dim3 grid((unsigned) (ne01 / 32), (unsigned) n_used, 1);
            const dim3 block(64, 8, 1);
            const int8_t * in_xq  = (const int8_t *) xb;
            const half2  * in_xds = (const half2 *) (xb + ncols * ne00);
            int8_t       * o_xq   = (int8_t *) xb_out;
            half2        * o_xds  = (half2 *) (xb_out + n_used * ne01);
            cudaStream_t   st     = ctx.stream();
            if (wt == GGML_TYPE_Q8_0) {
                if (act == 1) rp_mmv_glu_id_q_k<GGML_TYPE_Q8_0, 1><<<grid, block, 0, st>>>(idp, in_xq, in_xds, o_xq, o_xds, (uint32_t) ne00);
                else          rp_mmv_glu_id_q_k<GGML_TYPE_Q8_0, 2><<<grid, block, 0, st>>>(idp, in_xq, in_xds, o_xq, o_xds, (uint32_t) ne00);
            } else if (wt == GGML_TYPE_IQ4_NL) {
                if (act == 1) rp_mmv_glu_id_q_k<GGML_TYPE_IQ4_NL, 1><<<grid, block, 0, st>>>(idp, in_xq, in_xds, o_xq, o_xds, (uint32_t) ne00);
                else          rp_mmv_glu_id_q_k<GGML_TYPE_IQ4_NL, 2><<<grid, block, 0, st>>>(idp, in_xq, in_xds, o_xq, o_xds, (uint32_t) ne00);
            } else {
                if (act == 1) rp_mmv_glu_id_q_k<GGML_TYPE_Q4_0, 1><<<grid, block, 0, st>>>(idp, in_xq, in_xds, o_xq, o_xds, (uint32_t) ne00);
                else          rp_mmv_glu_id_q_k<GGML_TYPE_Q4_0, 2><<<grid, block, 0, st>>>(idp, in_xq, in_xds, o_xq, o_xds, (uint32_t) ne00);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    int lpr, u;
    if (wt == GGML_TYPE_Q8_0) {
        rp_pick_shape<GGML_TYPE_Q8_0>(ne00, true, lpr, u);
    } else if (wt == GGML_TYPE_IQ4_NL) {
        rp_pick_shape<GGML_TYPE_IQ4_NL>(ne00, true, lpr, u);
    } else {
        rp_pick_shape<GGML_TYPE_Q4_0>(ne00, true, lpr, u);
    }
    // gate+up per expert: 64 lanes per row measured best on Qwen3-30B-A3B (2048-wide rows), tg128 two rounds:
    // 64 lanes 141.7, 32 lanes 140.0. GGML_CUDA_RP_GLU_ID_LPR=32 restores the shape picker's choice.
    static const int glu_lpr = rp_q4_env("GGML_CUDA_RP_GLU_ID_LPR", 64);
    if (glu_lpr == 64 || glu_lpr == 32) {
        lpr = glu_lpr;
        const int64_t n_ch = (ne00 / 32) << (wt == GGML_TYPE_Q8_0 ? 1 : 0);
        while (u > 1 && (int64_t) lpr * (u / 2) >= n_ch) {
            u /= 2;
        }
    }
    if (lpr < 32) {
        lpr = 32;   // GLU instances exist for 64/32 lanes only
    }
    const uint32_t rows_per_wave = (64 / lpr) * 1;   // R = 1 in GLU mode
    rp_q4_ids idp;
    idp.w             = (const uint8_t *) src0->data;
    idp.w2            = (const uint8_t *) up->src[0]->data;
    idp.expert_stride = repack_gcn_nbytes(wt, ne00, ne01);
    idp.ids           = (const int32_t *) ids->data;
    idp.dst           = (float *) glu->data;
    idp.dst_s1        = (uint32_t) (glu->nb[1] / sizeof(float));
    idp.ne11          = (uint32_t) src1->ne[1];
    idp.ne01          = (uint32_t) ne01;
    idp.n_used        = (uint32_t) ids->ne[0];
    idp.ids_s1        = (uint32_t) (ids->nb[1] / sizeof(int32_t));
    const rp_q4_mats mats = {};
    const uint32_t waves = (ne01 + rows_per_wave - 1) / rows_per_wave;
    const int8_t * xq  = (const int8_t *) xb;
    const half2  * xds = (const half2 *) (xb + ncols * ne00);
    cudaStream_t stream = ctx.stream();

    if (n_tok >= 2) {
        ggml_cuda_pool_alloc<rp_moe_dedup_meta> meta_own(ctx.pool());
        rp_moe_dedup_meta * meta = rp_moe_dedup_prepare(ctx, ids, src0->ne[2], meta_own);
        if (meta != nullptr) {
            static const int dedup_glu_lpr_env = rp_q4_env("GGML_CUDA_RP_GLU_ID_DEDUP_LPR", 0);
            const int dlpr = (dedup_glu_lpr_env == 64 || dedup_glu_lpr_env == 32)
                ? dedup_glu_lpr_env
                : ((wt != GGML_TYPE_Q8_0 && ne00 <= 4096) ? 32 : lpr);
            const uint32_t drpw   = (64 / dlpr) * 1;
            const uint32_t dwaves = (ne01 + drpw - 1) / drpw;
            if (wt == GGML_TYPE_Q8_0) {
                if (act == 1) rp_mmv_id_dedup_launch<GGML_TYPE_Q8_0, 1>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, stream);
                else          rp_mmv_id_dedup_launch<GGML_TYPE_Q8_0, 2>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, stream);
            } else if (wt == GGML_TYPE_IQ4_NL) {
                if (act == 1) rp_mmv_id_dedup_launch<GGML_TYPE_IQ4_NL, 1>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, stream);
                else          rp_mmv_id_dedup_launch<GGML_TYPE_IQ4_NL, 2>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, stream);
            } else {
                if (act == 1) rp_mmv_id_dedup_launch<GGML_TYPE_Q4_0, 1>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, stream);
                else          rp_mmv_id_dedup_launch<GGML_TYPE_Q4_0, 2>(idp, meta, xq, xds, ne00, dwaves, (uint32_t) (n_used * n_tok), dlpr, stream);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    if (wt == GGML_TYPE_Q8_0) {
        if (act == 1) rp_mmv_launch<GGML_TYPE_Q8_0, true, 1>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, stream);
        else          rp_mmv_launch<GGML_TYPE_Q8_0, true, 2>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, stream);
    } else if (wt == GGML_TYPE_IQ4_NL) {
        if (act == 1) rp_mmv_launch<GGML_TYPE_IQ4_NL, true, 1>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, stream);
        else          rp_mmv_launch<GGML_TYPE_IQ4_NL, true, 2>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, stream);
    } else {
        if (act == 1) rp_mmv_launch<GGML_TYPE_Q4_0, true, 1>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, stream);
        else          rp_mmv_launch<GGML_TYPE_Q4_0, true, 2>(mats, idp, xq, xds, ne00, waves, (uint32_t) (n_used * n_tok), lpr, u, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_rp_mmv_glu_id(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * glu, const int act) {
    rp_mmv_glu_id_impl(ctx, gate, up, glu, act, 0);
}

bool ggml_cuda_rp_mmv_glu_id_fwht_supported(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * fwht) {
    rp_w3p2_info ig = {}, iu = {};
    const int64_t ne01 = gate->src[0]->ne[1];
    return gate->src[2]->ne[1] == 1 && fwht->ne[0] == 64 && (ne01 % 64) == 0 &&
           ggml_cuda_repack_get_w3p2(gate->src[0], ig) && ggml_cuda_repack_get_w3p2(up->src[0], iu) &&
           ig.scale_mode == iu.scale_mode;
}

void ggml_cuda_rp_mmv_glu_id_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * fwht_dst, const int act) {
    rp_mmv_glu_id_impl(ctx, gate, up, fwht_dst, act, 64);
}

// MoE down projection + router-weighted sum over the used experts (+ the residual ADD), one token, repacked Q4_0.
// A workgroup is one wave per used-expert slot over the same rows. Each slot's dot product follows rp_mmv's lane
// order (same lane count, chunk order and reduction), the slot results go through LDS, and wave 0 sums them in slot
// order exactly as moe_weighted_reduction_f32 does, then adds the residual: bit-identical to the unfused nodes.
template <ggml_type WT, int LPR, int R>
static __global__ void __launch_bounds__(512) rp_mmv_down_red(
        const uint8_t * __restrict__ w0, const size_t expert_stride, const int32_t * __restrict__ ids,
        const float * __restrict__ weights, const int8_t * __restrict__ xq, const half2 * __restrict__ xds,
        const float * __restrict__ residual, float * __restrict__ dst, const uint32_t ne00, const uint32_t ne01) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int G = 64 / LPR;
    __shared__ float part[8][G * R];
    const uint32_t slot = threadIdx.y;
    const uint32_t li   = threadIdx.x % LPR;
    const uint32_t grp  = threadIdx.x / LPR;
    const uint32_t row0 = (blockIdx.x * G + grp) * R;
    const int32_t  e    = ids[slot];
    const typename rp_traits<WT>::geom g(ne00, ne01);
    const uint8_t  * wb  = w0 + (size_t) e * expert_stride;
    const uint4    * qsp = reinterpret_cast<const uint4 *>(wb);
    const uint16_t * dp  = reinterpret_cast<const uint16_t *>(wb + g.dplane_off);
    const uint4    * x4  = reinterpret_cast<const uint4 *>(xq + (size_t) slot * ne00);
    const half2    * xd  = xds + (size_t) slot * (ne00 / 32);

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
    for (uint32_t c = li; c < g.n_sub; c += LPR) {
        uint4    q[R];
        uint16_t d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q[r] = qsp[rq[r] + c];
            d[r] = dp[rd[r] + c];
        }
        const uint4  x0  = x4[2 * c];
        const uint4  x1  = x4[2 * c + 1];
        const half2  dsh = xd[c];
        const float  dx  = __low2float(dsh);
        const int    sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float dw = __half2float(*reinterpret_cast<const __half *>(&d[r]));
            if constexpr (WT == GGML_TYPE_IQ4_NL) {
                uint4 lo, hi;
                rp_iq4nl_expand(q[r], lo, hi);
                int s = 0;
                s = ggml_cuda_dp4a((int) lo.x, (int) x0.x, s);
                s = ggml_cuda_dp4a((int) lo.y, (int) x0.y, s);
                s = ggml_cuda_dp4a((int) lo.z, (int) x0.z, s);
                s = ggml_cuda_dp4a((int) lo.w, (int) x0.w, s);
                s = ggml_cuda_dp4a((int) hi.x, (int) x1.x, s);
                s = ggml_cuda_dp4a((int) hi.y, (int) x1.y, s);
                s = ggml_cuda_dp4a((int) hi.z, (int) x1.z, s);
                s = ggml_cuda_dp4a((int) hi.w, (int) x1.w, s);
                acc[r] += dw * dx * (float) s;
            } else {
                const uint32_t mk = 0x0F0F0F0Fu;
                int s = 0;
                s = ggml_cuda_dp4a((int) (q[r].x & mk),        (int) x0.x, s);
                s = ggml_cuda_dp4a((int) (q[r].y & mk),        (int) x0.y, s);
                s = ggml_cuda_dp4a((int) (q[r].z & mk),        (int) x0.z, s);
                s = ggml_cuda_dp4a((int) (q[r].w & mk),        (int) x0.w, s);
                s = ggml_cuda_dp4a((int) ((q[r].x >> 4) & mk), (int) x1.x, s);
                s = ggml_cuda_dp4a((int) ((q[r].y >> 4) & mk), (int) x1.y, s);
                s = ggml_cuda_dp4a((int) ((q[r].z >> 4) & mk), (int) x1.z, s);
                s = ggml_cuda_dp4a((int) ((q[r].w >> 4) & mk), (int) x1.w, s);
                acc[r] += dw * dx * (float) (s - 8 * sq);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = rp_warp_reduce_sum<LPR>(acc[r]);
    }
    if (li == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            part[slot][grp * R + r] = acc[r];
        }
    }
    __syncthreads();
    if (slot == 0 && li == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t row = row0 + r;
            if (row < ne01) {
                float sum = (part[0][grp * R + r] * 1.0f) * weights[0];
                for (uint32_t k = 1; k < blockDim.y; ++k) {
                    sum += (part[k][grp * R + r] * 1.0f) * weights[k];
                }
                dst[row] = residual != nullptr ? sum + residual[row] : sum;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w0, expert_stride, ids, weights, xq, xds, residual, dst, ne00, ne01);
    NO_DEVICE_CODE;
#endif
}

// Variant 2: each wave takes its rows for every used expert (the expert loop is inside the wave), folding
// wave-uniform router weights[k] before the lane reduction: drops 8*R VGPR accumulators -> R VGPRs and
// 8*R LDS bpermute reductions -> R register-only DPP reductions.
template <ggml_type WT, int LPR, int R>
static __global__ void __launch_bounds__(256) rp_mmv_down_red2(
        const uint8_t * __restrict__ w0, const size_t expert_stride, const int32_t * __restrict__ ids,
        const float * __restrict__ weights, const int8_t * __restrict__ xq, const half2 * __restrict__ xds,
        const float * __restrict__ residual, float * __restrict__ dst, const uint32_t ne00, const uint32_t ne01,
        const int n_used) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int G = 64 / LPR;
    const uint32_t li   = threadIdx.x % LPR;
    const uint32_t grp  = threadIdx.x / LPR;
    const uint32_t row0 = ((blockIdx.x * blockDim.y + threadIdx.y) * G + grp) * R;
    const typename rp_traits<WT>::geom g(ne00, ne01);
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
    int32_t eid[8];
    float   wt[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        eid[k] = k < n_used ? __builtin_amdgcn_readfirstlane(ids[k]) : 0;
        wt[k]  = k < n_used ? weights[k] : 0.0f;
    }
    for (uint32_t c = li; c < g.n_sub; c += LPR) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < n_used) {
                const uint8_t  * wb  = w0 + (size_t) eid[k] * expert_stride;
                const uint4    * qsp = reinterpret_cast<const uint4 *>(wb);
                const uint16_t * dp  = reinterpret_cast<const uint16_t *>(wb + g.dplane_off);
                const uint4    * x4  = reinterpret_cast<const uint4 *>(xq + (size_t) k * ne00);
                const uint4  x0  = x4[2 * c];
                const uint4  x1  = x4[2 * c + 1];
                const half2  dsh = xds[(size_t) k * (ne00 / 32) + c];
                const float  wdx = wt[k] * __low2float(dsh);
                const int    sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4    q = qsp[rq[r] + c];
                    const uint16_t d = dp[rd[r] + c];
                    const float dw = __half2float(*reinterpret_cast<const __half *>(&d));
                    if constexpr (WT == GGML_TYPE_IQ4_NL) {
                        uint4 lo, hi;
                        rp_iq4nl_expand(q, lo, hi);
                        int s = 0;
                        s = ggml_cuda_dp4a((int) lo.x, (int) x0.x, s);
                        s = ggml_cuda_dp4a((int) lo.y, (int) x0.y, s);
                        s = ggml_cuda_dp4a((int) lo.z, (int) x0.z, s);
                        s = ggml_cuda_dp4a((int) lo.w, (int) x0.w, s);
                        s = ggml_cuda_dp4a((int) hi.x, (int) x1.x, s);
                        s = ggml_cuda_dp4a((int) hi.y, (int) x1.y, s);
                        s = ggml_cuda_dp4a((int) hi.z, (int) x1.z, s);
                        s = ggml_cuda_dp4a((int) hi.w, (int) x1.w, s);
                        acc[r] += dw * wdx * (float) s;
                    } else {
                        const uint32_t mk = 0x0F0F0F0Fu;
                        int s = 0;
                        s = ggml_cuda_dp4a((int) (q.x & mk),        (int) x0.x, s);
                        s = ggml_cuda_dp4a((int) (q.y & mk),        (int) x0.y, s);
                        s = ggml_cuda_dp4a((int) (q.z & mk),        (int) x0.z, s);
                        s = ggml_cuda_dp4a((int) (q.w & mk),        (int) x0.w, s);
                        s = ggml_cuda_dp4a((int) ((q.x >> 4) & mk), (int) x1.x, s);
                        s = ggml_cuda_dp4a((int) ((q.y >> 4) & mk), (int) x1.y, s);
                        s = ggml_cuda_dp4a((int) ((q.z >> 4) & mk), (int) x1.z, s);
                        s = ggml_cuda_dp4a((int) ((q.w >> 4) & mk), (int) x1.w, s);
                        acc[r] += dw * wdx * (float) (s - 8 * sq);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = rp_warp_reduce_sum<LPR>(acc[r]);
    }
    if (li == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t row = row0 + r;
            if (row < ne01) {
                dst[row] = residual != nullptr ? acc[r] + residual[row] : acc[r];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w0, expert_stride, ids, weights, xq, xds, residual, dst, ne00, ne01, n_used);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_rp_down_red_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_DOWN_RED", 1) != 0;
    return on;
}

void ggml_cuda_rp_mmv_down_red(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * weights,
        const ggml_tensor * residual, ggml_tensor * dst) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];
    const int64_t ne00   = src0->ne[0];
    const int64_t ne01   = src0->ne[1];
    const int64_t n_used = ids->ne[0];
    const ggml_type wt   = src0->type;
    GGML_ASSERT((wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_IQ4_NL) && n_used >= 1 && n_used <= 8 && src1->ne[1] == n_used);
    GGML_ASSERT(ggml_nelements(weights) == n_used && ggml_nelements(dst) == ne01);

    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb = rp_quantize_src1(ctx, src1, ne00, n_used, xown);
    const int64_t n_sub = ne00 / 32;
    static const int ver     = rp_q4_env("GGML_CUDA_RP_DOWN_RED_V", 2);
    static const int lpr_env = rp_q4_env("GGML_CUDA_RP_DOWN_RED_LPR", 0);
    static const int r_env   = rp_q4_env("GGML_CUDA_RP_DOWN_RED_R", 0);
    static const int w_env   = rp_q4_env("GGML_CUDA_RP_DOWN_RED_W", 4);
    int lpr = (lpr_env == 8 || lpr_env == 16 || lpr_env == 32 || lpr_env == 64)
        ? lpr_env
        : (n_sub <= 8 ? 8 : n_sub <= 16 ? 16 : (ver == 2 ? 32 : 16));
    const int R = (r_env == 4 || r_env == 2 || r_env == 1) ? r_env : (lpr <= 16 ? 1 : 2);
    const int rows_per_wg = (64 / lpr) * R;
    const dim3 grid((unsigned) ((ne01 + rows_per_wg - 1) / rows_per_wg), 1, 1);
    const dim3 block(64, (unsigned) n_used, 1);
    const uint8_t * w  = (const uint8_t *) src0->data;
    const size_t    es = repack_gcn_nbytes(wt, ne00, ne01);
    const int32_t * id = (const int32_t *) ids->data;
    const float   * wtp = (const float *) weights->data;
    const int8_t  * xq = (const int8_t *) xb;
    const half2   * xd = (const half2 *) (xb + n_used * ne00);
    const float   * rs = residual ? (const float *) residual->data : nullptr;
    float         * o  = (float *) dst->data;
    cudaStream_t stream = ctx.stream();
    rp_w3p2_info w3_info = {};
    if (ggml_cuda_repack_get_w3p2(src0, w3_info)) {
        const int wlpr = (lpr_env == 16 || lpr_env == 32 || lpr_env == 64) ? lpr_env : (n_sub <= 16 ? 16 : 32);
        const int wR   = (r_env == 1 || r_env == 2) ? r_env : (wlpr <= 16 ? 1 : 2);
        const int w_w3 = rp_q4_env("GGML_CUDA_RP_DOWN_RED_W", 2);
        const int W2   = (w_w3 == 1 || w_w3 == 2 || w_w3 == 4) ? w_w3 : 2;
        const int rpw  = (64 / wlpr) * wR;
        const dim3 grid2((unsigned) ((ne01 + W2 * rpw - 1) / (W2 * rpw)), 1, 1);
        const dim3 block2(64, (unsigned) W2, 1);
        const uint8_t sm = w3_info.scale_mode;
#define W3_DR2(L_, R_, S_) rp_mmv_down_red2_w3p2<L_, R_, S_><<<grid2, block2, 0, stream>>>(w, es, w3_info, id, wtp, xq, xd, rs, o, (uint32_t) ne00, (uint32_t) ne01, (int) n_used)
#define W3_DR2_S(L_, R_) if (sm == 0) W3_DR2(L_, R_, 0); else if (sm == 1) W3_DR2(L_, R_, 1); else W3_DR2(L_, R_, 2);
#define W3_DR2_R(L_) if (wR == 1) { W3_DR2_S(L_, 1) } else { W3_DR2_S(L_, 2) }
        if (wlpr == 64)      { W3_DR2_R(64) }
        else if (wlpr == 32) { W3_DR2_R(32) }
        else                 { W3_DR2_R(16) }
#undef W3_DR2_R
#undef W3_DR2_S
#undef W3_DR2
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (ver == 2) {
        const int W2 = (w_env == 1 || w_env == 2 || w_env == 4) ? w_env : 4;
        const dim3 grid2((unsigned) ((ne01 + W2 * rows_per_wg - 1) / (W2 * rows_per_wg)), 1, 1);
        const dim3 block2(64, (unsigned) W2, 1);
#define RP_DR2(T, L, RR) rp_mmv_down_red2<T, L, RR><<<grid2, block2, 0, stream>>>(w, es, id, wtp, xq, xd, rs, o, (uint32_t) ne00, (uint32_t) ne01, (int) n_used)
#define RP_DR2_L(T, L) if (R == 1) RP_DR2(T, L, 1); else if (R == 4) RP_DR2(T, L, 4); else RP_DR2(T, L, 2);
#define RP_DR2_T(T) switch (lpr) { case 64: RP_DR2_L(T, 64) break; case 32: RP_DR2_L(T, 32) break; case 16: RP_DR2_L(T, 16) break; default: RP_DR2_L(T, 8) break; }
        if (wt == GGML_TYPE_IQ4_NL) { RP_DR2_T(GGML_TYPE_IQ4_NL) } else { RP_DR2_T(GGML_TYPE_Q4_0) }
#undef RP_DR2_T
#undef RP_DR2_L
#undef RP_DR2
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#define RP_DR(T, L, RR) rp_mmv_down_red<T, L, RR><<<grid, block, 0, stream>>>(w, es, id, wtp, xq, xd, rs, o, (uint32_t) ne00, (uint32_t) ne01)
#define RP_DR_L(T, L) if (R == 1) RP_DR(T, L, 1); else if (R == 4) RP_DR(T, L, 4); else RP_DR(T, L, 2);
#define RP_DR_T(T) switch (lpr) { case 64: RP_DR_L(T, 64) break; case 32: RP_DR_L(T, 32) break; case 16: RP_DR_L(T, 16) break; default: RP_DR_L(T, 8) break; }
    if (wt == GGML_TYPE_IQ4_NL) { RP_DR_T(GGML_TYPE_IQ4_NL) } else { RP_DR_T(GGML_TYPE_Q4_0) }
#undef RP_DR_T
#undef RP_DR_L
#undef RP_DR
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_rp_add_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_ADD", 1) != 0;
    return on;
}

// SwiGLU (split form, one row) that also writes the activation planes the next repacked mat-vec reads, claiming the
// activation cache for the GLU tensor: the down projection's own quantize launch then hits. Values: silu(g) * u as
// unary_gated_op_kernel computes it, planes as rp_q4_0_quantize_x writes them.
static __global__ void rp_swiglu_q(const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ dst,
        int8_t * __restrict__ q, half2 * __restrict__ ds, const int ne) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float xv = i < ne ? x[i] : 0.0f;
    const float gv = i < ne ? g[i] : 0.0f;
    const float v  = i < ne ? (xv / (1.0f + expf(-xv))) * gv : 0.0f;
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
    if (i < ne) {
        dst[i] = v;
        q[i]   = (int8_t) qv;
        if ((threadIdx.x & 31) == 0) {
            half2 o;
            *reinterpret_cast<__half *>(&o) = __float2half(d);
            *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
            ds[i >> 5] = o;
        }
    }
}

bool ggml_cuda_rp_swiglu_q_enabled() {
    static const bool on = rp_q4_env("GGML_CUDA_RP_SWIGLU_Q", 1) != 0;
    return on;
}

bool ggml_cuda_rp_swiglu_q(ggml_backend_cuda_context & ctx, ggml_tensor * glu) {
    const ggml_tensor * x = glu->src[0];
    const ggml_tensor * g = glu->src[1];
    const int64_t ne = ggml_nelements(glu);
    if (g == nullptr || ggml_nrows(glu) != 1 || ne % 32 != 0 || x->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(g) || !ggml_is_contiguous(glu) ||
            ggml_nelements(x) != ne || ggml_nelements(g) != ne) {
        return false;
    }
    char * xb = ggml_cuda_rp_xcache_claim(ctx, glu, ne);
    if (xb == nullptr) {
        return false;
    }
    rp_swiglu_q<<<(ne + 255) / 256, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) g->data,
        (float *) glu->data, (int8_t *) xb, (half2 *) (xb + ne), (int) ne);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Fused SwiGLU + block-FWHT (R4 online Hadamard) + rp_xcache activation quantize in one launch.
// Eliminates the intermediate SwiGLU buffer, standalone fwht_cuda_block pass, and rp_q4_0_quantize_x pass.
template <int N, int NT>
static __global__ void __launch_bounds__(NT) rp_swiglu_fwht_q_k(
        const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ dst,
        int8_t * __restrict__ q, half2 * __restrict__ ds, const float scale) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr int warp_size = 64;
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad rp_swiglu_fwht_q shape");

    __shared__ float s[NT > warp_size ? N : 1];

    const size_t r = (size_t) blockIdx.x;
    x   += r * N;
    g   += r * N;
    dst += r * N;
    q   += r * N;
    ds  += r * (N / 32);

    const int tid  = threadIdx.x;
    const int lane = tid & 63;

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        const int idx = i * NT + tid;
        const float xv = x[idx];
        const float gv = g[idx];
        reg[i] = ((xv / (1.0f + expf(-xv))) * gv) * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; ++j) {
            const float val  = reg[j];
            const float val2 = __shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    if constexpr (NT > warp_size) {
#pragma unroll
        for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
            for (int j = 0; j < NE; ++j) {
                s[j * NT + tid] = reg[j];
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < NE; ++j) {
                const float val  = reg[j];
                const float val2 = s[j * NT + (tid ^ h)];
                reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float a = reg[j + k];
                const float b = reg[j + k + step];
                reg[j + k]        = a + b;
                reg[j + k + step] = a - b;
            }
        }
    }

    // Consecutive 32 threads hold a contiguous 32-element Q4_0 block for every i = 0..NE-1.
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        const int   idx = i * NT + tid;
        const float v   = reg[i];
        dst[idx] = v;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        }
        const float d  = amax / 127.0f;
        const int   qv = amax == 0.0f ? 0 : (int) roundf(v / d);
        int sq = qv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor(sq, o, 32);
        }
        q[idx] = (int8_t) qv;
        if ((tid & 31) == 0) {
            half2 o;
            *reinterpret_cast<__half *>(&o) = __float2half(d);
            *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
            ds[idx >> 5] = o;
        }
    }
#else
    GGML_UNUSED_VARS(x, g, dst, q, ds, scale);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_rp_swiglu_fwht_q(ggml_backend_cuda_context & ctx, const ggml_tensor * glu,
        ggml_tensor * fwht_dst, const ggml_tensor * cache_key) {
    static const bool on = rp_q4_env("GGML_CUDA_RP_SWIGLU_FWHT_Q", 1) != 0;
    if (!on) {
        return false;
    }
    const ggml_tensor * x = glu->src[0];
    const ggml_tensor * g = glu->src[1];
    const int64_t ne0 = glu->ne[0];
    const int64_t ncols = ggml_nrows(glu);
    const int64_t ne = ggml_nelements(glu);
    const int64_t had_n = fwht_dst->ne[0];
    if (g == nullptr || ncols < 1 || ncols > ggml_cuda_rp_mmv_max_cols() || ne0 % had_n != 0 || had_n % 32 != 0 ||
            x->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            fwht_dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(g) ||
            !ggml_is_contiguous(fwht_dst) || ggml_nelements(x) != ne || ggml_nelements(g) != ne ||
            ggml_nelements(fwht_dst) != ne) {
        return false;
    }
    if (had_n != 256 && had_n != 512 && had_n != 1024 && had_n != 2048 && had_n != 4096) {
        return false;
    }
    char * xb = ggml_cuda_rp_xcache_claim(ctx, cache_key, ne0, ncols);
    if (xb == nullptr) {
        return false;
    }
    const unsigned n_blocks = (unsigned) (ne / had_n);
    const float    scale    = 1.0f / sqrtf((float) had_n);
    const float  * xd  = (const float *) x->data;
    const float  * gd  = (const float *) g->data;
    float        * dd  = (float *) fwht_dst->data;
    int8_t       * xq  = (int8_t *) xb;
    half2        * xds = (half2 *) (xb + ne);
    cudaStream_t   st  = ctx.stream();
    switch (had_n) {
        case 256:  rp_swiglu_fwht_q_k<256,  64><<<n_blocks,  64, 0, st>>>(xd, gd, dd, xq, xds, scale); break;
        case 512:  rp_swiglu_fwht_q_k<512,  64><<<n_blocks,  64, 0, st>>>(xd, gd, dd, xq, xds, scale); break;
        case 1024: rp_swiglu_fwht_q_k<1024, 256><<<n_blocks, 256, 0, st>>>(xd, gd, dd, xq, xds, scale); break;
        case 2048: rp_swiglu_fwht_q_k<2048, 256><<<n_blocks, 256, 0, st>>>(xd, gd, dd, xq, xds, scale); break;
        case 4096: rp_swiglu_fwht_q_k<4096, 1024><<<n_blocks, 1024, 0, st>>>(xd, gd, dd, xq, xds, scale); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Small f32 weight times one f32 column (MoE router, gated-delta-net alpha/beta: a few dozen to a few hundred rows of
// 2-5k). One 256-lane workgroup per row, every lane with its float4 loads in flight at once; the generic mat-vec gives
// such a matrix too few workgroups and measured 8-12 us per call on gfx906.
static __global__ void __launch_bounds__(256) rp_f32_mmv_small(const float * __restrict__ w, const float * __restrict__ x,
        float * __restrict__ dst, const int ne00) {
    const int row = blockIdx.x;
    const float4 * w4 = reinterpret_cast<const float4 *>(w + (size_t) row * ne00);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const int k4 = ne00 / 4;
    float acc = 0.0f;
#pragma unroll 8
    for (int i = threadIdx.x; i < k4; i += 256) {
        const float4 a = w4[i];
        const float4 b = x4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = rp_warp_reduce_sum<64>(acc);
    __shared__ float part[4];
    if (threadIdx.x % 64 == 0) {
        part[threadIdx.x / 64] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        dst[row] = (part[0] + part[1]) + (part[2] + part[3]);
    }
}

bool ggml_cuda_rp_f32_mmv_small_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const bool on = rp_q4_env("GGML_CUDA_RP_F32_MMV", 1) != 0;
    return on && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_nrows(src1) == 1 &&
           src0->ne[0] % 4 == 0 && src0->ne[0] >= 1024 && src0->ne[0] <= 16384 && src0->ne[1] <= 1024 &&
           ((uintptr_t) src0->data % 16) == 0 && ((uintptr_t) src1->data % 16) == 0;
}

void ggml_cuda_rp_f32_mmv_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    rp_f32_mmv_small<<<(unsigned) src0->ne[1], 256, 0, ctx.stream()>>>((const float *) src0->data,
        (const float *) src1->data, (float *) dst->data, (int) src0->ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

struct rp_f32_small_mats {
    const float * w[RP_Q4_MAX_MATS];
    float       * dst[RP_Q4_MAX_MATS];
    int           row_end[RP_Q4_MAX_MATS];
    int           n;
};

static __global__ void __launch_bounds__(256) rp_f32_mmv_small_multi_k(const rp_f32_small_mats mats,
        const float * __restrict__ x, const int ne00) {
    const int b = blockIdx.x;
    int m = 0;
#pragma unroll
    for (int k = 0; k < RP_Q4_MAX_MATS - 1; ++k) {
        m += (k < mats.n - 1 && b >= mats.row_end[k]) ? 1 : 0;
    }
    const int row = b - (m > 0 ? mats.row_end[m - 1] : 0);
    const float4 * w4 = reinterpret_cast<const float4 *>(mats.w[m] + (size_t) row * ne00);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const int k4 = ne00 / 4;
    float acc = 0.0f;
#pragma unroll 8
    for (int i = threadIdx.x; i < k4; i += 256) {
        const float4 a  = w4[i];
        const float4 b4 = x4[i];
        acc += a.x * b4.x + a.y * b4.y + a.z * b4.z + a.w * b4.w;
    }
    acc = rp_warp_reduce_sum<64>(acc);
    __shared__ float part[4];
    if (threadIdx.x % 64 == 0) {
        part[threadIdx.x / 64] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        mats.dst[m][row] = (part[0] + part[1]) + (part[2] + part[3]);
    }
}

void ggml_cuda_rp_f32_mmv_small_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, const int n) {
    GGML_ASSERT(n >= 1 && n <= RP_Q4_MAX_MATS);
    rp_f32_small_mats mats = {};
    int total_rows = 0;
    const int ne00 = (int) mms[0]->src[0]->ne[0];
    for (int k = 0; k < n; ++k) {
        mats.w[k]   = (const float *) mms[k]->src[0]->data;
        mats.dst[k] = (float *) mms[k]->data;
        total_rows += (int) mms[k]->src[0]->ne[1];
        mats.row_end[k] = total_rows;
    }
    mats.n = n;
    rp_f32_mmv_small_multi_k<<<(unsigned) total_rows, 256, 0, ctx.stream()>>>(
        mats, (const float *) mms[0]->src[1]->data, ne00);
    CUDA_CHECK(cudaGetLastError());
}

// Qwen4 HC mega-fusion: SILU(lo [256, NC]) -> MUL_MAT(w_up Q4_0 [256, hc*n_embd]) -> DSV4_HC_PRE<gated>(xn, gate, scale)
// + rp_xcache(mixed) in ONE launch. 1 workgroup = 256 threads = 32 consecutive i0 dims (LPR=8, 100% active lanes, 1 block/lane),
// eliminating SILU, quantize(lo), 32 KB gate HBM round-trip, DSV4_HC_PRE, and quantize(mixed) (5 kernels -> 1!).
template <int NC>
static __global__ void __launch_bounds__(256) rp_hc_up_pre_q_k(
        const uint8_t * __restrict__ w_up,
        const float   * __restrict__ lo_in,
        const float   * __restrict__ xn,
        float         * __restrict__ dst,
        int8_t        * __restrict__ out_xq,
        half2         * __restrict__ out_xds,
        const uint32_t               n_embd,
        const uint32_t               hc,
        const size_t                 lo_s1,
        const size_t                 sx1,
        const size_t                 sx2,
        const float                  scale) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr uint32_t K = 256;
    __shared__ union {
        int8_t b[NC][K];
        uint4  u4[NC][K / 16];
    } s_xq;
    __shared__ half2 s_xds[NC][K / 32];
    __shared__ float s_out[NC][32];

    const uint32_t tid      = threadIdx.y * 64 + threadIdx.x;   // 0..255
    const uint32_t i0_local = tid >> 3;                         // 0..31
    const uint32_t li       = tid & 7u;                         // 0..7 (chunk in K=256)
    const uint32_t i0_base  = blockIdx.x * 32u;
    const uint32_t i0       = i0_base + i0_local;

    // Step 1: cooperative SILU + Q8 activation quantize of lo_in[j][0..255] into LDS
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float raw = lo_in[(size_t) j * lo_s1 + tid];
        const float v   = raw / (1.0f + expf(-raw));
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        }
        const float d  = amax / 127.0f;
        const int   qv = amax == 0.0f ? 0 : (int) roundf(v / d);
        int sq = qv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor(sq, o, 32);
        }
        s_xq.b[j][tid] = (int8_t) qv;
        if ((tid & 31u) == 0u) {
            half2 o;
            *reinterpret_cast<__half *>(&o) = __float2half(d);
            *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
            s_xds[j][tid >> 5] = o;
        }
    }
    __syncthreads();

    // Step 2: LPR=8 Q4_0 mat-vec for rows ih*n_embd + i0, sigmoid gate, accumulate sum_ih xn * sigmoid(gate)
    const uint32_t ne01 = hc * n_embd;
    const typename rp_traits<GGML_TYPE_Q4_0>::geom g(K, ne01);
    const uint4    * qsp = reinterpret_cast<const uint4 *>(w_up);
    const uint16_t * dp  = reinterpret_cast<const uint16_t *>(w_up + g.dplane_off);
    const uint32_t   mk  = 0x0F0F0F0Fu;

    float sum[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        sum[j] = 0.0f;
    }

    if (hc == 4u) {
        // Prefetch all 4 HC streams in parallel so 4x HBM2 weight loads are in flight simultaneously per wave
        uint4    qq[4];
        uint16_t d16[4];
        float    xnv[NC][4];
#pragma unroll
        for (uint32_t ih = 0; ih < 4u; ++ih) {
            const uint32_t row = ih * n_embd + i0;
            qq[ih]  = qsp[(size_t) row * g.rs_u4 + li];
            d16[ih] = dp[(size_t) row * g.n_sub + li];
            if (li == 0u) {
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    xnv[j][ih] = xn[(size_t) j * sx2 + (size_t) ih * sx1 + i0];
                }
            }
        }
#pragma unroll
        for (uint32_t ih = 0; ih < 4u; ++ih) {
            const float dw  = __half2float(*reinterpret_cast<const __half *>(&d16[ih]));
            const uint4 lo4 = make_uint4(qq[ih].x & mk, qq[ih].y & mk, qq[ih].z & mk, qq[ih].w & mk);
            const uint4 hi4 = make_uint4((qq[ih].x >> 4) & mk, (qq[ih].y >> 4) & mk, (qq[ih].z >> 4) & mk, (qq[ih].w >> 4) & mk);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const uint4 x0  = s_xq.u4[j][2 * li];
                const uint4 x1  = s_xq.u4[j][2 * li + 1];
                const half2 dsh = s_xds[j][li];
                const float dx  = __low2float(dsh);
                const int   sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
                int s = 0;
                s = ggml_cuda_dp4a((int) lo4.x, (int) x0.x, s);
                s = ggml_cuda_dp4a((int) lo4.y, (int) x0.y, s);
                s = ggml_cuda_dp4a((int) lo4.z, (int) x0.z, s);
                s = ggml_cuda_dp4a((int) lo4.w, (int) x0.w, s);
                s = ggml_cuda_dp4a((int) hi4.x, (int) x1.x, s);
                s = ggml_cuda_dp4a((int) hi4.y, (int) x1.y, s);
                s = ggml_cuda_dp4a((int) hi4.z, (int) x1.z, s);
                s = ggml_cuda_dp4a((int) hi4.w, (int) x1.w, s);
                float dot = dw * dx * (float) (s - 8 * sq);
                dot = rp_warp_reduce_sum<8>(dot);
                if (li == 0u) {
                    const float gate_sig = 1.0f / (1.0f + expf(-dot));
                    sum[j] += xnv[j][ih] * gate_sig;
                }
            }
        }
    } else {
        for (uint32_t ih = 0; ih < hc; ++ih) {
            const uint32_t row = ih * n_embd + i0;
            const uint4    qq  = qsp[(size_t) row * g.rs_u4 + li];
            const uint16_t d16 = dp[(size_t) row * g.n_sub + li];
            const float    dw  = __half2float(*reinterpret_cast<const __half *>(&d16));
            const uint4    lo4 = make_uint4(qq.x & mk, qq.y & mk, qq.z & mk, qq.w & mk);
            const uint4    hi4 = make_uint4((qq.x >> 4) & mk, (qq.y >> 4) & mk, (qq.z >> 4) & mk, (qq.w >> 4) & mk);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const uint4 x0  = s_xq.u4[j][2 * li];
                const uint4 x1  = s_xq.u4[j][2 * li + 1];
                const half2 dsh = s_xds[j][li];
                const float dx  = __low2float(dsh);
                const int   sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
                int s = 0;
                s = ggml_cuda_dp4a((int) lo4.x, (int) x0.x, s);
                s = ggml_cuda_dp4a((int) lo4.y, (int) x0.y, s);
                s = ggml_cuda_dp4a((int) lo4.z, (int) x0.z, s);
                s = ggml_cuda_dp4a((int) lo4.w, (int) x0.w, s);
                s = ggml_cuda_dp4a((int) hi4.x, (int) x1.x, s);
                s = ggml_cuda_dp4a((int) hi4.y, (int) x1.y, s);
                s = ggml_cuda_dp4a((int) hi4.z, (int) x1.z, s);
                s = ggml_cuda_dp4a((int) hi4.w, (int) x1.w, s);
                float dot = dw * dx * (float) (s - 8 * sq);
                dot = rp_warp_reduce_sum<8>(dot);
                if (li == 0u) {
                    const float gate_sig = 1.0f / (1.0f + expf(-dot));
                    sum[j] += xn[(size_t) j * sx2 + (size_t) ih * sx1 + i0] * gate_sig;
                }
            }
        }
    }

    // Step 3: scale, write mixed[j][i0], and write rp_xcache planes for downstream mat-vecs
    if (li == 0u) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float m = scale * sum[j];
            dst[(size_t) j * n_embd + i0] = m;
            s_out[j][i0_local] = m;
        }
    }
    __syncthreads();

    if (out_xq != nullptr && tid < 32u) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float v = s_out[j][tid];
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            }
            const float d  = amax / 127.0f;
            const int   qv = amax == 0.0f ? 0 : (int) roundf(v / d);
            int sq = qv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor(sq, o, 32);
            }
            out_xq[(size_t) j * n_embd + i0_base + tid] = (int8_t) qv;
            if (tid == 0u) {
                half2 o;
                *reinterpret_cast<__half *>(&o) = __float2half(d);
                *(reinterpret_cast<int16_t *>(&o) + 1) = (int16_t) sq;
                out_xds[(size_t) j * (n_embd >> 5) + blockIdx.x] = o;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, lo_in, xn, dst, out_xq, out_xds, n_embd, hc, lo_s1, sx1, sx2, scale);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_rp_hc_up_pre_q_supported(const ggml_tensor * silu, const ggml_tensor * mm, const ggml_tensor * hc_pre) {
    static const bool on = rp_q4_env("GGML_CUDA_RP_HC_UP_PRE_Q", 1) != 0;
    if (!on || !ggml_cuda_rp_q4_0_mmv_enabled()) {
        return false;
    }
    const ggml_tensor * lo_in = silu->src[0];
    const ggml_tensor * w_up  = mm->src[0];
    const ggml_tensor * xn    = hc_pre->src[0];
    const bool gated = ggml_get_op_params_i32(hc_pre, 1) != 0;
    if (!gated || w_up->type != GGML_TYPE_Q4_0 || !ggml_cuda_repack_mul_mat_should_fire(w_up) ||
            ggml_cuda_repack_is_w3p2(w_up) || ggml_cuda_repack_is_rowscale(w_up) ||
            ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }
    const int64_t K      = w_up->ne[0];
    const int64_t n_embd = xn->ne[0];
    const int64_t hc     = xn->ne[1];
    const int64_t nt     = xn->ne[2];
    if (K != 256 || (n_embd % 32) != 0 || hc < 2 || hc > 8 || nt < 1 || nt > ggml_cuda_rp_mmv_max_cols() ||
            w_up->ne[1] != n_embd * hc || w_up->ne[2] != 1 || w_up->ne[3] != 1) {
        return false;
    }
    return lo_in->type == GGML_TYPE_F32 && xn->type == GGML_TYPE_F32 && hc_pre->type == GGML_TYPE_F32 &&
           lo_in->ne[0] == K && lo_in->ne[1] == nt && lo_in->ne[2] == 1 && lo_in->ne[3] == 1 &&
           lo_in->nb[0] == sizeof(float) && (lo_in->nb[1] % sizeof(float)) == 0 &&
           xn->nb[0] == sizeof(float) && (xn->nb[1] % sizeof(float)) == 0 && (xn->nb[2] % sizeof(float)) == 0 &&
           ggml_is_contiguous(hc_pre) && hc_pre->ne[0] == n_embd && hc_pre->ne[1] == nt &&
           hc_pre->ne[2] == 1 && hc_pre->ne[3] == 1;
}

void ggml_cuda_rp_hc_up_pre_q(ggml_backend_cuda_context & ctx, const ggml_tensor * silu, const ggml_tensor * mm,
        ggml_tensor * hc_pre) {
    const ggml_tensor * lo_in = silu->src[0];
    const ggml_tensor * w_up  = mm->src[0];
    const ggml_tensor * xn    = hc_pre->src[0];
    const int64_t n_embd = xn->ne[0];
    const int64_t hc     = xn->ne[1];
    const int64_t nt     = xn->ne[2];
    const float   scale  = ggml_get_op_params_f32(hc_pre, 0);

    char * xb = ggml_cuda_rp_xcache_claim(ctx, hc_pre, n_embd, nt);
    int8_t * oq  = xb ? (int8_t *) xb : nullptr;
    half2  * ods = xb ? (half2 *) (xb + nt * n_embd) : nullptr;

    const dim3 grid((unsigned) (n_embd / 32), 1, 1);
    const dim3 block(64, 4, 1);
    const uint8_t * wd  = (const uint8_t *) w_up->data;
    const float   * lod = (const float *) lo_in->data;
    const float   * xnd = (const float *) xn->data;
    float         * dd  = (float *) hc_pre->data;
    const size_t lo_s1 = lo_in->nb[1] / sizeof(float);
    const size_t sx1   = xn->nb[1] / sizeof(float);
    const size_t sx2   = xn->nb[2] / sizeof(float);
    cudaStream_t st    = ctx.stream();
#define RP_HC_L(N) rp_hc_up_pre_q_k<N><<<grid, block, 0, st>>>(wd, lod, xnd, dd, oq, ods, (uint32_t) n_embd, (uint32_t) hc, lo_s1, sx1, sx2, scale)
    switch (nt) {
        case 1: RP_HC_L(1); break; case 2: RP_HC_L(2); break; case 3: RP_HC_L(3); break; case 4: RP_HC_L(4); break;
        case 5: RP_HC_L(5); break; case 6: RP_HC_L(6); break; case 7: RP_HC_L(7); break; default: RP_HC_L(8); break;
    }
#undef RP_HC_L
    CUDA_CHECK(cudaGetLastError());
}

// Qwen4 / Qwen3Next shared-expert epilogue: dst[tok] = moe_out[tok] + sigmoid(dot(w, cur[tok])) * shexp[tok].
// Replaces 4 consecutive kernels (MUL_MAT [ne00,1], SIGMOID, MUL, ADD) with 1 single 256-thread launch per token.
static __global__ void __launch_bounds__(256) rp_shexp_gate_mul_add_k(
        const float * __restrict__ w,
        const float * __restrict__ cur,
        const float * __restrict__ shexp,
        const float * __restrict__ moe_out,
        float       * __restrict__ dst,
        const int                  ne00) {
    const size_t tok = (size_t) blockIdx.x;
    const int    k4  = ne00 / 4;
    const float4 * w4   = reinterpret_cast<const float4 *>(w);
    const float4 * c4   = reinterpret_cast<const float4 *>(cur + tok * (size_t) ne00);
    const float4 * s4   = reinterpret_cast<const float4 *>(shexp + tok * (size_t) ne00);
    const float4 * m4   = reinterpret_cast<const float4 *>(moe_out + tok * (size_t) ne00);
    float4       * d4   = reinterpret_cast<float4 *>(dst + tok * (size_t) ne00);

    float acc = 0.0f;
#pragma unroll 8
    for (int i = threadIdx.x; i < k4; i += 256) {
        const float4 a = w4[i];
        const float4 b = c4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = rp_warp_reduce_sum<64>(acc);
    __shared__ float part[4];
    __shared__ float s_gate;
    if ((threadIdx.x & 63) == 0) {
        part[threadIdx.x >> 6] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float dot = (part[0] + part[1]) + (part[2] + part[3]);
        s_gate = 1.0f / (1.0f + expf(-dot));
    }
    __syncthreads();
    const float g = s_gate;
#pragma unroll 4
    for (int i = threadIdx.x; i < k4; i += 256) {
        const float4 sv = s4[i];
        const float4 mv = m4[i];
        d4[i] = make_float4(mv.x + sv.x * g, mv.y + sv.y * g, mv.z + sv.z * g, mv.w + sv.w * g);
    }
}

void ggml_cuda_rp_shexp_gate_mul_add(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * cur,
        const ggml_tensor * shexp, const ggml_tensor * moe_out, ggml_tensor * dst) {
    const int64_t ne00 = w->ne[0];
    const int64_t nt   = cur->ne[1];
    rp_shexp_gate_mul_add_k<<<(unsigned) nt, 256, 0, ctx.stream()>>>(
        (const float *) w->data, (const float *) cur->data, (const float *) shexp->data,
        (const float *) moe_out->data, (float *) dst->data, (int) ne00);
    CUDA_CHECK(cudaGetLastError());
}

// Qwen4 / Qwen3Next 5-op shared-expert down + gate + sigmoid + mul + add fusion:
// dst[j, row] = moe_out[j, row] + sigmoid(dot(w_gate, cur[j])) * dot(w_down[row], x[j]).
// Replaces 5 consecutive ops (repacked Q4_0 down_shexp + F32 gate + SIGMOID + MUL + ADD) with 1 single launch,
// hitting rp_xcache for shexp_glu and eliminating the intermediate shexp[M] HBM write/read completely!
template <int NC, int LPR>
static __global__ void __launch_bounds__(256) rp_shexp_down_gate_add_k(
        const uint8_t * __restrict__ w_down,
        const int8_t  * __restrict__ xq,
        const half2   * __restrict__ xds,
        const float   * __restrict__ w_gate,
        const float   * __restrict__ cur,
        const float   * __restrict__ moe_out,
        float         * __restrict__ dst,
        const uint32_t               K,
        const uint32_t               M) {
#if defined(GGML_USE_HIP) && defined(__gfx906__)
    constexpr uint32_t G = 64u / (uint32_t) LPR;
    const uint32_t tid   = threadIdx.y * 64u + threadIdx.x;
    const uint32_t li    = threadIdx.x & ((uint32_t) LPR - 1u);
    const uint32_t grp   = threadIdx.x / (uint32_t) LPR;
    const uint32_t row   = (blockIdx.x * 4u + threadIdx.y) * G + grp;

    // Step 1: cooperatively compute sigmoid(dot(w_gate, cur[j])) across the 256-thread WG (from L2)
    __shared__ float s_part[NC][4];
    __shared__ float s_gate[NC];
    const uint32_t m4 = M >> 2;
    const float4 * wg4 = reinterpret_cast<const float4 *>(w_gate);
    const float4 * c4  = reinterpret_cast<const float4 *>(cur);
    float gacc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        gacc[j] = 0.0f;
    }
    for (uint32_t i = tid; i < m4; i += 256u) {
        const float4 a = wg4[i];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float4 b = c4[(size_t) j * m4 + i];
            gacc[j] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float s = rp_warp_reduce_sum<64>(gacc[j]);
        if (threadIdx.x == 0u) {
            s_part[j][threadIdx.y] = s;
        }
    }
    __syncthreads();
    if (tid < (uint32_t) NC) {
        const float dot = (s_part[tid][0] + s_part[tid][1]) + (s_part[tid][2] + s_part[tid][3]);
        s_gate[tid] = 1.0f / (1.0f + expf(-dot));
    }
    __syncthreads();

    // Step 2: repacked Q4_0 mat-vec of w_down[row] * x[j], fused with * s_gate[j] + moe_out[j, row]
    if (row >= M) {
        return;
    }
    const typename rp_traits<GGML_TYPE_Q4_0>::geom g(K, M);
    const uint4    * qsp = reinterpret_cast<const uint4 *>(w_down);
    const uint16_t * dp  = reinterpret_cast<const uint16_t *>(w_down + g.dplane_off);
    const uint4    * x4  = reinterpret_cast<const uint4 *>(xq);
    const uint32_t   x4_s = K >> 4;
    const uint32_t   ds_s = K >> 5;
    const size_t     rq   = (size_t) row * g.rs_u4;
    const size_t     rd   = (size_t) row * g.n_sub;
    const uint32_t   mk   = 0x0F0F0F0Fu;

    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = 0.0f;
    }
    for (uint32_t c = li; c < g.n_sub; c += (uint32_t) LPR) {
        const uint4    qq  = qsp[rq + c];
        const uint16_t d16 = dp[rd + c];
        const float    dw  = __half2float(*reinterpret_cast<const __half *>(&d16));
        const uint4    lo4 = make_uint4(qq.x & mk, qq.y & mk, qq.z & mk, qq.w & mk);
        const uint4    hi4 = make_uint4((qq.x >> 4) & mk, (qq.y >> 4) & mk, (qq.z >> 4) & mk, (qq.w >> 4) & mk);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const uint4 x0  = x4[(size_t) j * x4_s + 2u * c];
            const uint4 x1  = x4[(size_t) j * x4_s + 2u * c + 1u];
            const half2 dsh = xds[(size_t) j * ds_s + c];
            const float dx  = __low2float(dsh);
            const int   sq  = (int) *(reinterpret_cast<const int16_t *>(&dsh) + 1);
            int s = 0;
            s = ggml_cuda_dp4a((int) lo4.x, (int) x0.x, s);
            s = ggml_cuda_dp4a((int) lo4.y, (int) x0.y, s);
            s = ggml_cuda_dp4a((int) lo4.z, (int) x0.z, s);
            s = ggml_cuda_dp4a((int) lo4.w, (int) x0.w, s);
            s = ggml_cuda_dp4a((int) hi4.x, (int) x1.x, s);
            s = ggml_cuda_dp4a((int) hi4.y, (int) x1.y, s);
            s = ggml_cuda_dp4a((int) hi4.z, (int) x1.z, s);
            s = ggml_cuda_dp4a((int) hi4.w, (int) x1.w, s);
            acc[j] += dw * dx * (float) (s - 8 * sq);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float v = rp_warp_reduce_sum<LPR>(acc[j]);
        if (li == 0u) {
            const size_t idx = (size_t) j * M + row;
            dst[idx] = moe_out[idx] + v * s_gate[j];
        }
    }
#else
    GGML_UNUSED_VARS(w_down, xq, xds, w_gate, cur, moe_out, dst, K, M);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_rp_shexp_down_gate_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_down,
        const ggml_tensor * w_gate, const ggml_tensor * cur, const ggml_tensor * moe_out, ggml_tensor * dst) {
    const ggml_tensor * w_down = mm_down->src[0];
    const ggml_tensor * x_glu  = mm_down->src[1];
    const int64_t K  = w_down->ne[0];
    const int64_t M  = w_down->ne[1];
    const int64_t nc = cur->ne[1];
    GGML_ASSERT(w_down->type == GGML_TYPE_Q4_0 && nc >= 1 && nc <= 8 && (K % 32) == 0 && (M % 4) == 0);

    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb = rp_quantize_src1(ctx, x_glu, K, nc, xown);
    const int8_t * xq  = (const int8_t *) xb;
    const half2  * xds = (const half2 *) (xb + nc * K);
    const uint8_t * wd = (const uint8_t *) w_down->data;
    const float   * wg = (const float *) w_gate->data;
    const float   * cd = (const float *) cur->data;
    const float   * md = (const float *) moe_out->data;
    float         * dd = (float *) dst->data;
    cudaStream_t    st = ctx.stream();

    const int lpr = (K / 32) <= 16 ? 16 : 32;
    const uint32_t rows_per_wg = 4u * (64u / (uint32_t) lpr);
    const dim3 grid((unsigned) ((M + rows_per_wg - 1u) / rows_per_wg), 1, 1);
    const dim3 block(64, 4, 1);
#define RP_SDGA_L(N, L) rp_shexp_down_gate_add_k<N, L><<<grid, block, 0, st>>>(wd, xq, xds, wg, cd, md, dd, (uint32_t) K, (uint32_t) M)
#define RP_SDGA(N) if (lpr == 16) RP_SDGA_L(N, 16); else RP_SDGA_L(N, 32);
    switch (nc) {
        case 1: RP_SDGA(1); break; case 2: RP_SDGA(2); break; case 3: RP_SDGA(3); break; case 4: RP_SDGA(4); break;
        case 5: RP_SDGA(5); break; case 6: RP_SDGA(6); break; case 7: RP_SDGA(7); break; default: RP_SDGA(8); break;
    }
#undef RP_SDGA
#undef RP_SDGA_L
    CUDA_CHECK(cudaGetLastError());
}

// Fast small F16 weight times 1..8 F32 columns (e.g. Qwen4 indexer q/k proj: [2048, 128] & [2048, 512]).
// One wave (64 lanes) per row, 4 waves (4 rows) per workgroup, 16-byte loads (8 halfs/load), ZERO __syncthreads()!
template <int NC>
static __global__ void __launch_bounds__(256) rp_f16_mmv_small_k(
        const half  * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        const int                  ne00,
        const int                  ne01) {
    const int row  = blockIdx.x * 4 + (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    if (row >= ne01) {
        return;
    }
    const uint4  * w8 = reinterpret_cast<const uint4 *>(w + (size_t) row * ne00);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const int k8 = ne00 / 8;
    const int k4 = ne00 / 4;

    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = 0.0f;
    }
#pragma unroll 4
    for (int i = lane; i < k8; i += 64) {
        const uint4 wv = w8[i];
        const half2 * h2 = reinterpret_cast<const half2 *>(&wv);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        const float2 f2 = __half22float2(h2[2]);
        const float2 f3 = __half22float2(h2[3]);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float4 b0 = x4[(size_t) j * k4 + 2 * i];
            const float4 b1 = x4[(size_t) j * k4 + 2 * i + 1];
            acc[j] += f0.x * b0.x + f0.y * b0.y + f1.x * b0.z + f1.y * b0.w
                    + f2.x * b1.x + f2.y * b1.y + f3.x * b1.z + f3.y * b1.w;
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float s = rp_warp_reduce_sum<64>(acc[j]);
        if (lane == 0) {
            dst[(size_t) j * ne01 + row] = s;
        }
    }
}

bool ggml_cuda_rp_f16_mmv_small_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const bool on = rp_q4_env("GGML_CUDA_RP_F16_MMV", 1) != 0;
    return on && src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           src1->ne[1] >= 1 && src1->ne[1] <= 8 &&
           src0->ne[0] % 8 == 0 && src0->ne[0] >= 512 && src0->ne[0] <= 16384 && src0->ne[1] <= 1024 &&
           ((uintptr_t) src0->data % 16) == 0 && ((uintptr_t) src1->data % 16) == 0;
}

void ggml_cuda_rp_f16_mmv_small(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    const half  * wd   = (const half *) src0->data;
    const float * xd   = (const float *) src1->data;
    float       * dd   = (float *) dst->data;
    const int     ne00 = (int) src0->ne[0];
    const int     ne01 = (int) src0->ne[1];
    const int     nc   = (int) src1->ne[1];
    const dim3    grid((unsigned) ((ne01 + 3) / 4), 1, 1);
    const dim3    block(64, 4, 1);
    cudaStream_t  st   = ctx.stream();
#define RP_F16_L(N) rp_f16_mmv_small_k<N><<<grid, block, 0, st>>>(wd, xd, dd, ne00, ne01)
    switch (nc) {
        case 1: RP_F16_L(1); break; case 2: RP_F16_L(2); break; case 3: RP_F16_L(3); break; case 4: RP_F16_L(4); break;
        case 5: RP_F16_L(5); break; case 6: RP_F16_L(6); break; case 7: RP_F16_L(7); break; default: RP_F16_L(8); break;
    }
#undef RP_F16_L
    CUDA_CHECK(cudaGetLastError());
}
