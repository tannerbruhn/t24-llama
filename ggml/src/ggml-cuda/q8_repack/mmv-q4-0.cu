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
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < ne01) {
                        dst[(size_t) j * ne01 + row0 + r] = acc[j][0][r];
                    }
                }
            }
        }
        return;
    }
    if (li == 0) {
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
                    dst[row0 + r] = res != nullptr ? acc[0][0][r] + res[row0 + r] : acc[0][0][r];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(mats, idp, xq, xds, ne00);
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
    static const int n = rp_q4_env("GGML_CUDA_RP_MMV_COLS", 4);
    return n < 1 ? 1 : n > 4 ? 4 : n;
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

// a repacked Q4_0/Q8_0 (or canonical Q4_K) weight times a single F32 token: what rp_mmv computes
bool ggml_cuda_rp_q4_0_mmv_supported(const ggml_tensor * mm) {
    if (mm->op != GGML_OP_MUL_MAT || !ggml_cuda_rp_q4_0_mmv_enabled()) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    return rp_mmv_type_ok(src0->type) &&
           src0->view_src == nullptr && src0->ne[2] == 1 && src0->ne[3] == 1 &&
           rp_weight_ok(src0) &&
           src1->type == GGML_TYPE_F32 && src1->ne[1] >= 1 && src1->ne[1] <= ggml_cuda_rp_mmv_max_cols() &&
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

// Single-entry cache of the quantized activation, valid within one graph pass: k/v and gate/up read the same
// src1, so it is quantized once. The buffer is allocated once outside stream capture and never moved, so a
// captured HIP graph keeps pointing at valid memory. Keyed like the mmvq q8_1 cache (same pass counter).
uint64_t ggml_cuda_mmvq_q8_cache_gen(int device);
struct rp_q4_xcache {
    const ggml_tensor * t = nullptr; const void * data = nullptr; int64_t ne0 = 0; int64_t ne1 = 0; uint64_t gen = 0;
    char * buf = nullptr; size_t cap = 0;
};
static rp_q4_xcache g_rp_q4_xcache[GGML_CUDA_MAX_DEVICES];

static bool rp_q4_capturing(cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(stream, &st) == hipSuccess && st != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
#endif
}

// quantize ncols contiguous columns of src1 (or reuse them from earlier in this pass); returns the plane base:
// the int8 plane of all columns first (column k at + k*ne00), then the half2 plane (column k at + k*ne00/32)
static char * rp_quantize_src1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int64_t ne00,
        const int64_t ncols, ggml_cuda_pool_alloc<char> & own) {
    cudaStream_t stream = ctx.stream();
    static const bool use_cache = rp_q4_env("GGML_CUDA_RP_Q4_XCACHE", 1) != 0;
    const size_t xbytes = ncols * (ne00 + (ne00 / 32) * sizeof(half2));
    rp_q4_xcache & c = g_rp_q4_xcache[ctx.device];
    if (use_cache && c.buf == nullptr && !rp_q4_capturing(stream)) {
        c.cap = (size_t) 4 << 20;
        if (cudaMalloc((void **) &c.buf, c.cap) != cudaSuccess) {
            (void) cudaGetLastError();
            c.buf = nullptr;
            c.cap = 0;
        }
    }
    char * xb;
    bool   hit = false;
    if (use_cache && c.buf != nullptr && xbytes <= c.cap) {
        const uint64_t gen = ggml_cuda_mmvq_q8_cache_gen(ctx.device);
        // a reshape of the cached tensor (MoE experts read the norm output through ggml_reshape_3d) is the same bytes
        static const bool view_ok = rp_q4_env("GGML_CUDA_RP_XCACHE_VIEW", 1) != 0;
        const bool same = c.t == src1 || (view_ok && src1->view_src == c.t && ggml_is_contiguous(src1));
        hit = same && c.data == src1->data && c.ne0 == ne00 && c.ne1 == ncols && c.gen == gen;
        c.t = src1; c.data = src1->data; c.ne0 = ne00; c.ne1 = ncols; c.gen = gen;
        xb = c.buf;
    } else {
        xb = own.alloc(xbytes);
    }
    if (!hit) {
        rp_q4_0_quantize_x<<<(ne00 * ncols + 255) / 256, 256, 0, stream>>>(
            (const float *) src1->data, (int8_t *) xb, (half2 *) (xb + ncols * ne00), (int) (ne00 * ncols));
    }
    return xb;
}

// Claim the activation cache for t (one column of ne00) without quantizing: the caller writes the planes itself
// (norm-q.cu). nullptr when the cache is off, not allocated yet, or too small.
char * ggml_cuda_rp_xcache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * t, const int64_t ne00) {
    static const bool use_cache = rp_q4_env("GGML_CUDA_RP_Q4_XCACHE", 1) != 0;
    rp_q4_xcache & c = g_rp_q4_xcache[ctx.device];
    const size_t xbytes = ne00 + (ne00 / 32) * sizeof(half2);
    if (!use_cache || c.buf == nullptr || xbytes > c.cap) {
        return nullptr;
    }
    c.t = t; c.data = t->data; c.ne0 = ne00; c.ne1 = 1; c.gen = ggml_cuda_mmvq_q8_cache_gen(ctx.device);
    return c.buf;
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
    const int auto_lpr = KQ && !moe ? 32 : n_ch >= 128 ? 64 : 32;
    const int eff_forced = (WT == GGML_TYPE_IQ4_NL && lpr_iq4 != 0) ? lpr_iq4 : forced;
    lpr = eff_forced == 64 || eff_forced == 32 || eff_forced == 16 || eff_forced == 8 ? eff_forced : auto_lpr;
    u   = WT == GGML_TYPE_Q8_0 ? u_q8 : KQ ? u_q4k : WT == GGML_TYPE_IQ4_NL ? u_iq4 : u_q4;
    // a second (or fourth) chunk-column that no lane of the group ever reaches only costs registers
    while (u > 1 && (int64_t) lpr * (u / 2) >= n_ch) {
        u /= 2;
    }
}

template <ggml_type WT, bool ID, int GLU = 0, int NC = 1>
static void rp_mmv_launch(const rp_q4_mats & mats, const rp_q4_ids & idp, const int8_t * xq, const half2 * xds,
        const int64_t ne00, const uint32_t waves, const uint32_t slots, const int lpr, const int u, cudaStream_t stream) {
    // GLU mode loads gate and up together: one row per wave keeps its registers at the plain kernel's 2 rows
    constexpr int R = GLU ? 1 : 2;
    constexpr int W = 4;   // waves per workgroup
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
        ggml_tensor * out0, const ggml_tensor * res0);

void ggml_cuda_rp_q4_0_mmv_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, const int n) {
    rp_mmv_multi_impl(ctx, mms, n, nullptr, nullptr);
}

// one single-token mat-vec whose result feeds a residual ADD: writes mm + residual to out (the ADD node)
void ggml_cuda_rp_q4_0_mmv_add(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * residual,
        ggml_tensor * out) {
    GGML_ASSERT(mm->src[1]->ne[1] == 1 && residual->type == GGML_TYPE_F32 && ggml_nelements(residual) == mm->ne[0]);
    rp_mmv_multi_impl(ctx, &mm, 1, out, residual);
}

static void rp_mmv_multi_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mms, const int n,
        ggml_tensor * out0, const ggml_tensor * res0) {
    GGML_ASSERT(n >= 1 && n <= RP_Q4_MAX_MATS);
    const ggml_tensor * src1 = mms[0]->src[1];
    const int64_t       ne00 = mms[0]->src[0]->ne[0];
    const ggml_type     wt   = mms[0]->src[0]->type;

    const int64_t ncols = src1->ne[1];
    GGML_ASSERT(ncols >= 1 && ncols <= 4);
    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb = rp_quantize_src1(ctx, src1, ne00, ncols, xown);

    int lpr, u;
    if (wt == GGML_TYPE_Q8_0) {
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
    const uint32_t rows_per_wave = (64 / lpr) * 2;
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
    if (out0 != nullptr) {
        GGML_ASSERT(n == 1 && ncols == 1);
        mats.dst[0] = (float *) out0->data;
        mats.res[0] = (const float *) res0->data;
    }
    const rp_q4_ids idp = {};
    const int8_t * xq  = (const int8_t *) xb;
    const half2  * xds = (const half2 *) (xb + ncols * ne00);
    cudaStream_t stream = ctx.stream();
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

// glu = act(gate) * up for one token, gate/up repacked Q4_0/Q8_0 of the same shape sharing src1; act: 1 SwiGLU, 2 GeGLU
void ggml_cuda_rp_mmv_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * glu, const int act) {
    const ggml_tensor * src1 = gate->src[1];
    const int64_t       ne00 = gate->src[0]->ne[0];
    const int64_t       ne01 = gate->src[0]->ne[1];
    const ggml_type     wt   = gate->src[0]->type;
    GGML_ASSERT(up->src[1] == src1 && up->src[0]->type == wt && up->src[0]->ne[0] == ne00 && up->src[0]->ne[1] == ne01);
    GGML_ASSERT(act == 1 || act == 2);
    GGML_ASSERT(src1->ne[1] == 1);
    GGML_ASSERT(wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_Q8_0 || wt == GGML_TYPE_IQ4_NL);   // the fusion matcher keeps other types out

    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb = rp_quantize_src1(ctx, src1, ne00, 1, xown);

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
    rp_q4_mats mats = {};
    mats.w[0]   = (const uint8_t *) gate->src[0]->data;
    mats.w[1]   = (const uint8_t *) up->src[0]->data;
    mats.dst[0] = (float *) glu->data;
    mats.ne01[0] = mats.ne01[1] = (uint32_t) ne01;
    const uint32_t waves = (ne01 + rows_per_wave - 1) / rows_per_wave;
    mats.wave_end[0] = waves;
    mats.n = 2;
    mats.rs_mask = (ggml_cuda_repack_is_rowscale(gate->src[0]) ? 1u : 0u) | (ggml_cuda_repack_is_rowscale(up->src[0]) ? 2u : 0u);
    mats.rs_late = rp_rowscale_late();
    const rp_q4_ids idp = {};
    const int8_t * xq  = (const int8_t *) xb;
    const half2  * xds = (const half2 *) (xb + ne00);
    cudaStream_t stream = ctx.stream();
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

// MoE, one token: act(gate_exps[e] x) * (up_exps[e] x) for every used expert in one launch, written to glu [ne01, n_used]
void ggml_cuda_rp_mmv_glu_id(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * glu, const int act) {
    const ggml_tensor * src0 = gate->src[0];
    const ggml_tensor * src1 = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];
    const int64_t ne00   = src0->ne[0];
    const int64_t ne01   = src0->ne[1];
    const int64_t n_used = ids->ne[0];
    const ggml_type wt   = src0->type;
    GGML_ASSERT(up->src[1] == src1 && up->src[2] == ids && up->src[0]->type == wt && ggml_are_same_shape(up->src[0], src0));
    GGML_ASSERT(wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_Q8_0 || wt == GGML_TYPE_IQ4_NL);
    GGML_ASSERT(act == 1 || act == 2);

    ggml_cuda_pool_alloc<char> xown(ctx.pool());
    char * xb = rp_quantize_src1(ctx, src1, ne00, src1->ne[1], xown);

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
    const half2  * xds = (const half2 *) (xb + src1->ne[1] * ne00);
    cudaStream_t stream = ctx.stream();
    if (wt == GGML_TYPE_Q8_0) {
        if (act == 1) rp_mmv_launch<GGML_TYPE_Q8_0, true, 1>(mats, idp, xq, xds, ne00, waves, (uint32_t) n_used, lpr, u, stream);
        else          rp_mmv_launch<GGML_TYPE_Q8_0, true, 2>(mats, idp, xq, xds, ne00, waves, (uint32_t) n_used, lpr, u, stream);
    } else if (wt == GGML_TYPE_IQ4_NL) {
        if (act == 1) rp_mmv_launch<GGML_TYPE_IQ4_NL, true, 1>(mats, idp, xq, xds, ne00, waves, (uint32_t) n_used, lpr, u, stream);
        else          rp_mmv_launch<GGML_TYPE_IQ4_NL, true, 2>(mats, idp, xq, xds, ne00, waves, (uint32_t) n_used, lpr, u, stream);
    } else {
        if (act == 1) rp_mmv_launch<GGML_TYPE_Q4_0, true, 1>(mats, idp, xq, xds, ne00, waves, (uint32_t) n_used, lpr, u, stream);
        else          rp_mmv_launch<GGML_TYPE_Q4_0, true, 2>(mats, idp, xq, xds, ne00, waves, (uint32_t) n_used, lpr, u, stream);
    }
    CUDA_CHECK(cudaGetLastError());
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
    int lpr, u;
    rp_pick_shape<GGML_TYPE_Q4_0>(ne00, true, lpr, u);
    static const int ver = rp_q4_env("GGML_CUDA_RP_DOWN_RED_V", 2);
    static const int lpr_env = rp_q4_env("GGML_CUDA_RP_DOWN_RED_LPR", ver == 2 ? 32 : 16);
    static const int r_env   = rp_q4_env("GGML_CUDA_RP_DOWN_RED_R", 2);
    if (lpr_env == 8 || lpr_env == 16 || lpr_env == 32 || lpr_env == 64) {
        lpr = lpr_env;
    }
    const int R = r_env == 4 ? 4 : r_env == 1 ? 1 : 2;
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
    if (ver == 2) {
        const dim3 grid2((unsigned) ((ne01 + 4 * rows_per_wg - 1) / (4 * rows_per_wg)), 1, 1);
        const dim3 block2(64, 4, 1);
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
