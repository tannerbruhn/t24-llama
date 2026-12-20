// Repack buffer type: on upload, supported weights (Q8_0, MXFP4) are converted to the
// gfx906 two-plane layout; everything else is copied through unchanged. Enabled
// only on gfx906 (the arch the kernels compile for); which tensors qualify is
// decided by ggml_cuda_repack_tensor_supported().
#include "repack.cuh"
#include "repack-common.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

struct ggml_backend_cuda_repack_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_repack_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_repack_buffer_type_context * ctx =
        (ggml_backend_cuda_repack_buffer_type_context *) buft->context;
    return ctx->name.c_str();
}

bool ggml_backend_buft_is_cuda_repack(ggml_backend_buffer_type_t buft) {
    bool is_repack = buft->iface.get_name == ggml_backend_cuda_repack_buffer_type_get_name;
    return is_repack;
}

// Pinned upload slots: two per device, alternating, event-guarded.
struct upl_slot {
    uint8_t *   p       = nullptr;
    size_t      cap     = 0;
    cudaEvent_t ev      = nullptr;
    bool        ev_live = false;
};
static upl_slot     s_upl[GGML_CUDA_MAX_DEVICES][2];
static int          s_upl_turn[GGML_CUDA_MAX_DEVICES] = {};
static cudaStream_t s_upl_stream[GGML_CUDA_MAX_DEVICES] = {};
static std::mutex   s_upl_mutex;

struct dev_staging {
    uint8_t *    buf     = nullptr;
    size_t       cap     = 0;
    const void * key     = nullptr;
    size_t       filled  = 0;
    cudaEvent_t  ev      = nullptr;
    bool         ev_live = false;
};
static dev_staging  s_stage[GGML_CUDA_MAX_DEVICES][2];
static int          s_stage_turn[GGML_CUDA_MAX_DEVICES] = {};

// Repack one tensor into the GCN layout (per-expert stride repack_gcn_nbytes) and
// upload it; the source may be the host upload buffer or an accumulated staging copy.
// Activation witness, once per type and device: the server suppresses INFO, so an A/B log must carry a WARN line naming the repacked type, the card and its first tensor, and under a tensor split every lane that repacks must show up.
// Called from every repack entry (host upload, buffer set_tensor, backend async set_tensor).
static void repack_witness(const ggml_tensor * tensor, int device) {
    static std::mutex s_wit_mutex;
    static bool s_witnessed[GGML_TYPE_COUNT][GGML_CUDA_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lock(s_wit_mutex);
    const int d = device >= 0 && device < GGML_CUDA_MAX_DEVICES ? device : 0;
    if (!s_witnessed[tensor->type][d]) {
        s_witnessed[tensor->type][d] = true;
        GGML_LOG_WARN("q8_repack: repacking %s tensors on device %d (first: %s, %zu bytes)\n",
            ggml_type_name(tensor->type), device, tensor->name, ggml_nbytes(tensor));
    }
}

// ---- W4-row detection --------------------------------------------------------
// A W4-row file stores per-row-scale weights in the Q4_0 container: every block of a row carries the same d.
// The canonical bytes are scanned as they arrive (file order, any chunking): block b's d is bytes 18b, 18b+1.
// Tensors that pass are recorded by device address; the mat-vec then reads one scale slot per row. The values
// are identical either way, so a wrong "no" only costs speed. Out-of-order chunks give up (per-block reads).
struct rowscale_scan {
    size_t   pos  = 0;
    uint16_t dcur = 0;
    uint8_t  lo   = 0;
    bool     ok   = true;
};
static std::mutex                               s_rs_mutex;
static std::map<const ggml_tensor *, rowscale_scan> s_rs_scan;   // in progress
static std::map<std::pair<int, const void *>, int64_t> s_rowscale; // (device, device address) -> ne1 (rows)

static bool rowscale_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_RP_ROWSCALE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static void rowscale_feed(int device, const ggml_tensor * t, const uint8_t * data, size_t offset, size_t size) {
    if (t->type != GGML_TYPE_Q4_0 || !rowscale_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(s_rs_mutex);
    if (offset == 0) {
        s_rs_scan[t] = rowscale_scan();
        s_rowscale.erase({device, t->data});
    }
    auto it = s_rs_scan.find(t);
    if (it == s_rs_scan.end()) {
        return;
    }
    rowscale_scan & s = it->second;
    if (offset != s.pos) {
        s.ok = false;
    }
    const size_t n_sub = (size_t) t->ne[0] / 32;
    const size_t end   = offset + size;
    for (size_t p = offset; s.ok && p < end;) {
        const size_t b = p / 18;
        const size_t o = p % 18;
        if (o == 0) {
            s.lo = data[p - offset];
            p += 1;
        } else if (o == 1) {
            const uint16_t d = (uint16_t) (s.lo | (data[p - offset] << 8));
            if (b % n_sub == 0) {
                s.dcur = d;
            } else if (d != s.dcur) {
                s.ok = false;
            }
            p = (b + 1) * 18;
        } else {
            p = (b + 1) * 18;
        }
    }
    s.pos = end;
    if (s.pos == ggml_nbytes(t)) {
        if (s.ok) {
            s_rowscale[{device, t->data}] = t->ne[1] * t->ne[2];
            static bool s_said = false;
            if (!s_said) {
                s_said = true;
                GGML_LOG_WARN("q8_repack: one scale per row (W4-row) in Q4_0 tensors (first: %s)\n", t->name);
            }
        }
        s_rs_scan.erase(it);
    }
}

static void rowscale_purge(int device, const void * base, size_t size) {
    std::lock_guard<std::mutex> lock(s_rs_mutex);
    const char * lo = (const char *) base;
    for (auto it = s_rowscale.begin(); it != s_rowscale.end();) {
        const char * a = (const char *) it->first.second;
        it = (it->first.first == device && a >= lo && a < lo + size) ? s_rowscale.erase(it) : std::next(it);
    }
}

bool ggml_cuda_repack_is_rowscale(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_Q4_0 || t->view_src != nullptr || !rowscale_enabled() ||
            t->buffer == nullptr || !ggml_backend_buft_is_cuda_repack(t->buffer->buft)) {
        return false;
    }
    const int device = ((ggml_backend_cuda_repack_buffer_type_context *) t->buffer->buft->context)->device;
    std::lock_guard<std::mutex> lock(s_rs_mutex);
    auto it = s_rowscale.find({device, t->data});
    return it != s_rowscale.end() && it->second == t->ne[1] * t->ne[2];
}

static void repack_and_upload(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
        const uint8_t * src) {
    ggml_backend_cuda_repack_buffer_type_context * ctx =
        (ggml_backend_cuda_repack_buffer_type_context *) buffer->buft->context;
    ggml_cuda_set_device(ctx->device);

    const int64_t ne0 = tensor->ne[0];
    const int64_t ne1 = tensor->ne[1];
    const int64_t ne2 = tensor->ne[2];

    const size_t src_stride = ggml_nbytes(tensor) / ne2;
    const size_t dst_stride = repack_gcn_nbytes(tensor->type, ne0, ne1);
    const size_t need       = dst_stride * ne2;

    repack_witness(tensor, ctx->device);
    rowscale_feed(ctx->device, tensor, src, 0, ggml_nbytes(tensor));
    // Pinned double-buffered upload scratch per device: repack into one slot,
    // launch the H2D asynchronously on a dedicated stream, and only wait when
    // the slot comes around again. Hides the upload behind the next tensor's
    // read and splice; a pageable synchronous H2D here measured ~22 s of the
    // -sm tensor MoE load. Completion before compute is enforced by
    // ggml_cuda_repack_async_release() at the first graph compute.
    std::lock_guard<std::mutex> upl_lock(s_upl_mutex);
    const int dev = ctx->device;
    if (s_upl_stream[dev] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&s_upl_stream[dev], cudaStreamNonBlocking));
    }
    // LOW-RAM PATCH (headless box, 16 GB host): the original staged the WHOLE tensor
    // in pinned RAM, double-buffered, which fails for large MoE expert tensors.
    // Upload in chunks of whole experts through a bounded pinned slot instead
    // (GGML_CUDA_REPACK_UPLOAD_MB per slot, default 256), keeping the async
    // double-buffered overlap. A single expert/matrix larger than a slot, or a
    // failed pinned allocation, falls back to a pageable synchronous copy.
    static const size_t slot_cap = [] {
        const char * env = getenv("GGML_CUDA_REPACK_UPLOAD_MB");
        const long mb = env ? atol(env) : 256;
        return (size_t) (mb > 0 ? mb : 256) << 20;
    }();
    uint8_t * dst_base = (uint8_t *) tensor->data;

    auto pageable_upload = [&](int64_t e_begin, int64_t e_end) {
        std::vector<uint8_t> tmp(dst_stride);
        for (int64_t e = e_begin; e < e_end; e++) {
            repack_host(tensor->type, src + e * src_stride, tmp.data(), ne0, ne1);
            CUDA_CHECK(cudaMemcpy(dst_base + e * dst_stride, tmp.data(), dst_stride,
                cudaMemcpyHostToDevice));
        }
    };

    if (dst_stride > slot_cap) {
        pageable_upload(0, ne2);
        return;
    }
    const int64_t per = std::max<int64_t>(1, (int64_t) (slot_cap / dst_stride));
    for (int64_t e0 = 0; e0 < ne2; e0 += per) {
        const int64_t n     = std::min<int64_t>(per, ne2 - e0);
        const size_t  bytes = (size_t) n * dst_stride;
        upl_slot & u = s_upl[dev][s_upl_turn[dev]];
        s_upl_turn[dev] ^= 1;
        if (u.ev_live) {
            CUDA_CHECK(cudaEventSynchronize(u.ev));
            u.ev_live = false;
        }
        if (u.cap < bytes) {
            if (u.p != nullptr) {
                CUDA_CHECK(cudaFreeHost(u.p));
                u.p = nullptr;
                u.cap = 0;
            }
            if (cudaMallocHost((void **) &u.p, bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                u.p = nullptr;
                u.cap = 0;
                GGML_LOG_WARN("q8_repack: pinned staging of %zu bytes failed for %s, using pageable upload\n",
                    bytes, tensor->name);
                pageable_upload(e0, ne2);
                return;
            }
            u.cap = bytes;
        }
        if (u.ev == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&u.ev, cudaEventDisableTiming));
        }
        for (int64_t e = 0; e < n; e++) {
            repack_host(tensor->type, src + (e0 + e) * src_stride,
                u.p + e * dst_stride, ne0, ne1);
        }
        CUDA_CHECK(cudaMemcpyAsync(dst_base + e0 * dst_stride, u.p, bytes,
            cudaMemcpyHostToDevice, s_upl_stream[dev]));
        CUDA_CHECK(cudaEventRecord(u.ev, s_upl_stream[dev]));
        u.ev_live = true;
    }
}

// ---- async upload path ------------------------------------------------------
// The loader's async path delivers CANONICAL bytes in file-order chunks whose
// boundaries ignore the 34-byte block structure, so chunks stage into a
// per-device scratch at their canonical offsets and the repack kernel runs on
// the SAME stream once the tensor is complete. Stream ordering makes one
// scratch per device safe: the next tensor's H2D writes are queued after this
// tensor's repack kernel has read the bytes.

// Device-side repack: one thread per destination sub-block. Reads canonical
// block_q8_0 (34 B: half d, then 32 int8) and writes the two planes. Padding
// sub-blocks (blk >= n_blocks) are zeroed, matching repack_q8_0_host().
static __global__ void repack_q8_0_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_blocks, const int64_t qs_str,
        const int64_t qs_len, const int64_t src_stride, const int64_t dst_stride,
        const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t blk = i % n_blocks;
        const int64_t row = (i / n_blocks) % ne1;
        const int64_t e   = i / (n_blocks * ne1);

        uint8_t * d_qs = dst + e * dst_stride + row * qs_str + blk * 32;
        uint8_t * d_d  = dst + e * dst_stride + qs_len + (row * n_blocks + blk) * 2;

        const uint8_t * sb = src + e * src_stride + (row * n_blocks + blk) * 34;
#pragma unroll
        for (int k = 0; k < 32; k++) {
            d_qs[k] = sb[2 + k];
        }
        d_d[0] = sb[0];
        d_d[1] = sb[1];
    }
}

// Device-side MXFP4 repack: canonical block_mxfp4 (17 B: e8m0 byte, 16 nibble
// bytes) to de-aliased nibble rows + a 1-byte e plane. The de-alias gap bytes
// are never read (the kernels guard with sb < n_sub), matching the Q8_0 kernel.
static __global__ void repack_mxfp4_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_blocks, const int64_t qs_str,
        const int64_t qs_len, const int64_t src_stride, const int64_t dst_stride,
        const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t blk = i % n_blocks;
        const int64_t row = (i / n_blocks) % ne1;
        const int64_t e   = i / (n_blocks * ne1);

        uint8_t * d_qs = dst + e * dst_stride + row * qs_str + blk * 16;
        uint8_t * d_e  = dst + e * dst_stride + qs_len + row * n_blocks + blk;

        const uint8_t * sb = src + e * src_stride + (row * n_blocks + blk) * 17;
#pragma unroll
        for (int k = 0; k < 16; k++) {
            d_qs[k] = sb[1 + k];
        }
        d_e[0] = sb[0];
    }
}

// Device-side IQ4_NL repack: canonical block_iq4_nl (18 B: f16 d, 16 nibble bytes) to de-aliased nibble rows + an f16 plane, the MXFP4 kernel with a 2-byte scale.
static __global__ void repack_iq4nl_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_blocks, const int64_t qs_str,
        const int64_t qs_len, const int64_t src_stride, const int64_t dst_stride,
        const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t blk = i % n_blocks;
        const int64_t row = (i / n_blocks) % ne1;
        const int64_t e   = i / (n_blocks * ne1);

        uint8_t * d_qs = dst + e * dst_stride + row * qs_str + blk * 16;
        uint8_t * d_d  = dst + e * dst_stride + qs_len + (row * n_blocks + blk) * 2;

        const uint8_t * sb = src + e * src_stride + (row * n_blocks + blk) * 18;
#pragma unroll
        for (int k = 0; k < 16; k++) {
            d_qs[k] = sb[2 + k];
        }
        d_d[0] = sb[0];
        d_d[1] = sb[1];
    }
}

// Device-side Q4_1 repack: canonical block_q4_1 (20 B: half2 dm, 16 nibble bytes) to de-aliased nibble rows + half2 {d, m} plane.
static __global__ void repack_q41_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_blocks, const int64_t qs_str,
        const int64_t qs_len, const int64_t src_stride, const int64_t dst_stride,
        const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t blk = i % n_blocks;
        const int64_t row = (i / n_blocks) % ne1;
        const int64_t e   = i / (n_blocks * ne1);

        uint8_t * d_qs = dst + e * dst_stride + row * qs_str + blk * 16;
        uint8_t * d_dm = dst + e * dst_stride + qs_len + (row * n_blocks + blk) * 4;

        const uint8_t * sb = src + e * src_stride + (row * n_blocks + blk) * 20;
#pragma unroll
        for (int k = 0; k < 16; k++) {
            d_qs[k] = sb[4 + k];
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            d_dm[k] = sb[k];
        }
    }
}

// Device-side NVFP4 repack, one thread per 32-value group: canonical block_nvfp4 (36 B: 4 UE4M3 scales, 32 nibble bytes) to the paired nibble row and two f16 scales.
static __global__ void repack_nvfp4_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_blocks, const int64_t qs_str,
        const int64_t qs_len, const int64_t src_stride, const int64_t dst_stride,
        const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t blk = i % n_blocks;
        const int64_t row = (i / n_blocks) % ne1;
        const int64_t e   = i / (n_blocks * ne1);

        const uint8_t * sb = src + e * src_stride + (row * (n_blocks / 2) + blk / 2) * 36;
        const int h = (int) (blk & 1);
        rp_nvfp4_pack_nibbles(sb + 4 + 16 * h, sb + 4 + 16 * h + 8, dst + e * dst_stride + row * qs_str + blk * 16);
        __half * d_d = reinterpret_cast<__half *>(dst + e * dst_stride + qs_len + (row * n_blocks + blk) * 4);
        d_d[0] = __float2half(ggml_cuda_ue4m3_to_fp32(sb[2 * h]));
        d_d[1] = __float2half(ggml_cuda_ue4m3_to_fp32(sb[2 * h + 1]));
    }
}

// Device-side Q6_K repack, one thread per 32-value sub-block: the host converter's de-interleave, lows on the de-aliased row stride, highs, scale pair, and the f16 d plane written by the sub-block that owns k == 0 of its super-block.
static __global__ void repack_q6k_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_sub, const int64_t qs_str,
        const int64_t hoff, const int64_t soff, const int64_t doff, const int64_t nds,
        const int64_t src_stride, const int64_t dst_stride, const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t sb  = i % n_sub;
        const int64_t row = (i / n_sub) % ne1;
        const int64_t e   = i / (n_sub * ne1);
        const block_q6_K * b = reinterpret_cast<const block_q6_K *>(src + e * src_stride) + row * (n_sub / 8) + (sb >> 3);
        const int k = (int)(sb & 7);
        uint8_t raw[32];
#pragma unroll
        for (int j = 0; j < 32; j++) {
            const int v = k * 32 + j;
            const int h = v >> 7;
            const int l = v & 127;
            const uint8_t * ql = b->ql + 64 * h;
            const uint8_t * qh = b->qh + 32 * h;
            uint8_t r6;
            if      (l <  32) { r6 = (ql[l]      & 0xF) | (((qh[l]      >> 0) & 3) << 4); }
            else if (l <  64) { r6 = (ql[l]      & 0xF) | (((qh[l - 32] >> 2) & 3) << 4); }
            else if (l <  96) { r6 = (ql[l - 64] >>  4) | (((qh[l - 64] >> 4) & 3) << 4); }
            else              { r6 = (ql[l - 64] >>  4) | (((qh[l - 96] >> 6) & 3) << 4); }
            raw[j] = r6;
        }
        uint8_t * base  = dst + e * dst_stride;
        const int64_t wi = row * n_sub + sb;
        uint8_t * lows  = base + row * qs_str + sb * 16;
        uint8_t * highs = base + hoff + wi * 8;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            lows[j] = (uint8_t)((raw[j] & 0xF) | ((raw[j + 16] & 0xF) << 4));
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            const int bs = (m & 3) * 4 + (m >> 2) * 16;
            highs[m] = (uint8_t)( ((raw[bs + 0] >> 4) << 0) | ((raw[bs + 1] >> 4) << 2)
                                | ((raw[bs + 2] >> 4) << 4) | ((raw[bs + 3] >> 4) << 6));
        }
        base[soff + wi * 2 + 0] = (uint8_t) b->scales[2 * k + 0];
        base[soff + wi * 2 + 1] = (uint8_t) b->scales[2 * k + 1];
        if (k == 0) {
            const uint8_t * dp = reinterpret_cast<const uint8_t *>(&b->d);
            base[doff + (row * nds + (sb >> 3)) * 2 + 0] = dp[0];
            base[doff + (row * nds + (sb >> 3)) * 2 + 1] = dp[1];
        }
    }
}

// Device-side Q4_K repack, one thread per 32-value sub-block: the host converter's nibble pick, packed on the de-aliased row stride, the scale record and the half2 {d, dmin} written by the sub-block that owns k == 0 of its super-block.
static __global__ void repack_q4k_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_sub, const int64_t qs_str,
        const int64_t soff, const int64_t doff, const int64_t nsb,
        const int64_t src_stride, const int64_t dst_stride, const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t sb  = i % n_sub;
        const int64_t row = (i / n_sub) % ne1;
        const int64_t e   = i / (n_sub * ne1);
        const block_q4_K * b = reinterpret_cast<const block_q4_K *>(src + e * src_stride) + row * (n_sub / 8) + (sb >> 3);
        const int k = (int)(sb & 7);
        const uint8_t * q = b->qs + 32 * (k >> 1);
        const int shift = (k & 1) * 4;
        uint8_t * base = dst + e * dst_stride;
        uint8_t * lows = base + row * qs_str + sb * 16;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const uint8_t v0 = (q[j]      >> shift) & 0xF;
            const uint8_t v1 = (q[j + 16] >> shift) & 0xF;
            lows[j] = (uint8_t)(v0 | (v1 << 4));
        }
        if (k == 0) {
            const int64_t sbk = row * nsb + (sb >> 3);
            const uint8_t * bp = reinterpret_cast<const uint8_t *>(b);
#pragma unroll
            for (int j = 0; j < 12; j++) {
                base[soff + sbk * 12 + j] = b->scales[j];
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                base[doff + sbk * 4 + j] = bp[j];
            }
        }
    }
}

// Device-side Q5_1 repack, one thread per 32-value block: the canonical nibble bytes, the fifth-bit word and the half2 {d, m} are copied into their planes.
static __global__ void repack_q51_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_sub, const int64_t qs_str,
        const int64_t hoff, const int64_t doff,
        const int64_t src_stride, const int64_t dst_stride, const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t sb  = i % n_sub;
        const int64_t row = (i / n_sub) % ne1;
        const int64_t e   = i / (n_sub * ne1);
        const block_q5_1 * b = reinterpret_cast<const block_q5_1 *>(src + e * src_stride) + row * n_sub + sb;
        uint8_t * base = dst + e * dst_stride;
        const int64_t wi = row * n_sub + sb;
        uint8_t * lows = base + row * qs_str + sb * 16;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            lows[j] = b->qs[j];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            base[hoff + wi * 4 + j] = b->qh[j];
        }
        const uint8_t * bp = reinterpret_cast<const uint8_t *>(b);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            base[doff + wi * 4 + j] = bp[j];
        }
    }
}

// Device-side Q5_0 repack, one thread per 32-value block: nibble bytes, fifth-bit word and f16 d into their planes.
static __global__ void repack_q50_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_sub, const int64_t qs_str,
        const int64_t hoff, const int64_t doff,
        const int64_t src_stride, const int64_t dst_stride, const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t sb  = i % n_sub;
        const int64_t row = (i / n_sub) % ne1;
        const int64_t e   = i / (n_sub * ne1);
        const block_q5_0 * b = reinterpret_cast<const block_q5_0 *>(src + e * src_stride) + row * n_sub + sb;
        uint8_t * base = dst + e * dst_stride;
        const int64_t wi = row * n_sub + sb;
        uint8_t * lows = base + row * qs_str + sb * 16;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            lows[j] = b->qs[j];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            base[hoff + wi * 4 + j] = b->qh[j];
        }
        *reinterpret_cast<half *>(base + doff + wi * 2) = b->d;
    }
}

// Device-side IQ4_XS repack into the IQ4_NL planes, one thread per 32-value sub-block: nibble bytes and the f16 scale d*(ls - 32).
static __global__ void repack_iq4xs_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_blocks, const int64_t qs_str,
        const int64_t qs_len, const int64_t src_stride, const int64_t dst_stride,
        const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t blk = i % n_blocks;
        const int64_t row = (i / n_blocks) % ne1;
        const int64_t e   = i / (n_blocks * ne1);
        const block_iq4_xs * b = reinterpret_cast<const block_iq4_xs *>(src + e * src_stride) + row * (n_blocks / 8) + blk / 8;
        const int ib = (int) (blk % 8);
        const int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((b->scales_h >> 2 * ib) & 3) << 4);

        uint8_t * d_qs = dst + e * dst_stride + row * qs_str + blk * 16;
#pragma unroll
        for (int k = 0; k < 16; k++) {
            d_qs[k] = b->qs[16 * ib + k];
        }
        *reinterpret_cast<half *>(dst + e * dst_stride + qs_len + (row * n_blocks + blk) * 2) =
            __float2half_rn(__half2float(b->d) * (ls - 32));
    }
}

// Device-side Q5_K repack, one thread per 32-value sub-block: Q4_K's nibble pick plus the fifth-bit word gathered from qh, the scale record and {d, dmin} by k == 0.
static __global__ void repack_q5k_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t ne1, const int64_t n_sub, const int64_t qs_str,
        const int64_t hoff, const int64_t soff, const int64_t doff, const int64_t nsb,
        const int64_t src_stride, const int64_t dst_stride, const int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t sb  = i % n_sub;
        const int64_t row = (i / n_sub) % ne1;
        const int64_t e   = i / (n_sub * ne1);
        const block_q5_K * b = reinterpret_cast<const block_q5_K *>(src + e * src_stride) + row * (n_sub / 8) + (sb >> 3);
        const int k = (int)(sb & 7);
        const uint8_t * q = b->qs + 32 * (k >> 1);
        const int shift = (k & 1) * 4;
        const int hbit  = 2 * (k >> 1) + (k & 1);
        uint8_t * base = dst + e * dst_stride;
        const int64_t wi = row * n_sub + sb;
        uint8_t * lows = base + row * qs_str + sb * 16;
        uint32_t h = 0;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const uint8_t v0 = (q[j]      >> shift) & 0xF;
            const uint8_t v1 = (q[j + 16] >> shift) & 0xF;
            lows[j] = (uint8_t)(v0 | (v1 << 4));
        }
#pragma unroll
        for (int j = 0; j < 32; j++) {
            h |= (uint32_t)((b->qh[j] >> hbit) & 1) << j;
        }
        *reinterpret_cast<uint32_t *>(base + hoff + wi * 4) = h;
        if (k == 0) {
            const int64_t sbk = row * nsb + (sb >> 3);
            const uint8_t * bp = reinterpret_cast<const uint8_t *>(b);
#pragma unroll
            for (int j = 0; j < 12; j++) {
                base[soff + sbk * 12 + j] = b->scales[j];
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                base[doff + sbk * 4 + j] = bp[j];
            }
        }
    }
}

struct repack_async_state {
    uint8_t *           scratch  = nullptr;
    size_t              cap      = 0;
    const ggml_tensor * cur      = nullptr;
    size_t              received = 0;
};
static repack_async_state s_async[GGML_CUDA_MAX_DEVICES];
static std::mutex s_async_mutex;

void ggml_cuda_repack_set_tensor_async(int device, cudaStream_t stream,
        ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (!ggml_cuda_repack_tensor_supported(tensor)) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, stream));
        return;
    }
    std::lock_guard<std::mutex> lock(s_async_mutex);
    repack_async_state & st = s_async[device];
    const size_t total = ggml_nbytes(tensor);

    ggml_cuda_set_device(device);
    if (st.cap < total) {
        // cudaFree synchronizes, but growth is monotonic across a load
        if (st.scratch != nullptr) {
            CUDA_CHECK(cudaFree(st.scratch));
        }
        CUDA_CHECK(cudaMalloc(&st.scratch, total));
        st.cap = total;
    }
    if (st.cur != tensor) {
        // the loader finishes one tensor before starting the next - a switch
        // with bytes outstanding means interleaved chunks and silent corruption
        GGML_ASSERT(st.cur == nullptr && "repack async upload: previous tensor incomplete");
        st.cur      = tensor;
        st.received = 0;
        repack_witness(tensor, device);
    }
    GGML_ASSERT(offset + size <= total);
    rowscale_feed(device, tensor, (const uint8_t *) data, offset, size);
    CUDA_CHECK(cudaMemcpyAsync(st.scratch + offset, data, size, cudaMemcpyHostToDevice, stream));
    st.received += size;

    if (st.received == total) {
        const int64_t ne0      = tensor->ne[0];
        const int64_t ne1      = tensor->ne[1];
        const int64_t ne2      = tensor->ne[2];
        const int64_t n_blocks = ne0 / 32;
        const int64_t qs_str   = repack_qs_row_stride(tensor->type, ne0);
        const size_t  src_str  = total / ne2;
        const size_t  dst_str  = repack_gcn_nbytes(tensor->type, ne0, ne1);
        const int64_t n_out    = ne2 * ne1 * n_blocks;
        const int     block    = 256;
        const int     grid     = (int) std::min<int64_t>((n_out + block - 1) / block, 65535);
        switch (tensor->type) {
            case GGML_TYPE_Q8_0:
                repack_q8_0_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    ne1 * qs_str, (int64_t) src_str, (int64_t) dst_str, n_out);
                break;
            case GGML_TYPE_MXFP4:
                repack_mxfp4_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    ne1 * qs_str, (int64_t) src_str, (int64_t) dst_str, n_out);
                break;
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_Q4_0:   // byte-identical block layout
                repack_iq4nl_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    ne1 * qs_str, (int64_t) src_str, (int64_t) dst_str, n_out);
                break;
            case GGML_TYPE_Q4_1:
                repack_q41_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    ne1 * qs_str, (int64_t) src_str, (int64_t) dst_str, n_out);
                break;
            case GGML_TYPE_NVFP4:
                repack_nvfp4_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    ne1 * qs_str, (int64_t) src_str, (int64_t) dst_str, n_out);
                break;
            case GGML_TYPE_Q6_K: {
                const int64_t nds  = (n_blocks + 7) / 8;
                const int64_t hoff = ne1 * qs_str;
                const int64_t soff = hoff + ne1 * n_blocks * 8;
                const int64_t doff = soff + ne1 * n_blocks * 2;
                repack_q6k_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    hoff, soff, doff, nds, (int64_t) src_str, (int64_t) dst_str, n_out);
            } break;
            case GGML_TYPE_Q4_K: {
                const int64_t nsb  = (n_blocks + 7) / 8;
                const int64_t soff = ne1 * qs_str;
                const int64_t doff = soff + ne1 * nsb * 12;
                repack_q4k_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    soff, doff, nsb, (int64_t) src_str, (int64_t) dst_str, n_out);
            } break;
            case GGML_TYPE_Q5_K: {
                const int64_t nsb  = (n_blocks + 7) / 8;
                const int64_t hoff = ne1 * qs_str;
                const int64_t soff = hoff + ne1 * n_blocks * 4;
                const int64_t doff = soff + ne1 * nsb * 12;
                repack_q5k_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    hoff, soff, doff, nsb, (int64_t) src_str, (int64_t) dst_str, n_out);
            } break;
            case GGML_TYPE_Q5_1: {
                const int64_t hoff = ne1 * qs_str;
                const int64_t doff = hoff + ne1 * n_blocks * 4;
                repack_q51_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    hoff, doff, (int64_t) src_str, (int64_t) dst_str, n_out);
            } break;
            case GGML_TYPE_Q5_0: {
                const int64_t hoff = ne1 * qs_str;
                const int64_t doff = hoff + ne1 * n_blocks * 4;
                repack_q50_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    hoff, doff, (int64_t) src_str, (int64_t) dst_str, n_out);
            } break;
            case GGML_TYPE_IQ4_XS:
                repack_iq4xs_kernel<<<grid, block, 0, stream>>>(
                    st.scratch, (uint8_t *) tensor->data, ne1, n_blocks, qs_str,
                    ne1 * qs_str, (int64_t) src_str, (int64_t) dst_str, n_out);
                break;
            default:
                GGML_ABORT("unsupported repack type for async upload");
        }
        CUDA_CHECK(cudaGetLastError());
        st.cur      = nullptr;
        st.received = 0;
    }
}

bool ggml_cuda_repack_try_release_scratch(int device) {
    // The scratch is sized to the largest repacked tensor of this device, which on a MoE layer split is a whole expert tensor.
    // Compute reserves run before the first graph compute, so an allocation that fails for lack of VRAM can retry after this frees it.
    std::lock_guard<std::mutex> lock(s_async_mutex);
    repack_async_state & st = s_async[device];
    if (st.scratch == nullptr || st.cur != nullptr) {
        return false;
    }
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaFree(st.scratch));
    st.scratch = nullptr;
    st.cap     = 0;
    return true;
}

void ggml_cuda_repack_async_release(int device) {
    // Drain any in-flight pinned uploads from the sync/meta path first - this
    // runs at the first graph compute, so nothing may still be uploading.
    {
        std::lock_guard<std::mutex> lock(s_upl_mutex);
        for (int k = 0; k < 2; k++) {
            upl_slot & u = s_upl[device][k];
            if (u.ev_live) {
                CUDA_CHECK(cudaEventSynchronize(u.ev));
                u.ev_live = false;
            }
            dev_staging & d = s_stage[device][k];
            if (d.ev_live) {
                CUDA_CHECK(cudaEventSynchronize(d.ev));
                d.ev_live = false;
            }
        }
    }
    if (s_async[device].scratch == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(s_async_mutex);
    repack_async_state & st = s_async[device];
    if (st.scratch != nullptr) {
        GGML_ASSERT(st.cur == nullptr && "repack async upload: tensor incomplete at release");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(st.scratch));
        st.scratch = nullptr;
        st.cap     = 0;
    }
}

// Set-tensor override: repack supported Q8_0 weights into the GCN layout on upload;
// everything else is copied through unchanged.
static void ggml_backend_cuda_repack_buffer_set_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor,
        const void * data, size_t offset, size_t size) {

    ggml_backend_cuda_repack_buffer_type_context * ctx =
        (ggml_backend_cuda_repack_buffer_type_context *) buffer->buft->context;
    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_repack_tensor_supported(tensor)) {
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size,
            cudaMemcpyHostToDevice, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }

    const size_t t_nbytes = ggml_nbytes(tensor);
    repack_witness(tensor, ctx->device);

    if (offset != 0 || size != t_nbytes) {
        // Partial write (the meta splitter under -sm tensor): accumulate into a
        // persistent per-device host staging buffer - grown on demand, never
        // zero-filled, never freed between tensors - then repack once complete.
        // Two measured wrong shapes for this path: a fresh zero-filled vector
        // per lane tensor (~74 s of a 96 s MoE load: ~35 GB of value-init), and
        // streaming segments to the device scratch (207 s: tens of thousands of
        // tiny pageable H2D driver round-trips). The segments must stay host-
        // side and cheap; the tensor uploads once.
        // Completed tensors go to the DEVICE repack path - one big async H2D of
        // canonical bytes from pinned staging plus the repack kernel, the same
        // machinery that put -sm layer loads at vanilla parity. Two pinned
        // slots per device, event-guarded, so the next tensor's segments never
        // overwrite an upload still in flight. (Streaming individual segments
        // there instead measured 207 s - the granularity matters, not the path.)
        std::lock_guard<std::mutex> lock(s_upl_mutex);
        const int dev = ctx->device;
        dev_staging & d = s_stage[dev][s_stage_turn[dev]];
        if (d.key != tensor->data && d.key != nullptr) {
            GGML_ASSERT(d.filled == 0 && "repack staging: previous tensor incomplete");
        }
        if (d.ev_live) {
            // slot's previous upload must land before its bytes are overwritten
            CUDA_CHECK(cudaEventSynchronize(d.ev));
            d.ev_live = false;
        }
        if (d.cap < t_nbytes) {
            if (d.buf != nullptr) {
                CUDA_CHECK(cudaFreeHost(d.buf));
            }
            CUDA_CHECK(cudaMallocHost((void **) &d.buf, t_nbytes));
            d.cap = t_nbytes;
        }
        if (d.key != tensor->data) {
            d.key    = tensor->data;
            d.filled = 0;
        }
        GGML_ASSERT(offset + size <= t_nbytes);
        memcpy(d.buf + offset, data, size);
        d.filled += size;
        if (d.filled == t_nbytes) {
            d.key    = nullptr;
            d.filled = 0;
            if (s_upl_stream[dev] == nullptr) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&s_upl_stream[dev], cudaStreamNonBlocking));
            }
            ggml_cuda_repack_set_tensor_async(dev, s_upl_stream[dev], tensor, d.buf, 0, t_nbytes);
            if (d.ev == nullptr) {
                CUDA_CHECK(cudaEventCreateWithFlags(&d.ev, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventRecord(d.ev, s_upl_stream[dev]));
            d.ev_live = true;
            s_stage_turn[dev] ^= 1;
        }
        return;
    }

    repack_and_upload(buffer, tensor, (const uint8_t *) data);
}

// The CUDA buffer's own free_buffer, captured once so the repack wrapper can
// purge its view-cache entries and then delegate.
static void (*s_cuda_free_buffer)(ggml_backend_buffer_t) = nullptr;

static void ggml_backend_cuda_repack_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_repack_buffer_type_context * ctx =
        (ggml_backend_cuda_repack_buffer_type_context *) buffer->buft->context;
    repack_view_cache_purge(ctx->device, ggml_backend_buffer_get_base(buffer),
        ggml_backend_buffer_get_size(buffer));
    rowscale_purge(ctx->device, ggml_backend_buffer_get_base(buffer), ggml_backend_buffer_get_size(buffer));
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_w4row_purge(ctx->device, ggml_backend_buffer_get_base(buffer), ggml_backend_buffer_get_size(buffer));
    if (s_cuda_free_buffer != nullptr) {
        s_cuda_free_buffer(buffer);
    }
}

// Reading a repacked weight back would hand canonical-layout consumers the two-plane layout, and
// ggml_backend_tensor_get has no null guard: fail loudly with the tensor name instead of jumping to address 0.
// Canonically stored tensors in the buffer (types that are not repacked) read back through the CUDA get_tensor.
static void (*s_cuda_get_tensor)(ggml_backend_buffer_t, const ggml_tensor *, void *, size_t, size_t) = nullptr;

static void ggml_backend_cuda_repack_buffer_get_tensor_abort(ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
        void * data, size_t offset, size_t size) {
    const ggml_tensor * base = tensor->view_src ? tensor->view_src : tensor;
    if (!ggml_cuda_repack_tensor_supported(base) && s_cuda_get_tensor != nullptr) {
        s_cuda_get_tensor(buffer, tensor, data, offset, size);
        return;
    }
    GGML_ABORT("q8_repack: read-back of repacked weight %s (%s) is not supported", tensor->name, ggml_type_name(tensor->type));
}

static ggml_backend_buffer_t ggml_backend_cuda_repack_buffer_type_alloc_buffer(
        ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_repack_buffer_type_context * ctx =
        (ggml_backend_cuda_repack_buffer_type_context *) buft->context;

    ggml_backend_buffer_t buffer =
        ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(ctx->device), size);
    if (buffer == nullptr) {
        return nullptr;
    }

    buffer->buft              = buft;
    buffer->iface.set_tensor  = ggml_backend_cuda_repack_buffer_set_tensor;
    s_cuda_free_buffer        = buffer->iface.free_buffer;
    buffer->iface.free_buffer = ggml_backend_cuda_repack_buffer_free_buffer;
    // Weights are write-once; the inherited CUDA get_tensor would misread the
    // two-plane layout as canonical, so it must be explicitly nulled
    // (ggml_backend_tensor_get has no null guard).
    s_cuda_get_tensor         = buffer->iface.get_tensor;
    buffer->iface.get_tensor  = ggml_backend_cuda_repack_buffer_get_tensor_abort;
    buffer->iface.cpy_tensor  = nullptr;
    buffer->iface.set_tensor_2d = nullptr;
    buffer->iface.get_tensor_2d = nullptr;
    return buffer;
}

static size_t ggml_backend_cuda_repack_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 128;
}

static size_t ggml_backend_cuda_repack_buffer_type_get_alloc_size(
        ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    if (ggml_cuda_repack_tensor_supported(tensor)) {
        return repack_gcn_nbytes(tensor->type, tensor->ne[0], tensor->ne[1]) * tensor->ne[2];
    }
    return ggml_nbytes(tensor);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_repack_buffer_type_interface = {
    ggml_backend_cuda_repack_buffer_type_get_name,
    ggml_backend_cuda_repack_buffer_type_alloc_buffer,
    nullptr,
    ggml_backend_cuda_repack_buffer_type_get_alignment,
    nullptr,
    ggml_backend_cuda_repack_buffer_type_get_alloc_size,
    nullptr,
    nullptr,
};

// Repacked buffer type: gfx906 only, else returns nullptr so the caller falls
// back to the normal CUDA buffer type. Turning repack off is handled a level
// up: --no-repack clears use_extra_bufts, so this buft is never asked for.
// Gating discovery here makes "repack off" fully native: no repack buft is
// offered to the loader, so no structural repack code (meta supports_op,
// set_tensor bypass, fusion suppression) is ever active.
ggml_backend_buffer_type_t ggml_backend_cuda_repack_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }
    // Kernels only compile for gfx906 (__gfx906__ guard); a wider GCN gate would
    // hand two-plane weights to archs whose repack kernels are NO_DEVICE_CODE.
    if (ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_VEGA20) {
        return nullptr;
    }
    static ggml_backend_buffer_type buft_storage[GGML_CUDA_MAX_DEVICES];
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {};

    if (!initialized[device]) {
        buft_storage[device] = {
            ggml_backend_cuda_repack_buffer_type_interface,
            ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
            new ggml_backend_cuda_repack_buffer_type_context{
                                 device, GGML_CUDA_NAME + std::to_string(device) + "_Repacked"},
        };
        initialized[device] = true;
    }
    return &buft_storage[device];
}
