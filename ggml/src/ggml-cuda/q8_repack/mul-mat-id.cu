// MoE entry point (mul_mat_id) for repacked Q8_0 weights: route tokens to their
// experts, then run the mat-vec (single token) or tiled GEMM (multi-token) path.
#include "repack.cuh"

#include <cstdlib>
#include "repack-common.cuh"
#include "repack-kernels.cuh"
#include "flashnext-moe.cuh"
#include "../quantize.cuh"
#include "../mmq.cuh"
#include "../mmid.cuh"
#include "mmid-bounds.cuh"
#include "mmv-q4-0.cuh"

extern void ggml_cuda_w3p2_gemm_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const uint8_t * w0,
        size_t expert_stride, const ggml_tensor * src1, const int32_t * ids_src1, const int32_t * ids_dst,
        const int32_t * expert_bounds, int64_t n_assign, ggml_tensor * dst);

static void repack_get_moe_ids_routing(
        ggml_backend_cuda_context & ctx, const ggml_tensor * ids,
        const int64_t ne02, const int64_t n_tokens, const int64_t n_expert_used,
        const int64_t src1_ne1, const int si1, const int sis1,
        ggml_cuda_pool_alloc<int32_t> & own_src1,
        ggml_cuda_pool_alloc<int32_t> & own_dst,
        ggml_cuda_pool_alloc<int32_t> & own_bounds,
        int32_t * & out_src1, int32_t * & out_dst, int32_t * & out_bounds,
        cudaStream_t stream) {
    const int64_t n_assign = n_expert_used * n_tokens;
    auto & c = ctx.moe_ids_cache;
    if (c.data == ids->data && c.ne02 == ne02 && c.n_tokens == n_tokens &&
            c.n_expert_used == n_expert_used && c.src1_ne1 == src1_ne1 &&
            c.si1 == si1 && c.sis1 == sis1 &&
            c.ids_src1 && c.ids_dst && c.expert_bounds) {
        out_src1   = c.ids_src1->get();
        out_dst    = c.ids_dst->get();
        out_bounds = c.expert_bounds->get();
        return;
    }

    auto p_src1   = std::make_unique<ggml_cuda_pool_alloc<int32_t>>(ctx.pool());
    auto p_dst    = std::make_unique<ggml_cuda_pool_alloc<int32_t>>(ctx.pool());
    auto p_bounds = std::make_unique<ggml_cuda_pool_alloc<int32_t>>(ctx.pool());
    if (p_src1->try_alloc(n_assign) && p_dst->try_alloc(n_assign) && p_bounds->try_alloc(ne02 + 1)) {
        out_src1   = p_src1->get();
        out_dst    = p_dst->get();
        out_bounds = p_bounds->get();
        ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data,
            out_src1, out_dst, out_bounds,
            ne02, n_tokens, n_expert_used, src1_ne1, si1, sis1, false, stream);
        CUDA_CHECK(cudaGetLastError());
        c.data          = ids->data;
        c.ne02          = ne02;
        c.n_tokens      = n_tokens;
        c.n_expert_used = n_expert_used;
        c.src1_ne1      = src1_ne1;
        c.si1           = si1;
        c.sis1          = sis1;
        c.ids_src1      = std::move(p_src1);
        c.ids_dst       = std::move(p_dst);
        c.expert_bounds = std::move(p_bounds);
        return;
    }

    own_src1.alloc(ctx.pool(), n_assign);
    own_dst.alloc(ctx.pool(), n_assign);
    own_bounds.alloc(ctx.pool(), ne02 + 1);
    out_src1   = own_src1.get();
    out_dst    = own_dst.get();
    out_bounds = own_bounds.get();
    ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data,
        out_src1, out_dst, out_bounds,
        ne02, n_tokens, n_expert_used, src1_ne1, si1, sis1, false, stream);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_id_repacked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst) {
    if (ggml_cuda_rp_q4_0_mmv_id_mt_supported(dst)) {
        ggml_cuda_rp_q4_0_mmv_id(ctx, dst);
        return;
    }
    const ggml_type wtype = ggml_cuda_repack_store_type(src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(ids->nb[0]  == sizeof(int32_t));
    GGML_ASSERT(src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(src1->nb[2] == src1->nb[1] * src1->ne[1]);
    GGML_ASSERT(dst->nb[2]  == dst->nb[1]  * dst->ne[1]);
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 == ne00);
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t n_assign      = n_expert_used * n_tokens;

    cudaStream_t stream = ctx.stream();

    const uint8_t * w;
    if (src0->view_src != nullptr && ggml_cuda_repack_tensor_supported(src0->view_src)) {
        w = repack_view_get_cached(src0, src0->view_src, stream);
    } else {
        w = (const uint8_t *) src0->data;
    }
    float * dst_d = (float *) dst->data;
    const size_t expert_stride = repack_gcn_nbytes(wtype, ne00, ne01);
    const uint32_t dst_s1 = dst->nb[1] / sizeof(float);

    struct rp_i32_view {
        int32_t * p = nullptr;
        int32_t * get() const { return p; }
    };
    ggml_cuda_pool_alloc<int32_t> ids_src1_own;
    ggml_cuda_pool_alloc<int32_t> ids_dst_own;
    ggml_cuda_pool_alloc<int32_t> expert_bounds_own;
    rp_i32_view ids_src1, ids_dst, expert_bounds;
    if (n_tokens > 1) {
        const int si1  = ids->nb[1] / sizeof(int32_t);
        const int sis1 = src1->nb[2] / src1->nb[1];
        repack_get_moe_ids_routing(ctx, ids, ne02, n_tokens, n_expert_used, src1->ne[1], si1, sis1,
            ids_src1_own, ids_dst_own, expert_bounds_own,
            ids_src1.p, ids_dst.p, expert_bounds.p, stream);
        if (ggml_cuda_repack_is_w3p2(src0)) {
            ggml_cuda_w3p2_gemm_id(ctx, src0, w, expert_stride, src1,
                ids_src1.get(), ids_dst.get(), expert_bounds.get(), n_assign, dst);
            return;
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t x_stride    = ne10_padded / QK8_1;
    const int64_t n_cols      = src1->ne[1] * src1->ne[2];

    const int64_t s11 = src1->nb[1] / sizeof(float);

    // Narrow batch: one mat-vec per assignment in a single launch, instead of a
    // 32-wide tile per active expert. Weight loads go through rp_traits, so
    // every repacked type takes this path.
    if (n_tokens > 1 && n_tokens <= MMQ_RP_Q8_MOE_MMV_MAX_TOKENS) {
        ggml_cuda_pool_alloc<block_q8_1> src1_q8_1_own;
        block_q8_1 * src1_q8_1_d = repack_quantize_src1_q8_1(ctx, src0, src1, ne10,
            ne10_padded, s11, s11 * n_cols, s11 * n_cols, n_cols, 1, 1,
            (size_t) (n_cols * x_stride), src1_q8_1_own, stream);

        if (wtype == GGML_TYPE_IQ4_NL && flashnext_repacked_moe_enabled()) {
            const dim3 grouped_grid((ne01 + 7)/8, (unsigned) n_assign);
            flashnext_iq4_repacked_grouped<<<grouped_grid, 128, 0, stream>>>(
                w, src1_q8_1_d, dst_d, ne00, ne01, ids_src1.get(), ids_dst.get(),
                expert_bounds.get(), ne02, expert_stride, x_stride, dst_s1);
            return;
        }

        // Four rows per block, two waves. Five geometries were measured at
        // the verify widths and all landed within five percent; this was best.
        const dim3 grid((ne01 + 3) / 4, (unsigned) n_assign, 1);
        switch (wtype) {
            case GGML_TYPE_Q8_0:
                mul_mat_vec_repacked_id1<4, 2, 2><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_MXFP4:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_MXFP4><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_IQ4_NL:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_IQ4_NL><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q4_0:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q4_0><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_NVFP4:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_NVFP4><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q5_1:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q5_1><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q4_1:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q4_1><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q5_0:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q5_0><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q5_K:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q5_K><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q4_K:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q4_K><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            case GGML_TYPE_Q6_K:
                mul_mat_vec_repacked_id1<4, 2, 2, GGML_TYPE_Q6_K><<<grid, 128, 0, stream>>>(
                    w, src1_q8_1_d, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
        return;
    }

    if (n_tokens == 1) {
        ggml_cuda_pool_alloc<block_q8_1> src1_q8_1_own;
        const block_q8_1 * xq = repack_quantize_src1_q8_1(ctx, src0, src1, ne10,
            ne10_padded, s11, s11 * n_cols, s11 * n_cols, n_cols, 1, 1,
            (size_t) (n_cols * x_stride), src1_q8_1_own, stream);
        const uint32_t nchannels_y = (uint32_t) src1->ne[1];
        const uint32_t xs_id       = (uint32_t) x_stride;
        switch (wtype) {
            case GGML_TYPE_Q8_0: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_q8_0_repacked<64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nullptr, nullptr,
                    (uint32_t) ne02, nchannels_y, expert_stride, xs_id, dst_s1,
                    nullptr, nullptr, nullptr, GGML_GLU_OP_REGLU);
            } break;
            case GGML_TYPE_MXFP4: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_MXFP4, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_IQ4_NL: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_IQ4_NL, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q4_0: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q4_0, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q4_1: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q4_1, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_NVFP4: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_NVFP4, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q5_1: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q5_1, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q5_0: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q5_0, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q5_K: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q5_K, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q4_K: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q4_K, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            case GGML_TYPE_Q6_K: {
                const dim3 grid((ne01 + 63) / 64, n_assign, 1);
                mul_mat_vec_rp<GGML_TYPE_Q6_K, 64, 16, true, 16><<<grid, 1024, 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01,
                    (const int32_t *) ids->data, nchannels_y, expert_stride,
                    xs_id, dst_s1);
            } break;
            default: GGML_ABORT("unsupported repack type");
        }
        return;
    }

    const uint64_t n_groups   = (uint64_t) ne10_padded / (4 * QK8_1);
    const ggml_type q_type    = (wtype == GGML_TYPE_Q4_0) ? GGML_TYPE_IQ4_NL : wtype;

    ggml_cuda_pool_alloc<char> src1_q8_1_own;
    const block_q8_1 * xq = nullptr;
    {
        block_q8_1_mmq_h * cached = repack_try_quantize_src1_mmq_cached(
            ctx, src1, q_type, ne10, ne10_padded, s11, s11 * n_cols, s11 * n_cols, n_cols, 1, 1, n_groups, stream);
        if (cached != nullptr) {
            xq = reinterpret_cast<const block_q8_1 *>(cached);
        } else {
            src1_q8_1_own.alloc(ctx.pool(), (size_t) n_cols * n_groups * sizeof(block_q8_1_mmq_h));
            quantize_mmq_q8_1_cuda((const float *) src1->data, GGML_TYPE_F32, nullptr, src1_q8_1_own.get(),
                q_type, ne10, s11, s11 * n_cols, s11 * n_cols, ne10_padded, n_cols, 1, 1, stream);
            xq = reinterpret_cast<const block_q8_1 *>(src1_q8_1_own.get());
        }
    }

    // The tile token width is baked into repack_tile_off<BN>, so each path gets its
    // own prefix-sum + tile-meta buffers.
    constexpr int BN_ID   = 64 * MMQ_RP_Q8_TN;      // 64-wide tile
    constexpr int BN_W32  = 32 * 1;                 // 32-wide tile, TN==1
    // The 64-wide tile spills 5 VGPR (occupancy 2 against the 32-wide's 3), so it
    // only pays once every expert can fill it about once (BN_ID = 128 columns).
    // Columns come per expert, not per ubatch, which is why the crossover moves
    // with the expert count. gfx906, 128 experts top-8, pp2048: 64-wide is -7% at
    // 8192 assignments, +1.6% at 16384. GGML_CUDA_RP_ID_TILE=32|64 forces one.
    static const int rp_id_tile = [] { const char * e = getenv("GGML_CUDA_RP_ID_TILE"); return e ? atoi(e) : 0; }();
    static const bool rp_id_split = [] { const char * e = getenv("GGML_CUDA_RP_ID_SPLIT"); return e ? atoi(e) != 0 : true; }();
    static const int rp_id_tail_bn = [] { const char * e = getenv("GGML_CUDA_RP_ID_TAIL_BN"); return e ? atoi(e) : 32; }();
    const bool use_w32 = rp_id_tile == 32 ? true : rp_id_tile == 64 ? false : n_assign < BN_ID * ne02;

    switch (wtype) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4: {
            const bool is_mx = wtype == GGML_TYPE_MXFP4;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_MXFP4><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound; the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_MXFP4><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q4_0: {
            const bool is_iq4 = wtype == GGML_TYPE_IQ4_NL;
            // Split by default: full 128-wide tiles + narrow tail (16-wide or 32-wide via GGML_CUDA_RP_ID_TAIL_BN).
            const bool q4_split = rp_id_split && rp_id_tile == 0;
            const bool use_w16_tail = rp_id_tail_bn == 16;
            constexpr int BN_W16 = 16;
            if (use_w32 && !q4_split) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_iq4) {
                    mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_IQ4_NL><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                        ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                        (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                    mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q4_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                        ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                        (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else if (q4_split) {
                const int64_t max_full = n_assign / BN_ID;
                const int64_t tail_bn  = use_w16_tail ? BN_W16 : BN_W32;
                const int64_t max_tail = ne02 * (BN_ID / tail_bn);
                ggml_cuda_pool_alloc<int32_t>          off_f (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> meta_f(ctx.pool(), max_full > 0 ? max_full : 1);
                ggml_cuda_pool_alloc<int32_t>          off_t (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> meta_t(ctx.pool(), max_tail);
                if (max_full > 0) {
                    repack_tile_off<BN_ID, -BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), off_f.get(), meta_f.get(), ne02);
                    const dim3 grid_f((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_full, 1);
                    if (is_iq4) {
                        mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_IQ4_NL><<<grid_f, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                            w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                            ids_src1.get(), ids_dst.get(), expert_bounds.get(), off_f.get(), meta_f.get(),
                            (uint32_t) ne02, expert_stride, dst_s1);
                    } else {
                        mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q4_0><<<grid_f, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                            w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                            ids_src1.get(), ids_dst.get(), expert_bounds.get(), off_f.get(), meta_f.get(),
                            (uint32_t) ne02, expert_stride, dst_s1);
                    }
                }
                if (use_w16_tail) {
                    repack_tile_off<BN_W16, BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), off_t.get(), meta_t.get(), ne02);
                    const dim3 grid_t((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tail, 1);
                    if (is_iq4) {
                        mmq_gemm_repacked_w16<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_IQ4_NL><<<grid_t, dim3(16, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                            w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                            ids_src1.get(), ids_dst.get(), expert_bounds.get(), off_t.get(), meta_t.get(),
                            (uint32_t) ne02, expert_stride, dst_s1);
                    } else {
                        mmq_gemm_repacked_w16<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q4_0><<<grid_t, dim3(16, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                            w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                            ids_src1.get(), ids_dst.get(), expert_bounds.get(), off_t.get(), meta_t.get(),
                            (uint32_t) ne02, expert_stride, dst_s1);
                    }
                } else {
                    repack_tile_off<BN_W32, BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), off_t.get(), meta_t.get(), ne02);
                    const dim3 grid_t((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tail, 1);
                    if (is_iq4) {
                        mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_IQ4_NL><<<grid_t, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                            w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                            ids_src1.get(), ids_dst.get(), expert_bounds.get(), off_t.get(), meta_t.get(),
                            (uint32_t) ne02, expert_stride, dst_s1);
                    } else {
                        mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q4_0><<<grid_t, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                            w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                            ids_src1.get(), ids_dst.get(), expert_bounds.get(), off_t.get(), meta_t.get(),
                            (uint32_t) ne02, expert_stride, dst_s1);
                    }
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_iq4) {
                    mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_IQ4_NL><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                        ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                        (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                    mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q4_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                        w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                        ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                        (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_NVFP4: {
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_NVFP4><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_NVFP4><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
            }
        } break;
        case GGML_TYPE_Q4_1: {
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q4_1><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q4_1><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
            }
        } break;
        case GGML_TYPE_Q5_1: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q5_1><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q5_1><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_Q5_0: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q5_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q5_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_Q5_K: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q5_K><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q5_K><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_Q4_K: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q4_K><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q4_K><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        case GGML_TYPE_Q6_K: {
            const bool is_mx = true;
            if (use_w32) {
                const int64_t max_tiles_w32 = n_assign / BN_W32 + ne02;
                ggml_cuda_pool_alloc<int32_t>          tile_off_w32 (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta> tile_meta_w32(ctx.pool(), max_tiles_w32);
                repack_tile_off<BN_W32><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(), ne02);
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles_w32, 1);
                if (is_mx) {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q6_K><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked_w32<true, 1, MMQ_RP_Q8_NROW_LANES * 2, GGML_TYPE_Q8_0><<<grid, dim3(32, MMQ_RP_Q8_NROW_LANES * 2), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off_w32.get(), tile_meta_w32.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            } else {
                const int64_t max_tiles = n_assign / BN_ID + ne02;
                ggml_cuda_pool_alloc<int32_t>           tile_off (ctx.pool(), ne02 + 1);
                ggml_cuda_pool_alloc<repack_tile_meta>  tile_meta(ctx.pool(), max_tiles);
                repack_tile_off<BN_ID><<<1, 256, 0, stream>>>(expert_bounds.get(), tile_off.get(), tile_meta.get(), ne02);
                // Loose grid.y bound, the kernel's blockIdx.y >= tile_off[n_expert] guard skips slack.
                const dim3 grid((ne01 + MMQ_RP_Q8_BM - 1) / MMQ_RP_Q8_BM, max_tiles, 1);
                if (is_mx) {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q6_K><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                } else {
                mmq_gemm_repacked<true, MMQ_RP_Q8_TN, MMQ_RP_Q8_NROW_LANES, GGML_TYPE_Q8_0><<<grid, dim3(64, MMQ_RP_Q8_NROW_LANES), 0, stream>>>(
                    w, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), tile_off.get(), tile_meta.get(),
                    (uint32_t) ne02, expert_stride, dst_s1);
                }
            }
        } break;
        default: GGML_ABORT("unsupported repack type");
    }
}
// Fused MMV entry for repacked weights (MoE): single-token only, fuses the up
// and gate dot products (shared quantized input, shared expert lookup) plus
// optional biases and the GLU op.
// Dispatch: ggml_cuda_try_fuse `{op,op,GLU}` repack branch.
void ggml_cuda_mul_mat_id_vec_repacked_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    const ggml_type wtype = ggml_cuda_repack_store_type(src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(ids->nb[0]  == sizeof(int32_t));
    GGML_ASSERT(dst->nb[1]  == (size_t) dst->ne[0] * sizeof(float));
    GGML_ASSERT(dst->ne[3] == 1);
    // Narrow batches take the per-assignment mat-vec; wider ones never reach here.
    GGML_ASSERT(ggml_cuda_repack_mmv_fusion_width_ok(ids->ne[1], true, wtype));
    GGML_ASSERT(fusion != nullptr && fusion->gate != nullptr);
    GGML_ASSERT(fusion->gate->type == src0->type &&
                (wtype == GGML_TYPE_Q8_0 || wtype == GGML_TYPE_MXFP4 || wtype == GGML_TYPE_IQ4_NL || wtype == GGML_TYPE_Q4_0 || wtype == GGML_TYPE_Q6_K || wtype == GGML_TYPE_Q4_K || wtype == GGML_TYPE_Q5_K));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 == ne00);
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t n_assign      = n_expert_used * n_tokens;

    cudaStream_t stream = ctx.stream();

    const uint8_t * w;
    if (src0->view_src != nullptr && ggml_cuda_repack_tensor_supported(src0->view_src)) {
        w = repack_view_get_cached(src0, src0->view_src, stream);
    } else {
        w = (const uint8_t *) src0->data;
    }

    const ggml_tensor * gate = fusion->gate;
    const uint8_t * w_gate;
    if (gate->view_src != nullptr && ggml_cuda_repack_tensor_supported(gate->view_src)) {
        w_gate = repack_view_get_cached(gate, gate->view_src, stream);
    } else {
        w_gate = (const uint8_t *) gate->data;
    }

    // ADD_ID bias is [ne01, n_expert]; the kernel indexes it as expert*ne01 + row.
    const float * x_bias    = fusion->x_bias    ? (const float *) fusion->x_bias->data    : nullptr;
    const float * gate_bias = fusion->gate_bias ? (const float *) fusion->gate_bias->data : nullptr;

    const size_t   expert_stride = repack_gcn_nbytes(wtype, ne00, ne01);
    const uint32_t dst_s1        = dst->nb[1] / sizeof(float);
    const int64_t  ne10_padded   = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t  x_stride      = ne10_padded / QK8_1;
    const int64_t  n_cols        = src1->ne[1] * src1->ne[2];
    const int64_t  s11           = src1->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<block_q8_1> src1_q8_1_own;
    block_q8_1 * src1_q8_1_d = repack_quantize_src1_q8_1(ctx, src0, src1, ne10,
        ne10_padded, s11, s11 * n_cols, s11 * n_cols, n_cols, 1, 1,
        (size_t) (n_cols * x_stride), src1_q8_1_own, stream);

    // Eight rows per block, four waves, 32 lanes to a row. Seven geometries
    // were traced at decode and lane width dominates: a 1024-thread workgroup
    // is 16 waves, 4 per SIMD, which caps registers at 64 per lane, and fusion
    // doubles the live weight state. Against up and gate as separate kernels,
    // MoE mat-vec time per token:
    //   <64,16,16> 1024thr  +3.5%      <16,16,64> 1024thr  -6.2%
    //   < 8, 2,16>  128thr -10.1%      < 8, 4,32>  256thr -15.9%
    if (n_tokens > 1) {
        // Narrow batch: one fused mat-vec per assignment in a single launch,
        // routed exactly as the unfused narrow path routes it.
        ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_assign);
        ggml_cuda_pool_alloc<int32_t> ids_dst (ctx.pool(), n_assign);
        ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);
        const int si1  = ids->nb[1] / sizeof(int32_t);
        const int sis1 = src1->nb[2] / src1->nb[1];
        ggml_cuda_launch_mm_ids_helper(ctx.pool(), (const int32_t *) ids->data,
            ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, n_tokens, n_expert_used, src1->ne[1], si1, sis1, false, stream);
        CUDA_CHECK(cudaGetLastError());

        const dim3 grid_nc((ne01 + 3) / 4, (unsigned) n_assign, 1);
        // One row per lane, four waves. Two rows per lane costs a spill and
        // drops occupancy from 6 to 4 once the gate matrix shares the loop.
        switch (wtype) {
            case GGML_TYPE_Q8_0:
                mul_mat_vec_repacked_id1_fused<4, 4, 1><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_MXFP4:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_MXFP4><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_IQ4_NL:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_IQ4_NL><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_Q4_0:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_Q4_0><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_Q5_K:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_Q5_K><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_Q4_K:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_Q4_K><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            case GGML_TYPE_Q6_K:
                mul_mat_vec_repacked_id1_fused<4, 4, 1, GGML_TYPE_Q6_K><<<grid_nc, 256, 0, stream>>>(
                    w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
                    ids_src1.get(), ids_dst.get(), expert_bounds.get(), (uint32_t) ne02,
                    expert_stride, (uint32_t) x_stride, dst_s1,
                    w_gate, x_bias, gate_bias, fusion->glu_op);
                break;
            default: GGML_ABORT("unsupported repack type");
        }
        return;
    }

    const dim3 grid((ne01 + 7) / 8, (unsigned) n_assign, 1);
    if (wtype == GGML_TYPE_MXFP4) {
        mul_mat_vec_rp<GGML_TYPE_MXFP4, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    if (wtype == GGML_TYPE_IQ4_NL) {
        mul_mat_vec_rp<GGML_TYPE_IQ4_NL, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    if (wtype == GGML_TYPE_Q5_K) {
        mul_mat_vec_rp<GGML_TYPE_Q5_K, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    if (wtype == GGML_TYPE_Q4_K) {
        mul_mat_vec_rp<GGML_TYPE_Q4_K, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    if (wtype == GGML_TYPE_Q6_K) {
        mul_mat_vec_rp<GGML_TYPE_Q6_K, 8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
            w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
            (const int32_t *) ids->data, (uint32_t) src1->ne[1], expert_stride,
            (uint32_t) x_stride, dst_s1, w_gate, x_bias, gate_bias, fusion->glu_op);
        return;
    }
    mul_mat_vec_q8_0_repacked<8, 4, true, 32, true><<<grid, 256, 0, stream>>>(
        w, src1_q8_1_d, (float *) dst->data, (uint32_t) ne00, (uint32_t) ne01,
        (const int32_t *) ids->data, nullptr, nullptr,
        (uint32_t) ne02, (uint32_t) src1->ne[1], expert_stride,
        (uint32_t) x_stride, dst_s1,
        w_gate, x_bias, gate_bias, fusion->glu_op);
}

// Fused MoE prefill up+gate+SwiGLU/GeGLU GEMM (expanded LDS, zero inner unpack, shared cached D4 activations).
void ggml_cuda_mul_mat_id_repacked_glu(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up, const ggml_tensor * w_gate, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, int act) {
    const ggml_type wtype = ggml_cuda_repack_store_type(w_up->type);
    GGML_ASSERT(wtype == ggml_cuda_repack_store_type(w_gate->type));
    GGML_ASSERT(wtype == GGML_TYPE_Q4_0 || wtype == GGML_TYPE_IQ4_NL || wtype == GGML_TYPE_Q8_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);

    const int64_t ne00 = w_up->ne[0];
    const int64_t ne01 = w_up->ne[1];
    const int64_t ne02 = w_up->ne[2];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 == ne00);
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = ids->ne[1];
    const int64_t n_assign      = n_expert_used * n_tokens;

    cudaStream_t stream = ctx.stream();
    const uint8_t * wu = (w_up->view_src != nullptr && ggml_cuda_repack_tensor_supported(w_up->view_src))
        ? repack_view_get_cached(w_up, w_up->view_src, stream) : (const uint8_t *) w_up->data;
    const uint8_t * wg = (w_gate->view_src != nullptr && ggml_cuda_repack_tensor_supported(w_gate->view_src))
        ? repack_view_get_cached(w_gate, w_gate->view_src, stream) : (const uint8_t *) w_gate->data;

    float * dst_d = (float *) dst->data;
    const size_t   expert_stride = repack_gcn_nbytes(wtype, ne00, ne01);
    const uint32_t dst_s1        = dst->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<int32_t> ids_src1_own, ids_dst_own, expert_bounds_own;
    int32_t * ids_src1_p = nullptr;
    int32_t * ids_dst_p  = nullptr;
    int32_t * bounds_p   = nullptr;
    const int si1  = ids->nb[1] / sizeof(int32_t);
    const int sis1 = src1->nb[2] / src1->nb[1];
    repack_get_moe_ids_routing(ctx, ids, ne02, n_tokens, n_expert_used, src1->ne[1], si1, sis1,
        ids_src1_own, ids_dst_own, expert_bounds_own, ids_src1_p, ids_dst_p, bounds_p, stream);

    const int64_t   ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const uint64_t  n_groups    = (uint64_t) ne10_padded / (4 * QK8_1);
    const ggml_type q_type      = (wtype == GGML_TYPE_Q4_0) ? GGML_TYPE_IQ4_NL : wtype;
    const int64_t   n_cols      = src1->ne[1] * src1->ne[2];
    const int64_t   s11         = src1->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<char> src1_q8_1_own;
    const block_q8_1 * xq = nullptr;
    block_q8_1_mmq_h * cached = repack_try_quantize_src1_mmq_cached(
        ctx, src1, q_type, ne10, ne10_padded, s11, s11 * n_cols, s11 * n_cols, n_cols, 1, 1, n_groups, stream);
    if (cached != nullptr) {
        xq = reinterpret_cast<const block_q8_1 *>(cached);
    } else {
        src1_q8_1_own.alloc(ctx.pool(), (size_t) n_cols * n_groups * sizeof(block_q8_1_mmq_h));
        quantize_mmq_q8_1_cuda((const float *) src1->data, GGML_TYPE_F32, nullptr, src1_q8_1_own.get(),
            q_type, ne10, s11, s11 * n_cols, s11 * n_cols, ne10_padded, n_cols, 1, 1, stream);
        xq = reinterpret_cast<const block_q8_1 *>(src1_q8_1_own.get());
    }

    constexpr int BN_FULL = 128;
    constexpr int BN_TAIL = 32;
    const int64_t max_full = n_assign / BN_FULL;
    const int64_t max_tail = ne02 * (BN_FULL / BN_TAIL);
    ggml_cuda_pool_alloc<int32_t>          off_f (ctx.pool(), ne02 + 1);
    ggml_cuda_pool_alloc<repack_tile_meta> meta_f(ctx.pool(), max_full > 0 ? max_full : 1);
    ggml_cuda_pool_alloc<int32_t>          off_t (ctx.pool(), ne02 + 1);
    ggml_cuda_pool_alloc<repack_tile_meta> meta_t(ctx.pool(), max_tail);

#define LAUNCH_ID_GLU_T(WT_) \
    if (max_full > 0) { \
        repack_tile_off<BN_FULL, -BN_FULL><<<1, 256, 0, stream>>>(bounds_p, off_f.get(), meta_f.get(), ne02); \
        const dim3 grid_f((ne01 + 31) / 32, max_full, 1); \
        mmq_gemm_repacked_glu<true, 64, 2, 4, WT_><<<grid_f, dim3(64, 4), 0, stream>>>( \
            wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols, \
            ids_src1_p, ids_dst_p, bounds_p, off_f.get(), meta_f.get(), \
            (uint32_t) ne02, expert_stride, dst_s1, 0, act); \
    } \
    repack_tile_off<BN_TAIL, BN_FULL><<<1, 256, 0, stream>>>(bounds_p, off_t.get(), meta_t.get(), ne02); \
    { \
        const dim3 grid_t((ne01 + 31) / 32, max_tail, 1); \
        mmq_gemm_repacked_glu<true, 32, 1, 8, WT_><<<grid_t, dim3(32, 8), 0, stream>>>( \
            wu, wg, xq, dst_d, (uint32_t) ne00, (uint32_t) ne01, (uint32_t) n_cols, \
            ids_src1_p, ids_dst_p, bounds_p, off_t.get(), meta_t.get(), \
            (uint32_t) ne02, expert_stride, dst_s1, 0, act); \
    }

    if (wtype == GGML_TYPE_Q4_0)        { LAUNCH_ID_GLU_T(GGML_TYPE_Q4_0) }
    else if (wtype == GGML_TYPE_IQ4_NL) { LAUNCH_ID_GLU_T(GGML_TYPE_IQ4_NL) }
    else                                { LAUNCH_ID_GLU_T(GGML_TYPE_Q8_0) }
#undef LAUNCH_ID_GLU_T
}
