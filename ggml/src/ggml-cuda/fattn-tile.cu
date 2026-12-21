#include "common.cuh"
#include "fattn-tile.cuh"
#include "fattn-gqa-wave64.cuh"

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_tile_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 40,  40, type_K, type_V>(ctx, dst);
        } break;
        case  64: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 64,  64, type_K, type_V>(ctx, dst);
        } break;
        case  72: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 72,  72, type_K, type_V>(ctx, dst);
        } break;
        case  80: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 80,  80, type_K, type_V>(ctx, dst);
        } break;
        case  96: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 96,  96, type_K, type_V>(ctx, dst);
        } break;
        case 112: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<112, 112, type_K, type_V>(ctx, dst);
        } break;
        case 128: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<128, 128, type_K, type_V>(ctx, dst);
        } break;
        case 192: {
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_tile_case<192, 128, type_K, type_V>(ctx, dst);
        } break;
        case 256: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<256, 256, type_K, type_V>(ctx, dst);
        } break;
        case 320: {
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_tile_case<320, 256, type_K, type_V>(ctx, dst);
        } break;
        case 512: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<512, 512, type_K, type_V>(ctx, dst);
        } break;
        case 576: {
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_tile_case<576, 512, type_K, type_V>(ctx, dst);
        } break;
        default:
            GGML_ABORT("Unsupported head size");
    }
}

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

#if defined(GGML_USE_HIP)
    // GCN: zero-LDS, zero-barrier, pure-DPP wave64 GQA decode path for Q4_0 / Q8_0 / F16 KV.
    if (ggml_cuda_fattn_gqa_wave64_try(ctx, dst)) {
        return;
    }

    // GCN: native Q8_0 / Q4_0 KV tile path (dequantize in-register during LDS tile load) so GQA-grouped
    // decode and small-batch verify read quantized KV caches directly with zero FP16 scratch conversion.
    // Large prefill batches (Q->ne[1] > qkv_max_q) keep the 1x F16 conversion path which reuses F16 across all Q tiles.
    static const bool qkv_tile = [] { const char * e = getenv("GGML_CUDA_FA_QKV_TILE"); return e == nullptr || atoi(e) != 0; }();
    static const int qkv_max_q = [] { const char * e = getenv("GGML_CUDA_FA_QKV_TILE_MAX_Q"); return e ? atoi(e) : 8; }();
    const ggml_tensor * Q = dst->src[0];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (qkv_tile && GGML_CUDA_CC_IS_GCN(cc) && Q->ne[1] <= qkv_max_q && K->ne[0] == V->ne[0] &&
            (K->ne[0] == 64 || K->ne[0] == 128 || K->ne[0] == 256)) {
        if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
            switch (K->ne[0]) {
                case  64: ggml_cuda_flash_attn_ext_tile_case< 64,  64, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst); return;
                case 128: ggml_cuda_flash_attn_ext_tile_case<128, 128, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst); return;
                case 256: ggml_cuda_flash_attn_ext_tile_case<256, 256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst); return;
            }
        }
        if (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) {
            switch (K->ne[0]) {
                case  64: ggml_cuda_flash_attn_ext_tile_case< 64,  64, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst); return;
                case 128: ggml_cuda_flash_attn_ext_tile_case<128, 128, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst); return;
                case 256: ggml_cuda_flash_attn_ext_tile_case<256, 256, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst); return;
            }
        }
    }
#endif

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}
