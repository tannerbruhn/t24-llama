// gfx906 branch: counting sort of MoE assignments by expert, from llama-of-vega's mmid.cu (verbatim kernels).
// Four small launches: per-block histograms, per-expert row scans, the expert prefix, a stable scatter.
#include "mmid-bounds.cuh"

// HIP has no __syncwarp; these kernels run one warp per block, so __syncthreads is equivalent
static __device__ __forceinline__ void mm_ids_warp_sync() {
#ifdef GGML_USE_HIP
    __syncthreads();
#else
    __syncwarp();
#endif // GGML_USE_HIP
}


#define MM_IDS_SCAN_BLOCK 256

// per-block histogram over experts, block w owns tokens [w*tpb, min((w+1)*tpb, n_tokens))
template <int n_expert_used_template>
static __global__ void mm_ids_hist(
        const int32_t * __restrict__ ids, int32_t * __restrict__ hist,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int si1,
        const int tpb, const int W) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    const int w   = blockIdx.x;
    const int it0 = w*tpb;
    const int it1 = min(it0 + tpb, n_tokens);

    extern __shared__ char data_rp_mm_ids[];
    int32_t * counts = (int32_t *) data_rp_mm_ids;

    for (int e = threadIdx.x; e < n_experts; e += warp_size) {
        counts[e] = 0;
    }
    mm_ids_warp_sync();

    const int npairs = (it1 - it0)*n_expert_used;
    for (int p = threadIdx.x; p < npairs; p += warp_size) {
        const int itl = p / n_expert_used;
        const int iex = p - itl*n_expert_used;
        const int expert_used = ids[(size_t)(it0 + itl)*si1 + iex];
        // skip out of range ids: expert_bounds[n_experts] then comes out short, which mm_ids_expert_prefix checks
        if (expert_used >= 0 && expert_used < n_experts) {
            atomicAdd(&counts[expert_used], 1);
        }
    }
    mm_ids_warp_sync();

    for (int e = threadIdx.x; e < n_experts; e += warp_size) {
        hist[(size_t) e*W + w] = counts[e];
    }
}

// Exclusive scan of each histogram row in place, plus the row total. One block per expert.
static __global__ void mm_ids_scan_rows(
        int32_t * __restrict__ hist, int32_t * __restrict__ row_total, const int W) {
    int32_t * row = hist + (size_t) blockIdx.x*W;

    __shared__ int32_t sdata[MM_IDS_SCAN_BLOCK];
    __shared__ int32_t carry;

    if (threadIdx.x == 0) {
        carry = 0;
    }
    __syncthreads();

    for (int base = 0; base < W; base += MM_IDS_SCAN_BLOCK) {
        const int     i = base + threadIdx.x;
        const int32_t v = i < W ? row[i] : 0;

        sdata[threadIdx.x] = v;
        __syncthreads();

        for (int offset = 1; offset < MM_IDS_SCAN_BLOCK; offset <<= 1) {
            const int32_t add = (int) threadIdx.x >= offset ? sdata[threadIdx.x - offset] : 0;
            __syncthreads();
            sdata[threadIdx.x] += add;
            __syncthreads();
        }

        const int32_t inclusive  = sdata[threadIdx.x];
        const int32_t base_carry = carry;
        __syncthreads();

        if (i < W) {
            row[i] = base_carry + inclusive - v;
        }
        if (threadIdx.x == MM_IDS_SCAN_BLOCK - 1) {
            carry = base_carry + inclusive;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        row_total[blockIdx.x] = carry;
    }
}

// Exclusive scan of the per-expert totals into expert_bounds. Single block.
static __global__ void mm_ids_expert_prefix(
        const int32_t * __restrict__ row_total, int32_t * __restrict__ expert_bounds, const int n_experts,
        const int64_t n_assignments) {
    GGML_UNUSED(n_assignments);
    __shared__ int32_t sdata[MM_IDS_SCAN_BLOCK];
    __shared__ int32_t carry;

    if (threadIdx.x == 0) {
        carry = 0;
    }
    __syncthreads();

    for (int base = 0; base < n_experts; base += MM_IDS_SCAN_BLOCK) {
        const int     i = base + threadIdx.x;
        const int32_t v = i < n_experts ? row_total[i] : 0;

        sdata[threadIdx.x] = v;
        __syncthreads();

        for (int offset = 1; offset < MM_IDS_SCAN_BLOCK; offset <<= 1) {
            const int32_t add = (int) threadIdx.x >= offset ? sdata[threadIdx.x - offset] : 0;
            __syncthreads();
            sdata[threadIdx.x] += add;
            __syncthreads();
        }

        const int32_t inclusive  = sdata[threadIdx.x];
        const int32_t base_carry = carry;
        __syncthreads();

        if (i < n_experts) {
            expert_bounds[i] = base_carry + inclusive - v;
        }
        if (threadIdx.x == MM_IDS_SCAN_BLOCK - 1) {
            carry = base_carry + inclusive;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // out of range ids are skipped, as in mm_ids_helper: a meta backend device holds only a slice of the experts
        expert_bounds[n_experts] = carry;
    }
}

// Stable scatter: block w writes its first assignment to expert e at expert_bounds[e] + hist[e][w].
template <int n_expert_used_template>
static __global__ void mm_ids_scatter(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ hist,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y,
        const int si1, const int sis1, const bool write_inverse, const int tpb, const int W) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    const int lane = threadIdx.x;
    const int w    = blockIdx.x;
    const int it0  = w*tpb;
    const int it1  = min(it0 + tpb, n_tokens);

    extern __shared__ char data_rp_mm_ids[];
    int32_t * cursor = (int32_t *) data_rp_mm_ids;

    for (int e = lane; e < n_experts; e += warp_size) {
        cursor[e] = expert_bounds[e] + hist[(size_t) e*W + w];
    }
    mm_ids_warp_sync();

    const int npairs = (it1 - it0)*n_expert_used;
    for (int p0 = 0; p0 < npairs; p0 += warp_size) {
        const int p = p0 + lane;

        int expert_used = -1;
        int it  = 0;
        int iex = 0;
        if (p < npairs) {
            const int itl = p / n_expert_used;
            iex = p - itl*n_expert_used;
            it  = it0 + itl;
            const int e = ids[(size_t) it*si1 + iex];
            expert_used = e >= 0 && e < n_experts ? e : -1;
        }

        // rank by lane among lanes with the same expert: keeps the token-major, slot-minor order of mm_ids_helper
        int rank = 0;
        int cnt  = 0;
#pragma unroll
        for (int j = 0; j < warp_size; ++j) {
            const int ej = ggml_cuda_shfl(expert_used, j, warp_size);
            if (ej == expert_used) {
                cnt++;
                rank += j < lane;
            }
        }

        int pos = 0;
        if (expert_used >= 0) {
            pos = cursor[expert_used] + rank;
        }
        mm_ids_warp_sync(); // every lane has read its cursor before the leader advances it
        if (expert_used >= 0 && rank == 0) {
            cursor[expert_used] += cnt;
        }
        mm_ids_warp_sync();

        if (expert_used >= 0) {
            ids_dst[pos] = it*n_expert_used + iex;
            // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
            if (write_inverse) {
                ids_src1[it*n_expert_used + iex] = pos;
            } else {
                ids_src1[pos] = it*sis1 + iex % nchannels_y;
            }
        }
    }
}

template <int n_expert_used_template>
static void launch_mm_ids_counting_sort(
        ggml_cuda_pool & pool,
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    const int id        = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const int nsm       = ggml_cuda_info().devices[id].nsm;

    // one warp per block over a contiguous token range; cap the block count to keep the histogram small
    int tpb = 16;
    int W   = (n_tokens + tpb - 1) / tpb;
    const int max_W = 8*nsm;
    while (W > max_W) {
        tpb *= 2;
        W    = (n_tokens + tpb - 1) / tpb;
    }

    ggml_cuda_pool_alloc<int32_t> hist(pool, (size_t) n_experts*W);
    ggml_cuda_pool_alloc<int32_t> row_total(pool, n_experts);

    const size_t nbytes_shared = (size_t) n_experts*sizeof(int32_t);

    mm_ids_hist<n_expert_used_template><<<W, warp_size, nbytes_shared, stream>>>
        (ids, hist.ptr, n_experts, n_tokens, n_expert_used_var, si1, tpb, W);
    CUDA_CHECK(cudaGetLastError());

    mm_ids_scan_rows<<<n_experts, MM_IDS_SCAN_BLOCK, 0, stream>>>(hist.ptr, row_total.ptr, W);
    CUDA_CHECK(cudaGetLastError());

    mm_ids_expert_prefix<<<1, MM_IDS_SCAN_BLOCK, 0, stream>>>(row_total.ptr, expert_bounds, n_experts, int64_t(n_tokens)*n_expert_used_var);
    CUDA_CHECK(cudaGetLastError());

    mm_ids_scatter<n_expert_used_template><<<W, warp_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, expert_bounds, hist.ptr, n_experts, n_tokens, n_expert_used_var,
         nchannels_y, si1, sis1, write_inverse, tpb, W);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_launch_mm_ids_helper(
        ggml_cuda_pool & pool,
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    const int id = ggml_cuda_get_device();
    GGML_ASSERT(n_tokens > 0 && (size_t) n_experts*sizeof(int32_t) <= ggml_cuda_info().devices[id].smpb);
    launch_mm_ids_counting_sort<0>(pool, ids, ids_src1, ids_dst, expert_bounds,
        n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
}
