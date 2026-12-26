# t24-llama — AMD Radeon Instinct MI50 / MI60 (`gfx906`) Edition

`t24-llama` is a `llama.cpp` fork by **t24 lab** ([@t24_lab](https://x.com/t24_lab)) tuned specifically for AMD Vega 20 (`gfx906`: Radeon Instinct MI50 32 GB / 16 GB, MI60, Radeon VII).

Every optimization is guarded by runtime `gfx906` / GCN checks, keeps standard GGUF file compatibility, and maintains upstream accuracy (verified via KLD against stock `llama.cpp` on WikiText-2 and non-wiki text).

For turnkey MI50 hardware setup, `200 W / -50 mV` undervolt scripts, model recipes, and reproducible benchmarks, see **[mi50-llm-recipes](https://github.com/tannerbruhn/mi50-llm-recipes)**.

---

## Headline Performance (MI50 32 GB, `200 W / -50 mV`, `q4_0` KV, FlashAttention On)

Measured on a single AMD Radeon Instinct MI50 32 GB (`gfx906`) with TheRock ROCm 10.3 (`rocm-sdk-device-gfx906`) on Linux 7.0. All decode/prefill numbers are from `llama-bench` (`-fa 1 -ctk q4_0 -ctv q4_0`); served MTP numbers are from `llama-server -c 16384` with MTP speculative depth 3.

### Flagship 32 GB Models

| Model | Quant | Context | Stock `llama.cpp` | `sixvolts/furnace` | **`t24-llama` (raw)** | **`t24-llama` (MTP d3)** | Gain vs Stock | Gain vs `furnace` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** ([HF](https://huggingface.co/tanman24/Qwen4-35B-A3B-GPTQ-Q4_0-GGUF)) | `GPTQ-Q4_0` (`4.50 bpw`) | `d0` | `59.5 t/s` | `34.9 t/s`* | **`100.9 t/s`** | **`130.9 t/s`** *(code)* | **`+69.5%`** | — |
| **Qwen4-35B-A3B** | `GPTQ-Q4_0` (`4.50 bpw`) | `d8192` | `58.9 t/s` | `67.8 t/s` | **`92.3 t/s`** | — | **`+56.7%`** | **`+36.2%`** |
| **Qwen4-35B-A3B** | `GPTQ-Q4_0` (`4.50 bpw`) | `d32768` | — | — | **`86.3 t/s`** | — | — | — |
| **Qwen3.8-27B** ([HF](https://huggingface.co/tanman24/Qwen3.8-27B-W3P2-GGUF)) | `W3P2-g64` (`3.25 bpw`) | `d0` | `27.3 t/s` *(Q4_0)* | `35.1 t/s` *(Q4_0)* | **`41.2 t/s`** | **`56.8 t/s`** *(code)* | **`+51.1%`** | **`+17.5%`** |
| **Qwen3.8-27B** | `W3P2-g64` (`3.25 bpw`) | `d8192` | — | — | **`40.2 t/s`** | — | — | — |
| **Qwen3.8-27B** | `W3P2-g64` (`3.25 bpw`) | `d32768` | — | — | **`38.2 t/s`** | — | — | — |

*\*`furnace` hit a cold-cache / launch anomaly at `d0` on Qwen4-35B-A3B (`34.9 t/s`); `d8192` (`67.8 t/s`) is the fair steady-state comparison (`+36.2%`).*

- **Qwen4-35B-A3B** uses the exact same GGUF file across all three engines (`100%` inference-engine speedup, plus `-35%` KLD / `-0.381` Wiki PPL from our FP32 GPTQ `Q4_0` weights).
- **Qwen3.8-27B** combines `t24-llama` engine optimizations (`37.6 t/s` on `Q4_0`) with our `3.25 bpw` `W3P2-g64` 3-bit planar weight format (`41.2 t/s`, `+8.5%` faster than our own `Q4_0` at `-28%` weight traffic, packed inside standard `IQ4_NL` GGUF tensors).
- **Reference models (`200–225 W`):** `Qwen3-30B-A3B Q4_0` reaches **`158–162 t/s`** (`d0`, `q8_0` KV) and **`135 t/s`** (`d8192`); `Qwen3-8B W3P2-row` (`3.00 bpw`) reaches **`140 t/s`** (`d0`).

---

## What Changed for `gfx906`

All engine work lives in `ggml/src/ggml-cuda/` (plus metadata loading in `src/llama-model.cpp`):

1. **HBM2-Dealiased Weight Repack & Planar Mat-Vec (`q8_repack/`)**
   - Repacks `Q4_0`, `Q4_1`, `Q8_0`, `Q6_K`, and `IQ4_NL` weights at upload into power-of-two de-aliased row-local layouts for Vega 20's 4096-bit HBM2 bus (`1 TB/s` peak), with streaming low-RAM upload (works on 16 GB hosts).
   - Native canonical `Q4_K` and `Q5_K` mat-vec kernels with warp header shuffles (zero repack overhead).
   - Exact integer `-8` correction for `Q4_0`, DPP warp reductions, and `0`-byte private scratch (`SCRATCH=0`) verified across all kernels.

2. **`W3P2` 3-Bit Planar Engine (`3.00` / `3.25 bpw`, Zero Custom GGUF Enums)**
   - Automatically detects any standard `IQ4_NL` or `Q4_0` tensor whose nibbles use `<= 8` unique codebook entries (and uniform/per-64/per-32 scales) during weight upload, repacking in-place to `3 × uint4 / 128w` (`48 B / 128w`) + compact `fp16` scales.
   - Decodes 8-level non-linear LUT weights in 1 instruction using `gfx906` `v_perm_b32`, supporting single-token decode (`rp_mmv_w3p2`), `NC=2..8` speculative verify (`rp_mmv_w3p2_nc`), prefill GEMM (`w3p2_gemm_k`), and MoE (`rp_mmv_glu_id_w3p2_q_k`, `rp_mmv_down_red2_w3p2`).
   - Any `W3P2` GGUF remains 100% valid `IQ4_NL` for stock `llama.cpp`, CPU, and Vulkan.

3. **Decoupled Single-Wave64 GQA FlashAttention Decode (`fattn-gqa-wave64.cuh`)**
   - Native GCN `Q8_0` and `Q4_0` KV-cache FlashAttention with branchless `v_perm_b32` dequantization.
   - Stages `Q` in LDS (`0 Q VGPRs`), uses wave-uniform SGPR online softmax (`16×` fewer `v_exp_f32`), and overlaps `K`/`V` prefetches.
   - Fused Q/K RMSNorm + RoPE + KV-cache `set_rows`, plus fused FlashAttention combine → `o_proj` quantized activation cache.

4. **MoE & Hybrid-Architecture Mega-Fusions (`Qwen4-35B-A3B`, `Qwen3.8-27B`)**
   - Cuts `Qwen4-35B-A3B` per-token kernel launches by **-50.2%** (`1,801 → 896`): fused router + `topk_moe` (coherent L2 handoff), `W=8` pipelined fused MoE `gate+up+SwiGLU` → `rp_xcache`, collapsed MoE `down+weighted_sum+residual` (`LPR=16`), 4-slot quantized activation cache (`rp_xcache`), hyper-connection pre/post norm+quant fusions (`dsv4-hc.cu`), and a `98.8×` faster HIP radix `top-k` (`top-k.cu`).
   - `Qwen3.8-27B` Gated DeltaNet (GDN) decode fusions (`rp_gate_sigmoid_mul_q`, `rp_rms_norm_gated_silu_q`, mixed multi-mat grouping).

5. **Multi-Token Speculative Verify (`NC=2..8`) & Fused Prefill GLU GEMM**
   - LDS-tiled `NC=2..8` verify mat-vec (`rp_mmv_nc`) + 1-wave64 `__ballot64` MoE expert deduplication (`rp_mmv_id_dedup`), delivering **`+42%` to `+54%`** `ub=4..8` verify throughput for MTP and draft-model speculation.
   - Expanded-LDS fused `up+gate+SwiGLU/GeGLU` prefill GEMM (`mmq_gemm_repacked_glu`) for dense and MoE layers.

---

## Build (`gfx906` with AMD TheRock ROCm)

Standard distro ROCm packages often omit `gfx906` `rocBLAS` / device libraries. We build and test against **AMD TheRock ROCm 10.3** (`rocm-sdk-device-gfx906`).

```bash
# Activate your TheRock Python venv (see mi50-llm-recipes/setup/install-therock.sh)
source ~/therock-venv/bin/activate

export ROCM_PATH="$(rocm-sdk path --root)"
export HIP_PATH="${ROCM_PATH}"
export HIP_PLATFORM=amd
export HIP_DEVICE_LIB_PATH="${ROCM_PATH}/amdgcn/bitcode"
export CMAKE_HIP_ARCHITECTURES=gfx906
export ROCBLAS_USE_HIPBLASLT=0
export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/llvm/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib64:${ROCM_PATH}/llvm/lib:${LD_LIBRARY_PATH:-}"

HIP_FLAGS="--rocm-path=${ROCM_PATH} --rocm-device-lib-path=${ROCM_PATH}/amdgcn/bitcode -isystem ${ROCM_PATH}/include"

cmake -S . -B build-gfx906 \
  -DGGML_HIP=ON \
  -DGGML_HIP_GRAPHS=ON \
  -DGGML_HIP_NO_VMM=ON \
  -DAMDGPU_TARGETS=gfx906 \
  -DGPU_TARGETS=gfx906 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="${ROCM_PATH}/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="${ROCM_PATH}" \
  -DCMAKE_HIP_FLAGS="${HIP_FLAGS}" \
  -Dhip_DIR="${ROCM_PATH}/lib/cmake/hip" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_CXX_FLAGS="-O3 -isystem ${ROCM_PATH}/include" \
  -DLLAMA_CURL=OFF

cmake --build build-gfx906 --target llama-server llama-cli llama-bench llama-perplexity -j"$(nproc)"
```

---

## Runtime Usage & Environment Switches

No flags are required to enable the `gfx906` optimizations — repacking and `W3P2` detection happen automatically at model load (typically 2–5 seconds). On 16–32 GB host RAM systems, pass `--no-mmap` (`-lm none` in `llama-bench`) for ~30 GB models so the OS does not thrash page cache during upload.

Optional debugging / A/B switches (all enabled by default when beneficial):

| Variable | Effect |
|---|---|
| `GGML_CUDA_REPACK=0` | Disable `gfx906` weight repack & custom kernels (A/B against upstream in one binary) |
| `GGML_CUDA_RP_W3P2=0` | Disable automatic `W3P2` 3-bit planar packing/kernels (run standard `IQ4_NL` path) |
| `GGML_CUDA_QKV_REORDER=0` | Disable grouped single-token Q/K/V mat-vec dispatch |
| `GGML_CUDA_QKV_ROPE=0` | Disable fused Q/K RMSNorm + RoPE + KV-cache write |
| `GGML_CUDA_FA_GQA_PAD_MAX_Q=0` | Revert FlashAttention GQA work split for uneven ratios |

---

## License & Credits

`t24-llama` is distributed under the **MIT License** (see [LICENSE](LICENSE)), matching upstream `llama.cpp` and the community `gfx906` forks below:

- **Upstream engine:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License)
- **ROCm toolchain:** [AMD TheRock](https://github.com/ROCm/TheRock) for modern `gfx906` ROCm SDK builds
- **Community `gfx906` projects:** initial `q8_repack` weight-repack port adapted from `kinchahoy/llama-of-vega.cpp` (MIT License); benchmarking and architecture comparisons against `sixvolts/llamacpp-gfx906-furnace` (MIT) and `G0ldd1/ruby-gfx906` (MIT)
- **Model weights:** linked Hugging Face GGUFs are derivatives of `Qwen/Qwen4-35B-A3B` and `Qwen/Qwen3.8-27B` under the **Apache-2.0** license
