# llama.cpp-qsa-sidecar

> **Research Preview** — Clean patch series (`0001`–`0026`) on upstream [`ggml-org/llama.cpp` `b13004` (`a105b1924`)](https://github.com/ggml-org/llama.cpp/commit/a105b1924) adding **Qwen Sparse Attention (QSA)** ([arXiv:2608.30320](https://arxiv.org/abs/2608.30320)) and **DFly2** ([arXiv:2611.34776](https://arxiv.org/abs/2611.34776)) sidecar speculative decoding (`0001`–`0023` use strictly universal `ggml` ops; `0024`–`0026` add optional CUDA prefill kernels with automatic universal fallback on all other backends).
> **Honest status:** On a single V100 32GB, DFly2 delivers **1.46×–1.52×** over QSA baseline (`57.49 t/s` 8k avg, `48.60 t/s` 27.4k), and **DMTP** (DFly2 + MTP hybrid, [arXiv:2611.37561](https://arxiv.org/abs/2611.37561)) reaches **1.53×** (`57.96 t/s` 8k avg), while Qwen3.8's built-in **MTP** (`blk.64`, the 65th GGUF block / built-in 1L Multi-Token Prediction head) remains faster today (**1.68×–1.76×**, zero extra weights). Patch `0021` makes multi-token verify attend to every QSA-selected cell (lossless union): in a same-GPU A/B it gains `+2–4%` at 8k but costs DFly2 `n_max=3` `-8%` at 27.4k ([details](#patch-0021-ab-v100-gpu1-0020--0021)).
> **Why this repo exists:** It independently verifies that the DFly2 paper's **zero draft KV cache**, **zero draft prefill**, and **target KV + QSA Top-K sharing** work end-to-end in `llama.cpp` on Qwen3.8-27B (`qwen35` architecture: 48 Gated DeltaNet recurrent layers + 16 QSA full-attention layers), providing a clean research baseline.

- **Pre-converted GGUF sidecars (QSA indexer + DFly2):** [`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF)
- **Unmerged dense base GGUF source (for `-m` with `--qsa-indexer`):** [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
- **Checkpoints:** DFly2 BF16 Step 3100 [`higa2515/Qwen3.8-27B-QSA-DFly2`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2) · Merged QSA BF16 [`higa2515/Qwen3.8-27B-QSA-BF16`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16) · Merged QSA GGUF [`higa2515/Qwen3.8-27B-QSA-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF)
- **Upstream base & training code:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0) · QSA indexer training [`kuraneko1/qsa-indexer-forge`](https://github.com/kuraneko1/qsa-indexer-forge) · DFly2 drafter training [`kuraneko1/qsa-dfly2`](https://github.com/kuraneko1/qsa-dfly2)

## Patch Series (`0001`–`0026`, [`b13004` / `a105b1924`](https://github.com/ggml-org/llama.cpp/commit/a105b1924))

| Patch | Summary |
|---|---|
| `0001`–`0004` | Sidecar GGUF loader, QSA sparse attention for `qwen35` (48 Gated DeltaNet + 16 QSA full-attention layers), converter/docs/tests, `llama-bench --qsa-indexer` flag |
| `0005` | Single-token QSA `ggml_flash_attn_ext_rows` (`kv_rows`) path |
| `0006`–`0007` | DFly2 sidecar drafter (`IntraBlockCorrection`, target KV + QSA Top-K sharing) & MTP `kv_rows` fix |
| `0008`–`0009` | Online adaptive speculative controller, EOG guard, Hadamard Q/O rotation & F16 KV cast hoisting |
| `0010` | Universal `ggml` optimizations: GPU greedy `ggml_argmax` verify, static QSA Top-K union gather (`T=2..8`, `3,072`/`3,584` cells), 10-slot `gf_res_prev` bucketed by `n_tokens`, vertical `IntraBlockCorrection` fusion + `ggml_swiglu_split` |
| `0011` | MTP KV-only catch-up (`n_outputs==0`), MTP draft & verify pure-greedy single `ggml_argmax`, `is_synced` guard, `fused_kv_rows_batch` probe for Turing+/Vulkan/Metal, DFly2 `n_total` 256-align |
| `0012`–`0014` | QSA F32 `pool_mask`/2-tree sum & `Q8_0`/`F16` indexer (`qsa-indexer-v2-q8_0.gguf`, 55.7 MB), Qwen35 48L `ggml_swiglu_split` & `build_rs` guard, DFly2 load-time QKV (de-interleaved Q/Gate) + FFN Gate+Up + `corr_kv_blk` fusion & direct F16 mask |
| `0015`–`0019` | Per-slot small-batch `ggml_backend_sched` reuse & `n_kv` shrink hysteresis, smooth 2-regime `T<=4`/`T>=5` cost controller & global prefix selection, opt-in DMTP hybrid (`LLAMA_DFLY2_DMTP=1`), multi-seq QSA & DMA safety guards |
| `0020` | `build_qsa_sel` `live_pool` partial-block tail guard, `resolve_fused_ops` `found_op` Volta multi-seq guard, `encode()` `ev_layer_inp` sync, `pure_greedy` / `has_embd` / DMTP `-fa off` / `pending_h` / `llama-bench` `cstate` guards, `LLM_ARCH_DFLY2` `test-llama-archs` skip, `convert_qsa_indexer_to_gguf.py --outtype {f32,f16,q8_0}` + BF16/F16 inputs, in-tree `docs/qsa-sidecar.md` update |
| `0021` | Review fixes for [issues #21–#33](https://github.com/kuraneko1/llama.cpp-qsa-sidecar/issues?q=is%3Aissue): lossless `T=2..8` verify union (`T × n_sel` cells, `LLAMA_QSA_UNION_APPROX=1` opt-out), DFly2 transposed-V stride, seq/pos-validated DFly2 QSA row lookup & newest-2048-cell dense fallback, fused top-k mask & per-batch-shape `kv_rows` probes, CPU_REPACK-safe DFly2 weight reads, DMTP/MTP state in prompt cache / checkpoints / slot copies, effective-sampler-chain backend greedy, drafter/target validation |
| `0022` | Partial mitigation for [#34](https://github.com/kuraneko1/llama.cpp-qsa-sidecar/issues/34) (`src/` only, universal `ggml` ops): short-context bypass (`n_kv <= indexer_top_k` falls through to dense FA while keeping pooled cache updated), contiguous per-layer pooled-key cache (`blk_k`, skips `gather_pooled` when contiguous; opt-in `LLAMA_QSA_BLK_F16=1`), and `kv_rows` `all_top_live` fast path + 16-layer shared scratch tensors |
| `0023` | Compact QSA indexer cache (`-82.6%` indexer VRAM at 262k, `4,608 → 800.5 MiB`): drops unused 2nd pooled column from `mem_idx` (`indexer_kpool_row = 1`, skipping `pzero`/`ggml_concat`), stores `mem_idx` in `-ctk` precision (`Q8_0`/`F16`/`BF16`, opt-out `LLAMA_QSA_IDX_F32=1`), and defaults `blk_k` to `F16` (opt-out `LLAMA_QSA_BLK_F32=1`) so 262k QSA + DFly2 + DMTP fits on a single 32 GB GPU |
| `0024` | Volta SM70 sparse MMA F16 FlashAttention prefill (`192k` PP `416.69 → 726.02 t/s`, `+74.2%`, 7/7 256k Needle PASS) |
| `0025` | `ncols1=4, ncols2=8` sparse MMA prefill, OOM-safe 64 MiB coalesced VMM growth, prefill `output_qsa_sel` skip (`n_outputs == 0`), and `LLAMA_QSA_INDEXER_FP32=0` opt-out (`256k` PP `705.97 → 755.60 t/s`, `+7.0%`) |
| `0026` | Direct block-ID QSA sparse attention (`qsa-attn.cu`, `dp4a` default ON) + chunked GPU-computed `pool_mask` (`<= 64 MiB` chunks): eliminates `[n_kv, n_tokens]` dense mask scatter/scan and 256 MB/ubatch PCIe `pool_mask` upload, cutting 262k `graph_reserve` compute buffer **`2,013.6 → 306.6 MiB` (`-84.8%`)**, 256k VRAM **`32,124 → 28,928 MiB` (`-3.1 GiB`)**, and `32k → 256k` PP decay from `-14.2%` to **`-10.7%`** (`192k`: `794.42 t/s`, `256k`: `771.53 t/s`) |

## Apply & Build

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout a105b1924
git -c user.name="qsa-sidecar" -c user.email="noreply@example.com" am /path/to/llama.cpp-qsa-sidecar/patches/*.patch

cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build --target llama-server llama-cli llama-bench llama-quantize test-qsa-sidecar -j
```

*(Any `llama.cpp` backend—CUDA, Vulkan, Metal, ROCm, CPU—builds cleanly; CUDA-only prefill kernels in `0024`–`0026` are gated behind `GGML_CUDA` and fall back automatically to universal `ggml` ops on non-CUDA backends.)*

> **Files created inside the patched `llama.cpp` tree after `git am`:**
> `docs/qsa-sidecar.md` (in-tree architecture, format, and C API reference), `convert_qsa_indexer_to_gguf.py` (`--outtype {f32,f16,q8_0}`), `convert_dfly2_to_gguf.py`, and `scripts/qsa-strip-indexer.py` live inside the patched `llama.cpp` directory (not in this patch-only repository).

## Run

> **Requirements & Base GGUF Note:** `>= 24 GB` VRAM (`Q4_K_M` base + `1.26 GB` DFly2 + `55.7 MB` QSA indexer + 40k `q8_0` KV cache). Pass an **unmerged dense `Qwen3.8-27B` GGUF** (e.g. from [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), or a merged GGUF stripped via `scripts/qsa-strip-indexer.py`) to `-m` when using `--qsa-indexer`; passing a merged QSA GGUF together with `--qsa-indexer` is rejected at load time.
> **Warning (`blk.64` / `--drop-nextn`):** If stripping a merged QSA GGUF with `scripts/qsa-strip-indexer.py`, **do NOT pass `--drop-nextn`** if you plan to use Built-in MTP (`--spec-type draft-mtp`) or DMTP (`LLAMA_DFLY2_DMTP=1`), as `--drop-nextn` removes `blk.64` (the 65th GGUF block containing the built-in 1L MTP head).
> **Why `-np 1`:** Running a single active sequence slot (`-np 1`) keeps single-token `kv_rows` decode and multi-token (`T=2..8`) QSA Top-K union verification active on every step without multi-slot KV partitioning.

```bash
# 1) QSA + DFly2 (zero draft KV, zero draft prefill)
./build/bin/llama-server -m Qwen3.8-27B-Q4_K_M.gguf \
  --qsa-indexer qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-dfly2 -md dfly2-p6c-Q4_K_M.gguf -ngld 99 \
  --spec-draft-n-max 3 -c 40960 -ctk q8_0 -ctv q8_0 -ngl 99 -np 1 -fa 1

# 2) QSA + Built-in MTP (blk.64, fastest today, zero extra weights)
./build/bin/llama-server -m Qwen3.8-27B-Q4_K_M.gguf \
  --qsa-indexer qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -c 40960 -ctk q8_0 -ctv q8_0 -ngl 99 -np 1 -fa 1

# 3) Opt-in DMTP hybrid (DFly2 + MTP hybrid: blk.64 MTP drafts slot 1 + DFly2 drafts slots 2..N; Patches 0017–0020)
LLAMA_DFLY2_DMTP=1 ./build/bin/llama-server -m Qwen3.8-27B-Q4_K_M.gguf \
  --qsa-indexer qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-dfly2 -md dfly2-p6c-Q4_K_M.gguf -ngld 99 \
  --spec-draft-n-max 3 -c 40960 -ctk q8_0 -ctv q8_0 -ngl 99 -np 1 -fa 1
```

### Runtime Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `LLAMA_ARG_QSA_INDEXER` | *(unset)* | Path to QSA indexer sidecar GGUF (equivalent to `--qsa-indexer`; comma-separated list supported in `llama-bench`) |
| `LLAMA_KV_ROWS_DISABLE` | `0` | Set to `1` (non-zero) to disable single-token `ggml_flash_attn_ext_rows` (`kv_rows`) and fall back to full-mask attention (`0` keeps `kv_rows` enabled) |
| `LLAMA_QSA_BLK_F32` | `0` | Set to `1` (or `LLAMA_QSA_BLK_F16=0`) to force the contiguous QSA pooled-key cache (`blk_k`) back to `F32` instead of default `F16` |
| `LLAMA_QSA_IDX_F32` | `0` | Set to `1` to force the per-token QSA indexer key cache (`mem_idx`) back to `F32` instead of following `-ctk` (`Q8_0`/`F16`/`BF16`) |
| `LLAMA_QSA_UNION_VERIFY` | `1` | Static Top-K union gather for single-sequence QSA verify `T=2..8` (`0` to fall back to full-context mask) |
| `LLAMA_QSA_UNION_K` | `0 (auto)` | Union cell capacity, padded to 256. Default (exact) mode uses at least `T × n_sel` cells (`8,448` at `T=4`) and falls back to the full-context mask when `n_kv < 3 × capacity`; with `LLAMA_QSA_UNION_APPROX=1` the default is `3072` (`T<=4`) / `3584` (`T=5..8`) |
| `LLAMA_QSA_UNION_APPROX` | `0` | Set to `1` to restore the capped `0010`–`0020` union (faster at long context, but cells selected only by later verify tokens can be dropped, which can change greedy output) |
| `LLAMA_SPEC_BACKEND_GREEDY` | `1` | GPU `ggml_argmax` on pure greedy verify & skip 248k CPU logit scan (`0` to disable) |
| `LLAMA_SPEC_ADAPTIVE` | `1` | Online smooth 2-regime (`T<=4`/`T>=5`) global prefix cost controller for DFly2 (`0` to disable) |
| `LLAMA_SPEC_ADAPTIVE_MTP` | `0` | Opt-in online adaptive draft length for standalone built-in MTP |
| `LLAMA_DFLY2_DMTP` | `0` | Opt-in **DMTP** (DFly2 + MTP hybrid): built-in `blk.64` MTP predicts slot 1, DFly2 predicts slots `2..N` (Patches `0017`–`0020`) |
| `LLAMA_DFLY2_HEAD_Q4K` | `0` | Opt-in load-time `Q4_K` requantization of the 48k DFly2 LM head (`1` to enable; `+~50s` startup, target verify stays lossless) |
| `LLAMA_QSA_DIRECT_BLK` | `1` | Direct block-ID CUDA sparse attention (`qsa-attn.cu`) for single-seq 4-aligned prefill (`n_tokens > 8`, `0` to disable) |
| `LLAMA_QSA_DIRECT_BLK_MIN_KV` | `0` | Minimum `n_kv` threshold before switching prefill from sparse MMA to `qsa-attn.cu` |
| `GGML_CUDA_QSA_DP4A` | `1` | Enable `dp4a` Q8_0 K/V kernel in `qsa-attn.cu` (`0` to use FP32 dequant fallback) |
| `LLAMA_QSA_INDEXER_FP32` | `1` | Keep cuBLAS FP32 indexer matmul accumulation (`0` to opt into `ggml_lightning_indexer` F16 staging) |

## Speculative Drafter Comparison

| Method | Own Draft KV | Target KV Sharing | QSA Top-K Sharing | Draft Prefill | Architecture & Extra Weights | V100 32GB (8k / 27.4k) |
|---|---|---|---|---|---|---|
| **DFly2** *(this repo)* | **None (0 MiB)** | **Yes** (5 layers, `F16` or Hadamard `q8_0`) | **Yes** (reuses target Top-K indices) | **None (0 ms)** | 5L block-parallel + `IntraBlockCorrection` (`1.26 GB` `Q4_K_M`) | 57.49 / 48.60 t/s |
| **DMTP** *(DFly2 + MTP hybrid)* | 1L MTP (`68 MiB` @ 32k `q8_0`) + `0 MiB` DFly2 | **Yes** (DFly2 slots `2..N`, `F16` or Hadamard `q8_0`) | **Yes** (reuses target Top-K indices) | Yes (1L MTP KV-only) | `blk.64` MTP slot 1 + DFly2 slots `2..N` (`1.26 GB` `Q4_K_M`) | 57.96 / 46.76 t/s |
| **Built-in MTP** (`blk.64`) | 1L dense (`128 MiB` @ 32k / `512 MiB` @ 128k `F16`; `68` / `272 MiB` `q8_0`) | No* | No | Yes (1L KV-only) | 1L sequential AR (`0 MB` extra; 65th GGUF block) | **63.68 / 58.63 t/s** |
| **DFlash / DFlash2** | 5L–8L (scales with context) | No* | No | Yes | Block diffusion / parallel + selector (`~0.6–1.2 GB`) | — |
| **DSpark** | Context-scaled (or `SWA=128` ring) | No* | No | Yes | Semi-AR parallel backbone + Markov/conf heads | — |
| **EAGLE-3** | 1L (scales with context) | No* | No | Yes (1L) | 1L sequential/tree AR (`~0.85 GB`) | — |
| **Standalone Draft** (0.8B–4B) | Full (24–36L, multi-GiB @ 128k) | No | No | Yes (full) | Separate AR LLM (`~0.5–2.5 GB`) | — |

\*MTP, DFlash/DFlash2, DSpark, and EAGLE-3 condition on **target hidden states** (DFlash/DFlash2 project target hidden states into draft K/V), whereas DFly2 directly reads the **target's cached K/V tensors** (`[47, 51, 55, 59, 63]`, supporting both `F16` and Hadamard-rotated `q8_0` target KV caches) and reuses the target's QSA sparse Top-K block indices without allocating its own KV cache.

## Benchmarks (V100 32GB, Patches `0019`–`0020` + `qsa-indexer-v2-q8_0.gguf`)

Tested on `base-exact.gguf` (`Qwen3.8-27B` `UD-Q4_K_M`) + `qsa-indexer-v2-q8_0.gguf` (`55.7 MB`) + `dfly2-p6c-Q4_K_M.gguf` (`-ngl 99 -np 1 -fa 1`, greedy, zero GPU-specific CUDA kernels). Here `tau` denotes mean tokens generated per target verification round (`1 + mean accepted draft tokens`, maximum `n_max + 1`):

| Configuration | Short 8k Avg (`math / code / ja`) | Short Speedup | Long 27.4k (`-c 40960`, `q8_0` KV) | Long Speedup | Needle `AURORA-9421` |
|---|---:|---:|---:|---:|:---:|
| QSA baseline | 37.83 t/s (`37.85 / 37.79 / 37.85`) | 1.00× | 33.22 t/s | 1.00× | PASS |
| QSA + DFly2 `n_max=3` | **57.49 t/s** (`65.70 / 58.91 / 47.86`) | **1.52×** | **48.60 t/s** (`51.71 ms/rnd`, `tau=2.53`) | **1.46×** | PASS |
| QSA + DFly2 `n_max=6` | **52.14 t/s** (`62.83 / 47.32 / 46.26`) | **1.38×** | **45.40 t/s** (`60.11 ms/rnd`, `tau=2.74`) | **1.37×** | PASS |
| QSA + DMTP `n_max=3` (`LLAMA_DFLY2_DMTP=1`) | **57.96 t/s** (`66.62 / 57.97 / 49.29`) | **1.53×** | 46.76 t/s (`53.74 ms/rnd`, `tau=2.53`) | 1.41× | PASS |
| **QSA + Built-in MTP `n_max=3`** | **63.68 t/s** (`71.42 / 64.93 / 54.68`, `44.87 ms/rnd`) | **1.68×** | **58.63 t/s** (`54.30 ms/rnd`, `tau=3.20`) | **1.76×** | PASS |

### Patch `0021` A/B (V100 GPU1, `0020` → `0021`)

Same GPU, same session, configurations interleaved, one run each: Z170 GPU1 (`Tesla PG500-216` V100 32GB, HBM2 ECC on, so absolute numbers sit below the GPU0 table above), `-ngl 99 -np 1 -fa 1`, greedy. 27.4k uses `-c 40960 -ctk q8_0 -ctv q8_0` (`prompt_n = 27,383`). The `0021` build is the first 12 fix commits (`dd60ec692`); the last 5 commits (multi-slot / restore / sampler / graph-slot fixes) were checked on the RTX 4070 instead because both Z170 GPUs were busy (see [`VERIFICATION.md`](VERIFICATION.md)).

| Configuration | 8k avg (`math / code / ja`) | 27.4k t/s | 27.4k ms/rnd |
|---|---:|---:|---:|
| QSA baseline | 33.96 → **34.99** (`+3.0%`) | 30.96 → 30.96 | — |
| QSA + DFly2 `n_max=3` | 50.79 → **51.82** (`+2.0%`) | 43.78 → **40.26** (`-8.0%`) | 57.40 → 63.26 |
| QSA + DFly2 `n_max=6` | 47.39 → **48.30** (`+1.9%`) | 41.85 → **40.43** (`-3.4%`) | 66.15 → 69.47 |
| QSA + Built-in MTP `n_max=3` | 56.37 → **57.46** (`+1.9%`) | 43.70 → 46.23* | 59.87 → 65.58 |
| QSA + DMTP `n_max=3` | 51.88 → **53.97** (`+4.0%`) | 41.91 → **41.43** (`-1.1%`) | 59.18 → 65.86 |

- 8k gains and the 27.4k prefill gain (`623 → 640 t/s`) come from the fused top-k mask now being enabled (#24).
- The 27.4k per-round cost (`+5–11%`) is the lossless union: at `T=4` verify gathers `8,448` instead of `3,072` cells (at `T=7` the exact union exceeds `n_kv / 3`, so verify uses the full-context mask). `LLAMA_QSA_UNION_APPROX=1` restores the `0020` speed.
- \*MTP generated different text in the two builds (`tau 2.63 → 3.05`), so its t/s is not a like-for-like comparison; per-round time rose `+9.5%`.
- Needle `AURORA-9421` PASS in every long run; QSA-baseline output identical between builds.

Single-token QSA vs dense: `34.52` vs `33.04 t/s` (`+4.5%`) at 32k, `33.56` vs `27.36 t/s` (`+22.7%`) at 64k, `9/9 (100%)` needle recall across 32k/64k/120k. Full verification logs, quantization/QSA ablations, and DFly2 Logit Lens diagnostics live in [`VERIFICATION.md`](VERIFICATION.md).

### 262k Context Prefill & VRAM Breakdown (V100 32GB GPU 0, Patches `0024` → `0026`)

Single `Tesla V100-PCIE-32GB` (ECC off, usable `32,495 MiB`), `base-exact.gguf` + `qsa-indexer-v2-f16.gguf` + `dfly2-p6c-Q4_K_M.gguf`, `-c 262144 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on -ngl 99 -ngld 99 -np 1 --spec-draft-n-max 6`, `thinking=low`:

#### 262k VRAM Breakdown (`0025` → `0026`)

| Component | Patch `0025` | Patch `0026` | Delta / Notes |
|---|---:|---:|---|
| Base model weights (`Q4_K_M`, CUDA0) | 14,774.5 MiB | 14,774.5 MiB | 64L trunk (`682.0 MiB` CPU-mapped) |
| Attention KV cache (`262,144`, `q8_0` K+V) | 8,704.0 MiB | 8,704.0 MiB | 16 QSA full-attention layers |
| Recurrent state (`RS`, 48 DeltaNet layers) | 173.4 MiB | 173.4 MiB | Constant w.r.t. context |
| QSA indexer cache (`mem_idx` `q8_0` + `blk_k` `f16`) | 800.5 MiB | 800.5 MiB | `544.0` + `256.5 MiB` (`-82.6%` vs `0022`) |
| DFly2 drafter (`Q4_K_M` weights + compute) | ~1,228 MiB | ~1,228 MiB | `0 MiB` draft KV (`28.1 MiB` compute) |
| **Target CUDA0 compute buffer (`graph_reserve`)** | **2,013.6 MiB** | **306.6 MiB** | **`-1,707.0 MiB` (`-84.8%`)** via 64 MiB chunked GPU `pool_mask` & direct block-ID attention |
| **Host pinned compute buffer (`CUDA_Host`)** | **340.1 MiB** | **83.6 MiB** | **`-256.5 MiB` (`-75.4%`)** (no CPU `pool_mask` fill/upload) |
| **Live total VRAM @ 256k (`nvidia-smi`)** | **32,124 MiB** | **28,928 MiB** | **`-3,196 MiB` (`3,567 MiB` free)** |

#### 262k Sweep (`llama-server`, QSA + DFly2 `Q4_K_M`)

| Context (PromptN) | `0024` PP | `0025` PP | `0026` PP | `0026` TG | `0026` VRAM (Used / Free) | Needle |
|---|---:|---:|---:|---:|---:|:---:|
| 32k (`32,791`) | 843.70 t/s | 880.28 t/s | 863.94 t/s | 62.39 t/s | 28,874 / 3,621 MiB | PASS (`ALTAIR-2651`) |
| 64k (`65,714`) | 812.72 t/s | 856.96 t/s | 846.46 t/s | 53.17 t/s | 28,908 / 3,587 MiB | PASS (`DENEB-7193`) |
| 192k (`196,439`) | 726.02 t/s | 759.15 t/s | **794.42 t/s** | 47.72 t/s | 28,914 / 3,581 MiB | PASS (`SIRIUS-8065`) |
| 256k (`255,832`) | 705.97 t/s | 755.60 t/s | **771.53 t/s** | 49.84 t/s | **28,928 / 3,567 MiB** | PASS (`POLARIS-3947`) |
| **32k → 256k Decay** | `-16.3%` | `-14.2%` | **`-10.7%`** | — | Flat (`+54 MiB` across 224k) | **4/4 PASS** |

![DFly2 vs MTP benchmarks](assets/dfly2-benchmarks.png)

## Limitations

- **MTP remains faster on V100:** DFly2's per-round latency (`42.44` vs `45.16 ms/rnd` on 8k `code`) is already faster than MTP, but Step 3100 acceptance length (`tau = 2.51` vs `2.94` on 8k `code`, where `tau = 1 + mean accepted draft tokens`) limits throughput. Ablation + Logit Lens diagnostics ([`VERIFICATION.md`](VERIFICATION.md)) show quantization (`-0.04`) and QSA sparsity (`-0.03`) are minor; closing the gap requires further drafter training (stronger `CorrSwiGLU`, `L0`–`L4` deep supervision, higher code/multilingual data ratio).
- **Verify union gather scope:** Since `0021` the Top-K union holds every cell selected by any verify token (`T × n_sel`, padded to 256) and applies to single-sequence `T=2..8` verify batches when `n_kv >= 3 * n_union`; otherwise (`T > 8`, multiple concurrent sequences, or shorter contexts) verify uses the full-context QSA mask. `LLAMA_QSA_UNION_APPROX=1` restores the faster capped union (`3,072`/`3,584` cells), which can drop cells selected only by later tokens.
- **Scope:** Benchmarked on Qwen3.8-27B QSA (`qwen35`: 48 Gated DeltaNet + 16 QSA full-attention layers) single-slot (`-np 1`) inference; `0021` adds multi-slot (`-np 2`) correctness checks (concurrent requests, slot copies, restores) but no multi-slot benchmarks.

## Credits & Licenses

- **DFly2:** Hong Liu et al. (Tencent Inc.), *DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity* ([arXiv:2611.34776](https://arxiv.org/abs/2611.34776) · [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec), Apache-2.0)
- **DMTP:** *DMTP: Hybrid Multi-Token Prediction and Block Drafting for Speculative Decoding* ([arXiv:2611.37561](https://arxiv.org/abs/2611.37561))
- **Base Model:** Qwen Team, [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0)
- **QSA:** Qwen Team, *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability* ([arXiv:2608.30320](https://arxiv.org/abs/2608.30320))
- **Compared Drafters:** MTP ([DeepSeek-V3 §2.2, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)), DFlash ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036)), DFlash 2 ([Inco AI Blog](https://inco.ai/blog/dflash2/)), DSpark ([arXiv:2607.05147](https://arxiv.org/abs/2607.05147)), EAGLE-3 ([arXiv:2503.01840](https://arxiv.org/abs/2503.01840))
- **Ecosystem:** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT, base commit [`a105b1924`](https://github.com/ggml-org/llama.cpp/commit/a105b1924)), [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT), [Tencent-Hunyuan/Hy4-flash](https://github.com/Tencent-Hunyuan/Hy4-flash) (Tencent Hy License 1.0, architectural reference only)
- **License:** MIT (`LICENSE`).
