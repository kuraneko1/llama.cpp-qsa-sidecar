# Verification (2026-12-10, Patches `0001`–`0026`)

Upstream base: [`ggml-org/llama.cpp` `b13004` (`a105b1924`)](https://github.com/ggml-org/llama.cpp/commit/a105b1924) (strictly universal `ggml` ops, zero GPU-specific CUDA kernels). Applying `patches/0001-*.patch` through `patches/0027-*.patch` via `git am` also creates `docs/qsa-sidecar.md`, `convert_qsa_indexer_to_gguf.py` (`--outtype {f32,f16,q8_0}`), `convert_dfly2_to_gguf.py`, and `scripts/qsa-strip-indexer.py` inside the patched `llama.cpp` tree.

Models used:

- **`base-exact.gguf`** *(also referred to as `exact base` in §1–§4)*: unmerged dense `Qwen3.8-27B` `UD-Q4_K_M` (`qwen35` architecture: 48 Gated DeltaNet recurrent layers + 16 QSA full-attention layers, plus `blk.64`—the 65th GGUF block containing the built-in 1L Multi-Token Prediction / MTP head) produced by stripping the 80 QSA v2 indexer tensors from **`merged`** with `scripts/qsa-strip-indexer.py` **without `--drop-nextn`** (passing `--drop-nextn` removes `blk.64` and must be omitted when using Built-in MTP or DMTP). Unmerged dense GGUFs from [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) work directly as `-m` with `--qsa-indexer`.
- **`merged`**: [`higa2515/Qwen3.8-27B-QSA-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF) (`UD-Q4_K_M`, derived from [`higa2515/Qwen3.8-27B-QSA-BF16`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16) and [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) revision `4ca72078`) with the 80 QSA v2 indexer tensors grafted in; has bit-identical trunk weights to `base-exact.gguf`.
- **`another revision`**: [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) `UD-Q4_K_M` from an independent revision (`sha256 1bce504d…`), verifying sidecar portability across separately quantized dense base GGUFs.
- **Sidecars** ([`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF)): QSA v2 indexer (`qsa-indexer-v2.gguf` `F32` 201 MB, `qsa-indexer-v2-f16.gguf` `F16` 101 MB, `qsa-indexer-v2-q8_0.gguf` `Q8_0` 55.7 MB; trained via [`kuraneko1/qsa-indexer-forge`](https://github.com/kuraneko1/qsa-indexer-forge) for [arXiv:2608.30320](https://arxiv.org/abs/2608.30320)) and DFly2 Step 3100 drafter (`dfly2-p6c-Q4_K_M.gguf` 1.20 GiB / `Q8_0` 2.18 GiB / `BF16` 4.10 GiB from [`higa2515/Qwen3.8-27B-QSA-DFly2`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2), trained via [`kuraneko1/qsa-dfly2`](https://github.com/kuraneko1/qsa-dfly2) on [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) for [arXiv:2611.34776](https://arxiv.org/abs/2611.34776)).

Terminology & CLI notes:

- **`tau`**: mean tokens generated per target verification round (`1 + mean accepted draft tokens`, maximum `n_max + 1`).
- **`DMTP`** ([arXiv:2611.37561](https://arxiv.org/abs/2611.37561)): opt-in DFly2 + MTP hybrid (`LLAMA_DFLY2_DMTP=1`) where `blk.64` MTP drafts slot 1 and DFly2 drafts slots `2..N`, directly sharing target KV (`F16` or Hadamard-rotated `q8_0`) and reusing target QSA Top-K block indices (`0 MiB` DFly2 KV + `68 MiB` 1L MTP KV @ 32k `q8_0`).
- **`-np 1`**: single active sequence slot so single-token `kv_rows` decode and multi-token (`T=2..8`) QSA Top-K union verification remain active on every step without multi-slot KV partitioning.

GPUs: RTX 4070 12 GB (sm_89, 27B partially offloaded) and dual Tesla V100 32 GB (sm_70, fully offloaded).

## 1. Base + sidecar vs merged: pass

Prompts: en, ja and code (6.8k–7.3k tokens each) plus one short prompt; prefill, then greedy 64 tokens.

| prompt | logits at every position | greedy 64 | selected block sets |
|---|---|---|---|
| en / ja / code / short | bit-identical | identical | identical on every row |

The raw byte dump of selections differs only in order: CUDA radix top-k writes outputs in `atomicAdd` order, which also varies between runs of the same build. As sorted sets, they are identical at every position. On a tiny random model, `test-qsa-sidecar` also confirms bit-identical results across no-NextN, rollback, state restore, and embedding input.

## 2. Parity with the PyTorch reference and batch invariance: pass

- **Selection semantics vs PyTorch reference**: our selection matches the PyTorch reference rule applied to our own inputs with **Jaccard ≥ 0.992** on every layer (differences are near-ties only). Against the V100 fork in reference mode, mean logit KL is ≈ 1e-3 — the same magnitude as dense-vs-dense between the two builds (≈ 1.3e-3).
- **Batch invariance on real weights** (V100 GPU1, en/ja, 192 generated tokens, 16 layers = 3056 `(layer, pos)` pairs beyond budget):
  - Comparing 1-token decoding (`A`) vs verification batches (`R1`, 2–4 tokens spanning block boundaries with rejected drafts and rollback):
  - **Self-consistency**: both `A` and `R1` match the exact top-512 of their own scores on **3056 / 3056** pairs (`0` violations), with `0` visibility mismatches.
  - **Rollback**: `R1` vs `R2` (different rejected tokens) is bit-identical at all 192 positions (`max |logit diff| = 0`).
  - **Near-tie swaps**: mean Jaccard `A` vs `R1` is **0.994** (en) / **0.995** (ja), median swapped blocks `1 / 512`. Median `kb / (kb+1)` score gap is `0.0019` vs median hidden-state rounding noise `0.038`; **100%** of swaps (en `2422/2422`, ja `2449/2449`) fall within 2× the pair's score noise.

## 3. MTP (`draft-mtp`) + QSA: pass

Works on both QSA and dense. Acceptance and speed on the RTX 4070 with partial offload, 192 generated tokens:

| | en | ja | code | short |
|---|---|---|---|---|
| dense, no MTP (t/s) | 3.63 | 3.61 | 3.62 | 4.03 |
| dense + MTP (t/s, accepted/drafted) | 8.74 (133/171) | 6.39 (111/237) | 10.21 (143/144) | 10.91 (136/165) |
| QSA, no MTP (t/s) | 3.69 | 3.63 | 3.67 | 3.97 |
| QSA + MTP (t/s, accepted/drafted) | 9.60 (132/174) | 7.62 (117/221) | 11.28 (141/147) | 10.82 (136/165) |

Rollback is bit-exact on both checkpoint and RS (`n_rs_seq=3`) paths. Occasional greedy divergence between plain and MTP (QSA en@178, QSA ja@144, dense ja@78) comes from batch-shape rounding in matmul/GDN crossing near-ties, as documented in `docs/qsa-sidecar.md` Limitations.

## 4. Long-context quality: KL / PPL & Recall Grid: pass

### KL / PPL vs dense (`llama-perplexity`, wikitext)

| model | ctx | chunks | PPL dense | PPL QSA | PPL ratio | mean KLD | same top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base-exact.gguf` + sidecar (4070) | 16k | 2 | 5.505 | 5.276 | 0.958 | 0.0445 | 96.12% |
| `merged` (4070) | 16k | 2 | 5.505 | 5.276 | 0.958 | 0.0445 | 96.12% |
| `another revision` + sidecar (V100) | 16k | 2 | 5.181 | 5.053 | 0.975 | 0.0216 | 97.05% |
| `another revision` + sidecar (V100) | 32k | 1 | 6.003 | 6.010 | 1.001 | 0.0054 | 96.94% |
| `base-exact.gguf` + sidecar (V100 GPU 0) | 32k | 1 | 6.026 | 6.023 | 0.999 | 0.0058 | 96.58% |

### Long-context Recall Grid (V100 32 GB GPU 0, `-c 131072 -ctk q8_0 -ctv q8_0 -fa on`, WikiText haystack)

Passkey extraction across 3 depths (10%, 50%, 90%) × 3 context lengths (`32,301` / `63,769` / `117,369` tokens), cold `cache_prompt=false`, greedy:

| context | depth 10% | depth 50% | depth 90% | QSA sidecar time | dense time |
|---|---|---|---|---:|---:|
| 32k (`32,301` tok) | **PASS / PASS** | **PASS / PASS** | **PASS / PASS** | 44.2–45.1 s | 43.4–43.9 s |
| 64k (`63,769` tok) | **PASS / PASS** | **PASS / PASS** | **PASS / PASS** | 102.8–104.7 s | 100.2–101.5 s |
| 120k (`117,369` tok) | **PASS / PASS** | **PASS / PASS** | **PASS / PASS** | 239.7–240.7 s | 231.9–232.9 s |

**9/9 (100%) PASS** for both `base-exact.gguf + qsa-indexer-v2.gguf` and dense (`24.0 GiB` VRAM on V100).

### Multimodal (`llama-mtmd-cli`, V100 GPU 0, `mmproj-F16.gguf`)

- Short prefix (< 2051 tokens before `<__media__>`): **bit-identical** output between dense and QSA sidecar.
- Long prefix (> 3,000 tokens / 16,182 chars before `<__media__>`, with an early passkey `ORION-942` before the filler): **bit-identical** output between dense and QSA sidecar; both extracted the image text and early passkey accurately.

## 5. Regression and backend-ops: pass

- `test-backend-ops` builtin: **3288/3288**; `FLASH_ATTN_EXT` sparse **50/50**; `MUL_MAT` F32 **322/322**.
- Dedicated realistic-input CUDA vs CPU check (`qsa_ops_check`) for the 3 ops that flagged under random exported-graph inputs:
  - `FLASH_ATTN_EXT` (valid QSA sparse mask, `n_kv_max=2052`, `n_kv=4096/8192/16384`, `1` & `4` tokens): **NMSE 2.0e-7–3.4e-7 (pass)**. Random-mask failures were contract violations (`finite_cells > n_kv_max`).
  - `TOP_K` (4160 pool, `k=512`, 1 & 512 rows): **0 set differences** (order is unspecified per ggml contract).
  - `CPY` f16→f32: **bit-identical** in-graph (`1×4160` and `512×4160`; exported test had read uninitialized `dst`).
- `ctest` (CPU): 68/71; the 3 failures are environmental (missing `git-lfs` vocab pointer, missing `torch`).
- `qwen4exp`, dense `qwen35`, and `qwen35moe`: every graph node identical before and after the patches.
- Load-time validation: all 8 negative cases (merged + sidecar, target arch/embd/trunk mismatches, wrong shape, non-adapter file, missing file, etc.) rejected with clear errors.

## 6. Speed and profiling (`llama-bench` + `nsys`, V100 32 GB GPU 0, FA on, full offload)

With patch `0005` (`ggml_flash_attn_ext_rows` / `kv_rows` for single-token decode, 100% existing ggml ops across all CUDA generations):

| test | dense (t/s) | QSA before `kv_rows` (t/s) | QSA + `kv_rows` (t/s) | QSA + `kv_rows` / dense |
|---|---:|---:|---:|---:|
| `tg128 @ d0` | 41.46 | 38.58 | 38.41 | 0.93× |
| `tg128 @ d8192` | 38.86 | 35.47 | 35.63 | 0.92× |
| `tg128 @ d32768` | 33.04 | 29.77 | **34.52** | **1.045× (+4.5%)** |
| `tg128 @ d65536` | 27.36 | 24.81 | **33.56** | **1.227× (+22.7%)** |

Parity check at ~10k context (`LLAMA_KV_ROWS_DISABLE=1` vs `0`): greedy 48-token output **bit-identical** (`PHOENIX-7741`).

Pre-`kv_rows` `nsys` kernel-time breakdown (V100 GPU1, `tg32`):

| metric | dense d0 | QSA d0 | dense 32k | QSA 32k |
|---|---:|---:|---:|---:|
| Total kernel time / token | 26.97 ms | 28.62 ms (+1.66 ms) | 33.39 ms | 36.64 ms (+3.25 ms) |
| Flash attention kernel / token | 0.391 ms | 0.392 ms | 6.680 ms | 6.679 ms |
| Kernels / token | 1701 | 2130 (+429) | 1712 | 2285 (+573) |

On Volta, ggml's sparse-gather FA path (MMA f16) is not available, so FA runs full-length (`6.68 ms` vs `6.68 ms`) while the indexer adds `+3.25 ms/tok` at 32k (`k_get_rows_float_vec` `0.71 ms`, radix top-k `0.72 ms`, F32 q/k `mul_mat_vec_f` `0.43 ms`, score GEMM + mask `0.39 ms`, small ops `~0.6 ms`). Turing+ benchmarks and universal speedups (`ggml_flash_attn_ext_rows`, contiguous pooled key cache, small-op fusion) are tracked in issue #1.

## 7. Build: pass

- Native `sm_89` (CUDA 12.9): **pass**, zero warnings.
- `sm_70` (V100): **pass**.
- All 7 architectures (`70-real;75-real;80-real;86-real;89-real;90-real;120a-real`, CUDA 12.9, including patches 0001–0005): **pass**, zero non-deprecation warnings. `cuobjdump --list-elf libggml-cuda.so` (`184 MiB`) confirmed **153 ELFs** for every target (`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120a`).

## 8. DFly2 drafter sidecar (`0006`, V100 32 GB GPU 0, `dfly2-p6c-Q4_K_M.gguf`)

Converted from `dfly2-p6c-angelspec-v2` step 3100 (`best_tau = 3.99`) via `convert_dfly2_to_gguf.py` (BF16 4.10 GiB) and quantized with `llama-quantize` to `Q8_0` (2.18 GiB) and `Q4_K_M` (1.20 GiB), preserving `mask_emb`, all ZeroCenteredRMSNorm (`1 + w` folded), `inj.gate`, `inj.mask_gate`, `corr.block_gate_bias`, `conf.proj.*`, and `d2t` in F32/I32.

- **Graph placement**: `splits = 1` (100% GPU, `0.00 MiB` on CPU; reduced 48,128-row target LM head + token embeddings built once on GPU at init; `4.54 ms/draft` at `n_max=2`, `5.68 ms/draft` at `n_max=3`, `8.20 ms/draft` at `n_max=6`).
- **Short-context greedy A/B (`base-exact.gguf` + `qsa-indexer-v2.gguf`, `-ngl 99 -fa 1 -c 8192`)**:

| prompt | QSA baseline (t/s) | QSA + DFly2 `n_max=3` (t/s) | QSA + DFly2 `n_max=2` (t/s) | `tau` (`n_max=3` / `2`) |
|---|---:|---:|---:|---:|
| math | 37.85 | **62.27** (1.65×) | **61.00** (1.61×) | 2.94 / 2.46 |
| code | 37.79 | **52.82** (1.40×) | **54.86** (1.45×) | 2.49 / 2.23 |
| ja | 37.85 | **42.23** (1.12×) | **46.65** (1.23×) | 1.97 / 1.87 |
| **avg** | **37.83** | **52.44 (1.39×)** | **54.17 (1.43×)** | **2.47 / 2.19** |

- **Long-context QSA + quantized KV (`prompt_n = 25,784`, `-c 40960 -ctk q8_0 -ctv q8_0`, Hadamard un-rotation)**:
  - `qsa_base`: `33.22 t/s`, needle `AURORA-9421` **PASS**.
  - `qsa_dfly2` (`n_max=3`): **`41.52 t/s` (1.25×)**, `tau = 2.46` (`114/228`), needle `AURORA-9421` **PASS**.
## 9. QSA + MTP `kv_rows` CPU fallback fix (`0007`, V100 32 GB GPU 0)

- **Root cause**: `cparams.auto_fkvr = cparams.kv_unified || hparams.indexer_kpool_own_block` enabled `fused_kv_rows` on `LLAMA_CONTEXT_TYPE_MTP` draft contexts (which do not use QSA), and `resolve_fused_ops` only probed `n_tokens_per_seq = 1`. On Volta (`sm_70`), `ggml_cuda_get_best_fattn_kernel` supports `kv_rows` only for `Q->ne[1] == 1`, silently falling back to CPU `FLASH_ATTN` on every prefill chunk (`bs=512`) and MTP catch-up batch (`bs=2..4`).
- **Fix**: restrict `hparams.indexer_kpool_own_block` auto-enabling to `LLAMA_CONTEXT_TYPE_DEFAULT`, and probe `n_tokens_per_seq = 2` in `resolve_fused_ops` when `kv_unified` is active.
- **Short-context (`-c 8192`, greedy, `max_tokens=256`, `n_max=3`)**:
  - `math`: **`68.30 t/s`** (`tau=3.20`), `code`: **`62.56 t/s`** (`tau=2.94`), `ja`: **`55.26 t/s`** (`tau=2.59`) → avg **`62.04 t/s` (1.64×)** vs `37.83 t/s` QSA baseline (`54.17 t/s` DFly2 `n_max=2`).
- **27k long-context (`prompt_n=27383`, `-c 40960 -ctk q8_0 -ctv q8_0`, `n_max=3`)**:
  - Before `0007`: prefill `92.09 s` (`297 t/s`), eval `15.99 t/s` (`189.66 ms/rnd`), `CUDA_Host = 234.17 MiB`, `splits = 4 / 2`.
  - After `0007`: prefill **`37.87 s`** (`723.1 t/s`), eval **`52.02 t/s` (1.57×)** (`58.28 ms/rnd`, `tau = 3.05`, `129/183`, needle `AURORA-9421` **PASS**), `CUDA_Host = 60.02 MiB`, `splits = 2`.
## 10. Adaptive cost-model early stopping & DFly2 softmax confidence (`0008`, V100 32 GB GPU 0)

- **Changes (100% backend-agnostic)**:
  - `src/models/dfly2.cpp`: computes exact top-1 softmax probability (`ggml_soft_max` + `ggml_get_rows`) on GPU when `conf_proj` is absent instead of hardcoding `1.0f`.
  - `common/speculative.cpp`: online EMA expected-value draft truncation (`common_speculative_cost_controller`, disableable via `LLAMA_SPEC_ADAPTIVE=0`) + EOG stop guard (`llama_vocab_is_eog`) for both `draft-mtp` and `draft-dfly2`.
- **Results (V100 32 GB GPU 0)**:
  - `8k DFly2 (Q4_K_M, n_max=3)`: `code 53.30` / `math 60.79` / `ja 44.99` (**+2.76 t/s** on Japanese prose) → avg **`53.03 t/s`** (up from `52.44 t/s`).
  - `27k DFly2 (Q4_K_M, n_max=3)`: **`42.75 t/s`** (`55.85 ms/rnd`, `112/179` = `62.6%`, needle **PASS**), up from `41.52 t/s` (`58.98 ms/rnd`, `114/228` = `50.0%`).
  - `8k MTP (n_max=5)`: up to **`70.04 t/s`** on `math` (`tau = 3.46`, `182/238`).
## 11. DFly2 graph & Hadamard Q/O rotation optimization (`0009`, V100 32 GB GPU 0)

- **Changes (100% universal ggml ops)**:
  - Orthogonal Hadamard rotation moved from 2,048-row K/V (`k_tgt`/`v_tgt`) to 1..7-row Q/O (`q_cur`/`k_blk`/`v_blk`/`attn_out` and correction `q_c_ctx`/`ctx_attn`), eliminating ~160 MiB/round of K/V un-rotation traffic under `-ctk q8_0 -ctv q8_0`.
  - Casts `k_tgt`/`v_tgt` to F16 once before `ggml_concat` (eliminating double `ggml_cont` and 6× repeated 16 MiB F32→F16 casts inside the `IntraBlockCorrection` slot loop).
  - Scalar `d2t` I32→F32 cast (1 element instead of 48,128) and reusable host scratch buffers in `llm_graph_input_dfly2::set_input()`.
- **Results (V100 32 GB GPU 0, `dfly2-p6c-Q4_K_M.gguf`, `splits = 1/1`, `CUDA_Host = 0.22 MiB`)**:
  - `8k DFly2 n_max=3`: `code 54.42` / `math 60.51` / `ja 45.49` → avg **`53.47 t/s`** (up from `53.03 t/s`).
  - `8k DFly2 n_max=6`: `code 48.25` / `math 57.16` / `ja 42.51` → avg **`49.31 t/s`** (up from `48.59 t/s`).
  - `27k DFly2 n_max=3` (`-ctk q8_0 -ctv q8_0`): **`44.03 t/s` (1.33×)** (`52.90 ms/rnd`, `-2.95 ms/rnd`, `110/162 = 67.9%`, needle `AURORA-9421` **PASS**), up from `42.75 t/s` (`55.85 ms/rnd`).
  - `27k DFly2 n_max=6` (`-ctk q8_0 -ctv q8_0`): **`41.21 t/s`** (`59.43 ms/rnd`, `114/191`, `tau = 2.46`, needle **PASS**).
- **Clean `git am`**: all 9 patches (`0001`–`0009`) apply cleanly to upstream `llama.cpp` `b13004` (`a105b1924`).

## Patch `0010` — GPU Greedy Verify, QSA Union Gather, 10-Slot Graph Arenas & DFly2 Corr Fusion

Verified on Tesla V100-PCIE-32GB GPU 0 (`base-exact.gguf` + `qsa-indexer-v2.gguf` + `dfly2-p6c-Q4_K_M.gguf`, `-ngl 99 -np 1 -fa 1`, greedy, universal `ggml` ops only):

| Workload | Patch `0009` | Patch `0010` | Delta | Notes |
|---|---:|---:|---:|---|
| 8k DFly2 `n_max=3` avg (`math / code / ja`) | 53.47 t/s | **55.63 t/s** (`64.04 / 56.62 / 46.22`) | **+2.16 t/s** | `43.4 ms/rnd`, `0 / 0` graph reallocs |
| 8k DFly2 `n_max=6` avg (`math / code / ja`) | 49.31 t/s | **51.12 t/s** (`57.33 / 51.75 / 44.29`) | **+1.81 t/s** | `49.1 ms/rnd` |
| 27.4k DFly2 `n_max=3` (`-c 40960 -ctk/-ctv q8_0`) | 44.03 t/s | **44.98 t/s** (`53.08 ms/rnd`, `tau=2.40`) | **+0.95 t/s** | Needle `AURORA-9421` PASS |
| 27.4k DFly2 `n_max=6` (`-c 40960 -ctk/-ctv q8_0`) | 41.21 t/s | **47.54 t/s** (`63.77 ms/rnd`, `tau=3.05`) | **+6.33 t/s** | Needle `AURORA-9421` PASS (`n_max=6 > n_max=3`) |
| 27.4k MTP `n_max=3` (`-c 40960 -ctk/-ctv q8_0`) | 52.02 t/s | **54.79 t/s** (`55.34 ms/rnd`, `tau=3.05`) | **+2.77 t/s** | Needle `AURORA-9421` PASS |

- Clean `git am` of all 10 patches (`0001`–`0010`, `42 files changed, +4237 / -375`) verified on fresh `b13004` (`a105b1924`).

## Patches `0011`–`0019` — Universal `ggml` Optimization Series, Ablations & DFly2 Logit Lens

Verified on Tesla V100-PCIE-32GB GPU 0 (`base-exact.gguf` + `qsa-indexer-v2-q8_0.gguf` [55.7 MB] + `dfly2-p6c-Q4_K_M.gguf`, `-ngl 99 -np 1 -fa 1`, greedy, strictly universal `ggml` ops / backend-agnostic C++):

### Final V100 32GB Benchmarks (Patch `0010` → Patch `0019`)

| Workload | Patch `0010` | Patch `0014` | Patch `0016`–`0019` | Notes |
|---|---:|---:|---:|---|
| 8k DFly2 `n_max=3` avg (`math / code / ja`) | 55.63 t/s | 56.57 t/s | **57.49 t/s** (`65.70 / 58.91 / 47.86`) | `code 58.91 t/s` (`42.44 ms/rnd`) |
| 8k DFly2 `n_max=6` avg (`math / code / ja`) | 51.12 t/s | 50.09 t/s | **52.14 t/s** (`62.83 / 47.32 / 46.26`) | `math 62.83 t/s` (`47.19 ms/rnd`) |
| 8k DMTP `n_max=3` (`LLAMA_DFLY2_DMTP=1`) | — | — | **57.96 t/s** (`66.62 / 57.97 / 49.29`) | Opt-in MTP slot 1 + DFly2 slots 2..3 |
| 8k MTP `n_max=3` (`math / code / ja`) | 62.04 t/s | 64.30 t/s | **63.68 t/s** (`71.42 / 64.93 / 54.68`) | `44.87 ms/rnd` avg |
| 27.4k DFly2 `n_max=3` (`-c 40960 -ctk/-ctv q8_0`) | 44.98 t/s (`53.08 ms`) | 48.82 t/s (`52.17 ms`) | **48.60 t/s** (`51.71 ms/rnd`, `tau=2.53`) | Needle `AURORA-9421` PASS |
| 27.4k DFly2 `n_max=6` (`-c 40960 -ctk/-ctv q8_0`) | 47.54 t/s (`63.77 ms`) | 45.09 t/s (`61.39 ms`) | **45.40 t/s** (`60.11 ms/rnd`, `tau=2.74`) | Needle `AURORA-9421` PASS |
| 27.4k DMTP `n_max=3` (`LLAMA_DFLY2_DMTP=1`) | — | — | **46.76 t/s** (`53.74 ms/rnd`, `tau=2.53`) | Needle `AURORA-9421` PASS |
| 27.4k MTP `n_max=3` (`-c 40960 -ctk/-ctv q8_0`) | 54.79 t/s (`55.34 ms`) | 54.28 t/s (`54.14 ms`) | **58.63 t/s** (`54.30 ms/rnd`, `tau=3.20`) | Needle `AURORA-9421` PASS |

### DFly2 Quantization & QSA Sparsity Ablation (8k `n_max=3`, `LLAMA_SPEC_ADAPTIVE=0`)

| Condition | `code` (`tau` / `t/s`) | `math` (`tau` / `t/s`) | `ja` (`tau` / `t/s`) | Finding |
|---|---:|---:|---:|---|
| `Q4_K_M` + QSA | `2.49` / `55.56` | `2.94` / `66.32` | `1.91` / `43.11` | Baseline |
| `Q8_0` + QSA | `2.53` / `56.37` | `3.01` / `67.66` | `1.90` / `42.56` | `Q4_K_M` quant loss only `-0.04` on `code` |
| `BF16` + QSA | `2.53` / `50.92` | `3.01` / `60.98` | `1.90` / `38.40` | Identical `tau` to `Q8_0` |
| `BF16` + Dense (no QSA) | `2.56` / `53.48` | `3.05` / `64.37` | `1.90` / `40.11` | QSA sparsity loss only `-0.03` on `code` |

### DFly2 Layer-by-Layer Logit Lens (`Q8_0` + QSA, `n_max=6`, Code Top-1 Match vs Target Greedy)

| Slot | `N` | `L0(47)` | `L1(51)` | `L2(55)` | `L3(59)` | `L4(63)` pre | `CorrSwiGLU` | `FinalPost` | `L4→Final` Fix / Brk |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1` | 105 | `15.2%` | `20.0%` | `25.7%` | `25.7%` | `52.4%` | `58.1%` | `60.0%` | `10.5%` / `2.9%` |
| `s2` | 63 | `3.2%` | `11.1%` | `17.5%` | `20.6%` | `25.4%` | `50.8%` | `55.6%` | `33.3%` / `3.2%` |
| `s3` | 35 | `8.6%` | `20.0%` | `22.9%` | `22.9%` | `31.4%` | `57.1%` | `60.0%` | `28.6%` / `0.0%` |
| `s4` | 21 | `14.3%` | `14.3%` | `9.5%` | `23.8%` | `23.8%` | `57.1%` | `52.4%` | `33.3%` / `4.8%` |

- Clean `git am` of all 19 patches (`0001`–`0019`) verified on fresh upstream `llama.cpp` `b13004` (`a105b1924`).

## Patch `0020` — Edge-Case Safety Guards, Indexer `--outtype` & V100 Regression Check (2026-12-08)

- **Universal `ggml` & C++ hardening (`a2dad0a2f` on top of `0f6981f03`, zero GPU-specific CUDA kernels)**:
  - `src/models/qsa.cpp`: multiplied `eq0` by `live_pool` before `ggml_sum_rows` in both `output_qsa_sel` and single-token `kv_rows` branches of `build_qsa_sel` so dead `-INF` pools never suppress `live_tail` on partial tail blocks.
  - `src/llama-cparams.h` & `src/llama-context.cpp`: initialized `fused_kv_rows_batch = false`, fixed `LLAMA_KV_ROWS_DISABLE=0` parsing, tracked `found_op` in `resolve_fused_ops()` (preventing false-positive `fused_kv_rows_batch = true` on Volta `sm_70` when `n_seq_max >= 2`), replicated `ev_layer_inp_written` / `ev_layer_inp_read` synchronization in `llama_context::encode()` for `LLM_ARCH_DFLY2`, added null guards to `llama_set_output_qsa_sel` / `llama_dfly2_set_step` / `llama_dfly2_set_slot1_token`, reset `dfly2_slot1_tok = LLAMA_TOKEN_NULL` in `dfly2_set_step()`, and added `llama_get_flash_attn_type(ctx)`.
  - `src/llama-graph.cpp`, `tools/server/server-context.cpp`, `common/speculative.cpp`, `tools/llama-bench/llama-bench.cpp`, `tests/test-llama-archs.cpp`: guarded unallocated `s_copy->buffer` / `rep_*->buffer` when `n_rs_seq == 0`, guarded `model_dft != nullptr` on `batch.has_embd()`, excluded `reasoning_control` / `grammar_lazy` / `ADAPTIVE_P` / `INFILL` from `pure_greedy` and synced `sp_eff.backend_sampling`, cleared MTP `pending_h` at `pos = 0`, added DMTP `-fa off` `F16` KV fallback and skipped EOG short-circuit `on_draft_done`, invalidated `llama-bench` `cstate` across model reloads and `--qsa-indexer` sweeps, and added `LLM_ARCH_DFLY2` to `test-llama-archs` drafter skip lists.
  - `convert_qsa_indexer_to_gguf.py` & `docs/qsa-sidecar.md`: added `--outtype {f32,f16,q8_0}` (quantizing 2D `q_proj`/`k_proj` via `gguf.quants.quantize` while keeping 1D norms folded `1 + w` in `F32`, accepting `F32`/`F16`/`BF16` `.safetensors`/`.pt` inputs) and updated in-tree documentation for Patches `0005`–`0020`.
- **Unit & converter verification**:
  - `convert_qsa_indexer_to_gguf.py`: verified BF16 `.safetensors` conversion across `--outtype f32`, `f16`, and `q8_0` (2D projections quantized, 1D norms exact `F32`).
  - `test-qsa-sidecar` (`sm_89` RTX 4070 & `sm_70` V100): **OK** (all positive parity checks + 8 negative load-time rejection checks passed).
  - `test-llama-archs -a "^(dfly2|qwen35)$"` (`sm_89` & `sm_70`): **all 3 test(s) passed** (`V100` `NMSE 2.19e-08`, mixed batch `1.13e-08`).
- **V100 32GB regression check (`CUDA_VISIBLE_DEVICES=1`, `Tesla PG500-216` V100 32GB with HBM2 ECC enabled; `base-exact.gguf` + `qsa-indexer-v2-q8_0.gguf` + `dfly2-p6c-Q4_K_M.gguf`, `-ngl 99 -np 1 -ngld 99 -fa 1`)**:
  - **8k DFly2 `n_max=3`**: `math 59.64 t/s` (`tau = 2.91`, `168/244`), `code 47.17 t/s` (`tau = 2.19`, `139/261`), `ja 45.33 t/s` (`tau = 2.02`, `129/261`) → avg **`50.72 t/s`** (HBM2 ECC-on GPU 1 vs `57.49 t/s` on ECC-off GPU 0).
  - **8k DMTP `n_max=3` (`LLAMA_DFLY2_DMTP=1`)**: `math 60.87 t/s` (`tau = 3.05`, `172/235`), `code 46.51 t/s` (`tau = 2.25`, `142/263`), `ja 47.30 t/s` (`tau = 2.19`, `139/247`) → avg **`51.56 t/s`** (`+0.84 t/s` over standalone DFly2 on ECC-on GPU 1).
  - **27.4k DFly2 `n_max=3` (`-c 40960 -ctk q8_0 -ctv q8_0`, `prompt_n = 27,383`)**: **`44.22 t/s`** (`57.59 ms/rnd`, **`tau = 2.56`**, `117/193 = 60.6%` draft acceptance, `72/72` generation graphs reused), needle `AURORA-9421` **PASS** (`hit = True`).
- **Clean 20-patch `git am` verification**: all 20 patches (`0001`–`0020`) apply cleanly with zero warnings onto detached [`ggml-org/llama.cpp` `b13004` (`a105b1924`)](https://github.com/ggml-org/llama.cpp/commit/a105b1924), yielding a worktree 100% byte-identical to `qsa-llama.cpp` `HEAD` (`a2dad0a2feb345d6f37e1a61a3c49f1360a40d38`).

## Patch `0021` — Review Fixes (#21–#33), Lossless Verify Union & Multi-Slot Safety (2026-12-09)

`1dc85518f` on top of `a2dad0a2f` (squash of 17 review commits). Fixed issues:

| Issue | Fix |
|---|---|
| #21 | `T=2..8` verify union sized to hold every selected cell (`GGML_PAD(T × n_sel, 256)`); before, cells selected only by later verify tokens could be dropped when the capped `3,072`/`3,584`-cell union overflowed. `LLAMA_QSA_UNION_APPROX=1` restores the capped union. |
| #22 | DFly2 transposed target V stride uses `ggml_row_size(type, kv_size)`. |
| #23 | DMTP forwards `get_state`/`set_state` to its MTP part; prompt cache, checkpoints and slot copies carry speculative state; MTP `pending_h` is position-tagged and an incomplete MTP prefix after a restore is rebuilt instead of drafting from stale state. |
| #24 | The fused top-k mask probe runs with `fused_kv_rows` off, so it is no longer disabled by `!found_op`; DFly2 registers its flash-attention nodes. |
| #25 / #32 | DFly2 dense fallback keeps the newest 2,048 eligible cells (was unbounded and kept the oldest); QSA selections are looked up by original batch row and every cell is checked for sequence membership and position before gathering. |
| #26 / #27 | Graph-slot compute buffers and fused drafter weights appear in the memory breakdown (partial: fit estimation still omits them; issues stay open). |
| #28 | Drafter/target structural validation before graph construction (partial: no checkpoint/tokenizer fingerprint; issue stays open). |
| #29 | Backend greedy is used only when the effective sampler chain is argmax (covers `typ_p` and custom chains such as `samplers=["top_k"]`). |
| #30 | DFly2 reads weights from non-readable (`CPU_REPACK`) buffers without crashing. |
| #31 | `fused_kv_rows` vs `fused_kv_rows_batch` is chosen per batch shape (partial: probe coverage with `n_parallel > 1`; issue stays open). |
| #33 | `n_outputs == 0` small ubatches get their own graph slot; large ubatches keep sharing slot 9 (a separate large-ubatch slot added a second scheduler arena to every model, so it was dropped). |

### V100 A/B (V100 GPU1, `0020` → `0021` @ `dd60ec692`)

Tesla PG500-216 (V100 32GB, HBM2 ECC on), `CUDA_VISIBLE_DEVICES=1`, `base-exact.gguf` + `qsa-indexer-v2-q8_0.gguf` + `dfly2-p6c-Q4_K_M.gguf`, `-ngl 99 -np 1 -ngld 99 -fa 1`, greedy, 256 tokens (8k) / 192 tokens (27.4k, `-c 40960 -ctk q8_0 -ctv q8_0`, `prompt_n = 27,383`); configurations interleaved between builds, one run each.

| Configuration | 8k avg t/s | 27.4k t/s | 27.4k ms/rnd |
|---|---:|---:|---:|
| QSA baseline | 33.96 → 34.99 | 30.96 → 30.96 | — |
| DFly2 `n_max=3` | 50.79 → 51.82 | 43.78 → 40.26 | 57.40 → 63.26 |
| DFly2 `n_max=6` | 47.39 → 48.30 | 41.85 → 40.43 | 66.15 → 69.47 |
| Built-in MTP `n_max=3` | 56.37 → 57.46 | 43.70 → 46.23 (`tau 2.63 → 3.05`, different text) | 59.87 → 65.58 |
| DMTP `n_max=3` | 51.88 → 53.97 | 41.91 → 41.43 | 59.18 → 65.86 |

- Startup log (`-v`): `0020` `fused top-k mask probe emitted no matching nodes, set to disabled`; `0021` `fused top-k mask enabled`. 27.4k prefill `623 → 640 t/s`.
- Needle `AURORA-9421` PASS in every long run. QSA-baseline output identical between builds.
- The last 5 commits (`c4e83c2b5`, `a501f0788`, `cf70a5283`, `1cfa51800`, `e4d974eee`) were not re-benchmarked on V100 (both V100 host GPUs were in use by other jobs); they were verified on the RTX 4070 below.

### RTX 4070 checks (`1dc85518f` tree, `sm_89`, 27B partially offloaded `-ngl 23`)

- Selected `ctest` (`test-sampling`, `test-qsa-sidecar`, `test-server-component`, `test-generate-speculative-target`, `test-speculative-rejection-sampling`): **5/5 passed**.
- Single-slot greedy, no speculation: 3 prompts × 32 tokens **identical** to `dd60ec692`. DFly2 / MTP / DMTP run and accept drafts; image input with `mmproj` and DFly2 answers correctly.
- **Cross-sequence reads (#25/#32):** `-np 2`, DFly2, concurrent prompts of very different lengths so the batch is split; audited cells gathered by the drafter: `dd60ec692` **10,240** cells from the other sequence, `0021` **0**. A 1,783-token prompt run concurrently with a short one gives the same text and acceptance (`14/15`) as when run alone.
- **Slot copy (#23):** every shared-prompt copy transfers the speculative boundary state (`20,484` bytes = position + `n_embd` hidden row).
- **Sampler chain (#29):** `samplers=["top_k"], top_k=10, temperature=0` with MTP: `dd60ec692` forced `greedy`; `0021` keeps `top-k -> dist`, the same chain as without speculation.
- **Legacy restore (#23):** restoring a slot file without speculative state no longer drafts from stale MTP state; the prompt is reprocessed (`cache 0, prefill 1028`). Normal prompt-cache reuse is unaffected (`cache 1018, prefill 10`).
- **Graph slot (#33):** plain model compute buffer `39 → 24 MiB` versus `dd60ec692`; decode unchanged (5 interleaved rounds, median `9128 → 9142 t/s`).

### Clean 21-patch `git am`

All 21 patches (`0001`–`0021`) apply cleanly onto detached `a105b1924`; the resulting tree (`4ca317f32b7a`) is byte-identical to `qsa-llama.cpp` `HEAD` (`1dc85518f`). Patches `0001`–`0020` changed only in their `[PATCH n/21]` subject line.

## Patch `0022` — Contiguous `blk_k` Cache, Short-Context Bypass & `kv_rows` Fast Path (2026-12-09)

Partial mitigation for [issue #34](https://github.com/kuraneko1/llama.cpp-qsa-sidecar/issues/34) (`src/` only: `src/llama-memory-hybrid-idx.h`, `src/llama-memory-hybrid-idx.cpp`, `src/models/qsa.cpp`; zero CUDA kernels):

- **Short-context bypass (`n_kv <= indexer_top_k`)**: `build_qsa_sel` updates the pooled cache (`cpy_k` + `scatter_pooled`) and returns `nullptr` when `n_kv <= indexer_top_k` (and `!output_qsa_sel[il]`), so `qwen35` falls through to standard dense Flash Attention.
- **Contiguous pooled-key cache (`blk_k`)**: allocates a per-layer contiguous `[idx_dim, blk_n_slots]` buffer on the same device buffer type as each QSA layer (`indexer_kpool_own_block` only). When `blk_contiguous` holds, `build_qsa_sel` reads pooled keys directly via `view_pooled_contiguous` off `scatter_pooled`'s return tensor instead of `gather_pooled` (falling back to `gather_pooled` when fragmented or multi-seq). Opt-in `LLAMA_QSA_BLK_F16=1` stores `blk_k` as `GGML_TYPE_F16` (default `GGML_TYPE_F32`).
- **`kv_rows` fast path + 16-layer shared tensors**: exposes `all_top_live` in `llm_graph_input_kpool` (checked in `can_reuse`) to skip `top_score`, `live_pool`, and 2048-element `cast/mul/log` when all selected blocks are live, and shares `pzero`, `tail_f`, `live_tail`, `tail0`, `mask_top`, `pad_rows`, and `pad_mask` once per graph across all 16 QSA layers.

### Tests & V100 `llama-bench` (V100 GPU0, `0021` → `0022`)

- **CPU `test-qsa-sidecar`**: default `F32` **PASS**, `LLAMA_QSA_BLK_F16=1` **PASS** (budget / rollback / state restore / embedding all 0 errors).
- **CPU `test-llama-archs -a "^(dfly2|qwen35|qwen4exp)$"`**: **2/2 PASS** (`qwen35` NMSE `0.00e+00`, `qwen4exp` NMSE `0.00e+00`).
- **GPU greedy output parity (`llama-server` on V100 GPU0, `Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf`, `-ngl 99 -fa on -c 8192`, `0021` vs `0022`)**: **100% byte-identical** for both default `F32` and `LLAMA_QSA_BLK_F16=1` on short (`23` prompt tokens, `short_dense` bypass, 48 generated tokens) and long (`4,005` prompt tokens, contiguous `blk_k` + `kv_rows` `all_top_live` fast path, 32 generated tokens) prompts.
- **V100 `llama-bench`** (Tesla V100-PCIE-32GB GPU0, ECC off, `Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf`, `-ngl 99 -fa 1 -p 0 -n 128 -d 512,8192,27383 -r 2`):

| Context (`tg128`) | IKISUGI | llama.cpp dense | Patch `0021` | Patch `0022` (`F32`) | Patch `0022` (`LLAMA_QSA_BLK_F16=1`) |
|---|---:|---:|---:|---:|---:|
| `d512` (0.5k) | 40.97 (`24.41 ms`) | 41.49 (`24.10 ms`) | 38.61 (`25.90 ms`) | **40.19 ± 0.12** (`24.88 ms`) | 39.15 ± 1.41 (`25.54 ms`) |
| `d8192` (8k) | 39.01 (`25.64 ms`) | 38.99 (`25.65 ms`) | 36.04 (`27.75 ms`) | **36.82 ± 0.13** (`27.16 ms`) | **36.95 ± 0.04** (`27.06 ms`) |
| `d27383` (27k) | 38.73 (`25.82 ms`) | 34.26 (`29.19 ms`) | 34.88 (`28.67 ms`) | **36.17 ± 0.00** (`27.65 ms`) | **36.32 ± 0.07** (`27.53 ms`) |

- Closes ~40% of the 27k gap to IKISUGI (`2.85 ms → 1.71 ms/tok`) and puts QSA cleanly **+6.0%** ahead of dense (`36.32` vs `34.26 t/s`) at 27k; `d512` overhead vs dense drops from `1.80 ms` to `0.78 ms/tok`.
- Remaining ~`1.7 ms/tok` at 27k is CUDA-side fixed cost (`ggml_top_k` radix top-k, F32 `idx_q`/`idx_k` projection, score GEMM + remaining small `kv_rows` ops); issue #34 was closed as complete within the universal-`ggml`-ops scope of this distribution series.
- **Audit hardening & `ggml_gallocr` leaf fix**: two-pass release-then-acquire in `kpool_layout_update()`, `blk_relocated` forced re-population on `!keep`, unified multi-seq `blk_n_slots` sizing + `n_new_g` free-slot clamp, `single_seq_unq` check in `llm_graph_input_kpool::can_reuse()`, and omitting unconsumed scoring input leafs (`pool_cells` under `blk_contiguous`, and `pool_cells`/`pool_idxs`/`pool_mask`/`tail_idxs`/`dense_*` under `all_short_dense`) with `nullptr`-safe `set_input_kpool` so `ggml_gallocr` never reuses stale offsets when `n_pool` grows.

### V100 A/B with DFly2 / MTP / DMTP (V100 GPU0, `0021` → `0022`)

Tesla V100-PCIE-32GB GPU0, `base-exact.gguf` + `qsa-indexer-v2-q8_0.gguf` + `dfly2-p6c-Q4_K_M.gguf`, `-ngl 99 -np 1 -ngld 99 -fa 1`, greedy, 256 tokens (`8k`, avg of `code`/`math`/`ja`) / 192 tokens (`27.4k`, `-c 40960 -ctk q8_0 -ctv q8_0`, `prompt_n = 27,383`, needle `AURORA-9421` **PASS** in every long run):

| Configuration | 8k avg t/s (`0021` → `0022`) | 27.4k t/s (`0021` → `0022`) | 27.4k ms/rnd (`0021` → `0022`) |
|---|---:|---:|---:|
| QSA baseline | 38.04 → **39.60** (`+4.1%`) | 33.61 → **34.57** (`+2.9%`) | 29.59 → **28.78** (`-0.81 ms`) |
| DFly2 `n_max=3` | 57.18 → **58.31** (`+2.0%`) | 42.51 → 42.03 (`tau 2.46 → 2.43`) | 57.60 → **57.52** (`-0.08 ms`) |
| DFly2 `n_max=6` | 54.94 → **55.72** (`+1.4%`) | 42.79 → **43.35** (`+1.3%`) | 64.69 → **63.85** (`-0.84 ms`) |
| Built-in MTP `n_max=3` | 63.41 → **65.03** (`+2.6%`) | 49.83 → **50.25** (`+0.8%`) | 60.84 → **60.33** (`-0.51 ms`) |
| DMTP `n_max=3` | 59.52 → **60.59** (`+1.8%`) | 43.12 → 43.01 (`tau 2.74`) | 63.28 → 63.44 |

## Patch `0023` — Compact 1-Col Quantized Indexer Cache & Default `F16` `blk_k` (2026-12-09)

- **1-column `mem_idx` (`indexer_kpool_row = 1`)**: removes the unused second pooled-key column from `mem_idx` when `blk_k` is active (`qwen35`), eliminating `pzero_shared` and `ggml_concat` across all 16 QSA layers (`-50%` `mem_idx` VRAM).
- **Quantized `mem_idx` + default `F16` `blk_k`**: stores per-token raw indexer keys in `-ctk` precision (`Q8_0`/`F16`/`BF16`, clamping sub-8-bit types to `Q8_0`; opt-out `LLAMA_QSA_IDX_F32=1`) while keeping `F32` scoring accumulation, and defaults `blk_k` to `F16` (opt-out `LLAMA_QSA_BLK_F32=1` / `LLAMA_QSA_BLK_F16=0`).
- **Tests**:
  - CPU `test-qsa-sidecar`: **PASS** (budget / batch `1,3,5` / compact QSA union / rollback `0` / state restore `0` / embedding `0`).
  - CPU `test-llama-archs -a "^(dfly2|qwen35|qwen4exp)$"`: **2/2 PASS** (`qwen35` NMSE `0.00e+00`, `qwen4exp` NMSE `0.00e+00`).
  - GPU 1 27.4k Needle + DFly2 (`-c 40960 -ctk q8_0 -ctv q8_0`, `AURORA-9421`): `temp=0.0` (`37.74 t/s`, `tau=2.32`, `acc=91/170`, **PASS**) & `temp=0.7, top_p=0.95` (`40.38 t/s`, `tau=2.50`, `acc=96/161`, **PASS**).

### 262k Context (`-c 262144 -ctk q8_0 -ctv q8_0`) VRAM Comparison (V100 GPU1, `0022` → `0023`)

Tesla PG500-216 (32 GB, ECC on, usable `32,494 MiB`), `base-exact.gguf` + `qsa-indexer-v2-q8_0.gguf` + `dfly2-p6c-Q4_K_M.gguf`, `-ngl 99 -ngld 99 -fa 1 -np 1`:

| Configuration | `0022` VRAM | `0023` VRAM | Delta | Free VRAM (`0023`) |
|---|---:|---:|---:|---:|
| Dense FullAttn + MTP | 26,990 MiB | **26,990 MiB** | — | 5,505 MiB |
| QSA + MTP | 31,794 MiB | **27,988 MiB** | **-3,806 MiB** | **4,507 MiB** |
| QSA + DFly2 | 32,424 MiB | **28,618 MiB** | **-3,806 MiB** | **3,877 MiB** |
| QSA + DFly2 + MTP (DMTP) | OOM | **30,908 MiB (OK)** | **Fits in 32 GB** | **1,587 MiB** |

QSA indexer cache at 262k drops from **`4,608.0 MiB`** (`4,096.0 MiB` `f32` `mem_idx` + `512.0 MiB` `f32` `blk_k`) to **`800.5 MiB`** (`544.0 MiB` `q8_0` `mem_idx` + `256.5 MiB` `f16` `blk_k`, **`-82.6%`**).

## Patches `0024`–`0026` — Volta Sparse MMA, Direct Block-ID `qsa-attn.cu` (`dp4a`) & Chunked GPU `pool_mask` (2026-12-10)

- **Patch `0024`**: Enables Volta SM70 sparse MMA F16 FlashAttention prefill (`192k` PP `416.69 → 726.02 t/s`, `+74.2%`, 7/7 256k Needle PASS).
- **Patch `0025`**: Upgrades sparse MMA prefill to `ncols1=4, ncols2=8`, adds OOM-safe 64 MiB coalesced VMM growth, skips `output_qsa_sel` during prefill (`n_outputs == 0`), and adds `LLAMA_QSA_INDEXER_FP32=0` opt-out (`256k` PP `705.97 → 755.60 t/s`, `+7.0%`).
- **Patch `0026`**:
  - Ports direct block-ID QSA sparse attention (`qsa-attn.cuh`, `qsa-attn.cu`, `qsa-attn-kernels.cuh`) with `dp4a` enabled by default (`GGML_CUDA_QSA_DP4A=0` opt-out), gated on `op_params[6] == QSA_ATTN_R` and `kv_blk_aligned` single-sequence 4-aligned contiguous blocks. Eliminates the `[n_kv, n_tokens]` dense mask scatter (`512 MiB/layer`) and full-cache sparse-index scan (`~16 GB/ubatch` at 256k).
  - Replaces host-filled `pool_mask` (`256 MB/ubatch` CPU fill + PCIe H2D upload) with GPU-computed causal visibility in `<= 64 MiB` token chunks (`n_pool * n_idx_h * chunk * 4B <= 64 MiB`), eliminating the `1,024 MiB` unchunked indexer `score` buffer.
  - Sets `blk_contiguous` and `kv_blk_aligned` in `llama_memory_hybrid_idx_context::init_full()` so `graph_reserve` reserves the compact chunked/direct-block workspace instead of the legacy dense-mask worst case.
- **Tests (`0026`)**:
  - `CUDA_VISIBLE_DEVICES=0 ./test-qsa-sidecar`: **OK** (batch `1/3/5` diff `0`, rollback `0`, state restore `0`, embedding `0`).
  - `git apply --check patches/0026-*.patch`: **OK**.

### 262k VRAM Breakdown & Full-Sweep A/B (V100 host GPU 0: Tesla V100-PCIE-32GB, ECC off, `-c 262144 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on -np 1`)

`base-exact.gguf` + `qsa-indexer-v2-f16.gguf` + `dfly2-p6c-Q4_K_M.gguf`, `--spec-draft-n-ubatch 512 --spec-draft-n-max 6 --spec-draft-n-min 1`, `thinking=low`:

| Buffer / Metric | Patch `0025` | Patch `0026` | Delta |
|---|---:|---:|---:|
| Target `CUDA0` compute buffer (`sched_reserve`) | 2,013.60 MiB | **306.56 MiB** | **-1,707.04 MiB (-84.8%)** |
| Target `CUDA_Host` compute buffer (`sched_reserve`) | 340.07 MiB | **83.57 MiB** | **-256.50 MiB (-75.4%)** |
| Startup total VRAM (`nvidia-smi`, idle server) | ~30,536 MiB | **27,450 MiB** | **-3,086 MiB (5,045 MiB free)** |
| Peak live VRAM @ 256k (`255,832 tok`) | 32,124 MiB | **28,928 MiB** | **-3,196 MiB (3,567 MiB free)** |

| Target | Depth | PromptN | `0024` PP | `0025` PP | `0026` PP | `0026` TG | `0026` MeanL | `0026` VRAM (Used/Free) | `0026` Wall | Needle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 32,768 | 75% | 32,791 | 843.70 t/s | 880.28 t/s | 863.94 t/s | 62.39 t/s | 4.90 | 28,874 / 3,621 MiB | 39.7s | PASS (`ALTAIR-2651`) |
| 65,536 | 50% | 65,714 | 812.72 t/s | 856.96 t/s | 846.46 t/s | 53.17 t/s | 4.50 | 28,908 / 3,587 MiB | 80.1s | PASS (`DENEB-7193`) |
| 196,608 | 67% | 196,439 | 726.02 t/s | 759.15 t/s | **794.42 t/s** | 47.72 t/s | 4.33 | 28,914 / 3,581 MiB | 251.0s | PASS (`SIRIUS-8065`) |
| 256,000 | 50% | 255,832 | 705.97 t/s | 755.60 t/s | **771.53 t/s** | 49.84 t/s | 4.29 | **28,928 / 3,567 MiB** | 338.7s | PASS (`POLARIS-3947`) |

---

## Patch `0027` Verification (2026-12-10, V100 32GB GPU 0)

- **Scope:** Deduplicate DFly2 unfused source weights in VRAM (`create_tensor_cpu()` using plain readable CPU buffer type directly so `dfly2_weight_is_readable()` succeeds on CPU-only / `--no-host` and `--no-mmap` avoids `CUDA_Host` pinning) when `dfly2_init_lm_head()` fuses them into `buf_dfly2_lm_head`.
- **Clean patch series:** All 27 patches (`0001`–`0027`) applied cleanly via `git am` onto upstream `a105b1924` (`27` commits, exit `0`).
- **Unit test:** `CUDA_VISIBLE_DEVICES=0 ./test-qsa-sidecar` — **PASS (`OK`)**, max logit diff `0` on budget-above-context / rollback / state restore / embedding input.
- **262k VRAM (`-c 262144 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on -np 1`):**
  - `DFly2 Q4_K_M`: `CUDA0 model buffer` `1,200.31 → 435.18 MiB` (**`-765.13 MiB`**), idle `27,402 → 26,636 MiB` (`-766 MiB`), 5.6k live `28,446 → 27,654 MiB` (`-792 MiB`), 32k live **`27,776 MiB` used / `4,719 MiB` (`4.61 GiB`) free**, `PP(32,718) = 880.49 t/s`, Needle `VEGA-4812` **PASS**.
  - `DFly2 Q8_0`: `CUDA0 model buffer` `2,179.02 → 723.15 MiB` (**`-1,455.87 MiB`**), idle **`27,614 MiB`** (`26.97 GiB`).
- **Base Dense vs QSA vs MTP compute buffer audit (262k, `q8_0` KV + FA):**
  - Base Dense (`-ub 1024`): `1,736.04 MiB` (`1,024.00 MiB` CUDA FA `f16_extra` 1-layer `q8_0→f16` scratch + `512.00 MiB` `kq_mask` + `~200 MiB` act); at `-ub 128`, `1,113.01 MiB` (`f16_extra` is `n_ctx`-bound).
  - QSA (`-ub 1024`): `306.56 MiB` (avoids both `f16_extra` and full `kq_mask` via sparse `kv_union_rows`).
  - Built-in MTP (`--spec-draft-n-ubatch 128`, F16 draft KV): draft compute `648.03 → 81.00 MiB` (`-567.03 MiB`), idle `26,618 MiB`; quantizing 1-layer MTP KV to `q8_0` triggers `+1,027 MiB` draft compute (`81 → 1,108 MiB`, net `+547 MiB`).
