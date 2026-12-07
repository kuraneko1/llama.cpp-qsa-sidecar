# Verification (2026-12-07)

Models used:

- **merged**: unsloth Qwen3.8-27B-GGUF UD-Q4_K_M (revision `4ca72078`) with the 80 QSA v2 indexer tensors grafted in.
- **exact base**: the merged GGUF with the indexer stripped by `scripts/qsa-strip-indexer.py`. It has exactly the same weights as merged.
- **another revision**: unsloth UD-Q4_K_M from a different revision (sha256 `1bce504d…`), used to check that the sidecar works on a different quantized file.

GPUs: RTX 4070 12 GB (sm_89, 27B partially offloaded) and V100 32 GB (sm_70, fully offloaded).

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
| exact base + sidecar (4070) | 16k | 2 | 5.505 | 5.276 | 0.958 | 0.0445 | 96.12% |
| merged (4070) | 16k | 2 | 5.505 | 5.276 | 0.958 | 0.0445 | 96.12% |
| another revision + sidecar (V100) | 16k | 2 | 5.181 | 5.053 | 0.975 | 0.0216 | 97.05% |
| another revision + sidecar (V100) | 32k | 1 | 6.003 | 6.010 | 1.001 | 0.0054 | 96.94% |
| exact base + sidecar (V100 GPU 0) | 32k | 1 | 6.026 | 6.023 | 0.999 | 0.0058 | 96.58% |

### Long-context Recall Grid (V100 32 GB GPU 0, `-c 131072 -ctk q8_0 -ctv q8_0 -fa on`, WikiText haystack)

Passkey extraction across 3 depths (10%, 50%, 90%) × 3 context lengths (`32,301` / `63,769` / `117,369` tokens), cold `cache_prompt=false`, greedy:

| context | depth 10% | depth 50% | depth 90% | QSA sidecar time | dense time |
|---|---|---|---|---:|---:|
| 32k (`32,301` tok) | **PASS / PASS** | **PASS / PASS** | **PASS / PASS** | 44.2–45.1 s | 43.4–43.9 s |
| 64k (`63,769` tok) | **PASS / PASS** | **PASS / PASS** | **PASS / PASS** | 102.8–104.7 s | 100.2–101.5 s |
| 120k (`117,369` tok) | **PASS / PASS** | **PASS / PASS** | **PASS / PASS** | 239.7–240.7 s | 231.9–232.9 s |

**9/9 (100%) PASS** for both `base-exact + qsa-indexer-v2.gguf` and dense (`24.0 GiB` VRAM on V100).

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
