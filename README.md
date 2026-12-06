[DFly2 Paper](https://arxiv.org/abs/2611.34776) | [QSA Paper](https://arxiv.org/abs/2608.30320) | [GGUF Sidecars](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF) | [BF16 Checkpoint](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2) | [QSA Full GGUFs](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF) | [Training Code](https://github.com/kuraneko1/qsa-dfly2) | [Verification Log](VERIFICATION.md) | [X](https://x.com/_ryu15_)

# llama.cpp QSA & DFly2 Sidecar Patches

> ## ⚠️ Research Preview — DFly2 Architecture Verification (Not Faster Than Built-in MTP Yet)
>
> **The DFly2 sidecar in this repository is a research preview for architectural verification.**
> At the current Step 3100 checkpoint and runtime state, **DFly2 (`55.63 t/s` @ 8k, `47.54 t/s` @ 27.4k) does not yet beat Qwen3.8-27B's built-in MTP head (`62.04 t/s` @ 8k, `54.79 t/s` @ 27.4k)**. For maximum out-of-the-box speed today, use `--spec-type draft-mtp`.
>
> **What this release demonstrates:** it verifies the paper [*DFly2: Turbocharging Long-Context Speculative Decoding*](https://arxiv.org/abs/2611.34776) ([Tencent/AngelSpec](https://github.com/Tencent/AngelSpec)) end-to-end in `llama.cpp` — proving that **target KV-cache sharing (0 MiB draft KV)**, **QSA Top-K index sharing (zero draft indexer)**, **zero separate draft prefill**, and **Hadamard-rotated `q8_0` KV compatibility** work cleanly in a single `splits = 1` graph using strictly universal `ggml` ops.

[![llama.cpp](https://img.shields.io/badge/llama.cpp-b13004%20(a105b1924)-1f6feb)](https://github.com/ggml-org/llama.cpp)
[![GGUF](https://img.shields.io/badge/Hugging%20Face-Qwen3.8--27B--QSA--DFly2--GGUF-ff9d00)](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF)
[![Checkpoint](https://img.shields.io/badge/Checkpoint-Qwen3.8--27B--QSA--DFly2%20(Step%203100)-8250df)](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Patches (`0001`–`0010`) for [llama.cpp](https://github.com/ggml-org/llama.cpp) tag `b13004` (commit `a105b1924`) adding:

1. **QSA v2 Indexer Sidecar (`--qsa-indexer`)** — attach Qwen Sparse Attention to any dense Qwen3.8-27B GGUF quantization at load time without repackaging the base model.
2. **DFly2 Drafter Sidecar (`--spec-type draft-dfly2`)** — block-parallel speculative drafter sharing the target QSA KV cache and Top-K indices (zero draft KV cache, Hadamard-aware quantized KV support, `splits = 1`).
3. **QSA + MTP Fix & Adaptive Early Stopping (`0007`–`0008`)** — eliminates `kv_rows` CPU fallback on MTP/multi-token batches and adds backend-agnostic online expected-value draft truncation + EOG guard for both `draft-mtp` and `draft-dfly2`.

```sh
# QSA v2 + built-in MTP (fastest out-of-the-box)
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --qsa-indexer qsa-indexer-v2.gguf --spec-type draft-mtp --spec-draft-n-max 3

# QSA v2 + DFly2 drafter sidecar (auto-detects --spec-type draft-dfly2)
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --qsa-indexer qsa-indexer-v2.gguf -md dfly2-p6c-Q4_K_M.gguf -ngld 99 --spec-draft-n-max 3
```

Status: **Release complete — all 10 patches (`0001`–`0010`) verified on V100 32 GB (all-7-arch CUDA 12.9 build `sm_70`–`120a` passes) and apply cleanly via `git am` on `b13004`.** Future optional tuning (Turing+ benchmarks, native multi-token `kv_rows`) is tracked in [issue #1](../../issues/1).

---

## Overview

- **What QSA does:** in each of the 16 attention layers of Qwen3.8-27B (`3, 7, …, 63`), a lightweight indexer scores the past context in blocks of 4 tokens. Each token attends only to the top 512 blocks (2048 tokens) plus its own block.
- **The QSA sidecar:** a 200 MiB GGUF holding only the 80 F32 indexer tensors (`adapter.type = qsa_indexer`). At load time it attaches to any dense Qwen3.8-27B GGUF quantization without modifying the base file.
- **The DFly2 sidecar:** a 5-layer block-parallel speculative drafter (`dfly2-p6c-Q4_K_M.gguf`, 1.20 GiB) that shares the target model's QSA KV cache, Top-K indices, token embeddings, and reduced 48k LM head (`splits = 1`, 0 MiB CPU compute).
- **Design policy:** strictly universal existing `ggml` operations — **zero GPU-specific CUDA kernels** — so all improvements work across CUDA (Volta through Blackwell), Vulkan, Metal, and CPU.

## Patches

| # | Content |
|---|---|
| 0001 | `llama : load sidecar GGUF files, add a QSA indexer sidecar (--qsa-indexer)` — generic sidecar GGUF loading (`llama_model_params::sidecar_paths`), the `--qsa-indexer` / `LLAMA_ARG_QSA_INDEXER` option, and load-time validation |
| 0002 | `model : Qwen Sparse Attention (QSA) for qwen35` — QSA path for `qwen35`, sharing helpers factored out of `qwen4exp`; `qwen4exp` builds the same graph as before |
| 0003 | `convert, docs, tests : QSA indexer sidecar` — `convert_qsa_indexer_to_gguf.py`, `scripts/qsa-strip-indexer.py`, `docs/qsa-sidecar.md`, `tests/test-qsa-sidecar` |
| 0004 | `llama-bench : support --qsa-indexer sidecar option` — `--qsa-indexer` / `LLAMA_ARG_QSA_INDEXER` support in `llama-bench` (supports sweeping dense vs QSA in one run) |
| 0005 | `qsa : use ggml_flash_attn_ext_rows (kv_rows) for single-token decode` — passes selected cells directly to `ggml_flash_attn_ext_rows` on all CUDA generations (including Volta `sm_70`), CPU, and Vulkan; +22.7% faster than dense at 64k on V100 |
| 0006 | `dfly2 : add DFly2 drafter sidecar architecture and draft-dfly2 speculator` — `convert_dfly2_to_gguf.py`, `LLM_ARCH_DFLY2` (BF16/Q8_0/Q4_K_M), reduced 48k GPU LM head + token embeddings (`splits=1`), Hadamard un-rotation for quantized KV, and `--spec-type draft-dfly2` (auto-detected) |
| 0007 | `qsa : avoid kv_rows CPU fallback on MTP contexts and multi-token batches` — stops MTP draft contexts from inheriting QSA `auto_fkvr` and probes multi-token `kv_rows` batch support when `kv_unified` is enabled (fixes 3.25× 27k MTP slowdown on Volta / pre-Turing GPUs) |
| 0008 | `spec : add online cost-model early stopping, EOG guard, and DFly2 top-1 softmax prob` — backend-agnostic online EMA expected-value draft truncation (`LLAMA_SPEC_ADAPTIVE=0` to disable) + EOG stop guard for `draft-mtp` and `draft-dfly2`, plus in-graph DFly2 top-1 softmax confidence when `conf_proj` is absent |
| 0009 | `dfly2 : move Hadamard rotation to Q/O, hoist F16 KV cast, and reuse host scratch` — rotates small Q/O (`l_blk` rows) instead of 2,048-row K/V under quantized KV (`-ctk/-ctv q8_0`), casts `corr_ctx_k/v` to F16 once outside the slot loop, scalarizes `d2t` cast, and eliminates per-round host vector allocations (27k DFly2 `42.75 → 44.03 t/s`, `-2.95 ms/rnd`) |
| 0010 | `spec,qsa,dfly2 : GPU backend greedy verify, QSA union gather, 10-slot graph arenas, and DFly2 corr fusion` — auto-enables GPU `ggml_argmax` backend sampling for pure greedy speculative verify (`LLAMA_SPEC_BACKEND_GREEDY=0` to disable), compacts long-context QSA verify (`T=2..8`) to a static Top-K union (`LLAMA_QSA_UNION_VERIFY=0` to disable), buckets `gf_res_prev` into 10 `n_tokens` arenas to stop CUDA/backend graph thrashing, splits & vertically fuses DFly2 `IntraBlockCorrection` projections (`corr_h`/`corr_e`), hoists norms/transpose/softmax, and fixes multi-slot adaptive detection (8k DFly2 `53.47 → 55.63 t/s`, 27k DFly2 `n_max=6` `41.21 → 47.54 t/s`, 27k MTP `52.02 → 54.79 t/s`) |

42 files changed, +4237 / −375.

## Build

```sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout b13004
git am /path/to/llama.cpp-qsa-sidecar/patches/*.patch

# CUDA example (requires CUDA 12.8 or later when 120a is included)
cmake -B build -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70-real;75-real;80-real;86-real;89-real;90-real;120a-real"
cmake --build build -j
```

`git am` on `b13004` (`a105b1924`) was verified to reproduce the exact development tree.

## Usage

Prebuilt GGUF sidecars (`qsa-indexer-v2.gguf` and `dfly2-p6c` in Q4_K_M / Q8_0 / BF16) are hosted at **[higa2515/Qwen3.8-27B-QSA-DFly2-GGUF](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF)**, and the original Step 3100 BF16 safetensors checkpoint is at **[higa2515/Qwen3.8-27B-QSA-DFly2](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2)**.

```sh
# Convert QSA indexer from a merged QSA GGUF (byte-exact copy)
python convert_qsa_indexer_to_gguf.py Qwen3.8-27B-QSA-Q4_K_M.gguf \
  --outfile qsa-indexer-v2.gguf --indexer-version v2

# Convert QSA indexer from PyTorch weights (.safetensors / .pt; norms folded as 1 + w in F32)
python convert_qsa_indexer_to_gguf.py qsa_indexers.pt \
  --outfile qsa-indexer-v2.gguf --indexer-version v2

# Convert DFly2 drafter checkpoint to GGUF (BF16) and quantize to Q4_K_M
python convert_dfly2_to_gguf.py dfly2-p6c-angelspec-v2/ --outfile dfly2-p6c-BF16.gguf
./build/bin/llama-quantize dfly2-p6c-BF16.gguf dfly2-p6c-Q4_K_M.gguf Q4_K_M

# Run QSA only
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --qsa-indexer qsa-indexer-v2.gguf
# Run QSA + MTP
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --qsa-indexer qsa-indexer-v2.gguf --spec-type draft-mtp --spec-draft-n-max 3
# Run QSA + DFly2 drafter sidecar (auto-detects --spec-type draft-dfly2)
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --qsa-indexer qsa-indexer-v2.gguf -md dfly2-p6c-Q4_K_M.gguf -ngld 99 --spec-draft-n-max 3
```

The sidecar format, load-time validation, computation details, and limitations are documented in `docs/qsa-sidecar.md` (added by patch `0003`).

### Main limitations

- The MTP (NextN) layer attends densely.
- In requests with image, video or other embedding input, tokens from the first embedding input onward attend densely.
- `llama-quantize` does not accept QSA indexer sidecars by design (the indexer is always F32 and never quantized).
- The indexer key cache is always F32: 16 KiB per cell (256 MiB at 16k).
- Single-token QSA decode uses `ggml_flash_attn_ext_rows` (`kv_rows`, patch `0005`) on all CUDA generations including Volta (+4.5% at 32k, +22.7% at 64k vs dense on V100). Multi-token verify uses the full-context QSA mask; multi-token `kv_rows` and Turing+ benchmarks are tracked in #1.


## Drafter Architecture Comparison (DFly2 vs Built-in MTP vs Other Drafters)

Credit: [*DFly2: Turbocharging Long-Context Speculative Decoding*](https://arxiv.org/abs/2611.34776) ([Tencent/AngelSpec](https://github.com/Tencent/AngelSpec)). This patch set verifies the paper's core mechanism — **sharing both the target KV cache and QSA Top-K block indices** — directly inside `llama.cpp`:

| Feature / Resource | **DFly2 (This Research Release)** | **Built-in MTP (`blk.64`)** | **EAGLE-3 / DFlash (Typical)** | **Standalone Draft Model (0.8B–4B)** |
|---|---|---|---|---|
| **Extra Draft KV Cache** | **0 MiB** (shares target QSA KV even at 128k–262k) | Own 1-layer dense KV (~0.25 GiB @ 32k, ~1.0 GiB @ 128k F16; half in `q8_0`) | Own 1–5 layer KV (~0.25–1.25 GiB @ 32k, ~1–5 GiB @ 128k) | Own full 24–36 layer KV (multi-GiB at 128k) |
| **Target KV Sharing** | **Yes** — paired target QSA layers `[47, 51, 55, 59, 63]` (incl. Hadamard `q8_0` KV) | No (maintains own KV) | No (maintains own KV) | No |
| **QSA Top-K Index Sharing** | **Yes** — reuses target `t_qsa_sel` directly (zero draft indexer) | No (attends densely over full context) | No | No |
| **Separate Draft Prefill** | **None (`0 ms`)** — gathers target KV on demand | Yes (1-layer prefill + catch-up) | Yes | Yes (full prompt prefill) |
| **Extra Weight VRAM** | `1.20 GiB` (`Q4_K_M`, 5L + `IntraBlockCorrection` + shared 48k head) | **0 MiB extra** (built into target GGUF; reads shared 248k head) | ~0.4–1.5 GiB | ~0.5–2.5 GiB |
| **Draft Rollout** | 5L block-parallel + in-graph `IntraBlockCorrection` (`gamma = 6`, `splits = 1`) | Sequential 1-token autoregressive | Sequential / tree (EAGLE-3) or block-parallel (DFlash) | Sequential autoregressive |
| **V100 8k Decode (`Q4_K_M`)** | `55.63 t/s` (`n_max=3`, `43.4 ms/rnd`) | **`62.04 t/s`** (`n_max=3`, fastest today) | — | — |
| **V100 27.4k Decode (`q8_0` KV)** | `47.54 t/s` (`n_max=6`, `tau = 3.05`) | **`54.79 t/s`** (`n_max=3`, `tau = 3.05`, fastest today) | — | — |
| **Status / Best Use** | **Research verification** (zero-KV, zero-prefill long-context drafter design) | **Production default** (fastest today on Qwen3.8-27B QSA) | Requires per-model training + own KV | Heavy KV & prefill overhead at long context |

### Paper Mechanisms Verified in `llama.cpp`
- **Target KV-Cache Sharing (`0 MiB` draft KV):** `src/models/dfly2.cpp` directly gathers K/V rows from the target context's paired QSA layers `[47, 51, 55, 59, 63]`, applying orthogonal Hadamard rotation on small Q/O (`l_blk` rows) to stay lossless with quantized `-ctk q8_0 -ctv q8_0` target caches.
- **QSA Top-K Index Sharing:** Target QSA layers export selected cell indices (`t_qsa_sel`), which DFly2 reuses directly without running its own indexer or scanning the full context.
- **Zero Draft Prefill & Single-Graph Rollout (`splits = 1`):** No draft prompt prefill is needed; all 5 backbone layers, `IntraBlockCorrection` (with bit-exact load-time `corr_h`/`corr_e` fusion), and 48k reduced-vocab argmax execute inside one GPU graph.

## Benchmark & Verification Summary

Full logs and tables are in [VERIFICATION.md](VERIFICATION.md).

### Speed Highlights (Tesla V100-PCIE-32GB GPU 0, `Q4_K_M`)

![Qwen3.8-27B QSA v2 + DFly2 / MTP benchmarks on V100 32GB](assets/dfly2-benchmarks.png)

| Workload | QSA Baseline | QSA + DFly2 (`Q4_K_M`) | QSA + MTP (`n_max=3`) |
|---|---:|---:|---:|
| Short-context (`-c 8192`, math / code / ja avg) | 37.83 t/s | **55.63 t/s** (1.47×; math `64.04 t/s`, `43.4 ms/rnd`) | **62.04 t/s** (1.64×; math `70.04 t/s` @ `n_max=5`) |
| 27.4k long-context (`-c 40960 -ctk q8_0 -ctv q8_0`) | 33.22 t/s | **47.54 t/s** @ `n_max=6` (1.43×, `tau=3.05`, needle PASS) | **54.79 t/s** (1.65×, prefill 37.87 s, needle PASS) |
| 64k single-token decode vs dense | **33.56 t/s** (+22.7% vs 27.36 dense) | — | — |

### Correctness & Build Checks

| Item | Result |
|---|---|
| Stripped base + sidecar vs merged QSA (4 prompts) | **Pass**: logits bit-identical at every position, greedy 64 tokens identical, selected blocks identical |
| Selection semantics vs PyTorch reference & batch invariance | **Pass**: Jaccard ≥ 0.992 vs reference; V100 1-tok vs verify-batch self-consistency 3056/3056 |
| Rollback under MTP + QSA | **Pass**: bit-exact on both checkpoint and RS (`n_rs_seq=3`) paths |
| Load validation & unchanged `qwen4exp` / dense graphs | **Pass** |
| `test-backend-ops` & `ctest` | **Pass**: 3288/3288 builtin, sparse FA 50/50, mulmat-f32 322/322; 68/71 ctest (3 env skips) |
| KL / PPL vs dense (16k / 32k) & Recall Grid (32k / 64k / 120k) | **Pass**: 32k KLD 0.0058 / PPL ratio 0.9994; **9/9 (100%)** needle recall up to 120k |
| Multimodal (`llama-mtmd-cli`) & `llama-bench --qsa-indexer` | **Pass**: bit-identical multimodal output vs dense |
| All-7-arch CUDA 12.9 build (`sm_70/75/80/86/89/90/120a`) | **Pass**: 0 non-deprecation warnings (153 ELFs verified per arch) |

## Papers, Credits & License

- **License:** [MIT](LICENSE)
- **Upstream runtime:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)
- **Tencent DFly2 & AngelSpec:** *DFly2: Turbocharging Long-Context Speculative Decoding* ([arXiv:2611.34776](https://arxiv.org/abs/2611.34776), [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec), Apache-2.0) — KV-sharing & index-sharing block-parallel speculative drafter architecture (`IntraBlockCorrection`, gated anchor fusion, online distillation).
- **Tencent Hunyuan Hy4-Flash:** [Tencent-Hunyuan/Hy4-flash](https://github.com/Tencent-Hunyuan/Hy4-flash) — sparse-attention + DFly2 co-design reference.
- **Qwen3.5 / Qwen3.8 & QSA reference:** [higa2515/Qwen3.8-27B-QSA-BF16](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16) (`indexer.py`, `modeling_qsa.py`), [higa2515/Qwen3.8-27B-QSA-GGUF](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF).
- **Strata:** [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT) — online expected-value cost-model controller (`hy4_spec`) design inspiration for patch `0008`.
- **Prebuilt GGUFs, Step 3100 checkpoint & training repo:** [higa2515/Qwen3.8-27B-QSA-DFly2-GGUF](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF), [higa2515/Qwen3.8-27B-QSA-DFly2](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2) (Apache-2.0), [kuraneko1/qsa-dfly2](https://github.com/kuraneko1/qsa-dfly2).
