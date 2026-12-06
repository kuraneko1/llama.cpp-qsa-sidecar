# llama.cpp QSA & DFly2 sidecar patches

Patches for [llama.cpp](https://github.com/ggml-org/llama.cpp) tag `b13004` (commit `a105b1924`). With them, any Qwen3.8-27B GGUF can run QSA (Qwen Sparse Attention): the QSA indexer comes from a separate small GGUF file (the sidecar). A merged QSA model is no longer required.

```sh
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --qsa-indexer qsa-indexer-v2.gguf
```

Status: **QSA indexer + DFly2 drafter sidecars verified on V100 32 GB (all-7-arch CUDA 12.9 build `sm_70`–`120a` passes).** Remaining performance tuning (Turing+ benchmarks, multi-token verify `kv_rows`) is tracked in [issues](../../issues).

---

## Overview

- **What QSA does:** in each of the 16 attention layers of Qwen3.8-27B (3, 7, …, 63), a small indexer scores the past context in blocks of 4 tokens. Each token attends only to the top 512 blocks (2048 tokens) plus its own block.
- **The sidecar:** a GGUF holding only the indexer, as 80 F32 tensors with the `qsa_indexer` adapter metadata. At load time it is attached to a dense Qwen3.8-27B GGUF; the model file itself is not modified. Any quantization should work.
- **Design policy:** these patches are not optimized for one GPU generation. They use only existing ggml operations, with no new CUDA kernels, and leave kernel and type choices to ggml on each backend and GPU generation. The V100-oriented llama.cpp fork is used only as a reference for semantics and numerics; none of its code was taken.

## Patches

| # | Content |
|---|---|
| 0001 | `llama : load sidecar GGUF files, add a QSA indexer sidecar (--qsa-indexer)` — generic sidecar GGUF loading (`llama_model_params::sidecar_paths`), the `--qsa-indexer` / `LLAMA_ARG_QSA_INDEXER` option, and load-time validation |
| 0002 | `model : Qwen Sparse Attention (QSA) for qwen35` — QSA path for qwen35, sharing helpers factored out of qwen4exp; qwen4exp builds the same graph as before |
| 0003 | `convert, docs, tests : QSA indexer sidecar` — `convert_qsa_indexer_to_gguf.py`, `scripts/qsa-strip-indexer.py`, `docs/qsa-sidecar.md`, `tests/test-qsa-sidecar` |
| 0004 | `llama-bench : support --qsa-indexer sidecar option` — `--qsa-indexer` / `LLAMA_ARG_QSA_INDEXER` support in `llama-bench` (supports sweeping dense vs QSA in one run) |
| 0005 | `qsa : use ggml_flash_attn_ext_rows (kv_rows) for single-token decode` — passes selected cells directly to `ggml_flash_attn_ext_rows` on all CUDA generations (including Volta `sm_70`), CPU, and Vulkan; +22.7% faster than dense at 64k on V100 |
| 0006 | `dfly2 : add DFly2 drafter sidecar architecture and draft-dfly2 speculator` — `convert_dfly2_to_gguf.py`, `LLM_ARCH_DFLY2` (BF16/Q8_0/Q4_K_M), reduced 48k GPU LM head + token embeddings (`splits=1`), Hadamard un-rotation for quantized KV, and `--spec-type draft-dfly2` (auto-detected) |
| 0007 | `qsa : avoid kv_rows CPU fallback on MTP contexts and multi-token batches` — stops MTP draft contexts from inheriting QSA `auto_fkvr` and probes multi-token `kv_rows` batch support when `kv_unified` is enabled (fixes 3.25× 27k MTP slowdown on Volta / pre-Turing GPUs) |
| 0008 | `spec : add online cost-model early stopping, EOG guard, and DFly2 top-1 softmax prob` — backend-agnostic online EMA expected-value draft truncation (`LLAMA_SPEC_ADAPTIVE=0` to disable) + EOG stop guard for `draft-mtp` and `draft-dfly2`, plus in-graph DFly2 top-1 softmax confidence when `conf_proj` is absent |

37 files changed, +3712 / −356.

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

`git am` on b13004 was checked to reproduce exactly the same tree as the development branch.

## Usage

Prebuilt sidecar weights (`qsa-indexer-v2.gguf` and the Phase 3 DFly2 drafter `dfly2-p6c-angelspec-v2`) are hosted at [higa2515/Qwen3.8-27B-QSA-DFly2](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2).

```sh
# Create a sidecar from a merged QSA GGUF (indexer tensors are copied byte for byte)
python convert_qsa_indexer_to_gguf.py Qwen3.8-27B-QSA-Q4_K_M.gguf \
  --outfile qsa-indexer-v2.gguf --indexer-version v2

# Create a sidecar from the training weights (.safetensors / .pt; norms stored as 1 + w in F32)
python convert_qsa_indexer_to_gguf.py qsa_indexers.pt \
  --outfile qsa-indexer-v2.gguf --indexer-version v2

# Run
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --qsa-indexer qsa-indexer-v2.gguf
# Works together with MTP
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --qsa-indexer qsa-indexer-v2.gguf --spec-type draft-mtp
# Works together with DFly2 drafter sidecar (auto-detects --spec-type draft-dfly2)
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf --qsa-indexer qsa-indexer-v2.gguf -md dfly2-p6c-Q4_K_M.gguf -ngld 99 --spec-draft-n-max 3
```

The sidecar format, the load-time checks, the computation and the limitations are described in `docs/qsa-sidecar.md`, which patch 0003 adds.

### Main limitations

- The MTP (NextN) layer attends densely.
- In requests with image, video or other embedding input, tokens from the first embedding input onward attend densely.
- `llama-quantize` does not accept sidecars by design (the indexer is always F32 and never quantized).
- The indexer key cache is always F32: 16 KiB per cell, 256 MiB at 16k.
- **Speed:** Single-token QSA decode uses `ggml_flash_attn_ext_rows` (`kv_rows`, patch 0005) on all CUDA generations including Volta (+4.5% at 32k, +22.7% at 64k vs dense on V100). Multi-token verify still uses the full-context QSA mask; multi-token `kv_rows` and Turing+ benchmarks are tracked in #1.

## Verification summary

Details are in [VERIFICATION.md](VERIFICATION.md).

| Item | Result |
|---|---|
| Stripped base + sidecar vs merged QSA, real weights, 4 prompts | **Pass**: logits at every position bit-identical, greedy 64 tokens identical, selected block sets identical |
| Selection semantics vs PyTorch reference & batch invariance | **Pass**: Jaccard ≥ 0.992 vs reference; V100 real-weight 1-tok vs verify-batch self-consistency 3056/3056 (mean J 0.994–0.995, 100% swaps within 2× score noise) |
| Rollback under MTP + QSA | **Pass**: bit-exact on both the checkpoint path and the RS path |
| Load errors: merged + sidecar, target mismatches, wrong shape, non-adapter file, missing file | **Pass** |
| qwen4exp / dense qwen35 / qwen35moe unchanged | **Pass**: every node of the graph identical before and after |
| test-backend-ops (builtin + realistic QSA inputs) | **Pass**: 3288/3288 builtin, sparse FA 50/50, mulmat-f32 322/322, `qsa_ops_check` FA/TOP_K/CPY all pass |
| ctest (CPU) | 68/71; the 3 failures are environmental (missing git-lfs or torch) |
| KL / PPL vs dense at 16k / 32k | **Pass**: 16k KLD 0.0445 (exact base), 0.0216 (`1bce504d`); 32k KLD 0.0058 / PPL ratio 0.9994 (exact base), 0.0054 / 1.001 (`1bce504d`) |
| Long-context Recall Grid (32k / 64k / 120k × 10/50/90%) | **Pass**: 9/9 (100%) on both `base-exact + sidecar` and dense (V100 32 GB, `-c 131072 -ctk q8_0 -ctv q8_0`) |
| Multimodal (`llama-mtmd-cli`, short & >3k-tok prefix) | **Pass**: bit-identical output between dense and QSA sidecar |
| `llama-bench --qsa-indexer` | **Pass**: dense/QSA sweep verified on CPU and V100 GPU |
| All-generation build (`sm_70`–`120a`, CUDA 12.9) | **Pass**: full 7-arch build completed with 0 non-deprecation warnings (`cuobjdump --list-elf` verified 153 ELFs each for `sm_70/75/80/86/89/90/120a`) |
| Speed (V100 32 GB, `kv_rows` decode) | **Pass**: beats dense at 32k (`34.52` vs `33.04` t/s, **+4.5%**) and 64k (`33.56` vs `27.36` t/s, **+22.7%**) using only existing ggml ops; Turing+ & further indexer tuning tracked in #1 |
| DFly2 drafter sidecar (`dfly2-p6c-Q4_K_M.gguf`, V100 GPU 0) | **Pass**: `splits = 1` (0 MiB CPU, 4.5–5.7 ms/draft), **+43% avg speedup** (`54.17` vs `37.83` t/s, up to `62.27` t/s on math), and **+25%** at 27k context with `-ctk q8_0 -ctv q8_0` (`41.52` vs `33.22` t/s, needle pass) |
| QSA + MTP (`0007`, V100 GPU 0, `n_max=3`) | **Pass**: zero CPU attention fallback (`splits = 2`), **+64% avg speedup** short-context (`62.04` vs `37.83` t/s), and **+57%** at 27k context (`52.02` vs `33.22` t/s, prefill `37.87 s` vs `92.09 s` pre-fix, needle pass) |

## License and references

- License: [MIT](LICENSE)
- Upstream: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)
- QSA reference implementation: [higa2515/Qwen3.8-27B-QSA-BF16](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16) (`indexer.py`, `modeling_qsa.py`)
