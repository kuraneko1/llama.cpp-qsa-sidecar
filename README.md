# llama.cpp-qsa-sidecar

> **Research Preview** — Clean patch series (`0001`–`0027`) on upstream [`ggml-org/llama.cpp` `b13004` (`a105b1924`)](https://github.com/ggml-org/llama.cpp/commit/a105b1924) adding **Qwen Sparse Attention (QSA)** ([arXiv:2608.30320](https://arxiv.org/abs/2608.30320)), **DFly2** ([arXiv:2611.34776](https://arxiv.org/abs/2611.34776)), and opt-in **DMTP** ([arXiv:2611.37561](https://arxiv.org/abs/2611.37561)) sidecar speculative decoding for **`Qwen3.8-27B`**.  
> **Honest status:** On a single V100 32GB, DFly2 delivers **1.46×–1.52×** over QSA baseline with **0 MiB draft KV** and **0 ms draft prefill** (`27.1 GiB` live VRAM at 32k in a **262k** context (`4.6 GiB` free, Patch `0027`)), while Qwen3.8's built-in **MTP (`blk.64`)** remains faster today (**1.68×–1.76×**, zero extra drafter weights).

![262k Speed & VRAM Overview](assets/dfly2_262k_overview.png)

![Decode Speed Comparison: QSA Baseline vs DFly2 vs DMTP vs Built-in MTP](assets/dfly2_mtp_speed_comparison.png)

![262k VRAM Overhead Breakdown](assets/vram_4way_262k_horizontal.png)

![How DFly2 Works](assets/dfly2_architecture.png)

![Speculative Drafter Comparison](assets/dfly2_drafter_comparison.png)

## Apply & Build

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout a105b1924
git -c user.name="qsa-sidecar" -c user.email="noreply@example.com" am /path/to/llama.cpp-qsa-sidecar/patches/*.patch

cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build --target llama-server llama-cli llama-bench llama-quantize test-qsa-sidecar -j
```

*(Builds cleanly on CUDA, Vulkan, Metal, ROCm, and CPU; CUDA-only prefill kernels in `0024`–`0026` fall back automatically to universal `ggml` ops on non-CUDA backends.)*

## Run

Pair with an **unmerged dense `Qwen3.8-27B` GGUF** (e.g. [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) and pre-converted sidecars from [`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF):

```bash
# 1) QSA + DFly2 (0 MiB draft KV, 0 ms draft prefill)
./build/bin/llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf \
  --qsa-indexer qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-dfly2 -md dfly2-p6c-Q4_K_M.gguf -ngld 99 \
  --spec-draft-n-max 3 -c 40960 -ctk q8_0 -ctv q8_0 -ngl 99 -np 1 -fa on

# 2) QSA + Built-in MTP (fastest today; only needs the 55.7 MB indexer)
./build/bin/llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf \
  --qsa-indexer qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-ubatch 128 \
  -c 40960 -ctk q8_0 -ctv q8_0 -ngl 99 -np 1 -fa on

# 3) Opt-in DMTP hybrid (blk.64 MTP slot 1 + DFly2 slots 2..N)
LLAMA_DFLY2_DMTP=1 ./build/bin/llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf \
  --qsa-indexer qsa-indexer-v2-q8_0.gguf \
  --spec-type draft-dfly2 -md dfly2-p6c-Q4_K_M.gguf -ngld 99 \
  --spec-draft-n-max 3 --spec-draft-n-ubatch 128 -c 40960 -ctk q8_0 -ctv q8_0 -ngl 99 -np 1 -fa on
```

*(For full **262k** context on a single 32 GB GPU, use `-c 262144 -b 2048 -ub 1024`. Passing a merged QSA GGUF with `--qsa-indexer` is rejected at load time; strip it first with `scripts/qsa-strip-indexer.py` **without** `--drop-nextn` if using MTP/DMTP.)*

## Related Repositories

- **Pre-converted GGUF sidecars:** [`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF)
- **BF16 Checkpoints & Training:** [`higa2515/Qwen3.8-27B-QSA-DFly2`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2) · [`kuraneko1/qsa-dfly2`](https://github.com/kuraneko1/qsa-dfly2) · [`kuraneko1/qsa-indexer-forge`](https://github.com/kuraneko1/qsa-indexer-forge)
- **Base & Merged QSA Models:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) · [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) · [`higa2515/Qwen3.8-27B-QSA-BF16`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16) · [`higa2515/Qwen3.8-27B-QSA-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF)
- **Full Verification Logs & Parity Matrix:** [`VERIFICATION.md`](VERIFICATION.md)

---

<details>
<summary><b>Patch Series (`0001`–`0027`, Base `b13004` / `a105b1924`)</b></summary>

| Patch | Summary |
|---|---|
| `0001`–`0004` | Sidecar GGUF loader, QSA sparse attention for `qwen35` (48 Gated DeltaNet + 16 QSA layers), converter/docs/tests, `llama-bench --qsa-indexer` |
| `0005` | Single-token QSA `ggml_flash_attn_ext_rows` (`kv_rows`) path |
| `0006`–`0007` | DFly2 sidecar drafter (`IntraBlockCorrection`, target KV + QSA Top-K sharing) & MTP `kv_rows` fix |
| `0008`–`0009` | Online adaptive speculative controller, EOG guard, Hadamard Q/O rotation & F16 KV cast hoisting |
| `0010` | Universal `ggml` optimizations: GPU greedy `ggml_argmax` verify, static QSA Top-K union gather (`T=2..8`), 10-slot `gf_res_prev`, vertical `IntraBlockCorrection` fusion + `ggml_swiglu_split` |
| `0011` | MTP KV-only catch-up (`n_outputs==0`), pure-greedy single `ggml_argmax`, `is_synced` guard, `fused_kv_rows_batch` probe, DFly2 `n_total` 256-align |
| `0012`–`0014` | QSA F32 `pool_mask`/2-tree sum & `Q8_0`/`F16` indexer (`55.7 MB`), Qwen35 48L `ggml_swiglu_split` & `build_rs` guard, DFly2 load-time QKV/FFN/`corr_kv_blk` fusion & direct F16 mask |
| `0015`–`0019` | Per-slot small-batch `ggml_backend_sched` reuse & `n_kv` shrink hysteresis, smooth 2-regime cost controller, opt-in DMTP (`LLAMA_DFLY2_DMTP=1`), multi-seq QSA & DMA guards |
| `0020` | Partial-block tail, Volta multi-seq, `encode()` sync, `pure_greedy` / `has_embd` / DMTP `-fa off` guards, `convert_qsa_indexer_to_gguf.py --outtype {f32,f16,q8_0}` |
| `0021` | Review fixes ([#21–#33](https://github.com/kuraneko1/llama.cpp-qsa-sidecar/issues?q=is%3Aissue)): lossless `T=2..8` verify union (`T × n_sel`), DFly2 transposed-V stride, seq/pos-validated QSA row lookup, fused top-k mask, multi-slot/checkpoint safety |
| `0022` | Short-context bypass (`n_kv <= indexer_top_k`), contiguous `blk_k` cache, `kv_rows` `all_top_live` fast path & 16-layer shared scratch tensors ([#34](https://github.com/kuraneko1/llama.cpp-qsa-sidecar/issues/34)) |
| `0023` | Compact 1-col `mem_idx` (`-ctk` precision) + default `F16` `blk_k` (`-82.6%` 262k indexer VRAM: `4,608 → 800.5 MiB`) |
| `0024` | Volta SM70 sparse MMA F16 FlashAttention prefill (`192k` PP `416.69 → 726.02 t/s`, `+74.2%`, 7/7 256k Needle PASS) |
| `0025` | `ncols1=4, ncols2=8` sparse MMA prefill, OOM-safe 64 MiB coalesced VMM growth, prefill `output_qsa_sel` skip (`256k` PP `705.97 → 755.60 t/s`) |
| `0026` | Direct block-ID QSA sparse attention (`qsa-attn.cu`, `dp4a` default ON) + `<= 64 MiB` chunked GPU `pool_mask`: cuts 262k compute buffer **`2,013.6 → 306.6 MiB` (`-84.8%`)**, 256k VRAM **`32,124 → 28,928 MiB`**, and `32k → 256k` PP decay to **`-10.7%`** (`192k`: `794.42 t/s`, `256k`: `771.53 t/s`) |
| `0027` | Deduplicate DFly2 fused weights (`wq/wk/wv`, `ffn_gate/up`, `corr_*`) by keeping unfused source tensors on CPU/mmap: DFly2 CUDA model buffer **`1,200.3 → 435.2 MiB` (`-765.1 MiB`)**, 262k startup VRAM **`27,402 → 26,636 MiB`**, live 32k VRAM **`27,776 MiB` (`4.6 GiB` free)** |

*(Applying `patches/*.patch` also creates `docs/qsa-sidecar.md`, `convert_qsa_indexer_to_gguf.py`, `convert_dfly2_to_gguf.py`, and `scripts/qsa-strip-indexer.py` inside the patched `llama.cpp` tree.)*

</details>

<details>
<summary><b>Runtime Environment Variables</b></summary>

| Variable | Default | Purpose |
|---|---|---|
| `LLAMA_ARG_QSA_INDEXER` | *(unset)* | Path to QSA indexer sidecar GGUF (equivalent to `--qsa-indexer`) |
| `LLAMA_QSA_DIRECT_BLK` | `1` | Direct block-ID CUDA sparse attention (`qsa-attn.cu`) for single-seq 4-aligned prefill (`n_tokens > 8`, `0` to disable) |
| `LLAMA_QSA_DIRECT_BLK_MIN_KV` | `0` | Minimum `n_kv` threshold before switching prefill from sparse MMA to `qsa-attn.cu` |
| `GGML_CUDA_QSA_DP4A` | `1` | Enable `dp4a` Q8_0 K/V kernel in `qsa-attn.cu` (`0` for FP32 dequant fallback) |
| `LLAMA_QSA_INDEXER_FP32` | `1` | Keep cuBLAS FP32 indexer matmul accumulation (`0` for `ggml_lightning_indexer` F16 staging) |
| `LLAMA_QSA_BLK_F32` | `0` | Force contiguous QSA pooled-key cache (`blk_k`) back to `F32` instead of default `F16` |
| `LLAMA_QSA_IDX_F32` | `0` | Force per-token QSA indexer cache (`mem_idx`) back to `F32` instead of following `-ctk` |
| `LLAMA_KV_ROWS_DISABLE` | `0` | Set to `1` to disable single-token `ggml_flash_attn_ext_rows` (`kv_rows`) |
| `LLAMA_QSA_UNION_VERIFY` | `1` | Static Top-K union gather for single-seq QSA verify `T=2..8` (`0` for full-context mask) |
| `LLAMA_QSA_UNION_K` | `0 (auto)` | Union cell capacity (padded to 256) |
| `LLAMA_QSA_UNION_APPROX` | `0` | Set to `1` to restore capped `3,072`/`3,584`-cell union (faster, can drop later-token cells) |
| `LLAMA_SPEC_BACKEND_GREEDY` | `1` | GPU `ggml_argmax` on pure greedy verify (`0` to disable) |
| `LLAMA_SPEC_ADAPTIVE` | `1` | Online adaptive draft-length controller for DFly2 (`0` to disable) |
| `LLAMA_SPEC_ADAPTIVE_MTP` | `0` | Opt-in online adaptive draft length for built-in MTP |
| `LLAMA_DFLY2_DMTP` | `0` | Opt-in **DMTP** hybrid (`blk.64` MTP slot 1 + DFly2 slots `2..N`) |
| `LLAMA_DFLY2_HEAD_Q4K` | `0` | Opt-in load-time `Q4_K` requantization of DFly2 48k LM head |

</details>

## Benchmarks: DFly2 vs DMTP vs Built-in MTP

Single V100 32GB — 8k &amp; 27.4k Decode Speed (V100 32GB, `qsa-indexer-v2-q8_0.gguf`, greedy, Patches `0016`–`0019` pre-`0021` lossless union)

| Configuration | Short 8k Avg (`math / code / ja`) | Short Speedup | Long 27.4k (`-c 40960`, `q8_0` KV) | Long Speedup | Needle `AURORA-9421` |
|---|---:|---:|---:|---:|:---:|
| QSA baseline | 37.83 t/s (`37.85 / 37.79 / 37.85`) | 1.00× | 33.22 t/s | 1.00× | PASS |
| QSA + DFly2 `n_max=3` | **57.49 t/s** (`65.70 / 58.91 / 47.86`) | **1.52×** | **48.60 t/s** (`51.71 ms/rnd`, `tau=2.53`) | **1.46×** | PASS |
| QSA + DFly2 `n_max=6` | **52.14 t/s** (`62.83 / 47.32 / 46.26`) | **1.38×** | **45.40 t/s** (`60.11 ms/rnd`, `tau=2.74`) | **1.37×** | PASS |
| QSA + DMTP `n_max=3` (`LLAMA_DFLY2_DMTP=1`) | **57.96 t/s** (`66.62 / 57.97 / 49.29`) | **1.53×** | 46.76 t/s (`53.74 ms/rnd`, `tau=2.53`) | 1.41× | PASS |
| **QSA + Built-in MTP `n_max=3`** | **63.68 t/s** (`71.42 / 64.93 / 54.68`, `44.87 ms/rnd`) | **1.68×** | **58.63 t/s** (`54.30 ms/rnd`, `tau=3.20`) | **1.76×** | PASS |

<details>
<summary><b>Detailed Benchmarks: 262k VRAM Breakdown, 262k Sweep &amp; Patch `0021` A/B</b></summary>

### 262k VRAM Breakdown (`0025` → `0026` → `0027`, Single V100 32GB GPU 0, `-c 262144 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on -np 1`)

| Component | Patch `0025` | Patch `0026` | Patch `0027` | Delta / Notes |
|---|---:|---:|---:|---|
| Base model + QSA indexer (`Q4_K_M`, CUDA0) | 14,727.6 MiB | 14,727.6 MiB | 14,727.6 MiB | `14,674.5` trunk + `53.2` QSA indexer (`682.0 MiB` CPU-mapped) |
| Attention KV cache (`262,144`, `q8_0` K+V) | 8,704.0 MiB | 8,704.0 MiB | 8,704.0 MiB | 16 QSA full-attention layers |
| Recurrent state (`RS`, 48 DeltaNet layers + DFly2) | 173.4 MiB | 173.4 MiB | 173.4 MiB | Constant w.r.t. context |
| QSA indexer cache (`mem_idx` `q8_0` + `blk_k` `f16`) | 801.5 MiB | 801.5 MiB | 801.5 MiB | `544.0` + `256.5` + `1.0 MiB` (`-82.6%` vs `0022`) |
| **DFly2 drafter (`Q4_K_M` model + fused `lm_head`)** | 2,290.4 MiB | 2,290.4 MiB | **1,525.3 MiB** | **`-765.1 MiB` dedup (`435.2` + `1,090.1 MiB`), `0 MiB` draft KV** |
| DFly2 state/inp + compute (`layer_inp_dev` + sched) | 68.1 MiB | 68.1 MiB | 68.1 MiB | `40.0` + `28.1 MiB` |
| **Target CUDA0 compute buffer (`graph_reserve`)** | **2,013.6 MiB** | **306.6 MiB** | **306.6 MiB** | **`-1,707.0 MiB` (`-84.8%`)** |
| **Host pinned compute buffer (`CUDA_Host`)** | **340.1 MiB** | **83.6 MiB** | **83.6 MiB** | **`-256.5 MiB` (`-75.4%`)** |
| **Live total VRAM (`nvidia-smi`)** | **32,124 MiB** *(256k)* | **28,928 MiB** *(256k)* | **27,776 MiB** *(32k)* | **Patch `0027`: `4,719 MiB` (`4.61 GiB`) free (`26,636 MiB` idle)** |

> **262k Compute Buffer Note (`Base Dense` vs `QSA` vs `MTP`):**
> - **Base Dense (`1,736.0 MiB` at `-ub 1024`, `1,113.0 MiB` at `-ub 128`):** `1,024.0 MiB` is `f16_extra` (`ggml_cuda_flash_attn_ext_get_f16_extra_data()` in `fattn.cu` / `fattn-common.cuh` — shared across all CUDA GPUs, dequantizing 1 full 262k layer of `q8_0` K+V into F16 scratch, `512 + 512 MiB`), plus `512.0 MiB` `kq_mask` (`[262144, 1024]` F16) and `~200 MiB` activations. Because `f16_extra` scales with `n_ctx` (not `n_ubatch`), lowering `-ub 128` still leaves `1,113.0 MiB`.
> - **QSA (`306.6 MiB`):** `src/models/qsa.cpp` gathers and casts only sparse `kv_union_rows` to F16 before `build_attn_mha`, avoiding both the `1,024 MiB` full-context `f16_extra` and the `512 MiB` full-context `kq_mask`.
> - **Built-in MTP:** Use `--spec-draft-n-ubatch 128` (`648 → 81 MiB` draft compute) with **F16 draft KV** (default). Quantizing 1-layer MTP KV to `q8_0` saves `480 MiB` of KV (`1,024 → 544 MiB`) but triggers `+1,024 MiB` `f16_extra` in draft compute (`81 → 1,108 MiB`), increasing total VRAM by `+547 MiB` (`+1,027 - 480`).

### 262k Sweep (`llama-server`, QSA + DFly2 `Q4_K_M`, `thinking=low`, Patches `0024`–`0026` pre-`0027` dedup)

| Context (PromptN) | `0024` PP | `0025` PP | `0026` PP | `0026` TG | `0026` VRAM (Used / Free) | Needle |
|---|---:|---:|---:|---:|---:|:---:|
| 32k (`32,791`) | 843.70 t/s | 880.28 t/s | 863.94 t/s | 62.39 t/s | 28,874 / 3,621 MiB | PASS (`ALTAIR-2651`) |
| 64k (`65,714`) | 812.72 t/s | 856.96 t/s | 846.46 t/s | 53.17 t/s | 28,908 / 3,587 MiB | PASS (`DENEB-7193`) |
| 192k (`196,439`) | 726.02 t/s | 759.15 t/s | **794.42 t/s** | 47.72 t/s | 28,914 / 3,581 MiB | PASS (`SIRIUS-8065`) |
| 256k (`255,832`) | 705.97 t/s | 755.60 t/s | **771.53 t/s** | 49.84 t/s | **28,928 / 3,567 MiB** | PASS (`POLARIS-3947`) |
| **32k → 256k Decay** | `-16.3%` | `-14.2%` | **`-10.7%`** | — | Flat (`+54 MiB` across 224k) | **4/4 PASS** |

### Patch `0021` A/B (V100 GPU1 ECC-on, `0020` → `0021`, Lossless Verify Union)

| Configuration | 8k avg (`math / code / ja`) | 27.4k t/s | 27.4k ms/rnd |
|---|---:|---:|---:|
| QSA baseline | 33.96 → **34.99** (`+3.0%`) | 30.96 → 30.96 | — |
| QSA + DFly2 `n_max=3` | 50.79 → **51.82** (`+2.0%`) | 43.78 → **40.26** (`-8.0%`) | 57.40 → 63.26 |
| QSA + DFly2 `n_max=6` | 47.39 → **48.30** (`+1.9%`) | 41.85 → **40.43** (`-3.4%`) | 66.15 → 69.47 |
| QSA + Built-in MTP `n_max=3` | 56.37 → **57.46** (`+1.9%`) | 43.70 → 46.23* | 59.87 → 65.58 |
| QSA + DMTP `n_max=3` | 51.88 → **53.97** (`+4.0%`) | 41.91 → **41.43** (`-1.1%`) | 59.18 → 65.86 |

Single-token QSA vs dense: `+4.5%` at 32k (`34.52` vs `33.04 t/s`), `+22.7%` at 64k (`33.56` vs `27.36 t/s`), `9/9 (100%)` needle recall across 32k/64k/120k.

</details>

<details>
<summary><b>Limitations, Credits &amp; Licenses</b></summary>

- **MTP remains faster on V100:** DFly2's per-round latency (`42.44` vs `45.16 ms/rnd` on 8k `code`) is already lower than MTP, but Step 3100 acceptance (`tau = 2.51` vs `2.94`) limits throughput.
- **Verify union gather scope:** Lossless Top-K union (`T × n_sel`, padded to 256) applies to single-seq `T=2..8` verify batches when `n_kv >= 3 * n_union`; `LLAMA_QSA_UNION_APPROX=1` restores the faster capped union (`3,072`/`3,584` cells).
- **Credits &amp; Licenses:** MIT (`LICENSE`). Built on [llama.cpp](https://github.com/ggml-org/llama.cpp), [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0), DFly2 ([arXiv:2611.34776](https://arxiv.org/abs/2611.34776) · [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec)), QSA ([arXiv:2608.30320](https://arxiv.org/abs/2608.30320)), and DMTP ([arXiv:2611.37561](https://arxiv.org/abs/2611.37561)).

</details>
