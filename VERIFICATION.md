# Verification (2026-12-05/06, snapshot when work was stopped)

Models used:

- **merged**: unsloth Qwen3.8-27B-GGUF UD-Q4_K_M (revision `4ca72078`) with the 80 QSA v2 indexer tensors grafted in.
- **exact base**: the merged GGUF with the indexer stripped by `scripts/qsa-strip-indexer.py`. It has exactly the same weights as merged.
- **another revision**: unsloth UD-Q4_K_M from a different revision (sha256 `1bce504d…`), used to check that the sidecar works on a different quantized file.

GPUs: RTX 4070 12 GB (sm_89, the 27B model only partly offloaded) and V100 32 GB (sm_70, fully offloaded).

## 1. Base + sidecar vs merged (acceptance 1): pass

Prompts: en, ja and code (6.8k–7.3k tokens each) plus one short prompt; prefill, then greedy 64 tokens.

| prompt | logits at every position | greedy 64 | selected block sets |
|---|---|---|---|
| en / ja / code / short | bit-identical | identical | identical on every row |

The byte dump of the selections differs only in order: CUDA top-k writes its outputs in atomicAdd order, which also changes between two runs of the same build. As sorted sets, they are identical. On a tiny random model, `test-qsa-sidecar` also confirms bit-identical results, together with these cases: no NextN, rollback, state restore and embedding input.

## 2. Parity with the PyTorch reference and the V100 fork

- Logits, ours vs the fork in reference mode: mean KL ≈ 1e-3. That is the same size as the gap between the two builds running dense (≈ 1e-3), so the difference comes from per-build numerics.
- Selected-block Jaccard, ours vs the fork: mean 0.965–0.981, but the minimum drops to 0.17 in layers 39–55 on the code prompt.
- Analysis of those low-Jaccard positions (`jaccard-worst-code`):
  - Our selection vs the PyTorch reference rule applied to our own inputs: Jaccard ≥ 0.992 on every layer. The selection logic matches the reference.
  - Swapping only the query input reproduces the low Jaccard; swapping only the keys gives ≈ 0.95. So the cause is that the two builds feed different query inputs (hidden states) at those positions (relative difference 0.4–1.1). The selection itself is not the cause.
  - On layer 39, the fork's own selection agrees with the reference only down to 0.79.
- Why the query inputs differ that much at a few positions is unresolved (issue).

## 3. MTP (draft-mtp) + QSA

- Works on both QSA and dense. Acceptance and speed on the 4070 with partial offload, 192 generated tokens:

| | en | ja | code | short |
|---|---|---|---|---|
| dense, no MTP (t/s) | 3.63 | 3.61 | 3.62 | 4.03 |
| dense + MTP (t/s, accepted/drafted) | 8.74 (133/171) | 6.39 (111/237) | 10.21 (143/144) | 10.91 (136/165) |
| QSA, no MTP (t/s) | 3.69 | 3.63 | 3.67 | 3.97 |
| QSA + MTP (t/s, accepted/drafted) | 9.60 (132/174) | 7.62 (117/221) | 11.28 (141/147) | 10.82 (136/165) |

- With and without MTP, greedy output diverged in 3 cases: QSA en, QSA ja and dense ja.
  - Rollback is bit-exact on both the checkpoint path and the RS path (`n_rs_seq=3`). Changing the content of the rejected tokens does not change the logits at the accepted positions.
  - The divergence comes from batch shape: verification batches change the rounding of the logits compared with one-token decoding. For QSA en at step 178, one-token decoding gives a margin of +0.73, and the verification batch gives −0.06, which flips the order.
  - The maximum logit difference between batched and one-token decoding is 5.7 (en) and 2.07 (ja) for QSA, against 1.31 for dense. The discrete block selection amplifies small rounding differences.
  - On a tiny model, decoding 3 or 5 tokens at a time is bit-identical to one batch, and one token at a time differs by at most 8.4e-6. Blocks completed inside a batch and the own block are handled independently of the batch split. This is now part of `test-qsa-sidecar`.

## 4. KL / PPL vs dense (`llama-perplexity`, wikitext)

| model | ctx | chunks | PPL dense | PPL QSA | PPL ratio | mean KLD | same top-1 |
|---|---|---|---|---|---|---|---|
| exact base + sidecar (4070) | 16k | 2 | 5.505 | 5.276 | 0.958 | 0.0445 | 96.1% |
| merged (4070) | 16k | 2 | 5.505 | 5.276 | 0.958 | 0.0445 | 96.1% (identical to the row above) |
| another revision + sidecar (V100) | 16k | — | 5.181 | 5.053 | 0.975 | 0.0216 | 97.0% |
| another revision + sidecar (V100) | 32k | 1 | 6.003 | 6.010 | 1.001 | 0.0054 | 96.9% |

The exact base was not measured at 32k: `llama-perplexity` keeps n_ctx × n_vocab × 4 B ≈ 32 GB of logits in host RAM, which does not fit the 31 GB local machine. The chunk counts are small, so sample size is a caveat.

## 5. Regression

- `test-backend-ops` builtin: 3288/3288; FLASH_ATTN_EXT sparse 50/50; MUL_MAT f32 322/322.
- Tests on ops exported from the real graph, CUDA vs CPU with random inputs:
  - Dense fails these as well: CPY cache_r/cache_s (inf) and GATED_DELTA_NET (NaN). These are artifacts of random inputs.
  - QSA-only failures:
    - TOP_K: probably an order difference
    - CPY f16→f32 (leaf_8)
    - FLASH_ATTN_EXT with n_tokens=1 (ERR 0.876; the 512-row case passes)
  - FLASH_ATTN_EXT has not been re-checked with a realistic mask (issue).
- ctest (CPU): 68/71. Failures: 1 because git-lfs is missing (vocab file is still an LFS pointer), 2 because torch is not installed.
- qwen4exp, and dense qwen35 / qwen35moe: every graph node identical before and after the patch.
- Load errors, all rejected with a clear message, on the real model:
  - a sidecar given to a merged model ("tensor … is duplicated")
  - `qsa.target.embedding_length` mismatch
  - `qsa.target.n_layer_trunk` mismatch
  - `qsa.target.architecture` mismatch
  - a wrong tensor shape
  - a model file given as the sidecar (`general.type` is 'model')
  - a missing file
- Also covered by `test-qsa-sidecar`:
  - a 64-layer base without NextN loads normally
  - other load errors on the tiny model

## 6. Speed (`llama-bench`, V100 32 GB, FA on, full offload)

| test | dense t/s | QSA t/s | QSA/dense |
|---|---|---|---|
| pp512 | 804.5 | 793.5 | 0.99 |
| tg128 | 37.98 | 35.55 | 0.94 |
| pp512 @ d8192 | 731.9 | 711.5 | 0.97 |
| tg128 @ d8192 | 35.85 | 32.92 | 0.92 |
| pp512 @ d32768 | 576.9 | 556.5 | 0.96 |
| tg128 @ d32768 | 30.52 | 27.64 | 0.91 |

On Volta, the selection is applied as a mask over the whole context, so attention saves no time and the indexer costs extra. This was expected. Turing and newer, where flash attention gathers only the finite cells of a sparse mask, has not been measured yet (issue).

## 7. Build

- Native sm_89 with CUDA 12.9: no warnings.
- sm_70 build: done.
- Build for all 7 architectures (`70-real;75-real;80-real;86-real;89-real;90-real;120a-real`): stopped partway, unconfirmed (issue).
