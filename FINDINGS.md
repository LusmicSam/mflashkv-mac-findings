# Findings: a per-prompt fitted lookahead for SSD-offloaded KV (MFlashKV-style) on a Mac

Draft research notes, 10–11 December 2026. Not peer-reviewed. This repo holds the write-up only; the code and
raw results are not published. A plain-language version with charts is in [`index.html`](index.html).

## Setup
- MacBook with Apple M4, 16 GB unified memory; MLX 0.32.5, mlx-lm 0.32.2.
- Models: Llama-3.2-3B-Instruct (4-bit, main), Qwen3-1.7B (4-bit, attention-level study only),
  Llama-3.1-8B-Instruct (4-bit, partial confirmation run).
- A Mac rebuild of MFlashKV's ideas (MiniMax's code needs CUDA Hopper / Ascend 950 and a Linux kernel module):
  KV cache as 4 KiB FP8 pages (16 tokens x 1 KV head x 1 layer) on the internal SSD, read with `F_NOCACHE`
  into GPU-visible memory, a RAM pool of hot pages, top-k block selection over per-block mean keys, and
  layer-l blocks guessed d layers early so the SSD read overlaps compute.

## Candidate finding: per-prompt fitted lookahead (no training)
MFlashKV trains its model so that layer l's KV blocks can be chosen 2 layers early (time to read them
from the SSD). Without training, its paper reports a median of 16–18% of blocks missed, and RULER-32K
multi-key accuracy 81.8% -> 70.2%.

Idea: during prefill, keep the hidden states of 4,096 prompt tokens and fit, per layer, a ridge map from
the state entering layer l-d to the part of layer l's query that layer l's own weights miss
(rank 128, ~40 MB for all layers). Use it at decode time. No training, no offline data, no correction reads.

Recipe, for layer l >= 1 and distance d, source s = max(0, l-d): X = norm_l(h_s),
Y = q_proj_l(norm_l(h_l)) - q_proj_l(X) on 4,096 sampled prompt rows (first 64 tokens skipped); ridge with
lambda = 1e-2 in float64; rank-128 factorisation W ~ A B by randomised SVD with 2 power iterations. At decode:
q_hat_l = q_proj_l(norm_l(h_s)) + (x A) B, then RoPE and top-k over per-block mean keys.

### 1. Attention level: fewer SSD reads for the same attention (Llama-3.2-3B, 16k, top-64)
Layers 1..27 (layers <= d are guessed from the embedding). "Budget to match" = how many blocks (x k) the
guess must fetch to capture as much attention as the real query's top-k.

| guess distance | budget, no fit | budget, fit | SSD reads saved | real top-k blocks missed (no fit -> fit) |
|---|---|---|---|---|
| 1 layer | 1.17x | 1.06x | 9% | 24% -> 17% |
| 2 layers (MFlashKV) | 1.33x | 1.11x | 17% | 33% -> 23% |
| 3 layers | 1.53x | 1.16x | 24% | 41% -> 27% |
| 4 layers | 1.78x | 1.21x | 32% | 48% -> 30% |

- The fitted guess 4 layers ahead costs less SSD traffic than the plain guess 2 layers ahead.
- Earlier study (layers 2..27, document tokens): the fit closes ~50% of the 2-layer gap on Llama
  (0.400 -> 0.422 vs 0.444) and ~45% on Qwen3-1.7B (0.516 -> 0.547 vs 0.585).

### 2. Same metrics on the actual answer tokens
The model answers 6 multi-key prompts (16k) with plain greedy decoding; at each of the 114 answer tokens
every predictor is scored against that token's real query. Top-64, all layers. Brackets: 95% cluster
bootstrap over prompts.

| distance | budget | attention mass: real query / no fit / fit | fit - no fit | real top-k covered: no fit -> fit |
|---|---|---|---|---|
| 2 | 1x | 0.468 / 0.425 / 0.451 | +0.026 [+0.025, +0.027] | 65% -> 75% |
| 2 | 1.5x | 0.468 / 0.494 / 0.523 | +0.029 [+0.028, +0.030] | 77% -> 88% |
| 4 | 1x | 0.468 / 0.368 / 0.438 | +0.069 [+0.067, +0.072] | 50% -> 68% |
| 4 | 1.5x | 0.468 / 0.434 / 0.509 | +0.076 [+0.073, +0.078] | 61% -> 81% |

- The fit closes 60% (distance 2) and 70% (distance 4) of the gap to the real query on answer tokens,
  a bit more than on document tokens. Same sign on all 6 prompts.
- Without the embedding-sourced first layers (layers >= d+1) the gain shrinks: +0.012 (d=2), +0.037 (d=4).
- Weighting the question rows x8 in the fit adds nothing (+0.001).

### 3. Answer level: helps only when the guess is far ahead
Multi-key retrieval (4 of 24 six-digit codes hidden in a long document), 16k tokens, top-32 blocks,
20 prompts x 4 codes, each mode decoded from the same prefilled state. Paired over prompts; sign test on
prompts that differ.

| mode | accuracy [95% CI] | overlap with real picks |
|---|---|---|
| plain mlx-lm (all KV in RAM) | 0.863 [0.79, 0.94] | - |
| real query, top-32 (sync) | 0.738 [0.65, 0.81] | 1.00 |
| guess 2 ahead, 1x: no fit / fit | 0.525 / 0.450 | 0.61 / 0.68 |
| guess 2 ahead, 1.25x: no fit / fit | 0.575 / 0.575 | 0.68 / 0.76 |
| guess 2 ahead, 1.5x: no fit / fit | 0.613 / 0.625 | 0.73 / 0.81 |
| **guess 4 ahead, 1.5x: no fit / fit** | **0.312 / 0.550** | 0.56 / 0.72 |

- 4 ahead: fit - no fit = **+0.24 [+0.13, +0.36], fit better on 11 prompts, worse on 0 (p = 0.001)**,
  still significant after correcting for the 4 fit-vs-no-fit comparisons. Without the fit, 15 of 20
  answers have a code that is missing or not 6 digits; with it, 8.
- 2 ahead: no difference at any budget (-0.075 [-0.21, +0.05], +0.000, +0.013; all p > 0.6). A 4-prompt
  early read (fit 0.69 vs 0.56 at 1.25x) did not hold up at 20 prompts.
- Fit 4 ahead at 1.5x ~ no fit 2 ahead at 1x (0.550 vs 0.525, 4 wins / 4 losses): the fit buys back
  twice the lookahead distance (twice the compute time to hide each SSD read) at 1.5x the reads.
- Guessing early costs real accuracy on its own (sync 0.738 -> 0.525, 9 losses / 0 wins), like MFlashKV
  reports; top-32 alone costs 0.125 vs plain. A tight budget (32 x 16 = 512 of 16k tokens).
- Fit costs ~16 s per prompt at 4,096 rows (prefill ~24 s); decode time per token unchanged (median 43-47 vs 43 ms).

**Confirmation set, fixed before running (2026-12-10 19:58):** primary test = fit vs no fit, guess 4 ahead,
1.5x, paired sign test, on (a) 20 new prompts (seeds 20-39) with Llama-3.2-3B and (b) seeds 0-19 with
Llama-3.1-8B-Instruct-4bit, both 16k, top-32. Secondary (descriptive only): 4 ahead at 1x, 3 ahead at
1.5x (3B), 2 ahead at 1.5x (8B).

**Confirmation result, Llama-3.2-3B, seeds 20-39:**

| mode | no fit | fit | fit - no fit [95% CI] | prompts better / worse | sign p |
|---|---|---|---|---|---|
| 4 ahead, 1.5x (primary) | 0.225 | 0.600 | +0.375 [+0.21, +0.54] | 12 / 2 | 0.013 |
| 4 ahead, 1x | 0.150 | 0.412 | +0.263 [+0.13, +0.40] | 11 / 1 | 0.006 |
| 3 ahead, 1.5x | 0.400 | 0.525 | +0.125 [-0.05, +0.29] | 10 / 3 | 0.09 |

plain 0.863, sync (real query, top-32, 1x) 0.625. The primary test passes. Fit 4 ahead at 1.5x vs sync:
0.600 vs 0.625 (3 / 6, p 0.51). Both 3B sets pooled (40 prompts, 4 ahead 1.5x): 0.575 vs 0.269,
23 better / 2 worse, p = 2e-5.

**Llama-3.1-8B (stopped at 7 of 20 prompts; the run was terminated from outside, cause unknown):** plain 1.00, real query top-32 0.86; guess 4 ahead at 1.5x: no fit 0.82, fit 0.86 (1 better / 1 worse / 5 same); guess 2 ahead at 1.5x: no fit 0.96, fit 0.93. On the bigger model the plain 4-ahead guess does not break down at this budget, so there is little for the fit to rescue. Neither a confirmation nor a refutation; the gain so far is shown only where the plain guess fails (the 3B model).

Reading: higher overlap does not by itself buy answers at distance 2 (fit raises overlap 0.61 -> 0.68
at 1x and loses 0.075, n.s.). The answer gain appears where the plain guess breaks down (distance 4,
overlap 0.56). One model family, one context length, one task, top-32 — not yet a general claim.

### 4. Audit (an independent AI agent read the study and engine code)
- No leakage (calibration rows [64, T/2), evaluation [3T/4, T)), RoPE offsets, GQA mapping, Qwen3 q_norm, scale
  and metric code checked correct.
- Caveats it raised, and what happened:
  - evaluation positions were document tokens, not answer tokens -> answer-token study (section 2): holds, slightly larger
  - the 2-layer "~50%" leans on layer 2 (embedding-sourced): without it 33% (Llama) / 35% (Qwen)
  - the engine fit used fewer rows and a randomised SVD without power iterations -> now 4,096 rows + 2 iterations
  - "fitting on the same prompt beats fitting on another text" was confounded and within 0.01: claim dropped
  - one prompt, no intervals -> bootstrap over whole prompts; multi-key now 20 + 20 prompts, paired
  - the engine supports Llama only (no q_norm/k_norm); Qwen3 results are attention-level only

## Prior art (web check by an AI agent, 2026-12-10; details second-hand except MFlashKV, SolidAttention, mlx-flashkv)
- KV on the Mac SSD: already done — okaybroda/mlx-flashkv (2026-12-09, 32.9 tok/s at 100k on M4 Pro),
  SolidAttention (FAST'26, laptops, incl. Llama-3.2-3B).
- Masking misses for a step: close to FreeKV (ICLR'26).
- Cross-layer query guesses: InfiniGen (OSDI'24), ScoutAttention, EarlySelectKV, Janus (2609.36938);
  offline ridge maps between layers: RidgeFill (2611.09709). No online per-prompt fit found.

## Systems side (the Mac rebuild)
- Llama-3.2-3B, 3 hidden codes per document: 7k tokens — plain 29 ms/token 3.1 GB vs SSD engine 61 ms/token
  ~2.5 GB; 32k — 60 vs 71 ms/token, 6.0 vs ~2.6 GB; 100k — plain needs ~14.3 GB (does not fit), SSD engine
  105 ms/token, ~2.9 GB decode, 3.5 GB peak, 3/3 codes. Where plain fits, plain is faster.
- Deferred mode (real query, one GPU graph per token, misses masked for one step): SSD reads land directly in
  GPU-visible memory; equals dense when top-k covers all blocks (test).
- Save and reopen a prefilled document: 0.46 s vs 24.3 s to prefill again; layer-major prefill reads 0 B back
  from the SSD, 18.7 s vs 24.3 s; holding a block selection for 16 tokens got a code wrong. These were measured
  once at 6,894 tokens with other jobs sharing the GPU.
