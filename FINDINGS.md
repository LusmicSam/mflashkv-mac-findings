# Findings: a per-prompt fitted lookahead for SSD-offloaded KV (MFlashKV-style) on a Mac

**Shivam Panjolia** · 10–11 December 2026 · draft research notes, not peer-reviewed. This repo holds the write-up only; the code and
raw results are not published. A plain-language version with charts is in [`index.html`](index.html).

## Setup
- MacBook with Apple M4, 16 GB unified memory; MLX 0.32.5, mlx-lm 0.32.2.
- Models: Llama-3.2-3B-Instruct (4-bit, main), Qwen3-1.7B (4-bit, attention-level study only),
  Llama-3.1-8B-Instruct (4-bit, partial confirmation run).
- A Mac rebuild of MFlashKV's ideas (MiniMax's code needs CUDA Hopper / Ascend 950 and a Linux kernel module):
  KV cache as 4 KiB FP8 pages (16 tokens x 1 KV head x 1 layer) on the internal SSD, read with `F_NOCACHE`
  into GPU-visible memory, a RAM pool of hot pages, top-k block selection over per-block mean keys, and
  layer-l blocks guessed d layers early so the SSD read overlaps compute.

## Main finding: per-prompt fitted lookahead (no training)

**Contribution.** A training-free, per-document correction for early KV-block selection. While the model reads the document, fit one small ridge map per layer, from the hidden state d layers earlier to the part of the query the early guess misses, and add it to every early guess while decoding. On Llama-3.2-3B this lets the model choose its KV blocks 4 layers ahead with about the accuracy of the plain guess 2 layers ahead (0.55 vs 0.53) and of the real query's own top-32 (0.60 vs 0.63 on the confirmation set), so the SSD gets twice the time per read — without retraining the model, which is how MFlashKV solves the same problem.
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

## Other experiments: making it faster

All on Llama-3.2-3B. The "v2" numbers come from one run on a 6,894-token document with other GPU jobs
running at the same time, so timings are rough; accuracy and byte counts are exact.

### 1. Reopening a document already read: 52x faster to the first new word
Prefill leaves two things behind: the KV pages, already in a file on the SSD, and a small in-RAM state
(index keys, page scales, the first and most recent tokens' KV, the last prompt token's queries and logits).
Saving that state next to the KV file (a 58 MB sidecar, written in 0.13 s) lets the engine reopen the
document instead of reading it again.

| returning to a 6,894-token document | seconds |
|---|---|
| read it again (chunk-by-chunk prefill) | 24.3 |
| read it again (layer-by-layer prefill, section 2) | 18.7 |
| **reopen: 0.14 s + 0.32 s to the first new word** | **0.46 (52.5x faster)** |

- After reopening, decoding produced exactly the same tokens as before closing.
- That test decoded with the "refresh every 16 tokens" setting from section 3, which finds 2 of 3 codes both
  before closing and after reopening; the reopen itself changes nothing.
- Measured in the same process with the model already loaded; reopening from a fresh process (which adds
  loading the model) was not measured. Sidecar at 100k tokens: ~358 MB by formula, not measured.

### 2. Reading the document layer by layer: no SSD reads during prefill
The original prefill goes chunk by chunk through all layers, so every chunk reads every layer's earlier KV
back from the SSD: 6.6 GB of reads at 32k tokens and 70.5 GB at 100k. Flipping the loops (all chunks through
layer 0, then layer 1, ...) keeps only one layer's KV in RAM at a time and never reads the SSD.

| 6,894 tokens | time | SSD read | SSD written | peak memory |
|---|---|---|---|---|
| chunk by chunk | 24.3 s | 0.25 GB | 0.39 GB | 2.44 GB |
| layer by layer | 18.7 s | 0 | 0.39 GB | 2.27 GB |

- Its output matches plain mlx-lm at least as well (logits cosine 1.000000 vs 0.999543 at 3k tokens),
  because earlier KV stays in fp16 instead of going through FP8 on the SSD.
- At 32k and 100k the removed reads (6.6 GB / 70.5 GB) are removed by construction; not timed there.

### 3. Reusing block choices across words: faster, but it loses codes
Instead of choosing the top blocks for every word, keep the chosen blocks ready in memory and re-choose only
every N words, or when the choice has drifted. Same 6,894-token document, 3 hidden codes:

| decoding mode | ms per word (median) | codes found | SSD MB per word |
|---|---|---|---|
| deferred (re-choose every word, skip blocks not yet loaded) | 108 | 3/3 | 12.7 |
| re-choose every 16 words | 42 | **2/3** (blue=7389, should be 7890) | 6.7 |
| re-choose every 4 words | 39 | **2/3** | 5.8 |
| re-choose every 2 words | 84 | 3/3 | 11.5 |
| re-choose when the choice drifts (threshold 0.5) | 36 | **2/3** | 1.8 |
| re-choose when the choice drifts (threshold 0.6) | 61-91 | 3/3 | 12.1 |

- The blocks a word needs change a lot from one word to the next (about 60% overlap), so holding a choice
  for even 4 words lost a code. The settings that kept 3/3 read as much from the SSD as choosing every word.
- So there is no "fewer SSD bytes per word" win here without losing answers.

### 4. A native page reader
Reading scattered 4 KiB pages with a small C reader and 32-64 threads: 14,336 pages (58.7 MB) in 68-91 ms vs
139-234 ms with Python's thread pool (2-2.6x); 4,000 pages in 21-26 ms vs 44-55 ms. With 8 threads the C
reader was slower than Python. Measured while other jobs ran.

### 5. Long documents: memory vs speed (3 hidden codes per document)

| length | plain mlx-lm | SSD engine (2-ahead guess, 2x fetch) | first read of the document |
|---|---|---|---|
| 7k | 29 ms/word, 3.1 GB, 3/3 | 61 ms/word, ~2.5 GB, 3/3 | ~15 s both |
| 32k | 60 ms/word, 6.0 GB, 3/3 | 71 ms/word, ~2.6 GB, 3/3 | 111 s vs 117 s (6.6 GB read from the SSD) |
| 100k | does not fit (~14.3 GB needed) | 105 ms/word, ~2.9 GB, 3/3 | 749 s, 3.5 GB peak, 70.5 GB read, 5.7 GB written |

- Where plain mlx-lm fits in memory it is faster; the SSD engine pays off when the KV cache does not fit.
- At 100k, choosing blocks with the real query and waiting for the SSD ran at 107 ms/word, about the same
  as the early guess (105), because Python I/O was not fully hidden.
- Deferred mode (one GPU job per word, blocks not yet loaded are skipped for that word) ran at 70 ms/word vs
  136 (real query, waiting) and 123 (early guess) in a 4k smoke test. Like FreeKV.

### 6. Small facts about the Mac that mattered
- Without `F_NOCACHE`, macOS caches the KV file in RAM and "SSD reads" are really memory reads. Even with it,
  macOS keeps a bounded ~14 MiB (896 pages of 16 KiB) of the file cached after single-page reads.
- SSD reads can land directly in memory the GPU uses: a numpy view of an MLX array shares its buffer, so
  `preadv` into it needs no copy. Scattering 2,000 pages into a 512 MB pool took 1.8 ms; a GPU gather of
  8 x 128 pages 0.5 ms.
- Decoding has a floor of ~21-29 ms per word on this Mac (the model's own weight maths), so a 50x speed-up
  can't come from decoding. The large factor is for documents already read (section 1).

## How to cite

```bibtex
@misc{panjolia2026fittedlookahead,
  author       = {Shivam Panjolia},
  title        = {Guessing Early Without Retraining: A Per-Prompt Fitted Lookahead
                  for SSD-Offloaded KV Cache on a Mac},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://github.com/LusmicSam/mflashkv-mac-findings}},
  note         = {Research notes}
}
```
