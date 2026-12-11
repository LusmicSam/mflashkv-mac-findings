# Guessing early without retraining: a fitted lookahead for SSD-offloaded KV on a Mac

Research notes from rebuilding the ideas of MiniMax's [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) on an
Apple M4 MacBook (16 GB) with MLX: the KV cache lives on the internal SSD as 4 KiB FP8 pages, and each layer's
blocks are guessed a few layers early so the SSD read finishes in time.

MFlashKV retrains its model so that the early guess is good. This work fits a small per-layer correction from
the document itself while it is being read (ridge regression, rank 128, ~40 MB, ~16 s for 16k tokens) — no
training, no extra data.

**Main result (Llama-3.2-3B, 16k tokens, 4-of-24 hidden-code retrieval, top-32 blocks):**
- Guessing 2 layers ahead (MFlashKV's distance): the correction improves the guess (60% of the gap to the
  real query closed on answer tokens) but **not** the answers.
- Guessing 4 layers ahead (fetching 1.5x blocks): accuracy **0.31 -> 0.55** on 20 documents (11 better / 0 worse),
  confirmed on 20 new documents with the test fixed in advance: **0.23 -> 0.60** (12 better / 2 worse, p = 0.013).
  With the correction, guessing 4 layers ahead scores about as well as the plain guess at 2 layers ahead,
  which gives the SSD twice as much time per read.
- Limits: one task, one length, one budget. On Llama-3.1-8B (7 of 20 documents) the plain 4-ahead guess
  barely fails (0.82 vs 0.86 for the real query) and the fit changes little (0.86): the gain so far shows only
  where the plain guess breaks down.

**Read:**
- [`index.html`](index.html) — plain-language report with charts
  (rendered at https://lusmicsam.github.io/mflashkv-mac-findings/ if GitHub Pages is on)
- [`FINDINGS.md`](FINDINGS.md) — every table, test and caveat

The engine code and raw results are not published. Draft notes, not peer-reviewed.
