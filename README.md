# Guessing early without retraining: a fitted lookahead for SSD-offloaded KV on a Mac

**Shivam Panjolia** · December 2026 · research notes, not peer-reviewed

Research notes from rebuilding the ideas of MiniMax's [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) on an
Apple M4 MacBook (16 GB) with MLX: the KV cache lives on the internal SSD as 4 KiB FP8 pages, and each layer's
blocks are guessed a few layers early so the SSD read finishes in time.

MFlashKV retrains its model so that the early guess is good. This work fits a small per-layer correction from
the document itself while it is being read (ridge regression, rank 128, ~40 MB, ~16 s for 16k tokens) — no
training, no extra data.

**Contribution.** A training-free, per-document correction for early KV-block selection. While the model reads the document, fit one small ridge map per layer, from the hidden state d layers earlier to the part of the query the early guess misses, and add it to every early guess while decoding. On Llama-3.2-3B this lets the model choose its KV blocks 4 layers ahead with about the accuracy of the plain guess 2 layers ahead (0.55 vs 0.53) and of the real query's own top-32 (0.60 vs 0.63 on the confirmation set), so the SSD gets twice the time per read — without retraining the model, which is how MFlashKV solves the same problem.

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

**Other experiments (making it faster, 6,894-token document, measured once):**
- Reopening a document already read: **0.46 s vs 24.3 s** to read it again (**52x**), same output as before closing
  (same process, model already loaded).
- Reading the document layer by layer: 18.7 s vs 24.3 s and **0 bytes** read back from the SSD (the old way reads
  70.5 GB at 100k tokens).
- 100k tokens decode in ~3.5 GB where plain mlx-lm needs ~14.3 GB; where plain fits, plain is faster.
- Reusing block choices across words is faster but lost a hidden code; the settings that kept all codes read as much
  from the SSD as choosing every word.

**Read:**
- [`index.html`](index.html) — plain-language report with charts
  (rendered at https://lusmicsam.github.io/mflashkv-mac-findings/ if GitHub Pages is on)
- [`FINDINGS.md`](FINDINGS.md) — every table, test and caveat

The engine code and raw results are not published. Draft notes, not peer-reviewed.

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
