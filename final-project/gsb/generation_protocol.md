# Does the paraphrase gain depend on the generation run?

Written on 2026-12-12 after the card comparison (`outputs/card_pair.json`) and before any of the runs below existed.

**Why.** With the same model revision, prompt and greedy decoding, the package's paraphrases gain +0.0038 nDCG@10 on the
official list and ours gain +0.0118. The course runtime uses float32 on a CPU and bfloat16 on a GPU. Ours ran in bfloat16 on
a Tesla T4. The package does not say where its text was generated.

**Runs.** Qwen/Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, the same 736 card prompts, at most 160 new tokens:
greedy in float32; greedy in float16; five sampled runs in float32 (temperature 0.7, top-p 0.8, top-k 20, seeds 1–5, the
model card's setting for non-thinking mode). Together with the existing bfloat16 run this gives eight sets of cards.

**Comparison.** Control, recommender and fallback as in `src/card_pair.py`. For every run: nDCG@10 on the 433 official customers
and its paired difference from the original card; the same on the seven validation cohorts of `protocol.md` (January – July
2021). Also the number of changed cards, and for the float32 greedy run the number of customers whose ten assets equal the
package's `llmrec_encoder` list.

**Reading, fixed now.** All eight runs are reported. The claim "a paraphrase helps this recommender" needs a positive difference in all
of them on both sets. If the float32 greedy lists equal the package's, the gap between +0.0038 and +0.0118 is due to
number precision alone. Nothing here changes the submitted predictions.
