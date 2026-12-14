# Protocol for the LLM-based benchmark file

Written on 2026-12-13, after the instructor's clarification to all GSB teams: the use of an LLM is a design
constraint; keep the strongest non-LLM method as the baseline and compare it with the LLM-based method under the same
conditions; for the final benchmark submit the LLM-based variant that performed best on the development set.

**What had been seen before this protocol.** `protocol.md` (b737d35) chose `team4_ranker`, a LightGBM ranker with no
generated text, and it was scored once on the 433 official customers (0.549321, `official.json`). The card comparison of
the paper (`card_pair.py`, text-only TF-IDF) was also scored on them. No ranker that uses LLM output has been scored on
the official list. This protocol is committed before any run below.

**Development data.** Unchanged from `protocol.md`: the package's customer rule at monthly cutoffs 2020-02-01 …
2021-07-01; validation on the seven cutoffs 2021-01-01 … 2021-07-01, each scored by models trained only on cohorts whose
60-day label window had closed; score = mean of the seven monthly nDCG@10 values; paired 95% intervals resample customers
and keep all their months together (4,000 draws). Same LightGBM settings, 300 trees, three seeds.

**LLM-based candidates.** The feature table of `team4_ranker` plus the TF-IDF similarity of each asset card to the
customer's purchases for two card versions: the original six fields and the cached Qwen3-1.7B paraphrase (revision
70d244cc, the paraphrases of the paper's first run; a card without a cached paraphrase keeps its original text). The
generated text is the only LLM input; it is computed once per card, not per customer.

| Candidate | Loss |
|---|---|
| `rank_qwen` | LambdaRank (same as `rank_card_original_qwen` in `selection.json`) |
| `binary_qwen` | cross-entropy, the loss of `team4_ranker` |
| `blend_qwen` | sum of the two per-customer z-scores |

**Decision rule.** Submit the candidate with the highest validation score (ties: first in the table). There is no gate
against the non-LLM ranker: the LLM-based variant is submitted even if it scores lower, as the instructor recommends.
It is trained once on all 18 cohorts and scored once on the official list; that score is reported whatever it is.
CSV method name: `team4_ranker_qwen`.

**Comparisons reported (validation and official).** Baseline: `team4_ranker`, the strongest non-LLM method. Matched
control: the same loss with the original-card similarity only (same source fields, no generated text). On validation
also the literal-template control (`card+original+template`) for the chosen loss. Official contrasts are paired by
customer and split into repeat and new assets, as in `official.json`.

**Not included.** Starchenko's fine-tuned Qwen3-8B score: the adapter is not available to us. If its scores arrive
(`llm_scores/README.md`), the same rule is applied with the 8B variants added as candidates; that would be a second
official run and reported as such.

**Addendum, 2026-12-14 (after all runs above).** The course limits graded experiments to models with fewer than 8 billion
parameters, so the 8B variants will not be added. The models used here are Qwen/Qwen3-1.7B (2,031,739,904 parameters)
and intfloat/multilingual-e5-base (278,044,162).
