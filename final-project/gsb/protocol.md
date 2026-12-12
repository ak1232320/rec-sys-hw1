# Protocol for the GSB benchmark file

Written on 2026-12-12 and committed before any ranking method of ours was scored on the 433 official customers.
Until then the official outcomes had been used for two things only: checking the six shipped references, and the paper's
card comparison (`src/card_pair.py`), whose arms were fixed in `final-project/llm-fill-study` before the package existed.

**Task.** Rank 10 of the 785 eligible assets for each customer in `users.txt` at 2021-09-01. Metric: mean nDCG@10 over
60 days.

**Development cohorts.** The package's own selection rule at earlier dates: known customer, at least one eligible buy in
the previous three months, at least three distinct eligible buys in the next 60 days. Applied to 2021-09-01 the code
returns exactly the 433 official IDs. Monthly cutoffs 2020-02-01 … 2021-07-01; the last label day is 2021-08-29.

**Validation.** The seven cutoffs 2021-01-01 … 2021-07-01. For each one, models train only on cohorts whose 60-day label
window had closed by that date. Score = mean of the seven monthly nDCG@10 values. Paired 95% intervals resample customers
and keep all months of a customer together (4,000 draws).

**Baselines.** `latest_buy` (starter) and `lr_prefix_e5_fill`, the team method of 9 December: Starchenko's
repeat-purchase regression with Kosychev's mE5 fill, unchanged code.

**Candidates.** One feature table, LightGBM, 15 leaves, 300 trees, learning rate 0.04, three seeds:
`rank` (LambdaRank), `binary` (cross-entropy), `blend` (sum of their per-customer z-scores). Candidate assets are everything
the customer bought before plus assets popular at the cutoff.

**Decision rule.** Take the candidate with the highest validation score. It replaces `lr_prefix_e5_fill` only if the 95%
interval of the paired difference is above zero. Otherwise `lr_prefix_e5_fill` stays. The chosen method is trained once on
all 18 cohorts and scored once on the official list. Its official score is reported whatever it is.

**What was tried earlier on the same validation months** (so the validation score is slightly optimistic): 31 instead of
15 leaves (no difference), a table without the last 24 features (−0.003), additional mid-month training cohorts
(−0.001), hand-made recency-decay scores (0.571).

**Ablations** are reported and do not change the choice: without other customers' behaviour, without asset text, without
prices, without the customer's own history; and with the TF-IDF similarity of the original card, the literal template or
the Qwen paraphrase added. If Starchenko's Qwen3-8B scores arrive (`llm_scores/README.md`), the matched pair
"same ranker with / without the 8B score" is run on the same months. It enters the benchmark file only under the rule
above, with the chosen method as the baseline. That would be a second official run and would be reported as such.

**Known limits.** The customer list itself is selected by future activity, in the package and therefore in our cohorts.
Homework experiments used a 30-day window starting at 2021-09-01 as one of six test dates, so general knowledge such as
"mE5 fill helps" is not fully blind to that period. The FKN example package scored on 9 December has the same cutoff and
window for another list of 500 customers, and `lr_prefix_e5_fill` was run on it. Every fitted weight and every choice above uses labels that end before it.
