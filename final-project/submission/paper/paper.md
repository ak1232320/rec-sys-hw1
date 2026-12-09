# Where Does an Open-Weight LLM Help a Recency Recommender? Matched Tests of Ranker, Encoder and Hybrid Roles on FAR-Trans

<div class="meta">
Team: name — Aleksei Kosychev, Konstantin Patrushev, Mark Starchenko (GSB cohort, LLM4Rec) &nbsp;&nbsp; Repository: https://github.com/ak1232320/rec-sys-hw1 (folder <code>final-project</code>)<br>
Submission commit: <code>6dddb07</code> &nbsp;&nbsp; Final method: <code>lr_prefix_e5_fill</code> &nbsp;&nbsp; Version 1, 2026-12-09
</div>

<div class="draft">VERSION 1 FOR TEAM DISCUSSION. Official results are on the FKN example package (same structure); they will be replaced by the GSB package (released by 11 Dec 19:59). Yellow blocks need a team member.</div>

## Abstract

The strongest classical FAR-Trans baseline, `latest_buy`, has two parts: a *prefix* of the customer's own
past assets, most recent first, and a *fill* of popular assets. We ask where an open-weight LLM helps this
pipeline, testing three roles against matched classical controls that see the same information: a zero-shot
Qwen3-1.7B *Ranker* that reorders the prefix, a frozen Qwen3-Embedding *Encoder* for the fill, and a
*Hybrid* LLM ranker over a fill shortlist. On six development cutoffs ({{dev:warm_user_windows|d}} warm
user-windows) no LLM role beats its classical control: the LLM prefix is far below recency and below a
logistic regression (LR) on the same facts, because it mostly copies the order in which the prompt lists the
assets; the LLM-embedding fill becomes safe only with a popularity prior and is still below a non-LLM
encoder (mE5); the Hybrid ranker does not improve any shortlist. Our final method is therefore classical:
the LR prefix with the mE5 popularity-prior fill ({{dev:rows.team_lr_e5}} vs {{dev:rows.latest_buy}} for
`latest_buy` on development). On the FKN example package it scores {{off:metrics.lr_prefix_e5_fill.ndcg_at_10}}
against {{off:metrics.latest_buy.ndcg_at_10}} for `latest_buy` and {{off:package_reference_metrics.llmrec_encoder.ndcg_at_10}}
for the supplied LLM Encoder; there the gain comes from the fill, and the LR prefix is neutral.

## 1. Question and prior work (C1)

> Does an open-weight LLM, used (a) as a **Ranker** of a customer's own past assets, (b) as an **Encoder** for
> the free slots behind them, or (c) as a **Hybrid** ranker of a fill shortlist, improve **nDCG@10 on purchases
> in the next window** over **the same `latest_buy` pipeline with a classical component that sees the same
> information**, for **warm FAR-Trans customers**?

| Work | What it establishes | What stays untested here |
|---|---|---|
| FAR-Trans [1] | data and classical FAR baselines | LLM roles in a recency pipeline |
| LLMRank [5] (supplied Ranker) | zero-shot LLM ranking of candidates; position bias | reordering *own past* assets against a learned ranker with the same facts |
| LLM-Rec [4] (supplied Encoder) | LLM-augmented item text helps content recommendation | a frozen LLM *embedding space* used only in the fill, behind a recency prefix |
| Steck [8] | offline accuracy favours popular items | whether a popularity prior rescues an LLM-embedding fill |

The two supplied LLM baselines are reported, as required, but they are not our matched controls: both rank
the whole list and drop the `latest_buy` prefix. Each role is instead compared with a classical arm that
changes only that role. **Which two runs isolate each change:** Ranker — LLM order vs LR order of the same
prefix (and vs the prompt's listing order, no model); Encoder — LLM vectors vs the same vectors shuffled
across assets, and vs mE5 vectors, under the same fill rule; Hybrid — LLM reranking vs the shortlist's own order.

## 2. Method and protocol

**Final method (`lr_prefix_e5_fill`).** Prefix: the user's past bought assets ordered by Starchenko's LR
(features: days since last and first buy, buy count, mean gap, a sell after the last buy, recency rank,
asset popularity and category, user's number of assets and days since any buy), trained once on six windows
2019-03-01 … 2020-06-01 (labels end by 2020-07-01). Fill: the free slots take the eligible assets not in the
prefix with the highest cos(profile, v) + {{off:settings.e5_lambda|g}}·log(1 + buyers), where v are frozen
multilingual-e5-base vectors of the as-of asset text (`name | category | subcategory | sector | industry | market`),
the profile is the buy-count-weighted sum of the user's vectors and λ was chosen on development labels that
end before 2021-04-01. **What the model sees before the cutoff:** the user's past Buy/Sell events and the
as-of asset rows; no label, profile text or future row. No text is generated, so there are no invalid outputs;
a user without a usable history vector would get the popularity fill ({{off:fallbacks.empty_profile_popularity_fill.lr_prefix_e5_fill|d}} cases).

**Development protocol** (fixed in Session 1, used by all three members): nine quarterly cutoffs
2020-09-01 … 2022-09-01, all warm customers, 30-day window, repeats allowed, users never selected by future
purchases; tuning on the three earliest cutoffs, claims on the six later ones. **Official protocol:** the
package's `protocol.json`, `users.txt` and evaluator; here the FKN example ({{off:protocol.users|d}} users, cutoff
{{off:protocol.cutoff}}, {{off:protocol.horizon_days|d}} days, {{off:protocol.nonempty_truth|d}} users with purchases).
Nothing was tuned or selected on it: {{off:label}}.

## 3. Results and ablation

### 3.1 Development (six test cutoffs; macro mean of nDCG@10 over all warm users)

{{table:dev}}

{{table:paired}}

**Ranker.** The LLM prefix copies the prompt's listing order in {{dev:llm_behaviour.S_answers_copy_listing_share|pct}}
of valid answers; {{dev:llm_behaviour.S_invalid_answers|d}} of {{dev:llm_behaviour.S_calls|d}} answers were invalid and fell back
to recency. **Encoder.** Without a prior the LLM fill pulls rarely bought assets; with it, the LLM fill is
slightly above `latest_buy`, and shuffling the vectors removes that gain, but mE5 under the same rule is
better. **Hybrid.** The LLM ranker leaves the LLM fill unchanged within noise and lowers the mE5 fill
({{dev:llm_behaviour.P_answer_status_R_e5.fallback|d}} fallbacks and {{dev:llm_behaviour.P_answer_status_R_e5.repaired|d}} repaired answers
on the mE5 shortlist). The prefix and the fill occupy disjoint positions, so their effects add exactly
(tested on real lists); the final method combines the best classical prefix and fill.

### 3.2 Official evaluation (FKN example package; GSB package pending)

{{table:official}}

The final method gains {{off:paired_vs.lr_prefix_e5_fill-latest_buy.mean_diff|+.4f}} over `latest_buy`
(user bootstrap 95% CI [{{off:paired_vs.lr_prefix_e5_fill-latest_buy.ci95.0|+.4f}}, {{off:paired_vs.lr_prefix_e5_fill-latest_buy.ci95.1|+.4f}}]).
**Ablation:** removing the mE5 fill costs {{off:paired_vs.lr_prefix_e5_fill-lr_pop.mean_diff|+.4f}}
([{{off:paired_vs.lr_prefix_e5_fill-lr_pop.ci95.0|+.4f}}, {{off:paired_vs.lr_prefix_e5_fill-lr_pop.ci95.1|+.4f}}];
{{off:paired_vs.lr_prefix_e5_fill-lr_pop.better|d}} users better, {{off:paired_vs.lr_prefix_e5_fill-lr_pop.worse|d}} worse),
while removing the LR prefix changes {{off:paired_vs.lr_prefix_e5_fill-e5_fill.mean_diff|+.4f}} (interval includes zero):
on this set the gain comes from the fill. Replacing mE5 by the LLM embedding gives exactly the LR-prefix
score. The +{{offk:paired_vs.llm_blend-llmrec_encoder.mean_diff|.4f}} of our LLM fill over the supplied Encoder
is the effect of keeping the `latest_buy` prefix, not of the LLM: the popularity fill gets the same. The
supplied Encoder re-run with our Kaggle T4 paraphrases gives {{offk:metrics.llmrec_encoder.ndcg_at_10}} instead of
{{off:package_reference_metrics.llmrec_encoder.ndcg_at_10}}; its control, with no generation, matches exactly, so we
use the package reference.

**Hybrid on the package** (Patrushev, `final-project/patrushev`; HW3 settings, only the prompt's window set to the
package's {{offp:prompt_window_days|d}} days). The LLM reorders the 20-asset fill shortlist for the
{{offp:users_with_free_slot|d}} users with a free slot. On the LLM-fill shortlist it scores {{offp:metrics.R_llm.ndcg_at_10}}
against {{offp:metrics.llm_blend.ndcg_at_10}} for the same shortlist in its own order
({{offp:paired_vs.R_llm-llm_blend.mean_diff|+.4f}} [{{offp:paired_vs.R_llm-llm_blend.ci95.0|+.4f}}, {{offp:paired_vs.R_llm-llm_blend.ci95.1|+.4f}}];
{{offp:paired_vs.R_llm-llm_blend.better|d}} users better, {{offp:paired_vs.R_llm-llm_blend.worse|d}} worse); on the mE5 shortlist
{{offp:metrics.R_e5.ndcg_at_10}} against {{offp:metrics.e5_blend.ndcg_at_10}} ({{offp:paired_vs.R_e5-e5_blend.mean_diff|+.4f}}
[{{offp:paired_vs.R_e5-e5_blend.ci95.0|+.4f}}, {{offp:paired_vs.R_e5-e5_blend.ci95.1|+.4f}}]; {{offp:paired_vs.R_e5-e5_blend.better|d}} better,
{{offp:paired_vs.R_e5-e5_blend.worse|d}} worse), the direction seen on development; on the popularity shortlist it changes no score.
With {{off:protocol.nonempty_truth|d}} labelled users these are a few users each, so neither interval excludes zero. All three
stay far above the supplied Ranker ({{offp:supplied_ranker_reference.ndcg_at_10}}), but that gap is the `latest_buy` prefix,
which the supplied Ranker does not keep, not the ranking. The model returns the initial order for
{{offp:diagnostics.R_llm.fill_identical_to_control|d}} of {{offp:users_with_free_slot|d}} users on the LLM-fill shortlist and
{{offp:diagnostics.R_e5.fill_identical_to_control|d}} on the mE5 one; {{offp:answer_status.R_llm.repaired|d}} answers were repaired and
{{offp:answer_status.R_llm.fallback|d}} fell back (main arm). Without the history in the prompt the LLM-fill arm scores
{{offp:metrics.R_llm_blind.ndcg_at_10}}. Generation: {{offp:generation.seconds_per_arm.R_llm|.0f}} s for the main arm on an M5 laptop (MLX).

<div class="todo">TODO (Starchenko): the LLM prefix was not run on an official package (GPU run). Decide whether to
run it on the GSB package or to report it as development-only.</div>

## 4. Failure case and limitations

**Traced case** (official example, `final-project/kosychev/outputs/FAR_Trans_FKN_Final/trace_cases.json`).
Customer `CBAD8365…` holds one fund, *DELOS GREEK GROW-DOMEST BOND*, and buys *A/K DHLOS SYNTHESIS BEST
YELLOW FUNDS* (an issuer sibling spelled DHLOS; popularity rank 24). The mE5 fill places it 5th
(nDCG@10 0.3869); the LLM-embedding fill (with or without the prior), TF-IDF, the supplied Encoder's text view and
the supplied Encoder all miss it. For customer `7F85889E…` the LLM fill without a prior does find a sibling
DHLOS fund (rank 5), and the prior with λ = 0.75 pushes it out. **Observed:** the LLM space finds some issuer
siblings, but the prior needed to keep it safe suppresses them. **Not concluded:** why Qwen3 misses the
DELOS/DHLOS match, or that a smaller λ would win here (choosing it on this set would be tuning on official outcomes).

**Limitations.** Official numbers are on another cohort's example package with {{off:protocol.nonempty_truth|d}} labelled
users (one user moves the mean by 0.002); the LR prefix gained on development (+{{dev:paired_labelled.S_lr_prefix-latest_buy.mean_diff|.4f}}
on labelled windows) but is neutral here. One institution, 2020–2022; one LLM family (Qwen3); the LR was
trained on windows that end 14 months before the official cutoff. No suitability, return or profit claim.

## 5. Credit and reproduction

| Member | Concrete contribution | Evidence |
|---|---|---|
| A. Kosychev | Encoder role: LLM-embedding fill, popularity prior, shuffled ablation, matched spaces; development protocol; Kaggle inference (embeddings, supplied-Encoder paraphrases); HW2 merge; official-package runs; final pipeline integration; this draft | `hw-module-2-2`, `hw-module-2-3`, `final-project` (commits 62e0fdb, 2b711ad, 95ce0d8) |
| M. Starchenko | Ranker role: zero-shot LLM prefix, LR control (used in the final method), listing-order control and permutation ablation, course LLMRank re-run | branches `starchenko/session2-prefix-rerank` (bb64f11), `starchenko/session3-order-bias` (dce0640); `hw-module-2-1/experiments/starchenko` |
| K. Patrushev | Hybrid role: zero-shot Qwen3-1.7B ranker of the 20-asset fill shortlist (popularity, LLM-embedding and mE5 orders) behind the fixed `latest_buy` prefix, history-blind ablation; protocol preregistered before the test run; failure analysis (copying, position bias); MLX inference on an M5 and an A100 with a cross-hardware check; the same arms on the official package | branches `patrushev/session2` (7d2dbc8), `patrushev/session3` (4bf8d34, c7ba3be, d444c07); `final-project/patrushev` |

<div class="todo">TODO (Kosychev, Starchenko): confirm or edit your row, and add what you personally verified by hand
for the final version. Kosychev's hand checks so far cover HW3 (one customer's blend score and nDCG by
calculator, the supplied-Encoder reproduction, the model inputs); the official-package results are not yet hand-checked.</div>

**Hand checks (Patrushev).** One HW3 test window recomputed by hand from `transactions.csv` (customer
`BF199955…` at 2021-09-01: the only new purchase sits at position 11 of the LLM-fill shortlist, outside the
control's 9 free slots, and at rank 2 of the ranked fill: nDCG@10 = 1/log<sub>2</sub>3 = 0.6309 against 0).

**Reproduce the submitted file** (Python 3.12, numpy 2.3; standard library for the LR and the evaluator):
`python final-project/submission/src/team_pipeline.py --package <package folder>` writes
`final-project/submission/outputs/<package>/predictions.csv` (method `lr_prefix_e5_fill`, 5,000 rows; sha256
`{{off:evaluator_output_predictions_csv.predictions_sha256}}`) and checks that `fkn_final_evaluate.py` scores it as
{{off:evaluator_output_predictions_csv.metrics.ndcg_at_10}} / {{off:evaluator_output_predictions_csv.metrics.ndcg_at_10_nonempty}}.
The same run reproduces Starchenko's HW2 LR result on the 100 teaching users exactly ({{off:checks.lr_integration_reproduces_starchenko_hw2}}).
**Runtime** (laptop CPU): LR training once {{off:timing_seconds.training_lr_once_incl_data_load|.1f}} s (reported separately);
end-to-end generation of all five arms for 500 users {{off:timing_seconds.end_to_end_generation_all_arms_500_users|.1f}} s,
of which data loading {{off:timing_seconds.of_which_data_loading|.1f}} s and the final fill {{off:timing_seconds.of_which_final_fill|.2f}} s;
preprocessing: mE5 vectors computed once on a Kaggle T4 (1.8 s for 736 texts) and stored in the repository.

**AI usage.** All three members used AI coding assistants (Claude Code; Patrushev with Claude Opus 5.5, see his
reports); they wrote the code and drafts. Every number in this paper is rendered from run
outputs; automated checks are listed in Section 5 and in each folder's README.

## References

[1] J. Sanz-Cruzado, N. Droukas, and R. McCreadie, "FAR-Trans: An Investment Dataset for Financial Asset Recommendation," IJCAI-24 Workshop on Recommender Systems in Finance, 2024. https://arxiv.org/abs/2407.08692

[2] University of Glasgow, "FAR-Trans dataset." https://researchdata.gla.ac.uk/1658/

[3] S. Jin, "RecSys-LLMs: FAR-Trans starter and LLM baselines," GitHub, commit 86df0e8, 2026. https://github.com/dryjins/RecSys-LLMs

[4] H. Lyu et al., "LLM-Rec: Personalized Recommendation via Prompting Large Language Models," Findings of NAACL, 2024. https://arxiv.org/abs/2307.15780

[5] Y. Hou et al., "Large Language Models are Zero-Shot Rankers for Recommender Systems," ECIR, 2024. https://arxiv.org/abs/2305.08845

[6] Y. Zhang et al., "Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models," arXiv:2506.05176, 2025.

[7] L. Wang et al., "Multilingual E5 Text Embeddings: A Technical Report," arXiv:2402.05672, 2024.

[8] H. Steck, "Item Popularity and Recommendation Accuracy," RecSys, 2011, pp. 125–132. doi: 10.1145/2043932.2043957
