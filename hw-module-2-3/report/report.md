# A Popularity Prior Makes an LLM-Embedding Fill Safe, Not Better: A Tuned-then-Tested Encoder Study on FAR-Trans

<div class="meta">
Student: Aleksei Kosychev &nbsp;&nbsp; Team: name (A. Kosychev, K. Patrushev, M. Starchenko) &nbsp;&nbsp; Date: 2026-12-02<br>
Email: amkosychev@edu.hse.ru &nbsp;&nbsp; Repository: https://github.com/ak1232320/rec-sys-hw1 (folder <code>hw-module-2-3</code>)<br>
Experiment commit: <code>2b711ad</code> &nbsp;&nbsp; Assignment: Session 3 / Homework 3 — Test Your Project Idea (development results, not benchmark scores)
</div>

## Abstract

In HW2, frozen LLM text embeddings (Qwen3-Embedding-0.6B) of as-of asset metadata were the worst
way to fill the Top-10 slots that the recency prefix of `latest_buy` leaves empty: the nearest
neighbours were rarely bought assets. Here I run the pre-registered follow-up. The fill score
becomes cosine + λ·log(1 + buyers), with λ chosen on three early quarterly cutoffs and tested on
six later ones ({{main:splits.test.warm_user_windows|d}} warm user-windows). On the test cutoffs
the LLM fill with the prior is {{derived:llm_blend_rel|pct1}} against the popularity fill in mean
nDCG@10 over all warm users ({{main:splits.test.macro.llm_blend.all_warm}} vs
{{main:splits.test.macro.pop_fill.all_warm}}); the pure-cosine fill was {{derived:llm_fill_rel|pct1}}.
The paired gain on labelled user-windows is
{{main:splits.test.paired_labelled.llm_blend-pop_fill.mean_diff|+.4f}} (customer-bootstrap 95% CI
[{{main:splits.test.paired_labelled.llm_blend-pop_fill.ci95_customer_bootstrap.0|+.4f}},
{{main:splits.test.paired_labelled.llm_blend-pop_fill.ci95_customer_bootstrap.1|+.4f}}]). An
ablation that shuffles the LLM vectors across assets keeps the prior and removes the semantics; it
falls back to the level of popularity, so the semantics carry the gain. Under the same rule,
however, TF-IDF of the same text, the course's LLM-paraphrase view (re-run on Kaggle; it reproduces
the published 0.0254) and the smaller non-LLM encoder mE5 all beat the LLM space. The prior makes
the LLM fill safe; it does not make the LLM the right encoder.

*Index Terms* — financial asset recommendation, LLM text embeddings, popularity prior, ablation, FAR-Trans

## 1. Introduction

**Problem.** Each evaluated FAR-Trans customer [1], [2] gets a Top-10 asset list, scored by binary
nDCG@10 against the purchases in the next 30 days under the course's past-only protocol [3]. The
provided `latest_buy` list is a *prefix* of the customer's own past buys (most recent first) and a
*fill* of the most popular other assets. Only the fill can reach an asset new to the customer.
I use the LLM as an **Encoder**: it changes how fill candidates are represented, nothing else.

**Question (continued from Sessions 1–2).**

> Does adding a popularity prior to **frozen LLM text embeddings of the as-of asset description**,
> used only to fill the slots behind the unchanged `latest_buy` prefix, improve **nDCG@10 on
> purchases in the next 30 days** over **the popularity fill**, and does the LLM space beat a
> **TF-IDF, a non-LLM dense and the course's LLM-paraphrase space under the same rule**, for
> **warm FAR-Trans customers**?

**What changed since HW2.** HW2 answered the pure-cosine version negatively and diagnosed why: the
LLM fill placed assets with a mean popularity rank near 200, while new purchases sit near rank 44.
Its Discussion fixed the next experiment before any HW3 result: one extra term, λ·log(1 + buyers),
λ chosen on the 2020-09 … 2021-03 cutoffs and tested on the six later ones, with the prefix, users,
texts, model, revision and vectors unchanged. HW3 runs it and adds two things: an ablation that
isolates what the LLM semantics contribute, and the provided LLM encoder of the course [3],
re-run on Kaggle and evaluated both as published and as a fill space.

**Contribution beyond the starter.** (i) A tuned-then-tested popularity-aware embedding fill with
matched spaces; (ii) a shuffled-vector ablation; (iii) a reproduction of the course's LLM-Rec
encoder on different hardware, with a fallback count; (iv) a failure analysis of what the fill
actually changes.

**Place in the pipeline.** history → `latest_buy` prefix (unchanged) → fill candidates = eligible
assets not in the prefix → score = cos(profile, v) + λ·log(1 + buyers) → Top-10 → starter nDCG@10.

## 2. Related Work

| Study | Method | Evaluation | Connection |
|---|---|---|---|
| Sanz-Cruzado et al., 2024 [1] | FAR-Trans release; classical FAR algorithms | temporal split, investment transactions | data and classical references |
| Lyu et al., 2024, LLM-Rec [4]; course adaptation [3] | LLM paraphrases item text, sparse retrieval over original + paraphrase | course: 100 users, nDCG@10 0.0254 | **nearest prior work**; reproduced here and used as a fill space |
| Zhang et al., 2025, Qwen3 Embedding [6]; Wang et al., 2024, mE5 [7] | LLM-based vs non-LLM text embedders | MTEB retrieval | the two dense spaces compared |
| Steck, 2011 [8] | accuracy vs item popularity | offline accuracy is biased towards popular items | why a long-tail fill loses nDCG and a prior can recover it |
| Ji et al., 2020 [9] | popularity baseline re-examined | time-aware popularity, MovieLens | popularity as a strong, time-dependent signal; my prior is as-of |

LLM-Rec changes the *text*; I keep the text and change the *space*, only in the fill slots, and add
a prior. I found no study of a popularity-aware LLM-embedding fill behind a recency prefix on FAR-Trans.

## 3. Method

**Fill rule and tuning.** For a user with history counts *h*, the profile is the count-weighted sum
of the history vectors; a fill candidate *i* (eligible, not in the prefix) scores
cos(profile, vᵢ) + λ·log(1 + buyersᵢ), where buyers is the starter's popularity (distinct customers
who bought *i* before the cutoff). Ties break by the rounded score, then popularity rank. λ is chosen
per space from a grid of 19 values (0 … 5) on the three **tune** cutoffs by the
primary metric, mean nDCG@10 over all warm users; ties go to the smaller λ. All claims use the six
**test** cutoffs 2021-06-01 … 2022-09-01 and the HW2 100-user sample (cutoff 2021-06-01, itself a
test cutoff). Tune labels end by 2021-04-01, before the first test cutoff.

**Arms.** All fill arms keep the `latest_buy` prefix. *Main:* `llm_blend` (Qwen3-Embedding-0.6B,
λ\* = {{main:lambda_star.llm_blend|g}}). *Component removed:* `llm_fill`, λ = 0 (HW2). *Ablation:*
`shuffled_blend` — the same λ\*, the same set of vectors, but permuted across asset texts (seed 0),
so the prior, the score scale and the geometry stay and only the text-to-vector meaning is removed.
*Matched controls under the same rule, each with its own tuned λ:* `tfidf_blend` (TF-IDF of the same
text: the original-text CBF space), `e5_blend` (multilingual-e5-base, non-LLM), `para_blend` (the
course LLM-Rec view: TF-IDF over the original JSON text and the Qwen3-1.7B paraphrase). *Full-list
references:* the starter's four baselines and the course's `llmrec_encoder` and `original_text_cbf`,
scored with the course's own functions.

**Model inference.** Asset vectors: Qwen3-Embedding-0.6B at `97b0c614…` and mE5-base at `83519381…`,
computed once on a Kaggle T4 in HW2 (float32, L2-normalised; Qwen3 last-token pooling), reused
unchanged. Paraphrases: the course's `runtime.py`, unchanged, run on Kaggle
({{kag:environment.gpu}}, CUDA {{kag:environment.cuda}}, torch {{kag:environment.torch}},
transformers {{kag:environment.transformers}} as pinned by the course) with Qwen/Qwen3-1.7B at
`70d244cc…`: chat template, thinking off, greedy, ≤160 new tokens, bfloat16. One paraphrase per unique
prompt ({{kag:prompts|d}} prompts cover the eligible assets of all nine cutoffs). A replay generator
feeds them to the course's `encoder.py` functions locally, so no model is downloaded locally.

**Fairness, failures and leakage.** Users, cutoffs, eligibility, labels and nDCG@10 come from the
unchanged starter. Users: all warm as-of customers per cutoff, never filtered by future purchases;
unlabelled users count as zero. The 100-user protocol hash (`{{derived:demo_protocol_hash}}…`)
equals HW2's; every cutoff's hash is saved. Paraphrases that break the course rule (empty or > 40
words) fall back to the source text, as the course does: {{derived:para_invalid_total|d}} assets.
A user with no usable history vector would get the popularity fill: {{derived:empty_profile_fallbacks|d}}
cases. Tests: λ = 0 reproduces the HW2 fills exactly (all cutoffs and the 100 users), a huge λ is
the popularity fill, the prefix is never changed, and deleting every CSV row dated on or after the
cutoff leaves history, popularity and as-of asset rows identical, so the fill cannot see the future.

## 4. Experiments

### 4.1 HW2 teaching setup: 100 users, cutoff 2021-06-01, 30 days

{{table:demo}}

Runtime: local list generation for the 100 users (median of 5 runs; i5-13420H CPU, Python
{{time:machine.python}}, numpy {{time:machine.numpy}}); the one-off model inference on Kaggle is
listed separately. With 11 labelled users one customer moves the all-user mean by up to 0.01, so
this table cannot rank the methods; the prior removes HW2's one-customer LLM gain here (0.0294 → 0.0277).

**Provided LLM comparison.** Re-run on a Kaggle T4 (bfloat16 emulated; compute capability
{{kag:environment.compute_capability}}), the course's LLM-Rec encoder gives
{{cmetrics:llmrec_encoder.ndcg_at_10}} / {{cmetrics:llmrec_encoder.ndcg_at_10_nonempty}} against the
published 0.0254 / 0.2306, and its original-text control {{cmetrics:original_text_cbf.ndcg_at_10}} /
{{cmetrics:original_text_cbf.ndcg_at_10_nonempty}} against 0.0235 / 0.2140: reproduced to four
decimals. No paraphrase broke the course rule, and 40 of 40 repeated prompts gave identical text.
But {{course:paraphrase_echo_all_prompts.identical_to_source_json|d}} of
{{course:paraphrase_echo_all_prompts.prompts|d}} "paraphrases" repeat the source JSON verbatim
(mean token overlap with the source {{course:paraphrase_echo_all_prompts.mean_token_jaccard_with_source|.2f}}),
so the LLM view adds little vocabulary. Both course methods rank the full list and stay far below
`latest_buy` on the test cutoffs (§4.2).

### 4.2 Development: λ chosen on tune cutoffs, tested on six later ones

<figure>
<img src="fig_lambda.png">
<figcaption><b>Figure 1.</b> Mean nDCG@10 over all warm users, % change against the popularity
fill, as a function of λ. Dots: λ* chosen on the tune cutoffs (left) and carried unchanged to the
test cutoffs (right). The shuffled ablation uses the LLM arm's λ*. Panels have their own y-scales.</figcaption>
</figure>

{{main:splits.test.labelled_user_windows|d}} of {{main:splits.test.warm_user_windows|d}} test
user-windows are labelled ({{derived:test_labelled_share|pct}}). Values are macro means over the six
cutoffs.

{{table:test}}

{{table:paired}}

Differences are on labelled user-windows (unlabelled ones are zero for every arm); the bootstrap
resamples customers, so a customer seen at several cutoffs is one unit.

**Main result.** With the prior, the LLM fill moves from below the popularity fill
({{main:splits.test.paired_labelled.llm_blend-llm_fill.mean_diff|+.4f}} over the pure-cosine fill) to slightly above it,
on {{main:splits.test.cutoffs_above_pop_fill.llm_blend|d}} of {{derived:test_n|d}} test cutoffs; the
gain is small ({{main:splits.test.paired_labelled.llm_blend-pop_fill.better|d}} windows better,
{{main:splits.test.paired_labelled.llm_blend-pop_fill.worse|d}} worse). **Ablation.** With the vectors
shuffled, the same rule is {{main:splits.test.paired_labelled.shuffled_blend-pop_fill.mean_diff|+.4f}}
against popularity, with an interval that includes zero: the gain comes from the LLM semantics, not
from the prior or the score scale. **Matched controls.** Under the same rule, TF-IDF of the same text
({{main:splits.test.paired_labelled.tfidf_blend-pop_fill.mean_diff|+.4f}}), the LLM-Rec view
({{main:splits.test.paired_labelled.para_blend-pop_fill.mean_diff|+.4f}}) and mE5
({{main:splits.test.paired_labelled.e5_blend-pop_fill.mean_diff|+.4f}}) all gain more than the LLM
space, and the differences to it are outside zero; mE5 is the best fill.

### 4.3 Failure analysis (test cutoffs; `outputs/main/diagnose.json`)

**It mostly changes nothing.** Of {{diag:coverage_test.labelled_windows|d}} labelled test windows,
{{diag:coverage_test.with_free_slot|d}} have a free slot and {{diag:coverage_test.with_new_and_free_slot|d}}
also contain a new-to-user purchase. The LLM fill changes the list in
{{diag:coverage_test.list_differs_from_latest_buy|d}} windows, but nDCG@10 only in
{{diag:coverage_test.ndcg_differs_from_latest_buy|d}}: it mostly reorders popular assets. **What it
gains and loses.** It moves {{diag:new_purchases_gained_by_blend.n|d}} new purchases into the Top-10
and pushes {{diag:new_purchases_lost_by_blend.n|d}} out; the gained ones are mostly stocks with a median
popularity rank of {{diag:new_purchases_gained_by_blend.median_pop_rank|.0f}}, and only
{{diag:new_purchases_gained_by_blend.share_issuer_with_held|pct}} share an issuer with a held asset. The
HW2 mechanism (a sibling fund of a held fund) is not what the tuned fill exploits; the inserted assets
have a mean popularity rank of {{diag:fill_mean_pop_rank_in_changed_windows.llm_blend|.1f}} against
{{diag:fill_mean_pop_rank_in_changed_windows.pop_fill|.1f}} for popularity. **λ does not transfer
well.** The tune cutoffs choose λ\* = {{diag:lambda_transfer.llm.tuned_lambda|g}} for the LLM space; on
the test cutoffs λ = {{diag:lambda_transfer.llm.test_optimal_lambda|g}} would have given
{{diag:lambda_transfer.llm.test_at_optimal}} instead of {{diag:lambda_transfer.llm.test_at_tuned}}
(Figure 1). The tune curve is flat above λ ≈ 0.3, so the choice there is close to noise; mE5 is the
only space whose λ\* is also optimal on test.

**Checks run by code (AI-performed).** The starter's 58 and the course LLM baselines' 26 tests pass on
the unchanged copies, and my 7 HW3 tests pass (the reused HW2 fill code has its own 20 tests). The four
baselines and the course encoder equal the course's published values to four decimals.

## 5. Discussion

**Answer.** A popularity prior turns the LLM-embedding fill from harmful into slightly helpful, and
the shuffled ablation shows that the LLM semantics carry that small gain. But the question also
asked whether the LLM space is the right one, and it is not: under the same rule, TF-IDF of the same
text, the course's LLM-paraphrase view and a smaller non-LLM encoder all do better. For a product owner, the evidence does not justify LLM
embedding infrastructure for this fill; mE5 with the prior is the better candidate to carry forward.

**Team discussion and individual contribution.** *Documented before HW3:* all three HW2 solutions are
in the team repository [5]. Starchenko reorders the customer's own past assets: Qwen3-1.7B mostly
echoes the order in which the prompt lists them, and a logistic regression (LR) on the same facts is
better. Patrushev builds a hybrid, an encoder fill plus a Qwen3-1.7B ranker over past and new assets;
on all 10,404 warm users of 2021-06-01 his encoder fill is 0.0524 against 0.0526 for `latest_buy`,
the same direction as my HW2 result. My HW2 merge of Starchenko's and my solutions proposed LR prefix
+ popularity fill with no LLM component, and Patrushev's report states that his results support it.
*What HW3 adds for the team pipeline.* The prefix and the fill occupy disjoint positions, so their
effects add exactly (identity tested on real lists in HW2); combining Starchenko's LR prefix
(Session 1 code, trained before 2020-07) with my fills on the six test cutoffs gives (macro nDCG@10,
all warm users):

{{table:team}}

*Decided for HW3:* the work runs in an agreed order, Kosychev, then Starchenko, then Patrushev, so that
each report continues from the previous one's results. *Starchenko's HW3* [10] (branch
`starchenko/session3-order-bias`, commit `dce0640`) builds on this report: on the nine development
cutoffs his Qwen3-1.7B prefix is below both `latest_buy` and the LR prefix, and a listing-order
ablation shows that about 80% of its valid answers copy the order in which the prompt lists the
assets. The team conclusion so far is that neither LLM component (his prefix, my fill) enters the
pipeline in its current form, and the LR prefix stays the only prefix change that helps. His
combination of the LR prefix with my mE5 fill on my six test cutoffs, 0.0550, equals the value in
the table above, an independent check of the additivity. *Unresolved:* which prefix and fill go into
the final submission (LR prefix + mE5 prior fill is the strongest candidate), whether the final method
must keep an LLM component, how Patrushev's ranker is evaluated on the development protocol (his HW2
sample of 60 customers was selected by future purchases, which HW3 rules out for comparisons; his
HW3 comes last in the agreed order), and the official evaluation set, not yet released.

*My contribution (individual):* everything in `hw-module-2-3`: the blend rule and tuning protocol,
the ablation, the Kaggle reproduction of the course encoder, the evaluation, the failure analysis,
the tests and the team combination script. *Shared:* the course starter and baselines, the
development protocol; the LR-prefix numbers are Starchenko's.

**Threats to validity.** One LLM embedder and one text template; λ chosen on only three cutoffs and
the tune curve is flat near λ\*; a fixed form of the prior (log of buyers); one institution, 2020–2022;
the bootstrap clusters customers but not cutoffs. Paraphrases were generated on a T4, not the course's
GPU. No suitability, return or profit claim is made.

**Next step.** Fix λ by a rule that does not depend on the flat region (e.g. the smallest λ within one
standard error of the tune optimum), and run the candidate team pipeline (LR prefix + mE5 prior fill)
end to end as one program instead of combining the two parts by additivity.

## 6. AI Usage Disclosure

**Tool.** Claude Code (model Claude Opus 5.5, Anthropic) in VS Code; the native session export is
submitted as `kosychev_session3_session.json`. **What the AI did:** it read the course repository and
the HW3 statement, wrote all code in `src/`, `kaggle/`, `tests/` and `report/`, pushed and ran the
Kaggle notebook through the API with my approval, ran the experiments and checks, and drafted this
report; after my checks it read Starchenko's HW3 branch and updated the team section. **My
decisions:** reproduce the course encoder on Kaggle rather than cite it; no model is run on my laptop;
the three hand checks below.

**What I personally verified** (by hand, following `manual/CHECKLIST.md`). (1) *One win of the main
arm, worked by hand.* Customer `739E2AA7…` at the test cutoff 2021-06-01 (`manual/handcheck.json`): in
the raw `transactions.csv` he bought Coca-Cola HBC (2020-05-14), Jumbo (2020-05-28) and Aegean Airlines
(2020-06-12) before the cutoff, once each, as in the history counts, and Mytilineos SA on 2021-06-18,
inside the window. The LLM fill with the prior replaces PPC SA by OPAP SA. With a calculator:
0.646695 + 0.75·ln(1 + 1,183) = 5.954186 for PPC and 0.691609 + 0.75·ln(1 + 1,123) = 5.960096 for OPAP,
so OPAP enters although it has fewer buyers. Mytilineos moves from rank 10 to rank 9; with one relevant
asset nDCG@10 = 1/log₂11 = 0.2891 for `latest_buy` and 1/log₂10 = 0.3010 for the LLM fill, the values in
the file. For one of the two swapped assets I recounted the distinct buyers before the cutoff in Excel
(filter by ISIN, Buy and date, remove duplicate customers) and got the number used. (2) *The provided
LLM comparison.* `outputs/course_encoder/reproduction.json` gives 0.0254 / 0.2306 and 0.0235 / 0.2140,
the values in the course's `HW2_RESULTS.md`; the Kaggle manifest shows Qwen3-1.7B at `70d244cc…`,
transformers 4.57.6, a Tesla T4, no paraphrase outside the course rule and 40 of 40 identical repeats;
in `generations.jsonl` I saw "paraphrases" that repeat the source JSON. (3) *Model input.*
`kaggle/input/paraphrase_prompts.json` holds only the course prompt and asset fields (name, category,
subcategory, sector, industry, market): no dates, customer IDs or amounts. **Trusted without my own
check:** the model download and runtime on Kaggle, the starter's eligibility rules, the development
pipeline and the bootstrap (checked by code only), and Starchenko's committed numbers.

## References

[1] J. Sanz-Cruzado, N. Droukas, and R. McCreadie, "FAR-Trans: An Investment Dataset for Financial Asset Recommendation," in *Proc. IJCAI-24 Workshop on Recommender Systems in Finance (Fin-RecSys)*, Jeju, 2024. [Online]. Available: https://arxiv.org/abs/2407.08692

[2] University of Glasgow, "FAR-Trans dataset," research data repository. [Online]. Available: https://researchdata.gla.ac.uk/1658/

[3] S. Jin, "RecSys-LLMs: FAR-Trans starter and LLM baselines (project/far-trans, project/far-trans-llm)," GitHub, commit 86df0e8, 2026. [Online]. Available: https://github.com/dryjins/RecSys-LLMs

[4] H. Lyu, S. Jiang, H. Zeng, Y. Xia, Q. Wang, S. Zhang, R. Chen, C. Leung, J. Tang, and J. Luo, "LLM-Rec: Personalized Recommendation via Prompting Large Language Models," in *Findings of NAACL*, 2024. [Online]. Available: https://arxiv.org/abs/2307.15780

[5] M. Starchenko and K. Patrushev, Session 2 reports, team "name," 2026, branches `starchenko/session2-prefix-rerank` (commit bb64f11) and `patrushev/session2` (commit 7d2dbc8) of https://github.com/ak1232320/rec-sys-hw1

[6] Y. Zhang, M. Li, D. Long, X. Zhang, H. Lin, B. Yang, P. Xie, A. Yang, D. Liu, J. Lin, F. Huang, and J. Zhou, "Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models," arXiv:2506.05176, 2025. [Online]. Available: https://arxiv.org/abs/2506.05176

[7] L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei, "Multilingual E5 Text Embeddings: A Technical Report," arXiv:2402.05672, 2024. [Online]. Available: https://arxiv.org/abs/2402.05672

[8] H. Steck, "Item Popularity and Recommendation Accuracy," in *Proc. 5th ACM Conf. Recommender Systems (RecSys)*, 2011, pp. 125–132. doi: 10.1145/2043932.2043957

[9] Y. Ji, A. Sun, J. Zhang, and C. Li, "A Re-visit of the Popularity Baseline in Recommender Systems," in *Proc. 43rd Int. ACM SIGIR Conf.*, 2020, pp. 1749–1752. [Online]. Available: https://arxiv.org/abs/2005.13829

[10] M. Starchenko, Session 3 report (order-permutation test of the LLM prefix reranker), team "name," 2026, branch `starchenko/session3-order-bias`, experiment commit dce0640, https://github.com/ak1232320/rec-sys-hw1
