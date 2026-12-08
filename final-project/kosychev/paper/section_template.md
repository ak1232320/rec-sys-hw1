# Encoder side of the team project (A. Kosychev): an LLM-embedding fill behind the `latest_buy` prefix

*Draft section for the team short paper, written for the optional C1/C2 feedback. Results below are on
the **{{package}}** package (500 official users, cutoff {{protocol.cutoff}}, window up to
{{protocol.end_exclusive}} exclusive, {{protocol.horizon_days|d}} days, {{protocol.nonempty_truth|d}} users with
purchases). That package is the FKN cohort's example; our GSB package is released by 11 December 19:59 and
the same command will be re-run on it. This run was {{label}}.*

## Question and closest prior work (C1)

> Does a frozen **LLM text-embedding space** (Qwen3-Embedding-0.6B) of as-of asset metadata, used only to
> fill the Top-10 slots behind the unchanged `latest_buy` prefix with a popularity prior
> (score = cos + λ·log(1 + buyers)), improve **official nDCG@10** over the **popularity fill** (= `latest_buy`)
> and over **the same rule in non-LLM spaces**, for the **official warm users**?

Closest prior work: LLM-Rec [Lyu et al., NAACL Findings 2024] and its course adaptation, the **supplied
Encoder**, change the *text* with an LLM paraphrase and rank the *whole list* by TF-IDF. We keep the text,
change the *vector space*, and only in the *fill* behind a recency prefix. We found no study of this on
FAR-Trans. The supplied Encoder is reported as required, but it is not the matched control for our claim,
because it also drops the `latest_buy` prefix: the matched comparisons hold the prefix, the candidates
(all eligible assets not in the prefix) and the rule fixed and change only the space.

**Which two runs isolate the change.** `llm_blend` vs `shuffled_blend` (ablation: same vectors permuted
across assets, same λ, so only the text-to-vector meaning changes), and `llm_blend` vs `tfidf_blend`,
`para_blend` (the supplied Encoder's own text view) and `e5_blend` (same rule, other space).

## Method and protocol

- **Fixed:** users, cutoff, eligible assets and labels from the package (`protocol.json`, `users.txt`, the
  unchanged starter); the `latest_buy` prefix; fill candidates = all eligible assets not in the prefix;
  ties by popularity rank.
- **What the model sees before the cutoff:** only the as-of asset text `name | category | subcategory |
  sector | industry | market` (latest row strictly before the cutoff); no customer, date or label field.
  Vectors were computed once on a Kaggle T4 in HW2 (Qwen/Qwen3-Embedding-0.6B @ `97b0c614…`,
  intfloat/multilingual-e5-base @ `83519381…`, float32) and are reused unchanged.
- **λ, fixed before this package existed:** chosen in HW3 on the development cutoffs
  {{lambda_tuned_on.0}}, {{lambda_tuned_on.1}}, {{lambda_tuned_on.2}} (labels end before
  {{tune_labels_end_before}}, strictly before the official cutoff): LLM {{lambda_star_from_hw3.llm_blend|g}},
  TF-IDF {{lambda_star_from_hw3.tfidf_blend|g}}, supplied-Encoder view {{lambda_star_from_hw3.para_blend|g}},
  mE5 {{lambda_star_from_hw3.e5_blend|g}}; the ablation reuses the LLM value. In HW3, on six later
  development cutoffs, mE5 + prior was already the best fill and was named the candidate to carry forward
  (report commit `2b711ad`, before this package).
- **Invalid outputs and fallbacks:** my arms generate no text; a user without any usable history vector
  would get the popularity fill (0 cases). The supplied Encoder's paraphrases follow the course rule
  (1–40 words, else the source text): {{invalid_outputs_and_fallbacks.supplied_encoder_paraphrase_fallbacks|d}} fallbacks.

## Main comparison and ablation on the official protocol

{{table:main}}

{{table:paired}}

**Answer.** On this protocol the LLM fill with the prior gives exactly the `latest_buy` score: its lists
differ from `latest_buy` for {{derived.llm_blend_lists_differ|d}} of the {{users_with_free_slot|d}} users
with a free slot, but no purchase moves in or out of the Top-10 (0 better, 0 worse). Its +{{paired_vs.llm_blend-llmrec_encoder.mean_diff|.4f}}
over the supplied Encoder is therefore the effect of keeping the `latest_buy` prefix, not of the LLM: the
popularity fill, which uses no embedding, gets the same. The shuffled ablation and the matched spaces show
no LLM-specific effect: the other spaces move at most two users. The only fill whose difference to
`latest_buy` is outside zero is mE5 + prior: {{paired_vs.e5_blend-latest_buy.mean_diff|+.4f}} [{{paired_vs.e5_blend-latest_buy.ci95.0|+.4f}},
{{paired_vs.e5_blend-latest_buy.ci95.1|+.4f}}] over `latest_buy`, {{paired_vs.e5_blend-latest_buy.better|d}}
users better and {{paired_vs.e5_blend-latest_buy.worse|d}} worse, the same direction as on development.

**Supplied Encoder: reference vs replay.** The package reference gives
{{supplied_encoder_reference.ndcg_at_10}}; our replay of the same course code with our Kaggle T4
paraphrases gives {{metrics.llmrec_encoder.ndcg_at_10}}
({{supplied_encoder_replay_minus_reference.ndcg_at_10|+.4f}}). The four baselines and the original-text
control, which involve no generation, equal the reference to full precision, so the difference must come
from the generated paraphrases, most likely because they were generated on a different GPU (bfloat16 is
emulated on the T4); we cannot confirm this, because the reference paraphrases are not in the package. On
the HW2 100 users the same
replay matched the published value to four decimals. We use the package reference as the official
comparator and our replay only for paired tests.

## Failure case (traced in `outputs/{{package}}/trace_cases.json`)

Customer `CBAD8365…` holds one fund, *DELOS GREEK GROW-DOMEST BOND*, and in the window buys
*A/K DHLOS SYNTHESIS BEST YELLOW FUNDS* (an issuer sibling, spelled DHLOS; popularity rank 24). mE5 + prior
puts it at rank 5 (nDCG@10 0.3869); the LLM fill with the prior, the pure LLM fill, TF-IDF, the
supplied-Encoder view and the supplied Encoder all miss it (0). For customer `7F85889E…`, the pure LLM fill
does place the sibling fund *DHLOS SYNTHESIS BEST FUND OF FUNDS* at rank 5 (0.2372), but with λ = 0.75 the
prior pushes it out (0). **What we observe:** the tuned prior is strong enough to suppress the semantic
matches that made the LLM fill useful, which is the λ-transfer problem found in HW3 (the test-optimal λ
was 0.1). **What we cannot conclude:** that a smaller λ would win on the official set (choosing it here
would be tuning on official outcomes), or why Qwen3 misses the DELOS/DHLOS match (we did not probe the
embedding); with {{protocol.nonempty_truth|d}} labelled users a single customer moves the mean by up to 0.002.

## Evidence trace (C2)

| Claim | Run and output |
|---|---|
| every score above | `python final-project/kosychev/src/official_run.py --package <package>` → `outputs/{{package}}/official_metrics.json`; for every method the package evaluator's score of `predictions_all_methods.csv` (`--method`) equals the internal score (checked in the script) |
| submission-format files | `predictions_llm_blend.csv` (sha256 `{{single_method_files.llm_blend.predictions_sha256}}`), `predictions_e5_blend.csv` (sha256 `{{single_method_files.e5_blend.predictions_sha256}}`), 5,000 rows each, validated by `fkn_final_evaluate.py` without `--method` |
| baselines are the package's | the four baselines' prediction rows equal a separate run of the package starter CLI; scores equal `reference_metrics/` (max abs. diff. {{checks.reference_metrics_max_abs_diff_without_generation|.1f}}) |
| protocol identity | `protocol.json` sha256 `{{protocol_json_sha256}}`; dataset and `users.txt` checksums verified before the run |
| vectors and λ | HW2 Kaggle manifest (`hw-module-2-2/kaggle/output/manifest.json`); HW3 `outputs/main/main_metrics.json` (`lambda_star`) |
| runtime | list generation for 500 users on a laptop CPU (table); data loading {{timing_seconds.data_and_four_baselines_in_process|.1f}} s; one-off Kaggle inference: Qwen3 embedding {{timing_seconds.one_off_kaggle_inference.qwen3_embedding_encode_736_texts|.1f}} s, course paraphrases {{timing_seconds.one_off_kaggle_inference.course_paraphrases_736_prompts|.0f}} s (T4); no training |

Checked by automation (AI-written scripts): everything in this table. Checked by hand by A. Kosychev:
the HW3 hand checks (one customer's blend scores and nDCG by calculator, the supplied Encoder
reproduction on the HW2 users, the model inputs); the official-package results above are not yet
hand-checked.

## Contribution (A. Kosychev) and proposal for the team submission

Everything in `final-project/kosychev` and `hw-module-2-{2,3}` outside teammates' folders: the fill arms,
the Kaggle inference, the supplied-Encoder replay, the official-package run and its checks, the failure trace.

For the single team method, the evidence on my side supports **mE5 + popularity-prior fill** as the fill
(best on development and on this package; not an LLM). Combined with Starchenko's LR prefix it was the best
development pipeline (0.0550 vs 0.0537 for `latest_buy` on the HW3 test cutoffs). The team still has to
decide the final method, whether it must contain an LLM component, and to run the LR prefix on the
official users; the research claims about LLMs stay the negative results above.
