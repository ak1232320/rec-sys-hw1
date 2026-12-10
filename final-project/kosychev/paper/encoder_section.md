# Encoder side of the team project (A. Kosychev): an LLM-embedding fill behind the `latest_buy` prefix

This section documents Kosychev's encoder experiments for Team 4’s GSB final project. The package-level results below come from the FKN example (500 customers, 71 with purchases, cutoff 2021-09-01, 60 days). The GSB paper also evaluates card paraphrases on twelve separate 30-day FAR-Trans windows. [GSB team paper](../../submission/paper/team_paper.pdf)

## Asset-card paraphrases in the final paper

The two matched runs rank the full eligible catalog with the same TF-IDF retriever. Duplicating the source card gives the control. Replacing the second copy with a cached Qwen3-1.7B paraphrase gives the intervention. All 12 evaluation dates favored the intervention. Across the first six dates the score rose from **0.035892 to 0.036471** (paired difference +0.000578, 97.5% interval [+0.000441, +0.000714]). The six follow-up dates gave +0.000443, of which +0.000416 came from repeat assets. A within-category text shuffle matched the overall gain within uncertainty. These results restrict the claim to this retrieval method and these controls. [Experiment protocols, outputs and failure cases](../../llm-fill-study/README.md)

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
  2020-09-01, 2020-12-01, 2021-03-01 (labels end before
  2021-04-01, strictly before the official cutoff): LLM 0.75,
  TF-IDF 0.5, supplied-Encoder view 0.5,
  mE5 0.03; the ablation reuses the LLM value. In HW3, on six later
  development cutoffs, mE5 + prior was already the best fill and was named the candidate to carry forward
  (report commit `2b711ad`, before this package).
- **Invalid outputs and fallbacks:** my arms generate no text; a user without any usable history vector
  would get the popularity fill (0 cases). The supplied Encoder's paraphrases follow the course rule
  (1–40 words, else the source text): 0 fallbacks.

## Main comparison and ablation on the official protocol

| Method | λ | nDCG@10, all 500 | nDCG@10, 71 with purchases | List generation, 500 users | Invalid / fallbacks |
|---|---:|---:|---:|---:|---:|
| Popularity | — | 0.0201 | 0.1413 | starter run | 0 |
| CBF | — | 0.0351 | 0.2475 | starter run | 0 |
| Latest buy | — | 0.0642 | 0.4523 | starter run | 0 |
| Latest buy or sell | — | 0.0619 | 0.4358 | starter run | 0 |
| Original-text TF-IDF (supplied Encoder control) | — | 0.0479 | 0.3376 | 0.76 s | 0 |
| Supplied LLM Encoder, package reference | — | 0.0485 | 0.3416 | not timed here | see package |
| Supplied LLM Encoder, our replay (T4 paraphrases) | — | 0.0498 | 0.3509 | 1.75 s | 0 |
| *Same `latest_buy` prefix, fill changed (λ fixed in HW3):* | | | | | |
| Popularity fill (= Latest buy) | — | 0.0642 | 0.4523 | 0.02 s | 0 |
| LLM fill, λ = 0 (HW2) | 0 | 0.0620 | 0.4367 | 0.27 s | 0 |
| **LLM fill + popularity prior (main arm)** | 0.75 | 0.0642 | 0.4523 | 0.31 s | 0 |
| Ablation: LLM vectors shuffled | 0.75 | 0.0642 | 0.4518 | 0.25 s | 0 |
| TF-IDF fill + prior (original text) | 0.5 | 0.0643 | 0.4527 | 0.31 s | 0 |
| Supplied-Encoder view fill + prior | 0.5 | 0.0643 | 0.4529 | 0.59 s | 0 |
| mE5 fill + prior (non-LLM) | 0.03 | 0.0680 | 0.4788 | 0.20 s | 0 |

| Paired over all 500 official users | Better | Worse | Mean diff. | 95% CI (user bootstrap) |
|---|---:|---:|---:|---|
| `llm_blend` − `latest_buy` | 0 | 0 | +0.0000 | [+0.0000, +0.0000] |
| `llm_blend` − `llmrec_encoder` | 31 | 15 | +0.0144 | [+0.0061, +0.0237] |
| `llm_blend` − `shuffled_blend` | 1 | 0 | +0.0001 | [+0.0000, +0.0002] |
| `llm_blend` − `tfidf_blend` | 0 | 1 | -0.0001 | [-0.0002, +0.0000] |
| `llm_blend` − `para_blend` | 0 | 2 | -0.0001 | [-0.0002, +0.0000] |
| `e5_blend` − `latest_buy` | 7 | 0 | +0.0038 | [+0.0009, +0.0073] |
| `e5_blend` − `llmrec_encoder` | 35 | 14 | +0.0182 | [+0.0094, +0.0278] |
| `llmrec_encoder` − `original_text_cbf` | 12 | 5 | +0.0019 | [-0.0002, +0.0043] |

**Answer.** On this protocol the LLM fill with the prior gives exactly the `latest_buy` score: its lists
differ from `latest_buy` for 383 of the 455 users
with a free slot, but no purchase moves in or out of the Top-10 (0 better, 0 worse). Its +0.0144
over the supplied Encoder is therefore the effect of keeping the `latest_buy` prefix, not of the LLM: the
popularity fill, which uses no embedding, gets the same. The shuffled ablation and the matched spaces show
no LLM-specific effect: the other spaces move at most two users. The only fill whose difference to
`latest_buy` is outside zero is mE5 + prior: +0.0038 [+0.0009,
+0.0073] over `latest_buy`, 7
users better and 0 worse, the same direction as on development.

**Supplied Encoder: reference vs replay.** The package reference gives
0.0485; our replay of the same course code with our Kaggle T4
paraphrases gives 0.0498
(+0.0013). The four baselines and the original-text
control, which involve no generation, equal the reference to full precision, so the difference must come
from the generated paraphrases, most likely because they were generated on a different GPU (bfloat16 is
emulated on the T4); we cannot confirm this, because the reference paraphrases are not in the package. On
the HW2 100 users the same
replay matched the published value to four decimals. We use the package reference as the official
comparator and our replay only for paired tests.

## Failure case (traced in `outputs/FAR_Trans_FKN_Final/trace_cases.json`)

Customer `CBAD8365…` holds one fund, *DELOS GREEK GROW-DOMEST BOND*, and in the window buys
*A/K DHLOS SYNTHESIS BEST YELLOW FUNDS* (an issuer sibling, spelled DHLOS; popularity rank 24). mE5 + prior
puts it at rank 5 (nDCG@10 0.3869); the LLM fill with the prior, the pure LLM fill, TF-IDF, the
supplied-Encoder view and the supplied Encoder all miss it (0). For customer `7F85889E…`, the pure LLM fill
does place the sibling fund *DHLOS SYNTHESIS BEST FUND OF FUNDS* at rank 5 (0.2372), but with λ = 0.75 the
prior pushes it out (0). **What we observe:** the tuned prior is strong enough to suppress the semantic
matches that made the LLM fill useful, which is the λ-transfer problem found in HW3 (the test-optimal λ
was 0.1). **What we cannot conclude:** that a smaller λ would win on the official set (choosing it here
would be tuning on official outcomes), or why Qwen3 misses the DELOS/DHLOS match (we did not probe the
embedding); with 71 labelled users a single customer moves the mean by up to 0.002.

## Evidence trace (C2)

| Claim | Run and output |
|---|---|
| every score above | `python final-project/kosychev/src/official_run.py --package <package>` → `outputs/FAR_Trans_FKN_Final/official_metrics.json`; for every method the package evaluator's score of `predictions_all_methods.csv` (`--method`) equals the internal score (checked in the script) |
| submission-format files | `predictions_llm_blend.csv` (sha256 `8e0fcd23c0e4380d3470d4181aa12bc818dab3be42a2704aa6f4d06b7ef389e7`), `predictions_e5_blend.csv` (sha256 `eec722bfb3a584937e5f139e740ee5c14a95ecb7430977d62ff7e77fae332ceb`), 5,000 rows each, validated by `fkn_final_evaluate.py` without `--method` |
| baselines are the package's | the four baselines' prediction rows equal a separate run of the package starter CLI; scores equal `reference_metrics/` (max abs. diff. 0.0) |
| protocol identity | `protocol.json` sha256 `350165674ae34fbc8cad25051ee86eeae5930690bd96b4f6c65b6ef0af8e629d`; dataset and `users.txt` checksums verified before the run |
| vectors and λ | HW2 Kaggle manifest (`hw-module-2-2/kaggle/output/manifest.json`); HW3 `outputs/main/main_metrics.json` (`lambda_star`) |
| runtime | list generation for 500 users on a laptop CPU (table); data loading 7.3 s; one-off Kaggle inference: Qwen3 embedding 10.3 s, course paraphrases 1259 s (T4); no training |

Checked by automation (AI-written scripts): everything in this table. Checked by hand by A. Kosychev:
the HW3 hand checks (one customer's blend scores and nDCG by calculator, the supplied Encoder
reproduction on the HW2 users, the model inputs); the official-package results above are not yet
hand-checked.

## Contribution (A. Kosychev) and the team benchmark

Everything in `final-project/kosychev` and `hw-module-2-{2,3}` outside teammates' folders: the fill arms,
the Kaggle inference, the supplied-Encoder replay, the official-package run and its checks, the failure trace.

The team's FKN benchmark file combines Starchenko's logistic-regression prefix with the **mE5 + popularity-prior fill**. Its nDCG@10 is **0.0678198043** across all 500 customers. This is the runnable configuration used in the team paper. Starchenko's separately reported 8B repeat-purchase features raised a matched tuned system from 0.055202 to 0.055422 on six earlier development dates. [Evaluator output for the FKN CSV](../../submission/outputs/FAR_Trans_FKN_Final/evaluator_output_predictions_csv.json)
