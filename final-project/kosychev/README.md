# Final project — Kosychev's part (Encoder side): fill arms on the official package

Team: name (A. Kosychev, K. Patrushev, M. Starchenko). This folder runs my HW2/HW3 Encoder-side arms on an
official evaluation package with its frozen protocol, checks them against the package, and renders my
section of the team paper: [paper/encoder_section.md](paper/encoder_section.md).

Current package: the FKN example `FAR_Trans_FKN_Final` (shared in the course chat as the structure for
all cohorts; not committed here). The GSB package will be released by 11 December 2026, 19:59 MSK; re-run
the two commands below with `--package <GSB package folder>`.

## Method (one line per arm)

All fill arms keep the `latest_buy` prefix and fill the free slots by `cos(profile, v) + λ·log(1 + buyers)`
over all eligible assets not in the prefix (ties: popularity rank). λ was fixed in HW3 on development
cutoffs whose labels end before 2021-04-01 (`hw-module-2-3/outputs/main/main_metrics.json`, `lambda_star`):

| Arm | Space `v` | λ |
|---|---|---:|
| `llm_blend` (main) | Qwen/Qwen3-Embedding-0.6B @ `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | 0.75 |
| `shuffled_blend` (ablation) | the same vectors permuted across asset texts, seed 0 | 0.75 |
| `tfidf_blend` | unigram TF-IDF of the same as-of text | 0.5 |
| `para_blend` | the supplied Encoder's view (TF-IDF of original JSON + Qwen3-1.7B paraphrase) | 0.5 |
| `e5_blend` | intfloat/multilingual-e5-base @ `835193815a3936a24a0ee7dc9e3d48c1fbb19c55` | 0.03 |
| `llm_fill` | Qwen3-Embedding, no prior | 0 |

Model outputs are reused, not regenerated: asset vectors from `hw-module-2-2/kaggle/output/` (Kaggle T4,
float32) and the supplied Encoder's paraphrases from `hw-module-2-3/kaggle/output/` (Qwen/Qwen3-1.7B @
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, the course runtime, greedy, ≤160 tokens; 0 outside the course's
1–40 word rule). They cover all eligible assets of the nine development cutoffs, which include 2021-09-01.
For a package with another cutoff, check that `official_run.py` finds every eligible asset (it stops if
not) and that the cutoff is after 2021-04-01 (it stops if not).

**Fallback policy.** My arms generate no text. A user with no usable history vector would get the
popularity fill and is counted (0 on the FKN package). The supplied Encoder keeps the course policy
(an invalid paraphrase is replaced by the source text; 0 cases).

## Reproduce

Python 3.12, numpy 2.3 (CPU); the FAR-Trans CSVs in `hw-module-2-1/data_raw/FAR-Trans/` (checksums are
verified against the package's `protocol.json`). From the repository root:

```bash
python final-project/kosychev/src/official_run.py --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
python final-project/kosychev/src/trace_cases.py --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
python final-project/kosychev/src/build_section.py --package-name FAR_Trans_FKN_Final
```

`official_run.py` (about 1 minute) writes to `outputs/<package>/`:

| File | What |
|---|---|
| `predictions_all_methods.csv` | all 13 methods (local multi-method file) |
| `predictions_llm_blend.csv`, `predictions_e5_blend.csv` | single-method files in the submission format (5,000 rows), validated by the package evaluator |
| `official_metrics.json` | scores, paired user-bootstrap intervals, evaluator outputs with sha256 of the scored files, fallback counts, timings, checks |
| `classical_starter_run/` | the package starter CLI run of the four baselines (`contexts.jsonl` not committed) |
| `trace_cases.json` | every labelled user whose score differs between the fill arms |

It stops unless: dataset and user-list checksums match; the four baselines equal both the package
starter CLI run and `reference_metrics/`; the original-text control equals `reference_metrics/`;
`pop_fill` equals `latest_buy`; and, for every method, `fkn_final_evaluate.py` gives the same score as the
script. The supplied Encoder's replay is compared with `reference_metrics/` and the difference is recorded
(it depends on generated paraphrases).
