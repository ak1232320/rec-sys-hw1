# GSB final project — Team 4 (“name”)

Members: A. Kosychev, K. Patrushev and M. Starchenko. Our GSB paper tests whether a Qwen3-1.7B asset-card paraphrase improves a fixed TF-IDF retriever across twelve evaluation dates. The FKN example package provides a separate reproducibility check for the team's repeat-purchase regression and mE5 fill.

| Deliverable | File |
|---|---|
| Short paper for submission | [team_paper.pdf](paper/team_paper.pdf) · [Source](paper/paper.md) |
| Defence | [Editable slides](slides/defence_v2/team4_defence.pptx) · [Presentation PDF](slides/defence_v2/team4_defence.pdf) |
| FKN example predictions | [predictions.csv](outputs/FAR_Trans_FKN_Final/predictions.csv) — one method, `lr_prefix_e5_fill`, 5,000 rows |
| Evaluator output for this CSV | [evaluator_output_predictions_csv.json](outputs/FAR_Trans_FKN_Final/evaluator_output_predictions_csv.json) · nDCG@10 0.0678198043 across 500 FKN users |
| All scores, checks, settings, timings | `outputs/<package>/team_metrics.json`; development evidence `outputs/dev_summary.json` |
| Twelve-window card study and error analysis | [Study report, protocols, outputs and commands](../llm-fill-study/README.md) |

## Final method: `lr_prefix_e5_fill`

1. **Prefix** — the user's past bought eligible assets, ordered by Starchenko's logistic regression (LR);
   the first min(10, number of past assets) enter the list. The LR is his Session 1 model, imported unchanged
   from `hw-module-2-1/experiments/starchenko/` (`pilot_gate.fit_lr`, `pilot_prefix_lr.build`), trained on
   six windows with cutoffs 2019-03-01 … 2020-06-01 (labels end by 2020-07-01); features at the cutoff
   follow his `lr_control.py` (branch `starchenko/session2-prefix-rerank`, commit `bb64f11`).
2. **Fill** — the free slots take the eligible assets not in the prefix with the highest
   `cos(profile, v) + 0.03 · log(1 + buyers)`: `v` = frozen `intfloat/multilingual-e5-base` vectors
   (revision `835193815a3936a24a0ee7dc9e3d48c1fbb19c55`, float32, "query: " prefix, mean pooling) of the as-of
   text `name | category | subcategory | sector | industry | market`; profile = buy-count-weighted sum of the
   user's vectors; buyers = distinct earlier buyers (starter popularity). λ = 0.03 was chosen in HW3 on
   development labels that end before 2021-04-01 (`hw-module-2-3/outputs/main/main_metrics.json`).
   Ties: popularity rank, then ISIN.

**Configuration** is fixed in code (no flags besides `--package`). **Fallback policy:** no text is
generated, so there are no invalid outputs; a user with no usable history vector would get the
popularity fill and is counted (0 on the FKN package). **Training** (LR, once, ~11 s on a laptop CPU) is
reported separately from **recommendation generation** (~6 s for all five arms and 500 users, of which
~5.7 s data loading). **Preprocessing/caching:** the mE5 vectors were computed once on a Kaggle T4 in HW2
(1.8 s for 736 texts) and are stored in `hw-module-2-2/kaggle/output/`; no model runs at prediction time.

## Reproduce

Python 3.12 and numpy 2.3 (CPU). Data: `FAR-Trans.zip` from https://researchdata.gla.ac.uk/1658/, extracted
to `hw-module-2-1/data_raw/FAR-Trans/` (the run checks the SHA-256 values in the package's `protocol.json`).
From the repository root:

```bash
python final-project/submission/src/team_pipeline.py --package /path/to/FAR_Trans_<cohort>_Final
python final-project/submission/src/collect_dev.py          # development evidence of all three members
python -B final-project/submission/paper/build_paper.py     # current PDF (needs markdown, playwright and Chrome)
# check the file independently, from the package folder:
python fkn_final_evaluate.py --data-dir /path/to/FAR-Trans --predictions /path/to/predictions.csv
```

To rebuild the paper, include the local `final-project/llm-fill-study` directory and its results. The builder checks the source and protocol hashes for the three study runs and the evaluator hash for the FKN CSV. It reads Mark's metrics from Git object `8be3b4800d94459e22264b018744dcd17dffdae0` (fetch `origin starchenko/final-llm-fill` if needed). The earlier discussion PDF has the filename `team_paper_v1.pdf`.

`team_pipeline.py` stops unless: the dataset and user-list checksums match the package; the LR integration
reproduces Starchenko's HW2 value on the 100 teaching users exactly (0.034270535542113255); every past-asset
list starts with the `latest_buy` prefix; the prefix and fill effects add up per user; and the package
evaluator scores `predictions.csv` and every arm exactly as computed. The supporting runs are in
`final-project/kosychev/` (four baselines, supplied Encoder, all fill arms on the package) and in the
members' HW3 folders and branches listed in the paper.
