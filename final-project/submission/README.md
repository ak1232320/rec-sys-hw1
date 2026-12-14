# GSB final project — Team 4 (“name”)

Members: A. Kosychev, K. Patrushev and M. Starchenko. Official package: `FAR_Trans_GSB_Final_433_v2` (433 customers,
cutoff 2021-09-01, 60 days).

| Deliverable | File |
|---|---|
| Short paper | [team_paper.pdf](paper/team_paper.pdf) · [source](paper/paper.md) |
| **Benchmark file** (upload as `predictions.csv`) | [predictions_llm.csv](../gsb/outputs/predictions_llm.csv): one method, `team4_ranker_qwen`, 433 × 10 rows |
| Evaluator output for this CSV | [llm_evaluator_output.json](../gsb/outputs/llm_evaluator_output.json) |
| Non-LLM baseline, same conditions | [predictions.csv](../gsb/outputs/predictions.csv) (`team4_ranker`) · [official.json](../gsb/outputs/official.json) · comparison in [llm_official.json](../gsb/outputs/llm_official.json) |
| Code and protocol of the official runs | [final-project/gsb](../gsb): [protocol.md](../gsb/protocol.md), `src/`, `tests/`, `outputs/` |
| Evidence on twelve other dates | [final-project/llm-fill-study](../llm-fill-study/README.md) |

## What is compared (C1)

Question: does adding a Qwen3-1.7B paraphrase to an asset card improve a fixed TF-IDF recommender? The two rows of each
pair use the same customers, catalogue, profile and ranking. Only the second text view of the card changes.

| Pair | Control | Treatment |
|---|---|---|
| A, course text | `original_text_cbf` (package reference) | `llmrec_encoder` (package reference) |
| B, our text | `card_original` | `card_qwen` |

Extra controls for B: a literal template on exactly the cards Qwen changed, paraphrases shuffled within a category, and a
view that holds only the asset's ISIN. Scores, intervals and the repeat/new split are in
[card_pair.json](../gsb/outputs/card_pair.json). The exact lists are in
[predictions_card_arms.csv](../gsb/outputs/predictions_card_arms.csv). Pair B is one of eight generation runs. All eight,
with the rule fixed before they were made ([generation_protocol.md](../gsb/generation_protocol.md)), are in
[generation_runs.json](../gsb/outputs/generation_runs.json): the gain ranges from −0.0005 to +0.0118, median +0.0043.

## The submitted method

The course treats the use of an LLM as a design constraint: the benchmark file is the LLM-based variant that did best on
the development months, and the strongest non-LLM method is its baseline under the same conditions
([llm_protocol.md](../gsb/llm_protocol.md), committed before the LLM-based runs).

**Benchmark file: `team4_ranker_qwen`.** The baseline ranker below plus the TF-IDF similarity of each asset card to the
customer's purchases for the original card and for the cached Qwen3-1.7B paraphrase (homework 3, revision `70d244cc`).
The paraphrase is computed once per card; no language model runs when the lists are made. Chosen among three losses on
the seven validation months ([llm_selection.json](../gsb/outputs/llm_selection.json)); matched control: the same ranker
with the original-card similarity only ([predictions_llm_control.csv](../gsb/outputs/predictions_llm_control.csv)).
Official score 0.545843 against 0.549321 for the non-LLM baseline (difference −0.0035, 95% interval includes zero).
Fallback: a card without a cached paraphrase keeps its original text (0 such cards on the official list).

**Models** (all under 8 billion parameters, counted from the released weights): `Qwen/Qwen3-1.7B` revision `70d244cc`,
2,031,739,904; `Qwen/Qwen3-Embedding-0.6B`, 595,776,512; `intfloat/multilingual-e5-base`, 278,044,162; `Qwen/Qwen3-4B` + LoRA
revision `1cfa9a72`, 4,022,468,096 (Starchenko's score, cited in the paper). Runs with larger models in `final-project/starchenko`
(Qwen3-8B, Qwen3-Embedding-8B, Qwen3-32B-AWQ, Qwen3-30B-A3B) are not part of the report.

**Non-LLM baseline: `team4_ranker`.** LightGBM ranks the assets a customer bought before together with the assets popular at the cutoff. Features: the customer's
own trades in the asset, recent purchases by other customers, co-purchases, prices before the cutoff, frozen mE5 card
similarity, customer profile. No generated text is used. It was trained and selected on earlier monthly cohorts that follow
the package's own customer rule; all their labels end on 2021-08-29. The candidates and the decision rule were fixed in
[protocol.md](../gsb/protocol.md) before the official run.

**Fallback policy.** Every customer gets at least 50 popular candidates, so ten assets are always available. The counts of
customers without past purchases and of candidates are in [run.json](../gsb/outputs/run.json).

## Reproduce

Python 3.12; numpy 2.3, pandas 2.3, scikit-learn 1.8, LightGBM 4.6 (CPU). FAR-Trans CSVs in `hw-module-2-1/data_raw/FAR-Trans/`,
the package in `FAR_Trans_GSB_Final_433_v2/`. From the repository root:

```bash
PKG=FAR_Trans_GSB_Final_433_v2
python -B final-project/gsb/src/gsb_data.py $PKG                  # the cohort rule returns the 433 official IDs
python -B final-project/gsb/src/card_pair.py --package $PKG       # section 2 of the paper
python -B final-project/gsb/src/generation_runs.py --package $PKG # section 3, eight generation runs
python -B final-project/gsb/src/ranker.py select                  # validation on past months, about 40 min
python -B final-project/gsb/src/ranker.py predict --package $PKG  # writes predictions.csv
python -B final-project/gsb/src/evaluate.py --package $PKG        # package evaluator and paired comparisons
python -B final-project/gsb/src/llm_select.py select               # LLM-based variants on the same months, about 10 min
python -B final-project/gsb/src/llm_select.py predict --package $PKG   # writes predictions_llm.csv (benchmark file)
python -B final-project/gsb/src/llm_select.py evaluate --package $PKG  # evaluator and comparison with team4_ranker
python -B final-project/gsb/src/llm_timing.py --package $PKG    # training and recommendation time of the benchmark file
python -B final-project/gsb/tests/test_gsb.py
python -B final-project/submission/paper/build_paper.py           # the PDF (markdown, playwright, Chrome)
```

Check the file independently, from the package folder:

```bash
python fkn_final_evaluate.py --data-dir /path/to/FAR-Trans --predictions /path/to/predictions.csv
```

Language models ran once, before these commands: Qwen3-1.7B paraphrases (`hw-module-2-3/kaggle/`) and mE5 vectors
(`hw-module-2-2/kaggle/`), both on Kaggle. Their outputs are cached in the repository.

## Earlier version

`src/team_pipeline.py` and `outputs/FAR_Trans_FKN_Final/` hold the method of 9 December (`lr_prefix_e5_fill`: Starchenko's
repeat-purchase regression with Kosychev's mE5 fill) and its run on the FKN example package. It is the baseline the
submitted ranker had to beat.
