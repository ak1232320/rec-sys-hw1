# Final project — Starchenko's part: where an LLM can enter the method

The final method `lr_prefix_e5_fill` uses an LLM only through frozen mE5 vectors in the fill. This folder
tries larger LLMs (on the A100 MIG 3g.40gb slice) in every place of the list where one can work, each time
against a classical twin that sees the same windows and facts:

* **fill** (free slots after the past assets): LLM embeddings, LLM-written asset descriptions, LLM issuer
  groups;
* **prefix** (order of the customer's own past assets, today Starchenko's Session 1 logistic regression):
  a zero-shot 32B reranker and a fine-tuned 4B ranker, alone and blended with the LR.

Protocol: the HW3 development protocol (Kosychev's `hw-module-2-3/src/run_main.py`, imported unchanged).
Weights are chosen on the three tune cutoffs (2020-09-01 … 2021-03-01) and fixed before the six test cutoffs
(2021-06-01 … 2022-09-01; 79,113 warm customer windows, 7,700 with a purchase in the next 30 days).
Metric: starter nDCG@10, empty truth = 0, macro over cutoffs. Paired differences are on the labelled windows
with a customer-clustered bootstrap (2,000 draws).

## Results on the six test cutoffs

`latest_buy` = 0.05365. The team method (LR prefix + mE5 fill) = 0.05501 (+2.53 %).

**Fill** (prefix = `latest_buy`; λ / γ / μ chosen on tune):

| Arm | LLM | macro nDCG@10 | vs latest_buy | paired vs mE5 fill |
|---|---|---|---|---|
| `e5_blend` (team) | multilingual-e5-base | 0.05430 | +1.21 % | — |
| `llm_blend` | Qwen3-Embedding-0.6B | 0.05380 | +0.28 % | −0.0048 [−0.0061, −0.0036] |
| `q8_blend` | Qwen3-Embedding-8B | 0.05378 | +0.25 % | −0.0050 [−0.0063, −0.0037] |
| `e5x_blend` | mE5 on Qwen3-32B-AWQ descriptions | 0.05371 | +0.11 % | −0.0057 [−0.0070, −0.0045] |
| `q8x_blend` | Qwen3-Embedding-8B on the descriptions | 0.05377 | +0.22 % | −0.0051 [−0.0065, −0.0039] |
| `blb_blend` | BLaIR-roberta-base (recommendation-specific, Amazon Reviews 2023) | 0.05384 | +0.36 % | −0.0045 [−0.0058, −0.0034] |
| `bll_blend` | BLaIR-roberta-large | 0.05385 | +0.38 % | −0.0043 [−0.0057, −0.0030] |
| `bllx_blend` | BLaIR-roberta-large on the descriptions | 0.05376 | +0.21 % | −0.0052 [−0.0065, −0.0040] |
| issuer bonus | Qwen3-32B issuer groups | γ* = 0 on tune | — | identical to `e5_blend` |
| ensemble | mE5 + μ · (0.6B / 8B / 8B-enriched) | μ* = 0 on tune | — | identical to `e5_blend` |

The descriptions add nothing beyond a shuffled-description control (`e5x` − `e5s` = −0.0003
[−0.0008, +0.0003]). BLaIR (Hou et al. 2024, arXiv:2403.03952; CLS pooling as in its model card,
`server/embed_blair.py`) is the best of the LLM / recommendation encoders but stays below mE5; it is
English-only and was trained on product reviews.

**Prefix** (fill = popularity, as in the LR's own evaluation):

| Arm | Model | macro nDCG@10 | vs latest_buy | paired vs LR | paired vs latest_buy |
|---|---|---|---|---|---|
| `lr` (team) | logistic regression, 13 features | 0.05436 | +1.33 % | — | +0.0078 [+0.0045, +0.0110] |
| `llm_lr` (pilot) | Qwen3-32B-AWQ, zero-shot reorder of the LR list | 2,000 windows of 2021-06-01 | — | −0.0046 [−0.018, +0.009] | — |
| `ft_llm` | Qwen3-4B + LoRA, P("Yes") per past asset | 0.05391 | +0.49 % | −0.0041 [−0.0067, −0.0014] | +0.0037 [+0.0002, +0.0074] |
| `blend` | LR rank + 1.5 · LLM rank (1.5 from tune) | 0.05424 | +1.11 % | −0.0009 [−0.0032, +0.0012] | +0.0069 [+0.0036, +0.0103] |

With the mE5 fill (team3 additivity): `ft_llm` 0.05456, `blend` 0.05489, team method 0.05501.

On the tune cutoffs the fine-tuned model was ahead of the LR (0.11288 against 0.11253), on test it is
behind. The LoRA model learns the repeat-purchase signal (it beats recency with an interval above zero),
but it does not add to what the 13 LR features already hold.

## The LLM as a feature of the LR prefix ranker (the positive result)

`build_gbm_table.py` + `server/train_gbm.py`. The LoRA model's P("Yes") enters a learned ranker as two
features (its logit and the asset's rank by it inside the prefix), next to the 13 LR features.
Learners are trained on the three tune cutoffs, where the LoRA scores are out of sample (the LoRA was
trained on 2019-03 … 2020-06); hyper-parameters by leave-one-tune-cutoff-out; test untouched. Two
controls separate the LLM from the rest: the same learner on the same windows without the LLM
features (fresher data, learner), and the team's Session 1 LR.

| Arm | Features | Learner | macro nDCG@10 | with mE5 fill |
|---|---|---|---|---|
| `lr` (team) | 13 LR | LR, 2019-03 … 2020-06 | 0.05436 | 0.05501 |
| `lr_tune` | 13 LR | LR, tune windows, C = 0.01 | 0.05444 | 0.05509 |
| **`lr_tune_llm`** | 13 LR + 2 LLM | LR, tune windows, C = 0.01 | **0.05460** | **0.05525** (+2.98 %) |
| `gbm` | 13 LR | LightGBM LambdaRank | 0.05394 | 0.05459 |
| `gbm_llm` | 13 LR + 2 LLM | LightGBM LambdaRank | 0.05434 | 0.05499 |
| `gbm_emb` | 13 LR + mE5 similarity to the rest of the portfolio | LightGBM | 0.05382 | 0.05447 |
| `gbm_llm_emb` | all | LightGBM | 0.05426 | 0.05491 |

Paired on the 7,700 labelled test windows (customer bootstrap):

* `lr_tune_llm` − `lr_tune` = +0.0020 [+0.0006, +0.0034] — the LLM features add to the same learner
  on the same windows;
* `lr_tune_llm` − `lr` = +0.0028 [+0.0013, +0.0044] — against the team's prefix;
* `lr_tune` − `lr` = +0.0008 [−0.0001, +0.0018] — fresher windows alone do not explain it;
* `gbm_llm` − `gbm` = +0.0045 [+0.0022, +0.0066], but `gbm` − `lr_tune` = −0.0056 [−0.0081, −0.0030]:
  boosting is the weaker learner here (the chosen setting is the smallest one, 7 leaves and 100 trees).

`lr_tune_llm` was also the best arm in the tune cross-validation (0.59357 labelled nDCG@10), so the
choice does not use the test cutoffs.

**FKN example package** (cutoff 2021-09-01, 60-day window, 500 users, 71 with a purchase;
`eval_fkn_example.py` first reproduces the team's 0.06422 / 0.06782): `lr_prefix_e5_fill` 0.06782,
`lr_tune_llm_prefix_e5_fill` 0.06799 (+0.0002 [−0.0020, +0.0028], 7 users better, 9 worse),
`lr_tune_prefix_e5_fill` 0.06784, `blend_prefix_e5_fill` 0.0663, `ft_prefix_e5_fill` 0.0641.
With 71 buyers the package cannot separate differences of this size.

## Fine-tuned ranker (`server/train_ft.py`)

Qwen/Qwen3-4B (revision in `outputs/ft/train_log.json`), LoRA r 16 / α 32 / dropout 0.05 on all attention
and MLP projections, bfloat16, AdamW 1e-4 with 50 warm-up steps and linear decay, one epoch, batch 16,
seed 0. One text per (customer, past asset) with the LR's facts in words (dates, buy count, mean gap, sale
after the last buy, recency rank, number of assets, popularity, category) and the question "Will the
customer buy this asset again within 30 days after the cutoff? Answer Yes or No." Score = softmax over the
logits of "Yes" and "No" at the answer position. Training data = the LR's six windows (cutoffs 2019-03-01 …
2020-06-01, labels end by 2020-07-01): 22,199 pairs, 26.6 % positive. Training 55 min; scoring 267,652
test pairs 3 h 9 min.

## Reproduce

```bash
# local (Python 3.12, numpy): text pairs, then evaluation
python final-project/starchenko/build_ft_data.py <FAR-Trans dir> <work>/ft train test tune
python final-project/starchenko/eval_ft_prefix.py <FAR-Trans dir> <HW3 dev dir> <work>/ft/scores_test.jsonl <work>/ft/scores_tune.jsonl final-project/starchenko/outputs/ft/ft_prefix_metrics.json
python final-project/starchenko/eval_fkn_example.py <FAR-Trans dir> <HW3 dev dir> <work>/ft/scores_test.jsonl final-project/starchenko/outputs/ft/fkn_example_metrics.json
# server (venv with torch 2.10, transformers 5.20, peft): copy the pairs to in/, then
python train_ft.py ft test
python score_ft.py in/ft_tune.jsonl.gz out/ft/scores_tune.jsonl ft
# LLM features in the LR / boosting (table local, training on the server CPU, LightGBM 4.7, scikit-learn)
python final-project/starchenko/build_gbm_table.py <FAR-Trans dir> <HW3 dev dir> <work>/ft/scores_tune.jsonl <work>/ft/scores_test.jsonl <work>/gbm/gbm_table.jsonl.gz
python train_gbm.py            # server: in/gbm_table*.{jsonl.gz,json} -> out/gbm/gbm_prefix_metrics.json
# BLaIR vectors (server) and the fill evaluation (local)
python embed_blair.py
python final-project/starchenko/eval_llm_fill.py
```

The HW3 dev dir holds `windows.jsonl.gz` from `hw-module-2-3/starchenko/experiments/build_dev.py`.
The fill arms: `eval_llm_fill.py`, `eval_issuer_fill.py`, `eval_ensemble_fill.py` (vectors from
`server/embed.py`, descriptions from `server/enrich.py`, issuer groups from `server/issuer.py`).
