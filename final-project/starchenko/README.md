# Final project — Starchenko's part: where an LLM can enter the method

The final method `lr_prefix_e5_fill` uses an LLM only through frozen mE5 vectors in the fill. This folder
tries larger LLMs (on the A100 MIG 3g.40gb slice) in every place of the list where one can work, each time
against a classical twin that sees the same windows and facts:

* **fill** (free slots after the past assets): LLM embeddings, LLM-written asset descriptions, LLM issuer
  groups, a recommendation-specific encoder (BLaIR) frozen and fine-tuned on FAR-Trans co-purchases;
* **prefix** (order of the customer's own past assets, today Starchenko's Session 1 logistic regression):
  a zero-shot 32B reranker and a fine-tuned 4B ranker, alone, blended with the LR, and as features
  inside the LR.

**Outcome.** Two LLM components help, each against its classical twin: the fine-tuned 4B ranker's
P("Yes") as LR features in the prefix, and BLaIR-large fine-tuned on our co-purchases in the fill.
Together: 0.05542 against the team method's 0.05501, +0.0046 [+0.0026, +0.0066] on the labelled test
windows (section "Full lists"). Everything else (frozen LLM encoders, LLM descriptions, issuer groups,
zero-shot reranking, the LLM ranker on its own) does not beat the classical parts.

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
| **`blftL_blend`** | **BLaIR-roberta-large fine-tuned on FAR-Trans co-purchases** | **0.05447** | **+1.53 %** | **+0.0018 [+0.0005, +0.0030]** |
| `blftB_blend` | BLaIR-roberta-base, same fine-tune | 0.05432 | +1.25 % | +0.0003 [−0.0010, +0.0015] |
| `cooc_blend` | classical twin: PPMI co-purchase vectors of the same pairs, no text | 0.05434 | +1.29 % | +0.0006 [−0.0007, +0.0018] |
| issuer bonus | Qwen3-32B issuer groups | γ* = 0 on tune | — | identical to `e5_blend` |
| ensemble | mE5 + μ · (0.6B / 8B / 8B-enriched) | μ* = 0 on tune | — | identical to `e5_blend` |

The descriptions add nothing beyond a shuffled-description control (`e5x` − `e5s` = −0.0003
[−0.0008, +0.0003]). BLaIR (Hou et al. 2024, arXiv:2403.03952; CLS pooling as in its model card,
`server/embed_blair.py`) is the best of the frozen LLM / recommendation encoders but stays below mE5; it
is English-only and was trained on product reviews.

**Fine-tuning BLaIR on our domain** (`build_blair_pairs.py`, `server/train_blair.py`) turns it from the
weakest into the strongest fill: `blftL` − `bll` = +0.0061 [+0.0048, +0.0075], `blftB` − `blb` = +0.0047
[+0.0033, +0.0061]. Pairs: when a customer buys an asset for the first time, it becomes the target for
each of their up to three most recently bought earlier assets (at most 5 copies of a pair); buys
before 2020-07-01 only (15,492 pairs; no tune or test data). The classical twin uses the
same pairs without text or model. On test the large model is ahead of the twin, `blftL` − `cooc` =
+0.0013 [+0.0002, +0.0023], but on the tune cutoffs the twin was ahead (0.11264 against 0.11248, `blftB`
0.11251). A strict choice of the fill on tune would therefore pick `cooc`; `blftL` is the choice of the
LLM component, and its edge over the twin should be read as a test-only result.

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

A second LoRA (`TAG=ctx`, same recipe, max length 640) also sees the customer's five other most recent
buys in the text. It is not better: `ft_llm` 0.05417, `blend` 0.05422, `ft_llm` − `lr` = −0.0017
[−0.0041, +0.0007] (`outputs/ctx/ctx_prefix_metrics.json`).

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

With the context LoRA's P("Yes") instead (`python train_gbm.py ctx`, `outputs/gbm/gbm_prefix_metrics_ctx.json`)
the gain is smaller: `lr_tune_llm` 0.05454, − `lr_tune` = +0.0010 [−0.0005, +0.0025]; tune CV 0.59321.
The final method keeps the first LoRA.

## Full lists: LLM in the prefix and in the fill

`combine_final.py`. The prefix fills the first len(P) slots and the fill the rest, so nDCG@10 of a window
splits exactly into a prefix part and a fill part (the team3 additivity, applied per window). The script
first reproduces every prefix arm of `train_gbm.py` and checks latest_buy + popularity fill window by
window against the fill script, then pairs whole lists with the customer bootstrap
(`outputs/final_combined_metrics.json`).

| Method | Prefix | Fill | macro nDCG@10 | vs latest_buy |
|---|---|---|---|---|
| team | `lr` | mE5 | 0.05501 | +2.53 % |
| classical twin | `lr_tune` (no LLM) | co-purchase PPMI | 0.05513 | +2.76 % |
| LLM in the prefix | `lr_tune_llm` | mE5 | 0.05525 | +2.98 % |
| LLM in the fill | `lr` | fine-tuned BLaIR-large | 0.05518 | +2.86 % |
| **LLM in both** | **`lr_tune_llm`** | **fine-tuned BLaIR-large** | **0.05542** | **+3.31 %** |
| tune-strict choice | `lr_tune_llm` | co-purchase PPMI | 0.05530 | +3.07 % |

Paired on the 7,700 labelled test windows:

* LLM in both − team = +0.0046 [+0.0026, +0.0066] (1,308 windows better, 995 worse);
* LLM in both − classical twin = +0.0032 [+0.0014, +0.0050];
* the prefix part alone: LLM features − same LR without them = +0.0020 [+0.0006, +0.0034], with any fill;
* the fill part alone: fine-tuned BLaIR − mE5 = +0.0018 [+0.0006, +0.0030];
* classical twin − team = +0.0014 [−0.0001, +0.0030]: fresher LR windows plus co-purchases do not
  explain the gain.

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

## Fine-tuned BLaIR (`server/train_blair.py`)

hyp1231/blair-roberta-large and -base, InfoNCE with in-batch negatives (duplicate items masked),
temperature 0.05, batch 64, AdamW 2e-5, 10 % warm-up, max length 64, bfloat16 autocast, seed 0. The
number of epochs (0–3) is chosen on a time split inside the training pairs (train before 2020-05-01,
validation May–June 2020, Recall@10 over all asset texts): large 0.089 frozen → 0.099 after 2 epochs,
base 0.072 → 0.102 after 1 epoch. Then the model is retrained on all pairs with that number of epochs
and embeds the same asset texts as the other fills (CLS, L2). About 6 min (large) and 2 min (base) on
the 3g.40gb slice.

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
python train_gbm.py ctx        # same with the context LoRA's table (gbm_table_ctx*)
# context LoRA: build_ft_data.py <FAR-Trans dir> <work>/ft --context train testl tune, then on the server
python train_ft.py ctx testl
python score_ft.py in/ctx_tune.jsonl.gz out/ctx/scores_tune.jsonl ctx
# BLaIR vectors, frozen and fine-tuned (server), co-purchase pairs and twin (local)
python final-project/starchenko/build_blair_pairs.py <FAR-Trans dir> <work>/blair_ft
python embed_blair.py
python train_blair.py models/blair-roberta-large blftL
python train_blair.py models/blair-roberta-base blftB
# fill evaluation (local; embeddings/*.npy from the server, cooc_orig.npy from build_blair_pairs.py)
python final-project/starchenko/eval_llm_fill.py <work>/fill_rows_test.jsonl.gz
# full lists
python final-project/starchenko/combine_final.py <work>/gbm/gbm_table.jsonl.gz final-project/starchenko/outputs/gbm/gbm_prefix_metrics.json <work>/fill_rows_test.jsonl.gz final-project/starchenko/outputs/final_combined_metrics.json
```

The HW3 dev dir holds `windows.jsonl.gz` from `hw-module-2-3/starchenko/experiments/build_dev.py`.
The fill arms: `eval_llm_fill.py`, `eval_issuer_fill.py`, `eval_ensemble_fill.py` (vectors from
`server/embed.py`, descriptions from `server/enrich.py`, issuer groups from `server/issuer.py`).
