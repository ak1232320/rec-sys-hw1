# Session 3 (Starchenko): does the LLM prefix reranker read the facts or the listing order?

Ranker track, continued from Session 2 (`hw-module-2-2/starchenko`). Every arm keeps the
`latest_buy` structure (own past assets first, then the same popularity fill of never-bought
assets) and changes only the order of the customer's own past assets.

| Arm | Prefix order |
|---|---|
| `recency` (= `latest_buy`) | most recent Buy first |
| `lr` | Session 1 logistic regression on as-of facts (trained on 2019-03 ... 2020-06 windows) |
| `list_<L>` | the order in which prompt variant `L` lists the assets, no model |
| `llm_<L>` | Qwen/Qwen3-1.7B @ 70d244cc, zero-shot, greedy, thinking off, on prompt variant `L` |

Prompt variants `L`: `isin` (the Session 2 prompt, assets listed by ISIN) and the pre-registered
ablation `perm1`, `perm2`, `perm3` (the same assets in seeded random order, ids reassigned).
Instruction text, facts, model, decoding and the strict output policy are identical.

**Development protocol** (fixed in the Session 2 report before any HW3 result): nine quarterly
cutoffs 2020-09-01 ... 2022-09-01, all warm as-of customers of the starter at each cutoff
(`select_users(..., 'warm', 0)`), 30-day window, repeats allowed, nDCG@10 with empty truth = 0.
The HW2 teaching sample (first 100 warm users at 2021-06-01) is scored through the unchanged
starter CLI with the unchanged Session 2 plugin. These are development results, not benchmark
scores.

## Reproduce

```bash
DATA=/path/to/FAR-Trans
cd hw-module-2-3/starchenko/experiments
python build_dev.py $DATA ../../../../outputs/dev               # label-free inputs, 9 cutoffs
python check_against_hw2.py ../../../../outputs/dev <HW2 inputs> <HW2 protocol.json> check.json
# GPU (vLLM 0.19.1, torch 2.10.0+cu128, transformers 5.20.2), A100 MIG 3g.40gb slice:
python ../server/run_dev_llm.py payloads.jsonl.gz out isin,perm1,perm2,perm3
python evaluate_dev.py $DATA ../../../../outputs/dev out ../../../../outputs/dev/dev_metrics.json
python make_demo_plugin_inputs.py ../../../../outputs/dev out ../../../../outputs/demo_inputs
powershell -File run_demo_arms.ps1 $DATA ../../../../outputs/demo_inputs ../../../../outputs/demo
python export_results.py ...                                        # aggregates -> results/
```

The provided LLM comparison (course LLMRank, `course/far-trans-llm/ranker.py`, unchanged) was
re-run with `server/start_course_ranker.sh`. No user-level outputs are committed; `results/`
holds aggregates, run metadata and protocol hashes.
