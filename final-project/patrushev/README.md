# Final project — Patrushev's part (Hybrid role): an LLM ranker of the fill shortlist on the official package

Team: name (A. Kosychev, K. Patrushev, M. Starchenko). This folder runs my HW3 arms
(`hw-module-2-3/patrushev`, protocol fixed in commit `4bf8d34` before the HW3 test run) on an official
evaluation package with its frozen protocol, and checks every score with the package evaluator.

Packages (not committed): the official GSB package `FAR_Trans_GSB_Final_433_v2` (repository root;
outputs in `outputs/FAR_Trans_GSB_Final_433_v2`, 126 of 433 customers have a free slot) and the FKN example
`FAR_Trans_FKN_Final/FAR_Trans_FKN_Final` (outputs in `outputs/FAR_Trans_FKN_Final`). The commands below take either
folder; `evaluate` reads the package's `reference_metrics` in both layouts. On GSB there is no committed list of
Kosychev's controls, so that one check is skipped (`controls_equal_kosychev_committed_lists: null`).

## Arms

Every arm keeps the `latest_buy` prefix; only the F = 10 − |prefix| free slots differ. The shortlist is the
first 20 never-bought eligible assets of a source order; Qwen/Qwen3-1.7B picks and orders F of them.

| Arm | Shortlist (initial order) | Ranker | Control (same shortlist, initial order) |
|---|---|---|---|
| `R_pop` | popularity | Qwen3-1.7B | `latest_buy` |
| `R_llm` (main) | Kosychev's `llm_blend` (Qwen3-Embedding + prior, λ 0.75) | Qwen3-1.7B | `llm_blend` |
| `R_e5` | Kosychev's `e5_blend` (mE5 + prior, λ 0.03) | Qwen3-1.7B | `e5_blend` |
| `R_llm_blind` (ablation) | `llm_blend` | Qwen3-1.7B, no customer history in the prompt | `llm_blend` |

`*_strict` variants treat repaired answers as fallbacks (sensitivity). The supplied LLM Ranker (course
LLMRank on 50 CBF candidates) is compared through the package's `reference_metrics/ranker.json`; the package
gives no per-user values, so there is no paired interval against it.

**Settings (unchanged from HW3):** `Qwen/Qwen3-1.7B` @ `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, bfloat16,
mlx 0.32.5 / mlx-lm 0.32.2 `batch_generate`, greedy, thinking off, at most 96 new tokens, batches of 32
prompts sorted by length. The prompt is `common_p.prompt_text`; its only package-specific value is the window
length, taken from `protocol.json` (60 days here; 30 in HW3). λ and the shortlist length were fixed in HW3 on
development data; nothing is tuned on the package.

**Fallback policy:** *valid* = a JSON array of F distinct known ids; *repaired* = ids read from objects such
as `[{"C1": 1}]`, unknown or duplicate ids dropped, missing slots completed from the initial order;
*fallback* = no usable id, the initial order. Every case stays in the scores; counts are in
`official_metrics.json` (`answer_status`, `answer_problems`).

## Reproduce

Python 3.12, numpy 2.3; the FAR-Trans CSVs in `hw-module-2-1/data_raw/FAR-Trans/` (checksums verified
against the package). From the repository root:

```bash
python final-project/patrushev/src/official_hybrid.py prepare --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
O=final-project/patrushev/outputs/FAR_Trans_FKN_Final
for arm in R_llm R_e5 R_pop R_llm_blind; do        # Apple silicon (Metal) or Linux + mlx[cuda12], see hw-module-2-3/patrushev/README.md
  python hw-module-2-3/patrushev/src/run_llm_prompts.py <Qwen3-1.7B snapshot dir> \
      $O/prompts_$arm.jsonl $O/answers_$arm.jsonl $O/run_meta.json
done
python final-project/patrushev/src/official_hybrid.py evaluate --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
```

`prepare` (seconds) writes the label-free inputs and prompts (not committed; rebuilt by the command).
`evaluate` writes `predictions_all_methods.csv` (controls, arms and strict variants) and `official_metrics.json`
(scores, paired user-bootstrap intervals, answer status, fallbacks, diagnostics, timings, checks).

It stops unless: dataset and user-list checksums match `protocol.json`; the `latest_buy` control equals the
starter's list for every user and `reference_metrics`; Kosychev's `blend_fill` equals the head of each
shortlist; the controls equal Kosychev's committed `llm_blend` / `e5_blend` lists for the same package; every
answer was generated from the prompt with the recorded SHA-256; and, for every method, `fkn_final_evaluate.py`
gives the same score as the script.
