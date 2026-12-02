# Session 3 (HW3) — K. Patrushev: an LLM ranker for the new-asset slots

Team **Name** (A. Kosychev, K. Patrushev, M. Starchenko). This folder continues the team's Session 3 work in the agreed
order (Kosychev → Starchenko → Patrushev): the Latest-buy prefix stays fixed, and a zero-shot Qwen3-1.7B ranker reorders a
20-asset shortlist of never-bought assets into the free slots. The shortlists come from popularity or from Kosychev's
popularity-aware fills (`hw-module-2-2/src/fill.py`, vectors and λ* from `hw-module-2-3`), reused unchanged.
This homework modifies the **ranker**; the encoder is Kosychev's.

- Report: `report/patrushev_konstantin_session3_report.pdf` (all numbers rendered from `evidence/`).
- Protocol fixed before the test run: `evidence/preregistration.md` (commit `4bf8d34`).
- Results are development results on Kosychev's six test cutoffs and the HW2 teaching sample, not benchmark scores.

## Layout

| Path | What |
|---|---|
| `src/common_p.py` | paths, arms, prompt, answer parser (`valid` / `repaired` / `fallback`) |
| `src/build_windows.py` | label-free inputs `outputs/windows_<set>.jsonl` and labels `outputs/labels_<set>.jsonl` on top of Kosychev's code |
| `src/run_llm.py` | MLX generation, resumable; raw answers `outputs/answers_<set>_<arm>.jsonl` (committed) |
| `src/export_prompts.py`, `src/run_llm_prompts.py` | the same prompts and generation code path on another machine (the A100 run) |
| `src/cross_hardware.py` | A100 against M5 on the same prompts → `evidence/cross_hardware.json` |
| `src/evaluate.py` | nDCG@10 of every arm, paired differences with the customer bootstrap, cross-checks against Kosychev → `evidence/eval_<set>.json` |
| `src/diagnose.py` | failure analysis, ablation agreement, example windows, exploratory headroom → `evidence/diagnose_<set>.json` |
| `src/hand_check.py` | facts of the hand-worked window, recomputed from the raw CSV → `evidence/hand_check.json` |
| `tests/test_p.py` | parser, label-free inputs, past-only prompts, truncation (no future rows needed) |
| `report/build_report.py` | HTML → PDF via headless Chrome |

## Reproduce (from this folder)

Environment: Apple Silicon, Python 3.12 venv at the repository root (`uv`), `numpy 2.3.5`, `mlx 0.32.5`, `mlx-lm 0.32.2`,
`transformers 5.25.0`; model `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` in the local
Hugging Face cache. Use `python -E -s`, not `-I`: `-I` drops the script folder from `sys.path` and breaks the sibling imports.

```bash
export HF_HUB_OFFLINE=1
PY="../../.venv/bin/python -E -s"
$PY src/build_windows.py pilot && $PY src/run_llm.py pilot R_llm,R_llm_blind --limit 160   # pilot, tune cutoff 2021-03-01
$PY src/build_windows.py demo && $PY src/build_windows.py test
$PY src/run_llm.py demo R_llm,R_pop,R_llm_blind,R_e5       # ~40 s per arm on an M5
$PY src/run_llm.py test R_llm,R_pop,R_llm_blind,R_e5       # 34-47 min per arm on an M5 MacBook Air (R_e5: see below)
$PY src/evaluate.py demo && $PY src/evaluate.py test
$PY src/diagnose.py demo && $PY src/diagnose.py test && $PY src/hand_check.py
$PY -m unittest discover -s tests -v
$PY report/build_report.py --pdf --commit <sha>
```

With the committed `outputs/answers_*.jsonl`, everything after `run_llm.py` reproduces without generating again
(`build_windows.py` is still needed for the windows and labels).

### R_e5 on an A100 (deviation from the protocol, to save time)

The M5 run was stopped during R_e5 (`outputs/answers_test_R_e5_m5_partial.jsonl` keeps the 544 windows it finished).
R_e5, the hardware check (R_llm again) and the batch check (teaching sample, batch 32 and 8) ran on an NVIDIA A100 with
MLX's CUDA backend, the same versions and the same prompts (sha256 checked against the M5 answers):

```bash
$PY src/export_prompts.py test R_e5,R_llm && $PY src/export_prompts.py demo R_llm      # on the Mac
# on the GPU machine (Linux, Python 3.12): copy outputs/prompts_*.jsonl and src/run_llm_prompts.py, then
python3 -m venv .venv && .venv/bin/pip install "mlx[cuda12]==0.32.5" mlx-lm==0.32.2 transformers==5.25.0 \
    numpy==2.3.5 "nvidia-cuda-runtime-cu12==12.9.*" huggingface_hub
# MLX compiles its kernels against $CUDA_HOME/include, else /usr/local/cuda: an older system CUDA (12.5 here)
# fails with 'incomplete type __nv_fp8_e8m0', so point CUDA_HOME at the pip headers
export CUDA_HOME=$PWD/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime CUDA_VISIBLE_DEVICES=0
.venv/bin/python run_llm_prompts.py <snapshot> prompts_test_R_e5.jsonl answers_test_R_e5.jsonl run_meta_test_a100.json
.venv/bin/python run_llm_prompts.py <snapshot> prompts_test_R_llm.jsonl answers_test_R_llm_a100.jsonl run_meta_test_a100.json
.venv/bin/python run_llm_prompts.py <snapshot> prompts_demo_R_llm.jsonl answers_demo_R_llm_a100.jsonl run_meta_demo_a100.json
.venv/bin/python run_llm_prompts.py <snapshot> prompts_demo_R_llm.jsonl answers_demo_R_llm_a100_b8.jsonl run_meta_demo_a100_b8.json --batch 8
# back on the Mac: answers to outputs/, run_meta_*_a100*.json to evidence/, then evaluate / diagnose and
$PY src/cross_hardware.py
```
