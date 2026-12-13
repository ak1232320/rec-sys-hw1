"""Recommendation-generation time of the submitted LLM-based file, apart from training (as time_generation.py does
for team4_ranker). The functions of ranker.py and llm_select.py are unchanged.

  python -B final-project/gsb/src/llm_timing.py --package FAR_Trans_GSB_Final_433_v2
Trains the chosen candidate once, then times data loading, features, card similarities from the cached Qwen paraphrases
and scoring for the 433 customers. The lists must equal outputs/predictions_llm.csv. Writes outputs/llm_timing.json.
"""
import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsb_data as g  # noqa: E402
import llm_select as ls  # noqa: E402
import ranker  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--package", type=Path, required=True)
users = (ap.parse_args().package / "users.txt").read_text(encoding="utf-8").split()
clock, seconds = time.perf_counter, {}
chosen = json.loads((ranker.OUT / "llm_selection.json").read_text())["chosen"]
assert chosen == "binary_qwen", chosen

t = clock()
windows = ranker.build(g.Store(), ranker.MONTHS(ranker.TRAIN_FROM, "2021-07-01"), cards=True)
train = ranker.closed(windows, g.WALL)
j = ranker.columns_for(train[0]["names"], ls.QWEN)
X, y = np.concatenate([w["X"][:, j] for w in train]), np.concatenate([w["Y"][w["cand"]] for w in train])
models = []
for seed in ranker.SEEDS:
    params = dict(ranker.PARAMS, objective="binary", seed=seed)
    params.pop("lambdarank_truncation_level")
    models.append(lgb.train(params, lgb.Dataset(X, y), ranker.ROUNDS))
seconds["training_once"] = clock() - t

t = clock()
st = g.Store()
seconds["load_data"] = clock() - t
t = clock()
w = g.window(st, str(g.WALL.date()), users)
seconds["features"] = clock() - t
t = clock()
ranker.card_features(w, (ranker.hw3().load_starter(), ranker.hw3().load_course_encoder(), ranker.hw3().load_generations()))
seconds["card_similarities_from_cached_paraphrases"] = clock() - t
t = clock()
total = np.zeros(w["cand"].shape)
for m in models:
    s = np.full(w["cand"].shape, np.nan)
    s[w["cand"]] = m.predict(w["X"][:, j], raw_score=True)
    total += (s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True) / len(models)
lists = [[w["items"][i] for i in row] for row in g.top10(np.where(w["cand"], total, -np.inf))]
seconds["score_and_rank"] = clock() - t
seconds["recommendation_generation"] = (seconds["load_data"] + seconds["features"]
                                        + seconds["card_similarities_from_cached_paraphrases"] + seconds["score_and_rank"])

with (ranker.OUT / "predictions_llm.csv").open(encoding="utf-8", newline="") as f:
    written = [r["ISIN"] for r in csv.DictReader(f)]
assert written == [i for row in lists for i in row], "lists differ from predictions_llm.csv"
out = {"method": ls.METHOD, "seconds": {k: round(v, 2) for k, v in seconds.items()}, "customers": len(users),
       "machine": (subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
                   if platform.system() == "Darwin" else platform.processor()) or platform.machine(),
       "note": "CPU only; Qwen3-1.7B paraphrases (736 cards, Kaggle, homework 3) and mE5 vectors are cached in the "
               "repository and read from disk; no language model runs at prediction time"}
(ranker.OUT / "llm_timing.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
