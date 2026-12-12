"""Recommendation-generation time for the 433 customers, apart from training, with the code of ranker.py unchanged.

  python -B final-project/gsb/src/time_generation.py --package FAR_Trans_GSB_Final_433_v2
Trains as `ranker.py predict` does, then times data loading, features and scoring. The lists must equal predictions.csv.
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsb_data as g  # noqa: E402
import ranker  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--package", type=Path, required=True)
users = (ap.parse_args().package / "users.txt").read_text(encoding="utf-8").split()
clock, seconds = time.perf_counter, {}
assert json.loads((ranker.OUT / "selection.json").read_text())["chosen"] == "binary"

t = clock()
windows = ranker.build(g.Store(), ranker.MONTHS(ranker.TRAIN_FROM, "2021-07-01"), cards=False)
train = ranker.closed(windows, g.WALL)
j = ranker.columns_for(train[0]["names"], "base")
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
total = np.zeros(w["cand"].shape)
for m in models:
    s = np.full(w["cand"].shape, np.nan)
    s[w["cand"]] = m.predict(w["X"][:, j], raw_score=True)
    total += (s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True) / len(models)
lists = [[w["items"][i] for i in row] for row in g.top10(np.where(w["cand"], total, -np.inf))]
seconds["score_and_rank"] = clock() - t
seconds["recommendation_generation"] = seconds["load_data"] + seconds["features"] + seconds["score_and_rank"]

with (ranker.OUT / "predictions.csv").open(encoding="utf-8", newline="") as f:
    written = [r["ISIN"] for r in csv.DictReader(f)]
assert written == [i for row in lists for i in row], "lists differ from predictions.csv"
out = {"seconds": {k: round(v, 2) for k, v in seconds.items()}, "customers": len(users), "machine": platform.processor(),
       "note": "CPU only; cached mE5 vectors (736 texts, computed once on a Kaggle T4 in HW2) are read from disk"}
(ranker.OUT / "timing.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
