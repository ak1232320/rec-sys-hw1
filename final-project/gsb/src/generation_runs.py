"""Eight sets of Qwen3-1.7B paraphrases in the paper's pair (generation_protocol.md).

  python -B final-project/gsb/src/generation_runs.py --package FAR_Trans_GSB_Final_433_v2
Reads kaggle/output/generations_*.jsonl and the HW3 bfloat16 run; writes outputs/generation_runs.json.
The official lists are scored with the starter's nDCG, which card_pair.py checks against the package evaluator.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsb_data as g  # noqa: E402
import ranker  # noqa: E402
from card_pair import paired, sha  # noqa: E402

KAGGLE = g.REPO / "final-project/gsb/kaggle/output"
NAMES = ["greedy_float32", "greedy_float16", *(f"sample{s}_float32" for s in range(1, 6))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, required=True)
    pkg = ap.parse_args().package.resolve()
    from card_controls import asof_views
    hw3 = ranker.hw3()
    starter, encoder = hw3.load_starter(), hw3.load_course_encoder()
    runs = {"greedy_bfloat16": hw3.load_generations()}
    for name in NAMES:
        rows = [json.loads(x) for x in (KAGGLE / f"generations_{name}.jsonl").open(encoding="utf-8")]
        runs[name] = {r["sha256"]: r["text"] for r in rows}
        assert set(runs[name]) == set(runs["greedy_bfloat16"])
    st = g.Store()
    sets = {"official": (str(g.WALL.date()), (pkg / "users.txt").read_text(encoding="utf-8").split())}
    sets |= {v: (v, st.cohort(v)) for v in ranker.VALID}
    reference = defaultdict(dict)
    with (pkg / "reference_metrics/predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == "llmrec_encoder":
                reference[r["user_id"]][int(r["rank"])] = r["ISIN"]
    scores, info, control, users_of = defaultdict(dict), defaultdict(dict), {}, {}
    for key, (cutoff, users) in sets.items():
        assets, _, history, truth, _, _ = starter.load_data(g.DATA, cutoff, g.HORIZON)
        ids = sorted(assets)
        at = {i: n for n, i in enumerate(ids)}
        counts = np.zeros((len(users), len(ids)))
        for r, u in enumerate(users):
            for i, n in history[u].items():
                counts[r, at[i]] = n

        def lists(G):
            dots = counts @ G
            norm = np.sqrt(np.maximum((counts * dots).sum(1, keepdims=True), 0))
            sims = np.divide(dots, norm, out=np.zeros_like(dots), where=norm > 0)
            return [[ids[i] for i in row] for row in np.argsort(-np.round(sims, 12), axis=1, kind="stable")[:, :10]]

        score = lambda x: np.array([starter.ndcg10(row, truth[u]) for u, row in zip(users, x)])
        users_of[key] = users
        for name, responses in runs.items():
            views, changed = asof_views(assets, ids, encoder, responses)
            if key not in control:
                control[key] = score(lists(views["raw"]))
            ranked = lists(views["qwen"])
            scores[name][key] = score(ranked)
            if key == "official":
                same = sum(row == [reference[u][k] for k in range(1, 11)] for u, row in zip(users, ranked))
                info[name] = {"cards_changed": sum(changed.values()), "lists_equal_to_package_encoder": same}
        print(key, len(users), flush=True)
    scores["original"] = control
    months = {v: users_of[v] for v in ranker.VALID}
    result = {"control_official": float(control["official"].mean()),
              "control_validation": float(np.mean([control[v].mean() for v in months])),
              "runs": {n: {**info[n], "official": {"ndcg_at_10": float(scores[n]["official"].mean()),
                                                   **paired(scores[n]["official"], control["official"])},
                           "validation": {"ndcg_at_10": float(np.mean([scores[n][v].mean() for v in months])),
                                          **ranker.paired(scores, months, n, "original")}} for n in runs},
              "manifest": json.loads((KAGGLE / "manifest.json").read_text()), "code_sha256": sha(__file__)}
    gains = {s: [x[s]["mean_diff"] for x in result["runs"].values()] for s in ("official", "validation")}
    result["summary"] = {s: {"min": min(x), "median": float(np.median(x)), "max": max(x), "positive": sum(v > 0 for v in x), "runs": len(x)}
                         for s, x in gains.items()}
    (ranker.OUT / "generation_runs.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for n, x in result["runs"].items():
        print(f"{n:<18}changed {x['cards_changed']}  equal lists {x['lists_equal_to_package_encoder']}  " + "  ".join(
            f"{s} {x[s]['ndcg_at_10']:.6f} {x[s]['mean_diff']:+.6f} [{x[s]['ci95'][0]:+.6f},{x[s]['ci95'][1]:+.6f}]" for s in gains))
    print(result["summary"])


if __name__ == "__main__":
    main()
