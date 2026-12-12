"""Score outputs/predictions.csv with the package evaluator and compare it with the references, paired by customer.

Run only after protocol.md, selection.json and predictions.csv are committed:
  python -B final-project/gsb/src/evaluate.py --package FAR_Trans_GSB_Final_433_v2
Also scores lr_prefix_e5_fill, the baseline named in the protocol (its list is written to predictions_baseline.csv).
Outputs: evaluator_output.json (the evaluator's own answer for predictions.csv) and official.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsb_data as g  # noqa: E402
import ranker  # noqa: E402
from card_pair import paired, sha  # noqa: E402

OUT = ranker.OUT


def read_lists(path):
    out = defaultdict(lambda: defaultdict(dict))
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out[r["method"]][r["user_id"]][int(r["rank"])] = r["ISIN"]
    return {m: {u: [x[k] for k in range(1, 11)] for u, x in lists.items()} for m, lists in out.items()}


def evaluator(pkg, path):
    cmd = [sys.executable, "-B", str(pkg / "fkn_final_evaluate.py"), "--data-dir", str(g.DATA), "--predictions", str(path)]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, required=True)
    pkg = ap.parse_args().package.resolve()
    protocol = json.loads((pkg / "protocol.json").read_text(encoding="utf-8"))
    users = (pkg / protocol["users_file"]).read_text(encoding="utf-8").split()

    final = evaluator(pkg, OUT / "predictions.csv")
    (OUT / "evaluator_output.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    assert final["predictions_sha256"] == json.loads((OUT / "run.json").read_text())["predictions_sha256"]

    base = OUT / "predictions_baseline.csv"
    lists = ranker.previous_team_method({"cutoff": g.WALL, "users": users})
    with base.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        writer.writerows(("lr_prefix_e5_fill", u, k, i) for u, row in zip(users, lists) for k, i in enumerate(row, 1))
    before = evaluator(pkg, base)

    starter = ranker.hw3().load_starter()
    _, _, history, truth, _, _ = starter.load_data(g.DATA, protocol["cutoff"], protocol["horizon_days"])
    everything = {**read_lists(pkg / "reference_metrics/predictions.csv"), **read_lists(base), **read_lists(OUT / "predictions.csv")}

    def parts(u, row):
        ideal = g.IDEAL[min(10, len(truth[u]))]
        hit = [(d, i in history[u]) for d, i in zip(g.DISC, row) if i in truth[u]]
        return sum(d for d, _ in hit) / ideal, sum(d for d, old in hit if old) / ideal, len(hit)

    score = {m: np.array([parts(u, x[u]) for u in users]) for m, x in everything.items()}
    name = final["method"]
    assert abs(score[name][:, 0].mean() - final["metrics"]["ndcg_at_10"]) < 1e-12
    assert abs(score["lr_prefix_e5_fill"][:, 0].mean() - before["metrics"]["ndcg_at_10"]) < 1e-12

    def contrast(a, b):
        x, y = score[a], score[b]
        return {"total": paired(x[:, 0], y[:, 0]), "repeat_part": paired(x[:, 1], y[:, 1]),
                "new_part": paired(x[:, 0] - x[:, 1], y[:, 0] - y[:, 1])}

    result = {"final_method": name, "predictions_sha256": final["predictions_sha256"], "code_sha256": ranker.code_sha(),
              "evaluate_sha256": sha(__file__), "baseline_predictions_sha256": sha(base),
              "methods": {m: {"ndcg_at_10": float(s[:, 0].mean()), "repeat_part": float(s[:, 1].mean()),
                              "hits_per_customer": float(s[:, 2].mean())} for m, s in score.items()},
              "contrasts": {f"{name}-{b}": contrast(name, b) for b in ("latest_buy", "lr_prefix_e5_fill", "llmrec_encoder")}}
    (OUT / "official.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for m, x in sorted(result["methods"].items(), key=lambda x: -x[1]["ndcg_at_10"]):
        print(f"{m:<22}{x['ndcg_at_10']:.6f}  repeat {x['repeat_part']:.6f}  hits {x['hits_per_customer']:.2f}")
    for k, v in result["contrasts"].items():
        print(f"{k:<40}" + "  ".join(f"{p} {x['mean_diff']:+.6f} [{x['ci95'][0]:+.6f},{x['ci95'][1]:+.6f}] {x['better']}/{x['worse']}" for p, x in v.items()))


if __name__ == "__main__":
    main()
