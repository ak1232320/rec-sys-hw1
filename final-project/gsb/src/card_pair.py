"""The paper's main comparison on the official GSB list: original asset card vs card + Qwen paraphrase.

The pair was fixed in final-project/llm-fill-study before this package existed; nothing is selected here.
  1. Course references, exactly as shipped (reference_metrics/predictions.csv):
       original_text_cbf (control)  vs  llmrec_encoder (adds the Qwen3-1.7B paraphrase), same ranker.
  2. Our replay with the paraphrases cached on Kaggle (HW3) and the controls of card_controls.py:
       raw | literal template on the cards Qwen changed | Qwen | Qwen text permuted within category | ISIN identity.
Every list of part 2 is scored by the package evaluator as well. Paired customer bootstrap, 10,000 draws.
Run from the repository root:  python -B final-project/gsb/src/card_pair.py --package FAR_Trans_GSB_Final_433_v2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "final-project/llm-fill-study"))
from card_controls import asof_views  # noqa: E402
from run import DATA, hw3  # noqa: E402

OUT = REPO / "final-project/gsb/outputs"
ARMS = {"raw": "card_original", "mask_template": "card_template_on_qwen_edits", "qwen": "card_qwen",
        "shuffled": "card_qwen_permuted", "identity": "card_isin_identity"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired(a, b, draws=10000, seed=4714):
    d = np.asarray(a) - np.asarray(b)
    boot = d[np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))].mean(1)
    return {"mean_diff": float(d.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist(),
            "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()), "equal": int((abs(d) <= 1e-12).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True)
    pkg = ap.parse_args().package.resolve()
    protocol = json.loads((pkg / "protocol.json").read_text(encoding="utf-8"))
    starter, encoder, responses = hw3.load_starter(), hw3.load_course_encoder(), hw3.load_generations()
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, protocol["cutoff"], protocol["horizon_days"])
    users = starter.select_users(profiles, history, protocol["cohort"], None, pkg / protocol["users_file"])
    assert len(users) == protocol["users"] and len(assets) == protocol["eligible_assets"] and end == protocol["end_exclusive"]
    disc = 1 / np.log2(np.arange(2, 12))

    def split(ranking, u):                      # repeat and new-asset part of nDCG@10, same ideal DCG
        ideal = disc[:min(10, len(truth[u]))].sum()
        rep = sum(g for g, i in zip(disc, ranking) if i in truth[u] and i in history[u]) / ideal
        return starter.ndcg10(ranking, truth[u]), rep, sum(i in history[u] for i in ranking)

    # 1. the course references, untouched
    ref = defaultdict(lambda: defaultdict(dict))
    with (pkg / "reference_metrics/predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            ref[r["method"]][r["user_id"]][int(r["rank"])] = r["ISIN"]
    official = json.loads((pkg / "reference_metrics/result.json").read_text(encoding="utf-8"))["metrics"]
    refs, per = {}, {}
    for m, lists in ref.items():
        s = np.array([split([lists[u][k] for k in range(1, 11)], u) for u in users])
        assert abs(s[:, 0].mean() - official[m]["ndcg_at_10"]) < 1e-12, m
        refs[m] = {"ndcg_at_10": float(s[:, 0].mean()), "repeat_part": float(s[:, 1].mean()), "owned_in_top10": float(s[:, 2].mean())}
        per[m] = s

    # 2. our replay and the controls
    ids = sorted(assets)
    index = {i: j for j, i in enumerate(ids)}
    views, changed = asof_views(assets, ids, encoder, responses)
    missing = sum(hw3.text_sha(encoder.paraphrase_prompt(encoder.source_text(assets[i]))) not in responses for i in ids)
    counts = np.zeros((len(users), len(ids)))
    for j, u in enumerate(users):
        for i, n in history[u].items():
            counts[j, index[i]] = n
    path = OUT / "predictions_card_arms.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        for key, name in ARMS.items():
            dots = counts @ views[key]
            norm = np.sqrt(np.maximum((counts * dots).sum(1, keepdims=True), 0))
            sims = np.divide(dots, norm, out=np.zeros_like(dots), where=norm > 0)
            top = np.argsort(-np.round(sims, 12), axis=1, kind="stable")[:, :10]
            s = []
            for u, order in zip(users, top):
                ranking = [ids[i] for i in order]
                writer.writerows((name, u, k, i) for k, i in enumerate(ranking, 1))
                s.append(split(ranking, u))
            per[name] = np.array(s)
    ours = {}
    for name in ARMS.values():
        out = json.loads(subprocess.run([sys.executable, "-B", str(pkg / "fkn_final_evaluate.py"), "--data-dir", str(DATA),
                                         "--predictions", str(path), "--method", name], check=True, capture_output=True, text=True).stdout)
        assert abs(out["metrics"]["ndcg_at_10"] - per[name][:, 0].mean()) < 1e-12, name
        ours[name] = {"ndcg_at_10": out["metrics"]["ndcg_at_10"], "repeat_part": float(per[name][:, 1].mean()),
                      "owned_in_top10": float(per[name][:, 2].mean())}

    def contrast(a, b):
        return {"total": paired(per[a][:, 0], per[b][:, 0]), "repeat_part": paired(per[a][:, 1], per[b][:, 1]),
                "new_part": paired(per[a][:, 0] - per[a][:, 1], per[b][:, 0] - per[b][:, 1])}

    result = {"package": pkg.name, "protocol_sha256": sha(pkg / "protocol.json"), "code_sha256": sha(__file__),
              "reference_predictions_sha256": sha(pkg / "reference_metrics/predictions.csv"),
              "card_arms_predictions_sha256": sha(path), "users": len(users),
              "missing_cached_paraphrases": missing, "cards_changed_by_qwen": changed,
              "course_references": refs, "our_card_arms": ours,
              "contrasts": {"course_qwen_vs_original": contrast("llmrec_encoder", "original_text_cbf"),
                            "our_qwen_vs_original": contrast("card_qwen", "card_original"),
                            "our_qwen_vs_template": contrast("card_qwen", "card_template_on_qwen_edits"),
                            "our_qwen_vs_permuted": contrast("card_qwen", "card_qwen_permuted"),
                            "our_qwen_vs_identity": contrast("card_qwen", "card_isin_identity"),
                            "course_qwen_vs_latest_buy": contrast("llmrec_encoder", "latest_buy")}}
    (OUT / "card_pair.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for k, v in {**refs, **ours}.items():
        print(f"{k:<30}{v['ndcg_at_10']:.6f}  repeat {v['repeat_part']:.6f}  owned in top ten {v['owned_in_top10']:.2f}")
    for k, v in result["contrasts"].items():
        print(f"{k:<28}" + "  ".join(f"{p} {x['mean_diff']:+.6f} [{x['ci95'][0]:+.6f},{x['ci95'][1]:+.6f}] {x['better']}/{x['worse']}" for p, x in v.items()))
    print("missing paraphrases", missing, "changed", changed)


if __name__ == "__main__":
    main()
