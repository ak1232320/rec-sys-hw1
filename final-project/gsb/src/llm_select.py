"""LLM-based ranker for the GSB benchmark file (protocol: final-project/gsb/llm_protocol.md).

  python -B final-project/gsb/src/llm_select.py select
      Validation on the seven monthly cohorts 2021-01 ... 2021-07 with the functions of ranker.py, unchanged.
      Writes outputs/llm_selection.json. Reads nothing dated 2021-09-01 or later.
  python -B final-project/gsb/src/llm_select.py predict --package FAR_Trans_GSB_Final_433_v2
      Trains the chosen LLM-based candidate and its matched control (same loss, original card only) on every closed
      cohort. Writes outputs/predictions_llm.csv (the benchmark file, one method), outputs/predictions_llm_control.csv
      and outputs/llm_run.json. No outcome is read here.
  python -B final-project/gsb/src/llm_select.py evaluate --package FAR_Trans_GSB_Final_433_v2
      Package evaluator on both files, paired comparisons with team4_ranker and the references -> outputs/llm_official.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsb_data as g  # noqa: E402
import ranker as r  # noqa: E402

OUT = r.OUT
QWEN, ORIG, TEMPLATE = "card+original+qwen", "card+original", "card+original+template"
LOSSES = {"rank": ["lambdarank"], "binary": ["binary"], "blend": ["lambdarank", "binary"]}
CANDIDATES = ["rank_qwen", "binary_qwen", "blend_qwen"]
METHOD, CONTROL_METHOD = "team4_ranker_qwen", "team4_ranker_original_card"


def loss_of(name):
    return name.split("_")[0]


def control_of(name):
    return name.replace("_qwen", "_original")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_sha():
    here = Path(__file__).resolve().parent
    return {f: sha(here / f) for f in ("gsb_data.py", "ranker.py", "llm_select.py")}


def select():
    t0 = time.time()
    windows = r.build(g.Store(), r.MONTHS(r.TRAIN_FROM, "2021-07-01"), cards=True)
    raw, scores = {}, {}

    def put(name, variant, loss):
        t = time.time()
        for o in LOSSES[loss]:
            for v in r.VALID:
                if (variant, o, v) not in raw:
                    raw[variant, o, v] = r.fit_score(r.closed(windows, v), windows[v], variant, o)[0]
        scores[name] = {v: g.ndcg(g.top10(sum(raw[variant, o, v] for o in LOSSES[loss])), windows[v]) for v in r.VALID}
        print(f"{name:<22}{np.mean([scores[name][v].mean() for v in r.VALID]):.5f}  {time.time() - t:.0f} s", flush=True)

    put("team4_ranker", "base", "binary")
    for name in CANDIDATES:
        put(name, QWEN, loss_of(name))
    for name in CANDIDATES:
        put(control_of(name), ORIG, loss_of(name))
    mean = lambda k: float(np.mean([scores[k][v].mean() for v in r.VALID]))
    chosen = max(CANDIDATES, key=mean)                                  # max keeps the first of equal values
    template = f"{loss_of(chosen)}_template"
    put(template, TEMPLATE, loss_of(chosen))
    users = {v: windows[v]["users"] for v in r.VALID}
    pairs = [(chosen, "team4_ranker"), (chosen, control_of(chosen)), (chosen, template),
             *((c, control_of(c)) for c in CANDIDATES if c != chosen), (control_of(chosen), "team4_ranker")]
    result = {
        "protocol": "final-project/gsb/llm_protocol.md", "validation_cutoffs": r.VALID, "train_from": r.TRAIN_FROM,
        "params": r.PARAMS, "rounds": r.ROUNDS, "seeds": r.SEEDS, "candidates": CANDIDATES, "chosen": chosen,
        "matched_control": control_of(chosen), "baseline": "team4_ranker",
        "missing_paraphrases": {c: w["missing_paraphrases"] for c, w in windows.items()},
        "ndcg_at_10": {k: mean(k) for k in scores},
        "ndcg_by_month": {k: {v: float(x[v].mean()) for v in r.VALID} for k, x in scores.items()},
        "contrasts": {f"{a}-{b}": r.paired(scores, users, a, b) for a, b in pairs},
        "code_sha256": code_sha(), "seconds": round(time.time() - t0)}
    (OUT / "llm_selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for k, v in sorted(result["ndcg_at_10"].items(), key=lambda x: -x[1]):
        print(f"{k:<22}{v:.5f}  " + " ".join(f"{scores[k][m].mean():.4f}" for m in r.VALID))
    for k, x in result["contrasts"].items():
        print(f"{k:<40}{x['mean_diff']:+.5f} [{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}]  {x['months_better']}/{x['months']}")
    print("chosen:", chosen)


def write(path, method, users, lists):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        writer.writerows((method, u, k, i) for u, row in zip(users, lists) for k, i in enumerate(row, 1))


def predict(package):
    clock, seconds = time.perf_counter, {}
    selection = json.loads((OUT / "llm_selection.json").read_text(encoding="utf-8"))
    chosen, loss = selection["chosen"], loss_of(selection["chosen"])
    protocol = json.loads((package / "protocol.json").read_text(encoding="utf-8"))
    assert (protocol["cutoff"], protocol["horizon_days"]) == (str(g.WALL.date()), g.HORIZON)
    users = (package / protocol["users_file"]).read_text(encoding="utf-8").split()
    assert len(users) == len(set(users)) == protocol["users"]
    t = clock()
    windows = r.build(g.Store(), r.MONTHS(r.TRAIN_FROM, "2021-07-01"), cards=True)
    train = r.closed(windows, protocol["cutoff"])
    seconds["training_features"] = clock() - t
    t = clock()
    st = g.Store()
    seconds["load_data"] = clock() - t
    t = clock()
    w = g.window(st, protocol["cutoff"], users)
    seconds["features"] = clock() - t
    t = clock()
    r.card_features(w, (r.hw3().load_starter(), r.hw3().load_course_encoder(), r.hw3().load_generations()))
    seconds["card_features_from_cached_paraphrases"] = clock() - t
    out = {}
    for name, variant, path, method in ((chosen, QWEN, OUT / "predictions_llm.csv", METHOD),
                                        (control_of(chosen), ORIG, OUT / "predictions_llm_control.csv", CONTROL_METHOD)):
        t = clock()
        s = sum(r.fit_score(train, w, variant, o)[0] for o in LOSSES[loss])
        seconds[f"train_and_score_{name}"] = clock() - t
        lists = [[w["items"][i] for i in row] for row in g.top10(s)]
        write(path, method, users, lists)
        out[method] = {"selection_name": name, "variant": variant, "losses": LOSSES[loss], "file": path.name,
                       "predictions_sha256": sha(path), "rows": sum(map(len, lists))}
    run = {"method": METHOD, "chosen_in_selection": chosen, "package": package.name, "users": len(users),
           "files": out, "training_cohorts": list(windows),
           "training_customer_months": sum(len(x["users"]) for x in windows.values()),
           "candidates_per_user_mean": float(w["group"].mean()), "users_without_past_assets": int((~w["owned"].any(1)).sum()),
           "missing_paraphrases_official": w["missing_paraphrases"], "fallback": "a card without a cached paraphrase keeps "
           "its original text; every customer has at least 50 popular candidates",
           "seconds": {k: round(v, 2) for k, v in seconds.items()}, "code_sha256": code_sha()}
    (OUT / "llm_run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in run.items() if k != "training_cohorts"}, indent=2))


def evaluate(package):
    import evaluate as ev                                                # final-project/gsb/src/evaluate.py
    from card_pair import paired
    protocol = json.loads((package / "protocol.json").read_text(encoding="utf-8"))
    users = (package / protocol["users_file"]).read_text(encoding="utf-8").split()
    run = json.loads((OUT / "llm_run.json").read_text(encoding="utf-8"))
    answers = {m: ev.evaluator(package, OUT / x["file"]) for m, x in run["files"].items()}
    for m, a in answers.items():
        assert a["method"] == m and a["predictions_sha256"] == run["files"][m]["predictions_sha256"]
    (OUT / "llm_evaluator_output.json").write_text(json.dumps(answers[METHOD], indent=2) + "\n", encoding="utf-8")

    starter = r.hw3().load_starter()
    _, _, history, truth, _, _ = starter.load_data(g.DATA, protocol["cutoff"], protocol["horizon_days"])
    everything = {**ev.read_lists(package / "reference_metrics/predictions.csv"), **ev.read_lists(OUT / "predictions_baseline.csv"),
                  **ev.read_lists(OUT / "predictions.csv"), **ev.read_lists(OUT / "predictions_llm.csv"),
                  **ev.read_lists(OUT / "predictions_llm_control.csv")}

    def parts(u, row):
        ideal = g.IDEAL[min(10, len(truth[u]))]
        hit = [(d, i in history[u]) for d, i in zip(g.DISC, row) if i in truth[u]]
        return sum(d for d, _ in hit) / ideal, sum(d for d, old in hit if old) / ideal, len(hit)

    score = {m: np.array([parts(u, x[u]) for u in users]) for m, x in everything.items()}
    for m, a in answers.items():
        assert abs(score[m][:, 0].mean() - a["metrics"]["ndcg_at_10"]) < 1e-12
    before = json.loads((OUT / "official.json").read_text(encoding="utf-8"))["methods"]["team4_ranker"]["ndcg_at_10"]
    assert abs(score["team4_ranker"][:, 0].mean() - before) < 1e-12

    def contrast(a, b):
        x, y = score[a], score[b]
        return {"total": paired(x[:, 0], y[:, 0]), "repeat_part": paired(x[:, 1], y[:, 1]),
                "new_part": paired(x[:, 0] - x[:, 1], y[:, 0] - y[:, 1])}

    pairs = [(METHOD, "team4_ranker"), (METHOD, CONTROL_METHOD), (CONTROL_METHOD, "team4_ranker"),
             (METHOD, "lr_prefix_e5_fill"), (METHOD, "latest_buy"), (METHOD, "llmrec_encoder")]
    result = {"final_method": METHOD, "predictions_sha256": answers[METHOD]["predictions_sha256"],
              "evaluator_sha256": sha(package / "fkn_final_evaluate.py"), "code_sha256": code_sha(),
              "methods": {m: {"ndcg_at_10": float(s[:, 0].mean()), "repeat_part": float(s[:, 1].mean()),
                              "hits_per_customer": float(s[:, 2].mean())} for m, s in score.items()},
              "contrasts": {f"{a}-{b}": contrast(a, b) for a, b in pairs}}
    (OUT / "llm_official.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for m, x in sorted(result["methods"].items(), key=lambda x: -x[1]["ndcg_at_10"]):
        print(f"{m:<28}{x['ndcg_at_10']:.6f}  repeat {x['repeat_part']:.6f}  hits {x['hits_per_customer']:.2f}")
    for k, v in result["contrasts"].items():
        print(f"{k:<46}" + "  ".join(f"{p} {x['mean_diff']:+.6f} [{x['ci95'][0]:+.6f},{x['ci95'][1]:+.6f}] {x['better']}/{x['worse']}"
                                      for p, x in v.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("select")
    for c in ("predict", "evaluate"):
        sub.add_parser(c).add_argument("--package", type=Path, required=True)
    a = ap.parse_args()
    {"select": lambda: select(), "predict": lambda: predict(a.package.resolve()),
     "evaluate": lambda: evaluate(a.package.resolve())}[a.command]()
