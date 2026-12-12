"""Learned ranker for the GSB benchmark file: selection on past cohorts, then one scored run.

  python -B final-project/gsb/src/ranker.py select
      Forward validation on the seven monthly cohorts 2021-01 ... 2021-07. A model for month v is trained only on
      cohorts whose 60-day label window had closed by v. Writes outputs/selection.json. Reads nothing dated
      2021-09-01 or later (gsb_data.Store drops it).
  python -B final-project/gsb/src/ranker.py predict --package FAR_Trans_GSB_Final_433_v2
      Trains the method named in outputs/selection.json on every closed cohort and writes outputs/predictions.csv
      (one method, 433 x 10 rows). No outcome is read here; scoring is the package evaluator's job.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsb_data as g  # noqa: E402
from gsb_data import D, REPO, T, WALL  # noqa: E402

sys.path[:0] = [str(REPO / "final-project/llm-fill-study"), str(REPO / "final-project/submission/src")]
OUT = REPO / "final-project/gsb/outputs"
MONTHS = lambda a, b: [str(x.date()) for x in g.pd.date_range(a, b, freq="MS")]
TRAIN_FROM, VALID = "2020-02-01", MONTHS("2021-01-01", "2021-07-01")
ROUNDS, SEEDS = 300, (0, 1, 2)
PARAMS = dict(objective="lambdarank", lambdarank_truncation_level=15, learning_rate=.04, num_leaves=15,
              min_data_in_leaf=200, feature_fraction=.6, bagging_fraction=.8, bagging_freq=1, lambda_l2=5.,
              max_bin=127, verbosity=-1, num_threads=10, deterministic=True, force_row_wise=True)
CARD = {"original": ["card_original", "card_original_recent"], "qwen": ["card_qwen", "card_qwen_recent"],
        "template": ["card_template", "card_template_recent"]}
ALL_CARD = sum(CARD.values(), [])
LLM, LLM_SCORES = ["llm8_logit", "llm8_rank"], REPO / "final-project/gsb/llm_scores/ft8_gsb.jsonl"
HISTORY = ("n_buy", "buy_days", "since_", "first_buy", "n_sell", "sold_after", "units_net", "holding", "decay",
           "log_value", "gap_ratio", "share_30", "share_90", "recency_rank", "return_since_buy")


def card_features(w, parts):
    """TF-IDF similarity of each asset card to the customer's purchases, for the three card versions of the paper."""
    from card_controls import asof_views
    starter, encoder, responses = parts
    st_assets = starter_assets(starter, w["cutoff"])
    ids = sorted(st_assets)
    views, _ = asof_views(st_assets, ids, encoder, responses)
    at = [ids.index(i) for i in w["items"]]
    col = {n: k for k, n in enumerate(w["names"])}
    U, A = w["cand"].shape
    full = np.zeros((2, U, A))                                         # purchase counts, recency-decayed purchases
    full[0][w["cand"]], full[1][w["cand"]] = w["X"][:, col["n_buy"]], w["X"][:, col["decay90"]]
    new = []
    for key, view in (("original", "raw"), ("qwen", "qwen"), ("template", "mask_template")):
        G = np.asarray(views[view])[np.ix_(at, at)]
        for W in full:
            dots = W @ G
            norm = np.sqrt(np.maximum((W * dots).sum(1, keepdims=True), 1e-18))
            new.append((dots / norm)[w["cand"]])
    w["X"] = np.concatenate([w["X"], np.stack(new, 1).astype(np.float32)], 1)
    w["names"] = w["names"] + ["card_original", "card_original_recent", "card_qwen", "card_qwen_recent",
                               "card_template", "card_template_recent"]
    missing = sum(hw3().text_sha(encoder.paraphrase_prompt(encoder.source_text(st_assets[i]))) not in responses for i in w["items"])
    w["missing_paraphrases"] = int(missing)


def llm_features(windows):
    """Optional: Starchenko's fine-tuned Qwen3-8B P("Yes") for the customer's past assets (llm_scores/README.md)."""
    if not LLM_SCORES.exists():
        return False
    p = {}
    for line in LLM_SCORES.open(encoding="utf-8"):
        r = json.loads(line)
        p[r["key"], r["isin"]] = min(max(r["p_yes"], 1e-6), 1 - 1e-6)
    for c, w in windows.items():
        m = np.array([[p.get((f"{c}|{u}", i), np.nan) for i in w["items"]] for u in w["users"]])
        logit = np.log(m / (1 - m))
        place = np.where(np.isnan(m), np.nan, np.argsort(np.argsort(-np.nan_to_num(m, nan=-1), 1, kind="stable"), 1))
        w["X"] = np.concatenate([w["X"], np.stack([logit[w["cand"]], place[w["cand"]]], 1).astype(np.float32)], 1)
        w["names"] = w["names"] + LLM
        if c >= "2020-07-01" and np.isnan(m[w["owned"]]).any():
            raise ValueError(f"{c}: pairs without an LLM score")
    return True


def hw3():
    from run import hw3 as module
    return module


def starter_assets(starter, cutoff):
    """As-of metadata of the eligible assets, through the starter's own loader."""
    return starter.load_data(g.DATA, str(cutoff.date()), 1)[0]


def previous_team_method(w):
    """lr_prefix_e5_fill, the team method fixed before the GSB package: unchanged code of submission/src."""
    import team_pipeline as tp
    starter = tp.load_module("starter_gsb", REPO / "hw-module-2-3/course/far-trans/starter.py")
    cache = previous_team_method.__dict__
    if "predict" not in cache:
        cache["predict"], cache["tables"] = tp.train_lr()[0], tp.load_tables(tp.HW2_EMBED_DIR)[0]
    cutoff = str(w["cutoff"].date())
    assets, _, history, _, _, _ = starter.load_data(g.DATA, cutoff, 1)
    ids, users = sorted(assets), w["users"]
    index = {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    place = {i: r for r, i in enumerate(starter.order(pop))}
    pop_rank, logpop = np.array([place[i] for i in ids]), np.log1p(np.array([pop[i] for i in ids], float))
    events = starter.scan_recent_events(g.DATA, cutoff, assets)
    M = np.zeros((len(ids), 768))
    for r, i in enumerate(ids):
        key = tp.rm.text_sha(tp.rm.asset_text(assets[i]))
        if key in cache["tables"]["e5_fill"]:
            M[r] = cache["tables"]["e5_fill"][key]
    norm = np.linalg.norm(M, axis=1, keepdims=True)
    M = np.divide(M, norm, out=M, where=norm > 0)
    orders, lists = tp.lr_orders(cache["predict"], starter, cutoff, users, assets, history, pop, events), []
    for u in users:
        prefix, ranked = orders[u]
        weight = np.zeros(len(ids))
        for i, n in history[u].items():
            weight[index[i]] += n
        p = weight @ M
        q = np.linalg.norm(p)
        cos = M @ (p / q) if q else np.zeros(len(ids))
        lists.append(tp.rm.blend_fill(ranked[:min(10, len(prefix))], cos, logpop, pop_rank, ids, .03, index))
    return lists


def score_lists(w, lists):
    """nDCG@10 of explicit ISIN lists against a development cohort."""
    at = {i: n for n, i in enumerate(w["items"])}
    Y = np.array([[w["Y"][r, at[i]] if i in at else 0 for i in row] for r, row in enumerate(lists)])
    return (Y * g.DISC).sum(1) / g.IDEAL[np.minimum(w["n_relevant"], 10)]


def columns_for(names, variant):
    drop = set(ALL_CARD) | (set() if variant == "llm8" else set(LLM))
    if variant.startswith("card+"):
        drop -= set(sum((CARD[k] for k in variant[5:].split("+")), []))
    keep = [n for n in names if n not in drop]
    if variant == "no_market":                                         # nothing about what other customers do
        keep = [n for n in keep if not n.startswith(("pop_", "events_", "rank_pop", "ease", "knn", "sellers", "rebuy", "growth", "buy_sell"))]
    if variant == "no_text":
        keep = [n for n in keep if not n.startswith("cos_e5")]
    if variant == "no_prices":
        keep = [n for n in keep if not (n.startswith(("return_", "volatility")) or n == "price_age")]
    if variant == "no_own_history":
        keep = [n for n in keep if not n.startswith(HISTORY)]
    return [names.index(n) for n in keep]


def fit_score(train, w, variant, objective="lambdarank", seeds=SEEDS):
    """Average of z-scored predictions over seeds; returns a users x items matrix (non-candidates = -inf)."""
    j = columns_for(w["names"], variant)
    X, y = np.concatenate([t["X"][:, j] for t in train]), np.concatenate([t["Y"][t["cand"]] for t in train])
    group = np.concatenate([t["group"] for t in train])
    total, gain = np.zeros(w["cand"].shape), 0
    for seed in seeds:
        params = dict(PARAMS, objective=objective, seed=seed)
        if objective == "binary":
            params.pop("lambdarank_truncation_level")
        data = lgb.Dataset(X, y, group=None if objective == "binary" else group, feature_name=[w["names"][k] for k in j])
        model = lgb.train(params, data, ROUNDS)
        s = np.full(w["cand"].shape, np.nan)
        s[w["cand"]] = model.predict(w["X"][:, j], raw_score=True)
        total += (s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True) / len(seeds)
        gain = gain + model.feature_importance("gain") / len(seeds)
    return np.where(w["cand"], total, -np.inf), dict(zip([w["names"][k] for k in j], gain))


def closed(windows, at):
    return [w for c, w in windows.items() if c >= TRAIN_FROM and g.label_end(c) <= T(at)]


def paired(scores, users, a, b, draws=4000, seed=4714):
    """Mean over months of the paired difference; bootstrap draws customers and keeps all their months together."""
    ids = sorted(set().union(*users.values()))
    at = {u: n for n, u in enumerate(ids)}
    diff = np.full((len(users), len(ids)), np.nan)
    for m, v in enumerate(users):
        diff[m, [at[u] for u in users[v]]] = scores[a][v] - scores[b][v]
    rng, have, boot = np.random.default_rng(seed), ~np.isnan(diff), []
    filled = np.nan_to_num(diff)
    for _ in range(draws):
        n = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        boot.append(((filled * n).sum(1) / (have * n).sum(1)).mean())
    return {"mean_diff": float(np.nanmean(diff, 1).mean()), "ci95": np.quantile(boot, [.025, .975]).tolist(),
            "months_better": int((np.nanmean(diff, 1) > 0).sum()), "months": len(users)}


def build(st, cutoffs, cards):
    t = time.time()
    out = {}
    parts = (hw3().load_starter(), hw3().load_course_encoder(), hw3().load_generations()) if cards else None
    for c in cutoffs:
        out[c] = g.window(st, c)
        if cards:
            card_features(out[c], parts)
    print(f"{len(out)} cohorts, {sum(len(w['users']) for w in out.values())} customer-months, "
          f"{sum(len(w['X']) for w in out.values())} rows, {len(out[cutoffs[0]]['names'])} features, {time.time() - t:.0f} s", flush=True)
    return out


def select():
    st = g.Store()
    windows = build(st, MONTHS(TRAIN_FROM, "2021-07-01"), cards=True)
    with_llm8 = llm_features(windows)
    runs = {"rank": ("base", "lambdarank"), "binary": ("base", "binary"),
            "rank_card_original": ("card+original", "lambdarank"),
            "rank_card_original_template": ("card+original+template", "lambdarank"),
            "rank_card_original_qwen": ("card+original+qwen", "lambdarank"),
            "rank_no_market": ("no_market", "lambdarank"), "rank_no_text": ("no_text", "lambdarank"),
            "rank_no_prices": ("no_prices", "lambdarank"), "rank_no_own_history": ("no_own_history", "lambdarank")}
    if with_llm8:
        runs["rank_llm8"] = ("llm8", "lambdarank")
    scores, raw, gains = {}, {}, {}
    put = lambda k, v, x: scores.setdefault(k, {}).__setitem__(v, x)
    for v in VALID:
        w = windows[v]
        put("latest_buy", v, g.ndcg(g.latest_buy(w), w))
        put("lr_prefix_e5_fill", v, score_lists(w, previous_team_method(w)))
    for name, (variant, objective) in runs.items():
        t = time.time()
        for v in VALID:
            raw[name, v], gains[name] = fit_score(closed(windows, v), windows[v], variant, objective)
            put(name, v, g.ndcg(g.top10(raw[name, v]), windows[v]))
        print(f"{name:<30}{np.mean([scores[name][v].mean() for v in VALID]):.5f}  {time.time() - t:.0f} s", flush=True)
    for v in VALID:
        put("blend", v, g.ndcg(g.top10(raw["rank", v] + raw["binary", v]), windows[v]))
    mean = {k: float(np.mean([x[v].mean() for v in VALID])) for k, x in scores.items()}
    users = {v: windows[v]["users"] for v in VALID}
    contrast = lambda a, b: paired(scores, users, a, b)
    candidates = ["rank", "binary", "blend"]
    best = max(candidates, key=mean.get)
    gate = contrast(best, "lr_prefix_e5_fill")
    chosen = best if gate["ci95"][0] > 0 else "lr_prefix_e5_fill"
    top = sorted(gains["rank"].items(), key=lambda x: -x[1])[:15]
    total = sum(gains["rank"].values())
    result = {
        "wall": str(WALL.date()), "validation_cutoffs": VALID, "train_from": TRAIN_FROM, "horizon_days": g.HORIZON,
        "last_label_day_used": str(max(g.label_end(c) for c in windows).date() - D(days=1))[:10],
        "cohort_sizes": {c: len(w["users"]) for c, w in windows.items()},
        "missing_paraphrases": {c: w["missing_paraphrases"] for c, w in windows.items()},
        "params": PARAMS, "rounds": ROUNDS, "seeds": SEEDS, "candidates": candidates, "chosen": chosen,
        "ndcg_at_10": mean, "ndcg_by_month": {k: {v: float(x[v].mean()) for v in VALID} for k, x in scores.items()},
        "contrasts": {f"{best}-lr_prefix_e5_fill": gate, f"{best}-latest_buy": contrast(best, "latest_buy"),
                      "lr_prefix_e5_fill-latest_buy": contrast("lr_prefix_e5_fill", "latest_buy"),
                      **{f"{a}-{b}": contrast(a, b) for a, b in (
                          ("rank_card_original", "rank"), ("rank_card_original_qwen", "rank_card_original"),
                          ("rank_card_original_qwen", "rank_card_original_template"),
                          ("rank", "rank_no_market"), ("rank", "rank_no_text"), ("rank", "rank_no_prices"),
                          ("rank", "rank_no_own_history"), *([("rank_llm8", "rank")] if with_llm8 else []))}},
        "top_features_by_gain": {k: round(v / total, 4) for k, v in top}, "code_sha256": code_sha()}
    (OUT / "selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (OUT / "selection_per_customer.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["cutoff", "user_id", *scores])
        writer.writerows((v, u, *(round(float(x[v][n]), 6) for x in scores.values())) for v in VALID for n, u in enumerate(users[v]))
    for k, v in sorted(mean.items(), key=lambda x: -x[1]):
        print(f"{k:<30}{v:.5f}  " + " ".join(f"{scores[k][m].mean():.4f}" for m in VALID))
    for k, x in result["contrasts"].items():
        print(f"{k:<55}{x['mean_diff']:+.5f} [{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}]  {x['months_better']}/{x['months']}")
    print("chosen:", chosen)


def code_sha():
    here = Path(__file__).resolve().parent
    return {f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in ("gsb_data.py", "ranker.py")}


def predict(package):
    t0 = time.time()
    chosen = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))["chosen"]
    protocol = json.loads((package / "protocol.json").read_text(encoding="utf-8"))
    assert (protocol["cutoff"], protocol["horizon_days"]) == (str(WALL.date()), g.HORIZON)
    users = (package / protocol["users_file"]).read_text(encoding="utf-8").split()
    assert len(users) == len(set(users)) == protocol["users"]
    st = g.Store()
    windows = build(st, MONTHS(TRAIN_FROM, "2021-07-01"), cards=False)
    w = g.window(st, protocol["cutoff"], users)
    if chosen == "lr_prefix_e5_fill":
        lists = previous_team_method(w)
    else:
        train = closed(windows, protocol["cutoff"])
        parts = {"rank": ["lambdarank"], "binary": ["binary"], "blend": ["lambdarank", "binary"]}[chosen]
        s = sum(fit_score(train, w, "base", o)[0] for o in parts)
        lists = [[w["items"][i] for i in row] for row in g.top10(s)]
    method = "team4_ranker" if chosen != "lr_prefix_e5_fill" else chosen
    path = OUT / "predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        writer.writerows((method, u, k, i) for u, row in zip(users, lists) for k, i in enumerate(row, 1))
    run = {"method": method, "chosen_in_selection": chosen, "package": package.name, "users": len(users),
           "rows": sum(map(len, lists)), "training_cohorts": list(windows), "training_customer_months": sum(len(x["users"]) for x in windows.values()),
           "candidates_per_user_mean": float(w["group"].mean()), "users_without_past_assets": int((~w["owned"].any(1)).sum()),
           "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "code_sha256": code_sha(),
           "seconds_total_cpu": round(time.time() - t0, 1)}
    (OUT / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in run.items() if k != "training_cohorts"}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("select")
    p = sub.add_parser("predict")
    p.add_argument("--package", type=Path, required=True)
    a = ap.parse_args()
    select() if a.command == "select" else predict(a.package.resolve())
