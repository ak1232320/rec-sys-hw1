"""Fit matched repeat-purchase rankers with cards from the pinned Git branch."""
import csv
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from run import (DATA, FKN, HERE, HW2_EMBED_DIR, NEW, REPO, TEST_CUTOFFS, asset_text,
                 dense_gram, file_sha, hw3, load_tables, summarise, text_sha)

sys.path.insert(0, str(REPO / "final-project/submission/src"))
from team_pipeline import lr_orders

REV = "8be3b4800d94459e22264b018744dcd17dffdae0"
OUT = HERE / "outputs"
ARMS = ("base", "raw", "name", "issuer", "description", "shuffled")
COMPARE = {"raw_vs_base": ("raw", "base"), "name_vs_raw": ("name", "raw"),
           "issuer_vs_name": ("issuer", "name"), "issuer_vs_raw": ("issuer", "raw"),
           "description_vs_raw": ("description", "raw"), "description_vs_shuffled": ("description", "shuffled")}


def branch_file(name):
    return subprocess.check_output(["git", "-C", str(REPO), "show", f"{REV}:final-project/starchenko/{name}"])


def card_cache(name, field):
    result = {}
    for line in branch_file(f"embeddings/{name}.jsonl").splitlines():
        row = json.loads(line)
        key = text_sha(row["text"])
        if key != row["sha256"] or key in result:
            raise ValueError("Invalid branch card manifest")
        result[key] = row[field].strip() if row["finish_reason"] == "stop" else ""
    return result


def make_cards(assets, descriptions, issuers):
    available = sorted({text_sha(asset_text(asset)) for asset in assets.values()} & descriptions.keys())
    permutation = np.random.default_rng(0).permutation(len(available))
    shuffled = {k: descriptions[available[j]] for k, j in zip(available, permutation)}
    cards = {}
    for isin, asset in assets.items():
        raw = asset_text(asset)
        key = text_sha(raw)
        tokens = re.findall(r"\w+", asset["assetName"].casefold())
        name = " ".join(tokens[:2]) or "unknown"
        group = issuers.get(key, "").casefold()
        cards[isin] = (raw, name, group if group not in {"", "unknown"} else name,
                       descriptions.get(key) or raw, shuffled.get(key) or raw)
    return cards


def vectorizers(cards):
    def words(view):
        return TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit(sorted({card[view] for card in cards}))

    def groups(view):
        return DictVectorizer().fit([{card[view]: 1.0} for card in cards])

    return [words(0), groups(1), groups(2), words(3), words(4)]


def matrices(numeric, cards, card_index, scaler, encoders):
    base = csr_matrix(scaler.transform(numeric))
    blocks = []
    for view, encoder in enumerate(encoders):
        values = [c[view] for c in cards]
        if view in (1, 2):
            values = [{v: 1.0} for v in values]
        blocks.append(encoder.transform(values)[card_index])
    raw = hstack([base, blocks[0]], format="csr")
    return {"base": base, "raw": raw, **{
        name: hstack([raw, block], format="csr") for name, block in zip(ARMS[2:], blocks[1:])}}


def load_window(starter, cutoff, horizon, keys, caches, package=False, train=False):
    assets, profiles, hist, truth, end, _ = starter.load_data(DATA, cutoff, horizon)
    ids = sorted(assets)
    cards = make_cards(assets, *caches)
    users = starter.select_users(profiles, hist, "warm", 0, FKN / "users.txt" if package else None)
    scored = users if package else [u for u in users if truth.get(u)]
    if train:
        scored = [u for u in scored if len(hist[u]) >= 2]
    pop = starter.popularity_scores(hist, assets)
    events = starter.scan_recent_events(DATA, cutoff, assets)
    features = []

    def collect(row):
        # lr_orders enumerates every candidate's as-of features before calling its predictor.
        features.append([row.get(k, 0.0) for k in keys])
        return 0.0

    orders = lr_orders(collect, starter, cutoff, scored, assets, hist, pop, events)
    repeats, labels = [], []
    index = {i: j for j, i in enumerate(ids)}
    for u in scored:
        prev = orders[u][0]
        repeats.extend(index[i] for i in prev)
        labels.extend(i in truth.get(u, ()) for i in prev)
    assert len(repeats) == len(features)
    coverage = {"assets": len(ids), "missing_description": sum(not caches[0].get(text_sha(c[0])) for c in cards.values()),
                "missing_or_unknown_issuer": sum(caches[1].get(text_sha(c[0]), "").casefold() in ("", "unknown")
                                                 for c in cards.values())}
    return dict(cutoff=cutoff, end=end, ids=ids, index=index, cards=[cards[i] for i in ids], hist=hist,
                truth=truth, users=users, scored=scored, pop=pop, orders=orders, coverage=coverage,
                X=np.array(features), y=np.array(labels), repeats=np.array(repeats))


def evaluate(starter, window, rankers, scaler, encoders, e5, package=False):
    w = window
    users, ids, index = w["users"], w["ids"], w["index"]
    blocks = matrices(w["X"], w["cards"], w["repeats"], scaler, encoders)
    predictions = {a: model.decision_function(blocks[a]) for a, model in rankers.items()}
    cos = dense_gram(e5, [text_sha(card[0]) for card in w["cards"]])
    logpop = np.log1p([w["pop"][i] for i in ids])
    pop_rank = np.array([index[i] for i in starter.order(w["pop"])]).argsort()
    user_idx = {u: i for i, u in enumerate(users)}
    ndcg = {a: np.zeros(len(users)) for a in ARMS}
    lists = {a: {} for a in ARMS} if package else {}
    offset = 0
    for u in w["scored"]:
        prev = w["orders"][u][0]
        end = offset + len(prev)
        history_idx = w["repeats"][offset:end]
        fill = []
        if len(prev) < 10:
            counts = np.array([w["hist"][u][i] for i in prev])
            dots = counts @ cos[history_idx]
            norm = np.sqrt(max(float(counts @ dots[history_idx]), 0))
            semantic = dots / norm if norm else np.zeros_like(dots)
            order = np.lexsort((pop_rank, -np.round(semantic + 0.03 * logpop, 12)))
            owned = set(prev)
            fill = [ids[j] for j in order if ids[j] not in owned][:10-len(prev)]
        for arm, probs in predictions.items():
            top = [prev[k] for k in np.argsort(-probs[offset:end], kind="stable")[:10]] + fill
            if len(top) != 10 or len(set(top)) != 10:
                raise ValueError("Invalid top ten")
            ndcg[arm][user_idx[u]] = starter.ndcg10(top, w["truth"].get(u, set()))
            if package:
                lists[arm][u] = top
        offset = end
    assert offset == len(w["y"])
    public = {"cutoff": w["cutoff"], "end_exclusive": w["end"], "users": len(users),
              "buyers": sum(bool(w["truth"].get(u)) for u in users), "coverage": w["coverage"],
              "ndcg": {a: float(v.mean()) for a, v in ndcg.items()}}
    return (public, users, ndcg), lists


def official_scores(lists, public):
    checker, = FKN.glob("*_evaluate.py")
    verified = {}
    with tempfile.TemporaryDirectory() as folder:
        for arm, rows in lists.items():
            path = OUT / "predictions_branch_description.csv" if arm == "description" else Path(folder) / "arm.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["method", "user_id", "rank", "ISIN"])
                for u, top in rows.items():
                    writer.writerows((arm, u, pos, isin) for pos, isin in enumerate(top, 1))
            checked = json.loads(subprocess.check_output([sys.executable, "-B", str(checker),
                                "--data-dir", str(DATA), "--predictions", str(path)]))
            verified[arm] = checked["metrics"]["ndcg_at_10"]
            if abs(verified[arm] - public["ndcg"][arm]) > 1e-12:
                raise ValueError(f"Course checker disagrees: {arm}")
    return verified


def main():
    OUT.mkdir(exist_ok=True)
    ref = json.loads(branch_file("outputs/gbm/gbm_prefix_metrics_ft8.json"))
    spec = ref["lr_models"]["lr_tune"]
    desc = card_cache("enriched", "description")
    issuer = card_cache("issuer", "group")
    caches = (desc, issuer)
    starter = hw3.load_starter()
    train = [load_window(starter, c, 30, spec["keys"], caches, train=True) for c in ref["train_cutoffs"]]
    train_cards = sorted({card for w in train for card in w["cards"]})
    lookup = {card: j for j, card in enumerate(train_cards)}
    card_idx = [lookup[w["cards"][j]] for w in train for j in w["repeats"]]
    numeric = np.vstack([w["X"] for w in train])
    y = np.concatenate([w["y"] for w in train])
    scaler = StandardScaler().fit(numeric)
    if not np.allclose(scaler.mean_, spec["mean"], atol=1e-9) or not np.allclose(scaler.scale_, spec["scale"], atol=1e-9):
        raise ValueError("Training rows differ from the branch")
    encoders = vectorizers(train_cards)
    blocks = matrices(numeric, train_cards, card_idx, scaler, encoders)
    # The exact dense sklearn path is used for the source model, the same solver for all expanded feature sets.
    rankers = {arm: LogisticRegression(C=spec["C"], max_iter=2000).fit(blocks[arm], y) for arm in ARMS[1:]}
    rankers["base"] = LogisticRegression(C=spec["C"], max_iter=2000).fit(scaler.transform(numeric), y)
    if not np.allclose(rankers["base"].coef_[0], spec["coef"], atol=1e-5):
        raise ValueError("Trained baseline coefficients differ from the published LR")
    del train, blocks
    e5 = load_tables(HW2_EMBED_DIR)[0]["e5_fill"]
    fkn = json.loads((FKN / "protocol.json").read_text())
    result = {"branch_commit": REV, "code_sha256": file_sha(Path(__file__)), "protocol_sha256": file_sha(HERE / "branch_protocol.md"),
              "train_cutoffs": ref["train_cutoffs"], "train_pairs": len(y), "train_positives": int(y.sum()),
              "training_C": spec["C"], "description_cards": len(desc), "issuer_cards": len(issuer), "windows": {}}
    for split, dates in (("replay", TEST_CUTOFFS), ("additional", NEW), ("package", [fkn["cutoff"]])):
        records = []
        for c in dates:
            package = split == "package"
            w = load_window(starter, c, fkn["horizon_days"] if package else 30, spec["keys"], caches, package)
            r, lists = evaluate(starter, w, rankers, scaler, encoders, e5, package)
            records.append(r)
            print(split, c, r[0]["ndcg"], flush=True)
            if package:
                result["evaluator"] = official_scores(lists, r[0])
        result["windows"][split] = [r[0] for r in records]
        result[split] = summarise(records, COMPARE)
    for actual, expected in [(result["replay"]["ndcg"]["base"], ref["team_macro_with_e5_fill"]["lr_tune"]),
                             (result["package"]["ndcg"]["base"], json.loads(branch_file("outputs/ft/fkn_example_metrics.json"))
                              ["ndcg_at_10"]["lr_tune_prefix_e5_fill"])]:
        if abs(actual - expected) > 1e-10:
            raise ValueError(f"Source baseline disagreement: {actual} vs {expected}")
    (OUT / "branch_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
