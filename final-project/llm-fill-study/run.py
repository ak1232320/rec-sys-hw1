"""Reproduce the matched FAR-Trans experiments described in protocol.md."""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "hw-module-2-3/src"))
import run_main as hw3
from common3 import DATA, HW2_EMBED_DIR, TEST_CUTOFFS, asset_text, file_sha, text_sha
from embeddings import load_tables
from fill import prefix_of

NEW = ("2021-11-01", "2022-02-01", "2022-05-01", "2022-08-01", "2022-10-01", "2022-11-01")
FKN = REPO / "FAR_Trans_FKN_Final/FAR_Trans_FKN_Final"
SHUFFLES = tuple(f"shuffle_{i}" for i in range(5))
CONTRASTS = {
    "embedding_assignment": ("qwen_prior", "mean_shuffle"),
    "generated_card": ("full_para", "full_raw"),
    "embedding_vs_pop": ("qwen_prior", "latest_buy"),
    "embedding_vs_e5": ("qwen_prior", "e5_prior"),
    "generated_vs_template": ("full_para", "full_template"),
    "numeric_guard_vs_raw": ("full_guard", "full_raw"),
    "numeric_guard_vs_para": ("full_guard", "full_para"),
    "soft_recency_text_effect": ("soft_para", "soft_raw"),
    "soft_vs_latest": ("soft_para", "latest_buy"),
    "shortlist_text_effect": ("pop20_para", "pop20_raw"),
    "shortlist_embedding_vs_order": ("pop20_qwen", "latest_buy"),
    "shortlist_embedding_vs_e5": ("pop20_qwen", "pop20_e5"),
    "strong_shortlist_text_effect": ("e520_para", "e520_raw"),
    "strong_shortlist_vs_intact": ("e520_para", "e5_prior"),
}
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def gram(matrix):
    return matrix @ matrix.T


def dense_gram(table, keys):
    present = [v for v in keys if v in table]
    if not present:
        raise ValueError("embedding table has no as-of matches")
    matrix = np.zeros((len(keys), len(table[present[0]])), dtype=np.float64)
    for i, key in enumerate(keys):
        if key in table:
            matrix[i] = table[key]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    np.divide(matrix, norms, where=norms > 0, out=matrix)
    return gram(matrix)


def spaces_for(assets, ids, tables, encoder, responses):
    docs = {i: encoder.source_text(assets[i]) for i in ids}
    generated, guarded = {}, {}
    missing = invalid = changed = echo = 0
    for i, doc in docs.items():
        key = text_sha(encoder.paraphrase_prompt(doc))
        txt = responses.get(key, "").strip()
        missing += key not in responses
        if not txt or len(txt.split()) > 40:
            invalid += key in responses
            txt = doc
        echo += txt == doc
        new_number = bool(set(NUM.findall(txt)) - set(NUM.findall(doc)))
        changed += new_number
        generated[i] = txt
        guarded[i] = doc if new_number else txt

    def lexical(documents):
        return gram(hw3.dense(encoder.tfidf(documents), ids))

    original = lexical(docs)
    # Every item has a unit vector in each text view. The normalized concatenation's
    # Gram matrix equals the mean of their Gram matrices, including on the diagonal.
    template = {i: asset_text(assets[i]) or "unknown" for i in ids}
    spaces = {"raw": original, "para": (original + lexical(generated)) / 2,
              "template": (original + lexical(template)) / 2,
              "guard": (original + lexical(guarded)) / 2}
    keys = [text_sha(asset_text(assets[i])) for i in ids]
    qwen = tables["llm_fill"]
    spaces["qwen"] = dense_gram(qwen, keys)
    spaces["e5"] = dense_gram(tables["e5_fill"], keys)
    # Permute the same manifest as HW3. No extra vector is assigned to a missing key.
    manifest_keys = list(qwen)
    for seed, name in enumerate(SHUFFLES):
        perm = np.random.default_rng(seed).permutation(len(manifest_keys))
        permuted = {k: qwen[manifest_keys[j]] for k, j in zip(manifest_keys, perm)}
        spaces[name] = dense_gram(permuted, keys)
    coverage = {"assets": len(ids), "missing_generation": missing, "invalid_generation": invalid,
                "source_equal_after_fallback": echo, "numeric_guard_extra_fallback": changed,
                "missing_qwen_vectors": sum(k not in qwen for k in keys),
                "missing_e5_vectors": sum(k not in tables["e5_fill"] for k in keys)}
    return spaces, coverage


def ranks(order):
    result = np.empty(len(order), dtype=np.int32)
    result[order] = np.arange(1, len(order) + 1)
    return result


def rank_user(sim, latest, prefix, pop_order, pop_rank, logpop):
    # IDs are sorted lexicographically. Stable sorting therefore breaks text ties by ISIN.
    text_order = {k: np.argsort(-np.round(sim[k], 12), kind="stable")
                  for k in ("raw", "para", "template", "guard")}
    lists = {"latest_buy": latest}
    for name, order in text_order.items():
        lists["full_" + name] = order[:10]
    tail = ~np.isin(pop_order, latest)
    rec_rank = ranks(np.concatenate((latest, pop_order[tail])))
    for name in ("raw", "para"):
        score = 1 / (10 + rec_rank) + 0.5 / (10 + ranks(text_order[name]))
        lists["soft_" + name] = np.argsort(-score, kind="stable")[:10]
    nfill = 10 - len(prefix)
    available = np.ones(len(pop_order), dtype=bool)
    available[prefix] = False

    def with_fill(order):
        return np.concatenate((prefix, order[:nfill]))

    for space in ("qwen", "e5", *SHUFFLES):
        prior = 0.03 if space == "e5" else 0.75
        score = np.round(sim[space] + prior * logpop, 12)
        order = np.lexsort((pop_rank, -score))
        unseen = order[available[order]]
        name = space if space in SHUFFLES else space + "_prior"
        lists[name] = with_fill(unseen)
        if space == "e5":
            best20 = unseen[:20]
    pop20 = pop_order[available[pop_order]][:20]
    for space in ("raw", "para", "qwen", "e5"):
        order = np.argsort(-np.round(sim[space][pop20], 12), kind="stable")
        lists["pop20_" + space] = with_fill(pop20[order])
    for space in ("raw", "para"):
        secondary = np.argsort(-np.round(sim[space][best20], 12), kind="stable")
        score = 1 / (11 + np.arange(len(best20))) + 0.5 / (10 + ranks(secondary))
        lists["e520_" + space] = with_fill(best20[np.argsort(-score, kind="stable")])
    return lists


def evaluate_window(cutoff, horizon, starter, encoder, tables, responses, package=None):
    assets, profiles, hist, truth, end, _ = starter.load_data(DATA, cutoff, horizon)
    users = starter.select_users(profiles, hist, "warm", 0, package / "users.txt" if package else None)
    ids = sorted(assets)
    index = {isin: i for i, isin in enumerate(ids)}
    pop = starter.popularity_scores(hist, assets)
    pop_order = np.array([index[i] for i in starter.order(pop)])
    pop_rank = ranks(pop_order)
    logpop = np.log1p([pop[i] for i in ids])
    spaces, coverage = spaces_for(assets, ids, tables, encoder, responses)
    # Empty truth contributes exactly zero for every ranking. Include every warm user in
    # denominators and bootstrap membership. Produce actual top tens for every package user.
    scored = users if package else [u for u in users if truth.get(u)]
    events = starter.scan_recent_events(DATA, cutoff, assets)
    rec = starter.recency_rankings({u: {"eligible_asset_ids": ids} for u in scored}, pop, events)
    memberships = {u: j for j, u in enumerate(users)}
    scores, package_lists = {}, {}
    for start in range(0, len(scored), 128):
        batch = scored[start:start+128]
        counts = np.zeros((len(batch), len(ids)))
        for row, u in enumerate(batch):
            for isin, count in hist[u].items():
                counts[row, index[isin]] = count
        sims = {}
        for name, matrix in spaces.items():
            dots = counts @ matrix
            norm = np.sqrt(np.maximum((counts * dots).sum(axis=1, keepdims=True), 0))
            sims[name] = np.divide(dots, norm, out=np.zeros_like(dots), where=norm > 0)
        for row, u in enumerate(batch):
            latest = rec[u]["latest_buy"]
            prefix = prefix_of(latest, hist[u])
            latest_idx = np.array([index[i] for i in latest])
            prefix_idx = np.array([index[i] for i in prefix], dtype=int)
            lists = rank_user({k: v[row] for k, v in sims.items()}, latest_idx, prefix_idx,
                              pop_order, pop_rank, logpop)
            if package:
                package_lists[u] = {}
            for name, top in lists.items():
                ranking = [ids[i] for i in top]
                if len(set(ranking)) != 10:
                    raise ValueError(f"Invalid ranking: {cutoff} {name}")
                if name not in scores:
                    scores[name] = np.zeros(len(users))
                scores[name][memberships[u]] = starter.ndcg10(ranking, truth.get(u, set()))
                if package:
                    package_lists[u][name] = ranking
    scores["mean_shuffle"] = np.mean([scores[m] for m in SHUFFLES], axis=0)
    public = {"cutoff": cutoff, "end_exclusive": end, "users": len(users),
              "buyers": sum(bool(truth.get(u)) for u in users), "coverage": coverage,
              "ndcg": {k: float(v.mean()) for k, v in scores.items()}}
    print(cutoff, horizon, "days", len(users), "users", public["buyers"], "buyers", flush=True)
    return public, users, scores, package_lists


def summarise(records, comparisons=CONTRASTS):
    # A whole customer's records carry the same bootstrap weight in every window.
    names = list(comparisons)
    union = sorted({u for _, users, _ in records for u in users})
    lookup = {u: i for i, u in enumerate(union)}
    mask = np.zeros((len(union), len(records)))
    delta = np.zeros((len(union), len(records), len(names)))
    for j, (_, users, scores) in enumerate(records):
        idx = [lookup[u] for u in users]
        mask[idx, j] = 1
        for k, (a, b) in enumerate(comparisons.values()):
            delta[idx, j, k] = scores[a] - scores[b]
    point = delta.sum(0) / mask.sum(0)[:, None]
    # Poisson cluster bootstrap with per-window Hájek normalization.
    rng = np.random.default_rng(4714)
    boots = []
    for _ in range(80):
        weights = rng.poisson(1, (50, len(union))).astype(float)
        numerator = (weights @ delta.reshape(len(union), -1)).reshape(50, len(records), -1)
        boots.append((numerator / (weights @ mask)[:, :, None]).mean(axis=1))
    samples = np.concatenate(boots)
    contrasts = {}
    for k, name in enumerate(names):
        ci = np.quantile(samples[:, k], [.0125, .025, .975, .9875])
        contrasts[name] = {"arms": comparisons[name], "delta": float(point[:, k].mean()),
                           "ci95": ci[[1, 2]].tolist(), "ci97.5": ci[[0, 3]].tolist(),
                           "per_window": point[:, k].tolist(),
                           "wins_user_windows": int((delta[:, :, k] > 1e-12).sum()),
                           "losses_user_windows": int((delta[:, :, k] < -1e-12).sum())}
    return {"unique_users": len(union), "user_windows": int(mask.sum()),
            "buyer_windows": sum(r["buyers"] for r, _, _ in records),
            "ndcg": {m: float(np.mean([s[m].mean() for _, _, s in records])) for m in records[0][2]},
            "contrasts": contrasts}


def verify_package(package, out, lists, public):
    protocol = json.loads((package / "protocol.json").read_text())
    if public["users"] != protocol["users"] or public["buyers"] != protocol["nonempty_truth"]:
        raise ValueError("Unexpected package cohort")
    evaluator, = package.glob("*_evaluate.py")
    verified = {}
    with tempfile.TemporaryDirectory() as tmp:
        for method in ("latest_buy", "qwen_prior", "e5_prior", "full_raw", "full_para",
                       "soft_para", "e520_para", *SHUFFLES):
            path = out / "predictions_soft_para.csv" if method == "soft_para" else Path(tmp) / "arm.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["method", "user_id", "rank", "ISIN"])
                for u, predictions in lists.items():
                    writer.writerows((method, u, rank, isin) for rank, isin in enumerate(predictions[method], 1))
            checked = json.loads(subprocess.check_output(
                [sys.executable, "-B", str(evaluator), "--data-dir", str(DATA), "--predictions", str(path)]))
            if abs(checked["metrics"]["ndcg_at_10"] - public["ndcg"][method]) > 1e-12:
                raise ValueError(f"Package evaluator disagrees for {method}")
            verified[method] = checked
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=FKN)
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((args.package / "protocol.json").read_text(encoding="utf-8"))
    for fn, digest in protocol["source_sha256"].items():
        if file_sha(DATA / fn) != digest:
            raise ValueError(f"Source checksum mismatch: {fn}")
    if file_sha(args.package / "users.txt") != protocol["users_sha256"]:
        raise ValueError("Package user list checksum mismatch")
    starter, encoder = hw3.load_starter(), hw3.load_course_encoder()
    tables, _ = load_tables(HW2_EMBED_DIR)
    responses = hw3.load_generations()
    if not responses:
        raise FileNotFoundError("Missing HW3 Qwen3-1.7B paraphrase cache")
    result = {"protocol_sha256": file_sha(HERE / "protocol.md"), "code_sha256": file_sha(Path(__file__)),
              "package": args.package.name, "package_protocol_sha256": file_sha(args.package / "protocol.json"),
              "source_sha256": protocol["source_sha256"], "cache_sha256": {
                  p.name: file_sha(p) for p in [*sorted(HW2_EMBED_DIR.glob("*.npy")),
                                                hw3.GEN_DIR / "generations.jsonl"]}, "windows": {}}
    for split, cutoffs in (("replay", TEST_CUTOFFS), ("additional", NEW), ("package", [protocol["cutoff"]])):
        records = []
        for cutoff in cutoffs:
            official = split == "package"
            row, users, scores, lists = evaluate_window(cutoff, protocol["horizon_days"] if official else 30,
                starter, encoder, tables, responses, args.package if official else None)
            records.append((row, users, scores))
            result["windows"].setdefault(split, []).append(row)
            if official:
                result["evaluator"] = verify_package(args.package, args.out, lists, row)
        result[split] = summarise(records)
        print(split, {k: round(result[split]["contrasts"][k]["delta"], 7) for k in CONTRASTS}, flush=True)
    previous = json.loads((hw3.OUT / "main/main_metrics.json").read_text())["splits"]["test"]["macro"]
    for ours, old in {"latest_buy":"latest_buy", "qwen_prior":"llm_blend", "shuffle_0":"shuffled_blend",
                      "e5_prior":"e5_blend"}.items():
        if abs(result["replay"]["ndcg"][ours] - previous[old]["all_warm"]) > 1e-12:
            raise ValueError(f"HW3 replay differs for {ours}")
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
