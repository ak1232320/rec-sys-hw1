"""Distinguish generated card content from an edit mask or template layout."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from run import DATA, HERE, file_sha, gram, hw3, summarise, text_sha

DATES = ("2021-05-01", "2021-07-01", "2021-08-01", "2022-01-01", "2022-04-01", "2022-07-01")
COMPARE = {"qwen_vs_mask_template": ("qwen", "mask_template"), "qwen_vs_raw": ("qwen", "raw"),
           "qwen_vs_template": ("qwen", "template"), "qwen_vs_category_shuffle": ("qwen", "shuffled"),
           "mask_template_vs_raw": ("mask_template", "raw"), "qwen_vs_identity": ("qwen", "identity")}


def asof_views(assets, ids, encoder, responses):
    raw, qwen, template, mask = {}, {}, {}, {}
    changed = defaultdict(list)
    for i in ids:
        raw[i] = encoder.source_text(assets[i])
        fields = json.loads(raw[i])
        answer = responses.get(text_sha(encoder.paraphrase_prompt(raw[i])), "").strip()
        qwen[i] = answer if answer and len(answer.split()) <= 40 else raw[i]
        template[i] = ". ".join(k.capitalize() + ": " + fields[k] for k in
                                ("name", "category", "subcategory", "sector", "industry", "market")
                                if fields[k] != "unknown") or "unknown"
        mask[i] = raw[i] if qwen[i] == raw[i] else template[i]
        if qwen[i] != raw[i]:
            changed[fields["category"]].append(i)
    rng = np.random.default_rng(0)
    shuffled = qwen.copy()
    for category in sorted(changed):
        group = changed[category]
        shuffled.update((i, qwen[group[j]]) for i, j in zip(group, rng.permutation(len(group))))
    original = gram(hw3.dense(encoder.tfidf(raw), ids))
    views = {"raw": original, "identity": (original + np.eye(len(ids))) / 2}
    for name, docs in (("qwen", qwen), ("template", template), ("mask_template", mask), ("shuffled", shuffled)):
        views[name] = (original + gram(hw3.dense(encoder.tfidf(docs), ids))) / 2
    return views, {k: len(v) for k, v in changed.items()}


def evaluate(cutoff, starter, encoder, responses):
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, cutoff, 30)
    ids = sorted(assets)
    index = {i: j for j, i in enumerate(ids)}
    users = starter.select_users(profiles, history, "warm", 0, None)
    eligible, changed = asof_views(assets, ids, encoder, responses)
    scored = [(j, u) for j, u in enumerate(users) if truth.get(u)]
    scores = {name: np.zeros(len(users)) for name in eligible}
    repeat_credit = {name: np.zeros(len(users)) for name in eligible}
    discounts = 1 / np.log2(np.arange(2, 12))
    ideal = np.cumsum(discounts)
    for start in range(0, len(scored), 128):
        batch = scored[start:start+128]
        counts = np.zeros((len(batch), len(ids)))
        for j, (_, u) in enumerate(batch):
            for i, n in history[u].items():
                counts[j, index[i]] = n
        for name, matrix in eligible.items():
            dots = counts @ matrix
            norm = np.sqrt(np.maximum((counts * dots).sum(axis=1, keepdims=True), 0))
            sims = np.divide(dots, norm, out=np.zeros_like(dots), where=norm > 0)
            top = np.argsort(-np.round(sims, 12), axis=1, kind="stable")[:, :10]
            for pairs, order in zip(batch, top):
                j, u = pairs
                ranking = [ids[i] for i in order]
                scores[name][j] = starter.ndcg10(ranking, truth[u])
                repeat_gain = sum(d for d, i in zip(discounts, ranking) if i in history[u] and i in truth[u])
                repeat_credit[name][j] = repeat_gain / ideal[min(10, len(truth[u])) - 1]
    public = {"cutoff": cutoff, "end_exclusive": end, "users": len(users), "buyers": len(scored),
              "assets": len(ids), "changed_by_category": changed,
              "ndcg": {k: float(v.mean()) for k, v in scores.items()},
              "repeat_credit": {k: float(v.mean()) for k, v in repeat_credit.items()}}
    credits = {part + "_" + method: values for method in scores for part, values in
               (("repeat", repeat_credit[method]), ("new", scores[method] - repeat_credit[method]))}
    return (public, users, scores), (public, users, credits)


def main():
    starter, encoder = hw3.load_starter(), hw3.load_course_encoder()
    responses = hw3.load_generations()
    records, split_credit = [], []
    for cutoff in DATES:
        record, credit = evaluate(cutoff, starter, encoder, responses)
        print(cutoff, record[0]["ndcg"], flush=True)
        records.append(record)
        split_credit.append(credit)
    components = {p + "_" + key: (p + "_" + first, p + "_" + second)
                  for key, (first, second) in COMPARE.items() for p in ("repeat", "new")}
    output = {"code_sha256": file_sha(Path(__file__)), "protocol_sha256": file_sha(HERE / "card_controls.md"),
              "windows": [r[0] for r in records], "summary": summarise(records, COMPARE),
              "credit_decomposition": summarise(split_credit, components)}
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs/card_controls.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
