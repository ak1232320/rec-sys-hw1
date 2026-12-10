"""Extract one favourable and one unfavourable card-retrieval example for the defence."""
import json
from collections import Counter

import numpy as np

from run import DATA, HERE, HW2_EMBED_DIR, NEW, hw3, load_tables, spaces_for, text_sha


def main():
    cutoff = NEW[-1]
    starter, encoder = hw3.load_starter(), hw3.load_course_encoder()
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, cutoff, 30)
    ids = sorted(assets)
    index = {isin: i for i, isin in enumerate(ids)}
    users = starter.select_users(profiles, history, "warm", 0, None)
    responses = hw3.load_generations()
    spaces, _ = spaces_for(assets, ids, load_tables(HW2_EMBED_DIR)[0], encoder, responses)

    def card(isin):
        original = encoder.source_text(assets[isin])
        return {"isin": isin, "raw_fields": json.loads(original),
                "cached_response": responses.get(text_sha(encoder.paraphrase_prompt(original)))}

    cases, priority, changes = {}, {}, Counter()
    # Prefer a top-ten crossing, a new asset, a rewritten target or history,
    # then the shortest history. Customer ID resolves remaining ties.
    for user in sorted(users):
        previously = history[user]
        target = truth.get(user, set())
        if len(target) != 1:
            continue
        bought, = target
        prev = list(previously)
        counts = np.array([previously[i] for i in prev])
        owned_indices = [index[i] for i in prev]
        results = {}
        for method in ("raw", "para"):
            dots = counts @ spaces[method][owned_indices]
            norm = np.sqrt(max(float(counts @ dots[owned_indices]), 0))
            sim = np.divide(dots, norm) if norm else np.zeros_like(dots)
            order = np.argsort(-np.round(sim, 12), kind="stable")
            rank = int(np.nonzero(order == index[bought])[0][0] + 1)
            results[method] = {"target_rank": rank, "first_ten": [ids[j] for j in order[:10]]}
        raw, generated = (results[m]["target_rank"] for m in ("raw", "para"))
        if raw == generated or min(raw, generated) > 10:
            continue
        side = "improves" if generated < raw else "worsens"
        repeat = bought in previously
        changes[("repeat_" if repeat else "new_") + side] += 1
        visible_edit = any((txt := responses.get(text_sha(encoder.paraphrase_prompt(src)))) and txt != src
                           for src in (encoder.source_text(assets[i]) for i in [bought, *prev]))
        key = (max(raw, generated) <= 10, repeat, not visible_edit, len(previously), user)
        if side not in cases or key < priority[side]:
            priority[side] = key
            cases[side] = {"pseudonymous_user": user, "history": [{"buys": previously[i], **card(i)} for i in prev],
                           "repeat": repeat, "purchased": card(bought), "rankings": results}
    result = {"cutoff": cutoff, "end_exclusive": end, "single_target_changes": changes, "examples": cases}
    if len(cases) != 2:
        raise ValueError("No examples for both directions under the fixed criteria")
    (HERE / "outputs/examples.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
