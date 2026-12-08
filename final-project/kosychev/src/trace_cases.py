"""Trace the users whose nDCG@10 differs between my fill arms on an official package (failure analysis).

Reads outputs/<package>/predictions_all_methods.csv and the package's frozen protocol, rebuilds the
truth with the package starter, and for every user where any fill arm differs from latest_buy prints
the purchased assets, their popularity rank and their rank under each arm.
Run (from the repo root):
  python final-project/kosychev/src/trace_cases.py --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
Output: outputs/<package>/trace_cases.json (customer IDs truncated to 8 characters)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from official_run import DATA, load_module

ARMS = ('latest_buy', 'llm_fill', 'llm_blend', 'shuffled_blend', 'e5_blend', 'tfidf_blend', 'para_blend', 'llmrec_encoder')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    args = parser.parse_args()
    pkg = args.package.resolve()
    out = Path(__file__).resolve().parents[1] / 'outputs' / pkg.name
    protocol = json.loads((pkg / 'protocol.json').read_text(encoding='utf-8'))
    starter = load_module('package_starter', pkg / 'far_trans_starter' / 'starter.py')
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, protocol['cutoff'], protocol['horizon_days'])
    pop = starter.popularity_scores(history, assets)
    pop_rank = {i: r + 1 for r, i in enumerate(starter.order(pop))}
    lists = defaultdict(dict)
    with (out / 'predictions_all_methods.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['method'] in ARMS:
                lists[row['user_id']].setdefault(row['method'], []).append(row['ISIN'])
    cases = []
    for user, by_arm in lists.items():
        relevant = truth.get(user, set())
        if not relevant:
            continue
        scores = {a: starter.ndcg10(by_arm[a], relevant) for a in ARMS}
        if all(abs(scores[a] - scores['latest_buy']) < 1e-12 for a in ARMS if a != 'llmrec_encoder'):
            continue
        cases.append({'user': user[:8], 'held': {assets[i]['assetName']: c for i, c in history[user].items()},
                      'free_slots': 10 - min(10, len(history[user])),
                      'bought': [{'name': assets[i]['assetName'], 'category': assets[i].get('assetCategory'),
                                  'new_to_user': i not in history[user], 'popularity_rank': pop_rank[i],
                                  'rank_in': {a: (by_arm[a].index(i) + 1 if i in by_arm[a] else None) for a in ARMS}}
                                 for i in sorted(relevant)],
                      'ndcg': {a: round(v, 4) for a, v in scores.items()}})
    (out / 'trace_cases.json').write_text(json.dumps(cases, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(cases, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
