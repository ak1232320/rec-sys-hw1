"""Failure analysis of the main arm (llm_blend) against the popularity fill on the test cutoffs.

Reads outputs/main/main_metrics.json (lambda*) and outputs/main/windows.jsonl, re-loads the
as-of data of each test cutoff with the unchanged starter, rebuilds the two fills for every
labelled window whose free slots differ, and reports:
  coverage      how often the fill can change anything, and how often it does
  wins/losses   what the new-to-user purchases gained or lost look like (category, popularity
                rank, issuer shared with a held asset)
  fill content  popularity rank and category of the assets each fill inserts
  lambda        the tuned lambda against the test-optimal one, per space
  examples      the largest wins and losses, with public asset names
Run (from hw-module-2-3/):  python src/diagnose.py      -> outputs/main/diagnose.json
"""
from __future__ import annotations

import json
from collections import Counter
from statistics import mean

import numpy as np

from common3 import DATA, HORIZON_DAYS, HW2_EMBED_DIR, OUT, TEST_CUTOFFS, load_starter
from embeddings import load_tables, vectors_for
from fill import DenseSpace, prefix_of
import run_main as rm


def issuer(row):
    words = row.get('assetName', '').split()
    return words[0].casefold() if words else ''


def main():
    metrics = json.loads((OUT / 'main' / 'main_metrics.json').read_text(encoding='utf-8'))
    lam = metrics['lambda_star']['llm_blend']
    lam_k = metrics['lambdas'].index(lam)
    windows = [json.loads(x) for x in (OUT / 'main' / 'windows.jsonl').read_text(encoding='utf-8').splitlines() if x]
    starter = load_starter()
    tables, _ = load_tables(HW2_EMBED_DIR)
    test = [w for w in windows if w['cutoff'] in TEST_CUTOFFS]
    cover = {'labelled_windows': len(test), 'with_free_slot': sum(w['free'] > 0 for w in test),
             'with_new': sum(bool(w['new']) for w in test),
             'with_new_and_free_slot': sum(bool(w['new']) and w['free'] > 0 for w in test),
             'list_differs_from_latest_buy': sum(not w['same']['llm'][lam_k] for w in test),
             'ndcg_differs_from_latest_buy': sum(abs(w['grid']['llm'][lam_k] - w['baseline']['latest_buy']) > 1e-12
                                                 for w in test)}
    gained, lost, fills, examples = [], [], {'pop_fill': [], 'llm_blend': []}, []
    for cutoff in TEST_CUTOFFS:
        assets, profiles, history, truth, _, _ = starter.load_data(DATA, cutoff, HORIZON_DAYS)
        warm = starter.select_users(profiles, history, 'warm', 0, None)
        by_hash = {rm.uhash(u): u for u in warm}
        ids = sorted(assets)
        index = {i: r for r, i in enumerate(ids)}
        pop = starter.popularity_scores(history, assets)
        pop_order = starter.order(pop)
        pop_rank = {i: r for r, i in enumerate(pop_order)}
        rank_arr = np.array([pop_rank[i] for i in ids])
        logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
        matrix = DenseSpace(vectors_for(assets, tables['llm_fill'])).matrix
        events = starter.scan_recent_events(DATA, cutoff, assets)
        for w in (w for w in test if w['cutoff'] == cutoff and not w['same']['llm'][lam_k]):
            uid = by_hash[w['u']]
            hist = history[uid]
            ctx = {uid: {'eligible_asset_ids': ids}}
            latest = starter.recency_rankings(ctx, pop, events)[uid]['latest_buy']
            prefix = prefix_of(latest, hist)
            weights = np.zeros(len(ids))
            for i, c in hist.items():
                weights[index[i]] += c
            p = weights @ matrix
            cos = matrix @ (p / np.linalg.norm(p))
            blend = rm.blend_fill(prefix, cos, logpop, rank_arr, ids, lam, index)
            pop_fill, blend_fill = latest[len(prefix):], blend[len(prefix):]
            fills['pop_fill'] += [pop_rank[i] for i in pop_fill]
            fills['llm_blend'] += [pop_rank[i] for i in blend_fill]
            held = {issuer(assets[i]) for i in hist}
            for isin in w['new']:
                rec = {'category': assets[isin].get('assetCategory', ''), 'pop_rank': pop_rank[isin],
                       'shares_issuer_with_held': issuer(assets[isin]) in held}
                if isin in blend_fill and isin not in pop_fill:
                    gained.append(rec)
                elif isin in pop_fill and isin not in blend_fill:
                    lost.append(rec)
            diff = w['grid']['llm'][lam_k] - w['baseline']['latest_buy']
            if abs(diff) > 1e-12:
                examples.append({'cutoff': cutoff, 'user': w['u'][:8], 'diff': diff, 'free': w['free'],
                                 'held': sorted(assets[i]['assetName'] for i in hist)[:4],
                                 'bought_new': [assets[i]['assetName'] for i in w['new']],
                                 'promoted': [assets[i]['assetName'] for i in blend_fill if i not in pop_fill][:3],
                                 'dropped': [assets[i]['assetName'] for i in pop_fill if i not in blend_fill][:3]})
        print(cutoff, 'done', flush=True)

    def describe(recs):
        return {'n': len(recs), 'category': dict(Counter(r['category'] for r in recs).most_common()),
                'mean_pop_rank': mean(r['pop_rank'] for r in recs) if recs else None,
                'median_pop_rank': float(np.median([r['pop_rank'] for r in recs])) if recs else None,
                'share_issuer_with_held': mean(r['shares_issuer_with_held'] for r in recs) if recs else None}

    curves = metrics['lambda_curves_all_warm_macro']
    lam_table = {s: {'tuned_lambda': metrics['lambdas'][max(range(len(c['tune'])), key=lambda k: (round(c['tune'][k], 12), -k))],
                     'test_optimal_lambda': metrics['lambdas'][int(np.argmax(c['test']))],
                     'test_at_tuned': c['test'][max(range(len(c['tune'])), key=lambda k: (round(c['tune'][k], 12), -k))],
                     'test_at_optimal': max(c['test']), 'test_at_zero': c['test'][0]}
                 for s, c in curves.items()}
    examples.sort(key=lambda e: e['diff'])
    result = {'lambda': lam, 'coverage_test': cover,
              'new_purchases_gained_by_blend': describe(gained),
              'new_purchases_lost_by_blend': describe(lost),
              'fill_mean_pop_rank_in_changed_windows': {k: mean(v) for k, v in fills.items() if v},
              'lambda_transfer': lam_table,
              'worst_examples': examples[:3], 'best_examples': examples[-3:][::-1]}
    (OUT / 'main' / 'diagnose.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n',
                                               encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if 'examples' not in k}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
