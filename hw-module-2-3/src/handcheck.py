"""Print everything needed to re-check one llm_blend win by hand (for manual/CHECKLIST.md).

Picks the first test window (by cutoff, then hashed id) where llm_blend beats the popularity
fill and the customer holds at most three assets, rebuilds both lists, and prints the history,
the two fills, the purchase, and for every asset that differs: cosine, buyers, log(1 + buyers)
and the blend score. Output: manual/handcheck.json (customer ID included, for filtering the CSV).
Run (from hw-module-2-3/):  python src/handcheck.py
"""
from __future__ import annotations

import csv
import json
import math

import numpy as np

from common3 import DATA, HORIZON_DAYS, HW2_EMBED_DIR, OUT, ROOT, TEST_CUTOFFS, load_starter
from embeddings import load_tables, vectors_for
from fill import DenseSpace, prefix_of
import run_main as rm


def main():
    metrics = json.loads((OUT / 'main' / 'main_metrics.json').read_text(encoding='utf-8'))
    lam = metrics['lambda_star']['llm_blend']
    k = metrics['lambdas'].index(lam)
    windows = [json.loads(x) for x in (OUT / 'main' / 'windows.jsonl').read_text(encoding='utf-8').splitlines() if x]
    pick = next(w for w in sorted(windows, key=lambda w: (w['cutoff'], w['u']))
                if w['cutoff'] in TEST_CUTOFFS and w['hist'] <= 3
                and w['grid']['llm'][k] > w['baseline']['latest_buy'] + 1e-12)
    starter = load_starter()
    cutoff = pick['cutoff']
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, cutoff, HORIZON_DAYS)
    uid = next(u for u in starter.select_users(profiles, history, 'warm', 0, None) if rm.uhash(u) == pick['u'])
    ids = sorted(assets)
    index = {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    pop_rank = {i: r for r, i in enumerate(starter.order(pop))}
    rank_arr = np.array([pop_rank[i] for i in ids])
    logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
    tables, _ = load_tables(HW2_EMBED_DIR)
    matrix = DenseSpace(vectors_for(assets, tables['llm_fill'])).matrix
    events = starter.scan_recent_events(DATA, cutoff, assets)
    latest = starter.recency_rankings({uid: {'eligible_asset_ids': ids}}, pop, events)[uid]['latest_buy']
    hist = history[uid]
    prefix = prefix_of(latest, hist)
    w = np.zeros(len(ids))
    for i, c in hist.items():
        w[index[i]] += c
    p = w @ matrix
    cos = matrix @ (p / np.linalg.norm(p))
    blend = rm.blend_fill(prefix, cos, logpop, rank_arr, ids, lam, index)
    relevant = truth.get(uid, set()) & set(ids)

    def info(i):
        c = float(cos[index[i]])
        return {'isin': i, 'name': assets[i]['assetName'], 'category': assets[i].get('assetCategory'),
                'cosine': round(c, 6), 'buyers_before_cutoff': pop[i], 'log1p_buyers': round(math.log1p(pop[i]), 6),
                'score = cosine + lambda*log1p': round(c + lam * math.log1p(pop[i]), 6),
                'popularity_rank_0_based': pop_rank[i]}

    with (DATA / 'transactions.csv').open(encoding='utf-8-sig', newline='') as stream:
        tx = [r for r in csv.DictReader(stream) if r['customerID'] == uid]
    out = {'customer_id': uid, 'cutoff': cutoff, 'window_end_exclusive': end, 'lambda_star': lam,
           'history_buy_counts': {i: {'count': c, 'name': assets[i]['assetName']} for i, c in hist.items()},
           'prefix': prefix,
           'latest_buy_list': latest, 'llm_blend_list': blend,
           'relevant_in_window': sorted(relevant),
           'ndcg_latest_buy': starter.ndcg10(latest, relevant), 'ndcg_llm_blend': starter.ndcg10(blend, relevant),
           'assets_only_in_latest_buy': [info(i) for i in latest if i not in blend],
           'assets_only_in_llm_blend': [info(i) for i in blend if i not in latest],
           'customer_transactions_raw': [{k: r[k] for k in ('timestamp', 'ISIN', 'transactionType', 'transactionID')}
                                         for r in sorted(tx, key=lambda r: r['timestamp'])]}
    path = ROOT / 'manual' / 'handcheck.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
