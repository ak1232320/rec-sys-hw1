#!/usr/bin/env python3
"""Evaluate the LLM refiner of the LR prefix (final project, Starchenko).

Arms (prefix order + the same popularity fill, cut to ten; starter nDCG@10, empty truth = 0):
  recency   latest_buy
  lr        Session 1 logistic regression
  llm_lr    Qwen3-32B-AWQ answer to the LR-ordered listing; an invalid answer keeps the LR order
Paired differences on labelled windows, 95% customer bootstrap. Behaviour over all calls:
valid answers, answers equal to the LR listing (copy), first asset kept.
Usage: python eval_lr_refine.py DATA_DIR DEV_DIR PAYLOADS_GZ RAW_JSONL OUT_JSON
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
REPO = S.parent.parent
sys.path.insert(0, str(REPO / 'hw-module-2-3' / 'starchenko' / 'experiments'))
from common_s3 import HORIZON_DAYS, K, load_starter  # noqa: E402
from llm_parse import parse_llm  # noqa: E402  (Session 2 strict parser)


def paired(rows, a, b, reps=2000, seed=0):
    by = {}
    for r in rows:
        s = by.setdefault(r['user_id'], [0.0, 0])
        s[0] += r['ndcg'][a] - r['ndcg'][b]
        s[1] += 1
    sums = np.array([v[0] for v in by.values()])
    cnt = np.array([v[1] for v in by.values()])
    pick = np.random.default_rng(seed).integers(0, len(sums), size=(reps, len(sums)))
    boots = np.sort(sums[pick].sum(1) / cnt[pick].sum(1))
    d = [r['ndcg'][a] - r['ndcg'][b] for r in rows]
    return {'mean_diff': float(np.mean(d)), 'better': sum(x > 1e-12 for x in d),
            'worse': sum(x < -1e-12 for x in d),
            'ci95': [float(boots[int(0.025 * reps)]), float(boots[int(0.975 * reps) - 1])]}


def main():
    data, dev, pay_path, raw_path, out = map(Path, sys.argv[1:6])
    starter = load_starter()
    listings = {}
    with gzip.open(pay_path, 'rt', encoding='utf-8') as f:
        for line in f:
            p = json.loads(line)
            listings[p['key']] = p['listings']['lr']
    raw = {json.loads(l)['key']: json.loads(l) for l in raw_path.read_text(encoding='utf-8').splitlines() if l}
    cutoffs = sorted({k.split('|')[0] for k in listings})
    partial = len(raw) < len(listings)
    if partial:
        # A run still in progress: evaluate only the customer-windows already answered. The payload
        # order follows the starter's hash order of customer ids, so this is a label-free subset.
        listings = {k: v for k, v in listings.items() if k in raw}
        print(f'PARTIAL: {len(listings)} answered windows', flush=True)
    windows = {}
    with gzip.open(dev / 'windows.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            w = json.loads(line)
            if w['cutoff'] in cutoffs:
                windows.setdefault(w['cutoff'], []).append(w)
    beh, rows, per = Counter(), [], {}
    for c in cutoffs:
        assets, _p, _h, truth, _e, _x = starter.load_data(data, c, HORIZON_DAYS)
        ids = set(assets)
        sums, n_w, n_l = Counter(), 0, 0
        for w in windows[c]:
            P, fill, key = w['prefix'], w['fill'], f"{c}|{w['user_id']}"
            if partial and key not in listings:
                continue
            n_w += 1
            lr = w.get('lr_prefix', P)
            orders = {'recency': P, 'lr': lr, 'llm_lr': lr}
            status = None
            if key in listings:
                if key not in raw:
                    raise SystemExit(f'missing answer {key}')
                lst = listings[key]
                alias = {f'A{k + 1}': i for k, i in enumerate(lst)}
                ordered, status = parse_llm(raw[key]['raw_text'], alias)
                beh['calls'] += 1
                beh['status:' + status] += 1
                if ordered is not None:
                    beh['valid'] += 1
                    beh['copy_lr'] += ordered == lst
                    beh['first_kept'] += ordered[0] == lst[0]
                    rest = [i for i in lr if i not in set(ordered)]
                    orders['llm_lr'] = ordered + rest
            rel = truth.get(w['user_id'], set()) & ids
            if not rel:
                continue
            n_l += 1
            nd = {a: starter.ndcg10((o + fill)[:K], rel) for a, o in orders.items()}
            for a, v in nd.items():
                sums[a] += v
            rows.append({'cutoff': c, 'user_id': w['user_id'], 'ndcg': nd, 'status': status,
                         'n_past': len(P)})
        per[c] = {'warm': n_w, 'labelled': n_l, 'all': {a: sums[a] / n_w for a in sums},
                  'nonempty': {a: sums[a] / n_l for a in sums}}
        print(c, n_w, n_l, {a: round(v, 5) for a, v in per[c]['all'].items()}, flush=True)
    NL = len(rows)
    res = {'cutoffs': cutoffs, 'per_cutoff': per,
           'macro_all': {a: sum(per[c]['all'][a] for c in cutoffs) / len(cutoffs) for a in ('recency', 'lr', 'llm_lr')},
           'labelled_mean': {a: sum(r['ndcg'][a] for r in rows) / NL for a in ('recency', 'lr', 'llm_lr')},
           'paired': {f'{a}-{b}': paired(rows, a, b) for a, b in
                      (('llm_lr', 'lr'), ('llm_lr', 'recency'), ('lr', 'recency'))},
           'over_10_past': {a: float(np.mean([r['ndcg'][a] for r in rows if r['n_past'] > 10] or [0]))
                            for a in ('recency', 'lr', 'llm_lr')},
           'behaviour': dict(beh)}
    out.write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps({k: res[k] for k in ('macro_all', 'labelled_mean', 'paired', 'over_10_past', 'behaviour')},
                     indent=1))


if __name__ == '__main__':
    main()
