#!/usr/bin/env python3
"""Build past-only inputs for the Session 3 development protocol (no labels are read).

For each of the nine cutoffs and every warm as-of customer of the starter:
  prefix  P  own eligible past Buy assets, most recent Buy first (the latest_buy prefix)
  fill       never-bought eligible assets in the starter's popularity order (first ten)
  lr_prefix  P reordered by the Session 1 logistic regression (trained on 2019-03 ... 2020-06
             windows, labels end by 2020-07-01, before the first dev cutoff)
  payload    as-of facts for the prompt (customers with >= 2 past assets only)
  listings   the order in which each prompt variant lists the assets (isin, perm1..perm3)
latest_buy is rebuilt from P and checked against starter.recency_rankings for every user.

Usage: python build_dev.py DATA_DIR OUT_DIR
Writes OUT_DIR/windows.jsonl.gz (evaluation side), OUT_DIR/payloads.jsonl.gz (GPU side),
OUT_DIR/build_summary.json.
"""
import gzip
import json
import math
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

from common_s3 import (DEMO_CUTOFF, DEMO_USERS, DEV_CUTOFFS, HORIZON_DAYS, K, load_starter,
                       protocol_hash)
from prompt_format import LISTINGS, MAX_PROMPT_ASSETS, listing
from pilot_gate import TRAIN_ONLY, fit_lr, load_all          # Session 1 code, unchanged
from pilot_prefix_lr import build as build_train_windows     # Session 1 code, unchanged

MISSING = ('', 'Not_Available', 'nan')


def val(row, key):
    v = (row.get(key) or '').strip()
    return 'unknown' if v in MISSING else v


def lr_features(P, buys, sells, pop, assets, cut):
    """Exactly the features of lr_control.py (Session 2) for one user's prefix."""
    days = lambda d: (cut - date.fromisoformat(d)).days
    user_last = max(b[-1] for b in buys.values())
    out = []
    for rank, i in enumerate(P):
        b = buys[i]
        n = len(b)
        span = days(b[0]) - days(b[-1])
        out.append({'log_days_since_last': math.log1p(days(b[-1])),
                    'log_buy_count': math.log1p(n),
                    'log_days_since_first': math.log1p(days(b[0])),
                    'log_recency_rank': math.log1p(rank),
                    'log_mean_gap': math.log1p(span / (n - 1)) if n > 1 else 0.0,
                    'single_buy': 1.0 if n == 1 else 0.0,
                    'sold_after_last_buy': 1.0 if sells.get(i, [''])[-1] > b[-1] else 0.0,
                    'log_user_days_since_any_buy': math.log1p(days(user_last)),
                    'log_user_distinct': math.log1p(len(P)),
                    'log_asset_popularity': math.log1p(pop[i]),
                    f'cat={assets[i]["assetCategory"]}': 1.0})
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    data_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    starter = load_starter()

    t0 = time.time()
    raw = load_all(data_dir)
    X, y = [], []
    for c in TRAIN_ONLY:
        for _u, P, feats, t, _F in build_train_windows(c, raw):
            for i, f in zip(P, feats):
                X.append(f)
                y.append(1 if i in t else 0)
    predict, weights = fit_lr(X, y, iters=150)
    del raw
    lr_fit_seconds = time.time() - t0

    summary = {'cutoffs': {}, 'lr': {'train_cutoffs': TRAIN_ONLY, 'train_pairs': len(X),
                                     'fit_seconds_incl_data_load': round(lr_fit_seconds, 1),
                                     'weights_standardized': {k: round(v, 3) for k, v in sorted(
                                         weights.items(), key=lambda p: -abs(p[1]))}}}
    win_f = gzip.open(out_dir / 'windows.jsonl.gz', 'wt', encoding='utf-8')
    pay_f = gzip.open(out_dir / 'payloads.jsonl.gz', 'wt', encoding='utf-8')
    for cutoff in DEV_CUTOFFS:
        t1 = time.time()
        # load_data also returns the label sets; they are discarded here on purpose.
        assets, profiles, history, _labels_not_used, end, _excl = starter.load_data(
            data_dir, cutoff, HORIZON_DAYS)
        del _labels_not_used
        warm = starter.select_users(profiles, history, 'warm', 0, None)
        demo = set(starter.select_users(profiles, history, 'warm', DEMO_USERS, None)) \
            if cutoff == DEMO_CUTOFF else set()
        pop = starter.popularity_scores(history, assets)
        pop_order = starter.order({i: pop[i] for i in assets})
        events = starter.scan_recent_events(data_dir, cutoff, assets)
        assert all(e[0] < cutoff for evs in events.values() for e in evs)
        ids = sorted(assets)
        recent = starter.recency_rankings({u: {'eligible_asset_ids': ids} for u in warm},
                                          pop, events)
        cut = date.fromisoformat(cutoff)
        sizes, n_prompts, lr_differs, max_shown = Counter(), 0, 0, 0
        for uid in warm:
            buys, sells = {}, {}
            for d, isin, kind in sorted(events.get(uid, ())):
                (buys if kind == 'Buy' else sells).setdefault(isin, []).append(d)
            P = sorted(buys, key=lambda i: (-date.fromisoformat(buys[i][-1]).toordinal(), i))
            Pset = set(P)
            fill = [i for i in pop_order if i not in Pset][:K]
            if (P + fill)[:K] != recent[uid]['latest_buy']:
                raise AssertionError(f'{cutoff} {uid}: latest_buy mismatch')
            sizes[min(len(P), 31)] += 1
            row = {'cutoff': cutoff, 'user_id': uid, 'demo': uid in demo, 'prefix': P,
                   'fill': fill}
            if len(P) >= 2:
                probs = {i: predict(f) for i, f in
                         zip(P, lr_features(P, buys, sells, pop, assets, cut))}
                row['lr_prefix'] = sorted(P, key=lambda i: (-probs[i], P.index(i)))
                lr_differs += row['lr_prefix'] != P
                shown = P[:MAX_PROMPT_ASSETS]
                max_shown = max(max_shown, len(shown))
                prof = starter.profile_context(profiles[uid])
                facts = {}
                for isin in shown:
                    r, b = assets[isin], buys[isin]
                    facts[isin] = {
                        'name': val(r, 'assetName'), 'category': val(r, 'assetCategory'),
                        'subcategory': val(r, 'assetSubCategory'), 'sector': val(r, 'sector'),
                        'industry': val(r, 'industry'), 'market': val(r, 'marketID'),
                        'buy_count': len(b), 'first_buy': b[0], 'last_buy': b[-1],
                        'days_since_last_buy': (cut - date.fromisoformat(b[-1])).days,
                        'recent_buy_dates_oldest_first': b[-10:],
                        'last_sell': sells.get(isin, [None])[-1]}
                payload = {'cutoff': cutoff,
                           'customer_profile': {
                               k: f"{prof[k]['value'] or 'unknown'} ({prof[k]['status']})"
                               for k in ('customerType', 'riskLevel', 'investmentCapacity')},
                           'facts': facts}
                lst = {name: listing(shown, name, cutoff, uid) for name in LISTINGS}
                row['listings'] = lst
                pay_f.write(json.dumps({'key': f'{cutoff}|{uid}', 'payload': payload,
                                        'listings': lst}, ensure_ascii=False) + '\n')
                n_prompts += 1
            win_f.write(json.dumps(row) + '\n')
        summary['cutoffs'][cutoff] = {
            'end_exclusive': end, 'eligible_assets': len(assets), 'warm_users': len(warm),
            'users_with_prompt (>=2 past assets)': n_prompts,
            'users_with_1_past_asset': sizes[1],
            'users_with_more_than_10_past_assets': sum(v for s, v in sizes.items() if s > 10),
            'users_with_more_than_30_past_assets': sizes[31],
            'max_assets_shown': max_shown,
            'lr_order_differs_from_recency': lr_differs,
            'latest_buy_equal_starter': len(warm),
            'protocol_hash_all_warm_all_candidates': protocol_hash(
                data_dir, cutoff, warm, assets, end, candidate_count=len(assets)),
            'seconds': round(time.time() - t1, 1)}
        if demo:
            demo_list = starter.select_users(profiles, history, 'warm', DEMO_USERS, None)
            summary['demo_100'] = {
                'cutoff': cutoff, 'users': len(demo_list),
                'protocol_hash_767': protocol_hash(data_dir, cutoff, demo_list, assets, end),
                'protocol_hash_50': protocol_hash(data_dir, cutoff, demo_list, assets, end, 50)}
        print(cutoff, summary['cutoffs'][cutoff], flush=True)
    win_f.close()
    pay_f.close()
    summary['total_seconds'] = round(time.time() - t0, 1)
    (out_dir / 'build_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'cutoffs'}, indent=1))


if __name__ == '__main__':
    main()
