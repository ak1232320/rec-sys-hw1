#!/usr/bin/env python3
"""Evaluate every prefix arm on the development protocol and on the HW2 teaching sample.

Arms (all keep the latest_buy structure: own past assets first, then the same popularity fill)
  recency         most recent Buy first (= latest_buy)
  lr              Session 1 logistic regression on as-of facts
  list_<L>        the order in which prompt variant L lists the assets, no model
  llm_<L>         Qwen3-1.7B answer to prompt variant L (strict parser; invalid -> recency)
for L in isin, perm1, perm2, perm3, plus the starter's four baselines.
Labels are loaded here only. nDCG@10 is the starter's function; user-windows with no
future purchase count as zero. Primary: mean over all warm user-windows of the nine cutoffs.

Usage: python evaluate_dev.py DATA_DIR DEV_DIR RAW_DIR OUT_JSON
"""
import gzip
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from common_s3 import DEMO_CUTOFF, DEV_CUTOFFS, HORIZON_DAYS, K, TEAM_TEST_CUTOFFS, load_starter
from llm_parse import parse_llm                       # Session 2 parser, unchanged
from prompt_format import LISTINGS

PREFIX_ARMS = ['recency', 'lr'] + [f'{p}_{L}' for L in LISTINGS for p in ('list', 'llm')]
BASELINES = ['popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell']
PAIRS = ([('llm_isin', 'list_isin'), ('llm_isin', 'recency'), ('llm_isin', 'lr'),
          ('lr', 'recency'), ('list_isin', 'recency')]
         + [(f'llm_{L}', f'list_{L}') for L in LISTINGS[1:]]
         + [(f'llm_{L}', 'llm_isin') for L in LISTINGS[1:]]
         + [(f'list_{L}', 'recency') for L in LISTINGS[1:]]
         + [(f'llm_{L}', 'recency') for L in LISTINGS[1:]])


def jl(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def kendall(a, b):
    """Kendall tau between two orders of the same items (1 = identical)."""
    pos = {x: k for k, x in enumerate(b)}
    seq = [pos[x] for x in a]
    n = len(seq)
    if n < 2:
        return 1.0
    conc = sum(1 if seq[i] < seq[j] else -1 for i in range(n) for j in range(i + 1, n))
    return conc / (n * (n - 1) / 2)


def bucket(n):
    return '2' if n == 2 else '3-5' if n <= 5 else '6-10' if n <= 10 else '11-30' if n <= 30 else '>30'


def clustered_ci(diffs, clusters, n_total, reps=2000, seed=0):
    """Customer-clustered bootstrap of the mean difference per labelled user-window."""
    sums, counts = defaultdict(float), Counter()
    for d, c in zip(diffs, clusters):
        sums[c] += d
        counts[c] += 1
    keys = list(sums)
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        s = n = 0
        for _k in range(len(keys)):
            c = keys[rng.randrange(len(keys))]
            s += sums[c]
            n += counts[c]
        stats.append(s / n)
    stats.sort()
    return [stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    data_dir, dev_dir, raw_dir, out_path = map(Path, sys.argv[1:5])
    t0 = time.time()
    starter = load_starter()
    build = json.loads((dev_dir / 'build_summary.json').read_text(encoding='utf-8'))
    raw = {}
    for L in LISTINGS:
        for name in (f'raw_{L}.jsonl', f'raw_{L}.jsonl.gz'):
            if (raw_dir / name).exists():
                raw[L] = {r['key']: r for r in jl(raw_dir / name)}
                break
    expected = sum(c['users_with_prompt (>=2 past assets)'] for c in build['cutoffs'].values())
    listings_run = [L for L in LISTINGS if L in raw and len(raw[L]) == expected]
    print('complete listings:', listings_run, {L: len(v) for L, v in raw.items()}, flush=True)
    arms = ['recency', 'lr'] + [f'{p}_{L}' for L in listings_run for p in ('list', 'llm')]
    windows = defaultdict(list)
    for r in jl(dev_dir / 'windows.jsonl.gz'):
        windows[r['cutoff']].append(r)

    beh = {L: defaultdict(Counter) for L in listings_run}       # behaviour, label-free
    tau_sum = {L: Counter() for L in listings_run}
    cross = Counter()
    cross_tau = []
    per_cutoff, rows, examples = {}, [], defaultdict(list)
    demo_rows = []
    for cutoff in DEV_CUTOFFS:
        assets, profiles, history, truth, end, _ = starter.load_data(data_dir, cutoff, HORIZON_DAYS)
        ids = set(assets)
        ws = windows[cutoff]
        labelled = [w for w in ws if truth.get(w['user_id'], set()) & ids]
        # starter baselines for labelled users (all other user-windows score zero everywhere)
        features = {i: starter.tokens(r) for i, r in assets.items()}
        pop = starter.popularity_scores(history, assets)
        lab_ids = [w['user_id'] for w in labelled]
        ctx, base = starter.contexts_for(lab_ids, assets, profiles, history, features, pop,
                                         cutoff, 50, False)
        events = starter.scan_recent_events(data_dir, cutoff, assets)
        recent = starter.recency_rankings(ctx, pop, events)
        lab_set = set(lab_ids)
        sums = {a: 0.0 for a in arms + BASELINES}
        for w in ws:
            uid, P, fill = w['user_id'], w['prefix'], w['fill']
            key = f'{cutoff}|{uid}'
            orders = {'recency': P, 'lr': w.get('lr_prefix', P)}
            status = {}
            if len(P) >= 2:
                shown_set = set(w['listings']['isin'])
                rest = [i for i in P if i not in shown_set]
                lr_shown = [i for i in orders['lr'] if i in shown_set]
                rec_shown = [i for i in P if i in shown_set]
                isin_orders = {}
                for L in listings_run:
                    lst = w['listings'][L]
                    alias = {f'A{k + 1}': isin for k, isin in enumerate(lst)}
                    orders[f'list_{L}'] = lst + rest
                    r = raw[L][key]
                    ordered, st = parse_llm(r['raw_text'], alias)
                    if r.get('finish_reason') == 'length' and ordered is None:
                        st = 'truncated_' + st
                    status[L] = st
                    b = beh[L]
                    b['status'][st] += 1
                    b['size_calls'][bucket(len(lst))] += 1
                    if ordered is None:
                        orders[f'llm_{L}'] = P
                        continue
                    isin_orders[L] = ordered
                    orders[f'llm_{L}'] = ordered + rest
                    echo = ordered == lst
                    b['valid'][bucket(len(lst))] += 1
                    b['echo'][bucket(len(lst))] += echo
                    b['equal_recency'][bucket(len(lst))] += ordered == rec_shown
                    b['equal_lr'][bucket(len(lst))] += ordered == lr_shown
                    b['top1_first_listed']['all'] += ordered[0] == lst[0]
                    b['top1_most_recent']['all'] += ordered[0] == rec_shown[0]
                    b['top1_lr']['all'] += ordered[0] == lr_shown[0]
                    tau_sum[L]['listing'] += kendall(ordered, lst)
                    tau_sum[L]['recency'] += kendall(ordered, rec_shown)
                    tau_sum[L]['lr'] += kendall(ordered, lr_shown)
                    tau_sum[L]['listing_vs_recency'] += kendall(lst, rec_shown)
                    tau_sum[L]['n'] += 1
                    if len(examples[f'echo_{L}']) < 2 and echo and len(lst) >= 5:
                        examples[f'echo_{L}'].append({'key': key, 'n_assets': len(lst),
                                                      'raw_text': r['raw_text'][:200]})
                    if not echo and len(examples[f'non_echo_{L}']) < 2 and len(lst) >= 4:
                        examples[f'non_echo_{L}'].append({'key': key, 'n_assets': len(lst),
                                                          'raw_text': r['raw_text'][:200]})
                if len(isin_orders) == len(listings_run) and len(listings_run) > 1:
                    vals = list(isin_orders.values())
                    cross['users'] += 1
                    cross['identical_all'] += all(v == vals[0] for v in vals)
                    cross['top1_same_all'] += all(v[0] == vals[0][0] for v in vals)
                    for i in range(len(vals)):
                        for j in range(i + 1, len(vals)):
                            cross_tau.append(kendall(vals[i], vals[j]))
                for L, st in status.items():
                    if st != 'ok' and len(examples[f'invalid_{L}']) < 3:
                        examples[f'invalid_{L}'].append(
                            {'key': key, 'status': st, 'n_assets': len(w['listings'][L]),
                             'raw_text': raw[L][key]['raw_text'][:240]})
            else:
                for a in arms[2:]:
                    orders[a] = P
            if uid not in lab_set:
                if w['demo']:
                    demo_rows.append({'labelled': False, 'ndcg': {a: 0.0 for a in arms + BASELINES}})
                continue
            rel = truth[uid] & ids
            nd, lists = {}, {}
            for a in arms:
                ranking = (orders[a] + fill)[:K]
                starter.validate_ranking(ranking, sorted(ids))
                lists[a] = ranking
                nd[a] = starter.ndcg10(ranking, rel)
            if lists['recency'] != recent[uid]['latest_buy']:
                raise AssertionError(f'{key}: recency arm != starter latest_buy')
            for b_name, ranking in (('popularity', base[uid]['popularity']),
                                    ('cbf', base[uid]['cbf']),
                                    ('latest_buy', recent[uid]['latest_buy']),
                                    ('latest_buy_or_sell', recent[uid]['latest_buy_or_sell'])):
                nd[b_name] = starter.ndcg10(ranking, rel)
            for a in nd:
                sums[a] += nd[a]
            row = {'cutoff': cutoff, 'user_id': uid, 'n_past': len(P), 'n_rel': len(rel),
                   'new': bool(rel - set(P)), 'repeat': bool(rel & set(P)),
                   'ndcg': nd, 'status': status,
                   'changed': {a: lists[a] != lists['recency'] for a in arms}}
            rows.append(row)
            if w['demo']:
                demo_rows.append({'labelled': True, 'ndcg': nd, 'user_id': uid,
                                  'status': status, 'lists': lists, 'relevant': sorted(rel)})
        n_w, n_l = len(ws), len(labelled)
        per_cutoff[cutoff] = {'warm_user_windows': n_w, 'labelled_user_windows': n_l,
                              'all': {a: sums[a] / n_w for a in sums},
                              'nonempty': {a: sums[a] / n_l for a in sums},
                              'protocol_hash_all_warm_all_candidates':
                                  build['cutoffs'][cutoff]['protocol_hash_all_warm_all_candidates']}
        print(cutoff, n_w, n_l, {a: round(per_cutoff[cutoff]['all'][a], 4)
                                 for a in ('recency', 'lr', 'list_isin', 'llm_isin')}, flush=True)

    all_arms = arms + BASELINES
    N = sum(p['warm_user_windows'] for p in per_cutoff.values())
    NL = len(rows)
    pooled = {a: {'all': sum(r['ndcg'][a] for r in rows) / N,
                  'nonempty': sum(r['ndcg'][a] for r in rows) / NL} for a in all_arms}
    macro = lambda cs: {a: sum(per_cutoff[c]['all'][a] for c in cs) / len(cs) for a in all_arms}
    paired = {}
    for a, b in PAIRS:
        if a not in arms or b not in arms:
            continue
        d = [r['ndcg'][a] - r['ndcg'][b] for r in rows]
        paired[f'{a}-{b}'] = {
            'mean_diff_labelled': sum(d) / NL, 'mean_diff_all': sum(d) / N,
            'better': sum(x > 1e-12 for x in d), 'worse': sum(x < -1e-12 for x in d),
            'ci95_customer_bootstrap_labelled': clustered_ci(d, [r['user_id'] for r in rows], NL)}
    # How much of llm_L - list_L comes from valid answers and how much from recency fallbacks
    # (contributions to the mean over all labelled windows; they add up to the paired mean).
    split = {}
    for L in listings_run:
        a, b = f'llm_{L}', f'list_{L}'
        parts = Counter()
        for r in rows:
            st = r['status'].get(L)
            part = 'no_call' if st is None else 'valid' if st == 'ok' else 'fallback'
            parts[part + '_n'] += 1
            parts[part] += r['ndcg'][a] - r['ndcg'][b]
            if part == 'fallback':
                parts['fallback_recency_minus_list'] += r['ndcg']['recency'] - r['ndcg'][b]
        split[f'{a}-{b}'] = {k: (v / NL if not k.endswith('_n') else v) for k, v in parts.items()}
    changes = {a: {'list_differs_from_latest_buy': sum(r['changed'][a] for r in rows),
                   'ndcg_differs': sum(abs(r['ndcg'][a] - r['ndcg']['recency']) > 1e-12 for r in rows)}
               for a in arms}
    # The prefix order can change nDCG@10 only if a purchased asset is among >= 2 past assets.
    coverage = {'labelled': NL,
                'labelled_with_2plus_past': sum(r['n_past'] >= 2 for r in rows),
                'labelled_with_repeat_purchase': sum(r['repeat'] for r in rows),
                'order_can_matter (2+ past and a repeat purchase)':
                    sum(r['n_past'] >= 2 and r['repeat'] for r in rows),
                'labelled_with_over_30_past (only 30 shown)': sum(r['n_past'] > 30 for r in rows),
                'calls_per_listing': sum(len(w['prefix']) >= 2 for ws in windows.values() for w in ws),
                'warm_user_windows': N}
    subgroups = {}
    for name, pick in (('repeat_only', lambda r: not r['new']), ('with_new', lambda r: r['new']),
                       ('over_10_past', lambda r: r['n_past'] > 10),
                       ('single_past_asset', lambda r: r['n_past'] == 1)):
        sel = [r for r in rows if pick(r)]
        subgroups[name] = {'n': len(sel), **{a: sum(r['ndcg'][a] for r in sel) / max(1, len(sel))
                                             for a in ('recency', 'lr', 'list_isin', 'llm_isin')}}
    behaviour = {}
    for L in listings_run:
        b = beh[L]
        valid = sum(b['valid'].values())
        behaviour[L] = {
            'calls': sum(b['status'].values()), 'valid': valid,
            'status': dict(b['status']),
            'echo_listing_exact': sum(b['echo'].values()),
            'equal_recency_exact': sum(b['equal_recency'].values()),
            'equal_lr_exact': sum(b['equal_lr'].values()),
            'top1_is_first_listed': b['top1_first_listed']['all'],
            'top1_is_most_recent': b['top1_most_recent']['all'],
            'top1_is_lr_top': b['top1_lr']['all'],
            'mean_kendall_with_listing': tau_sum[L]['listing'] / max(1, tau_sum[L]['n']),
            'mean_kendall_with_recency': tau_sum[L]['recency'] / max(1, tau_sum[L]['n']),
            'mean_kendall_with_lr': tau_sum[L]['lr'] / max(1, tau_sum[L]['n']),
            'mean_kendall_listing_itself_with_recency':
                tau_sum[L]['listing_vs_recency'] / max(1, tau_sum[L]['n']),
            'by_size': {s: {'calls': b['size_calls'][s], 'valid': b['valid'][s],
                            'echo': b['echo'][s], 'equal_recency': b['equal_recency'][s]}
                        for s in ('2', '3-5', '6-10', '11-30')}}
    demo_lab = [r for r in demo_rows if r['labelled']]
    demo = {'users': len(demo_rows), 'labelled_users': len(demo_lab),
            'arms': {a: {'all': sum(r['ndcg'][a] for r in demo_lab) / max(1, len(demo_rows)),
                         'nonempty': sum(r['ndcg'][a] for r in demo_lab) / max(1, len(demo_lab))}
                     for a in all_arms},
            'labelled_detail': [{'user': r['user_id'][:8], 'status': r['status'],
                                 'ndcg': {a: round(r['ndcg'][a], 4) for a in
                                          ('recency', 'lr', 'list_isin', 'llm_isin')}}
                                for r in demo_lab]}
    out = {'protocol': {'cutoffs': list(DEV_CUTOFFS), 'horizon_days': HORIZON_DAYS,
                        'users': 'all warm as-of customers per cutoff (starter select_users warm, 0)',
                        'metric': 'starter ndcg10, empty truth = 0',
                        'listings_evaluated': listings_run},
           'totals': {'warm_user_windows': N, 'labelled_user_windows': NL,
                      'customers_labelled': len({r['user_id'] for r in rows})},
           'pooled_9': pooled, 'macro_9': macro(DEV_CUTOFFS),
           'macro_team_test_6': macro(TEAM_TEST_CUTOFFS),
           'per_cutoff': per_cutoff, 'paired': paired, 'coverage': coverage,
           'llm_minus_listing_by_answer_status': split,
           'changes_vs_latest_buy_labelled': changes,
           'subgroups_labelled_nonempty_mean': subgroups, 'behaviour': behaviour,
           'cross_listing': dict(cross, mean_pairwise_kendall=sum(cross_tau) / max(1, len(cross_tau))),
           'demo_100': demo, 'examples': dict(examples),
           'seconds': round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(out, indent=1), encoding='utf-8')
    with gzip.open(out_path.with_name('per_window_labelled.jsonl.gz'), 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(json.dumps({'pooled_9': {a: [round(v['all'], 4), round(v['nonempty'], 4)]
                                   for a, v in pooled.items()},
                      'paired': {k: [round(v['mean_diff_labelled'], 4)] + [round(x, 4) for x in
                                 v['ci95_customer_bootstrap_labelled']] for k, v in paired.items()},
                      'behaviour': {L: {k: v for k, v in b.items() if k != 'by_size'}
                                    for L, b in behaviour.items()}}, indent=1))


if __name__ == '__main__':
    main()
