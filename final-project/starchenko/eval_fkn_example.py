#!/usr/bin/env python3
"""The fine-tuned LLM prefix on the FKN example package (cutoff 2021-09-01, 60-day window, 500 users).

2021-09-01 is one of the six test cutoffs, so the LoRA scores for every warm customer with >= 2 past
assets already exist (scores_test.jsonl of the TAG=ft run). This script takes the team's lists from
submission/outputs/FAR_Trans_FKN_Final/predictions_all_arms.csv, keeps the mE5 fill of
lr_prefix_e5_fill and reorders only the past-asset prefix:
  ft_prefix_e5_fill     prefix by the LLM's P(Yes), ties by recency
  blend_prefix_e5_fill  prefix by LR rank + w * LLM rank, w from the tune cutoffs (ft_prefix_metrics.json)
  lr_tune_prefix_e5_fill      the 13-feature LR refit on the tune windows (server/train_gbm.py)
  lr_tune_llm_prefix_e5_fill  the same LR with the two LoRA features (logit and in-prefix rank of
                              P("Yes")), coefficients from outputs/gbm/gbm_prefix_metrics.json
The LR features come from the Session 1 code (pilot_prefix_lr.build) at the package cutoff and
horizon; only customers with a purchase in the window are built (any other customer scores 0).
Truth: the starter's load_data at the package cutoff with the package horizon (60 days). The script
first recomputes latest_buy and lr_prefix_e5_fill from the CSV and stops unless both equal the values
in team_metrics.json (that is, the same truth and nDCG as the package evaluator).
Usage: python eval_fkn_example.py DATA_DIR DEV_DIR SCORES_TEST OUT_JSON
"""
import csv
import gzip
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
sys.path.insert(0, str(S.parent.parent / 'hw-module-2-3' / 'starchenko' / 'experiments'))
sys.path.insert(0, str(S.parent.parent / 'hw-module-2-1' / 'experiments' / 'starchenko'))
import math  # noqa: E402

import numpy as np  # noqa: E402
from common_s3 import K, load_starter  # noqa: E402
from eval_ft_prefix import blend, load_scores  # noqa: E402
from eval_lr_refine import paired  # noqa: E402
from pilot_gate import load_all  # noqa: E402
from pilot_prefix_lr import build  # noqa: E402

PKG = S.parent / 'submission' / 'outputs' / 'FAR_Trans_FKN_Final'


def lr_scores(model, P, feats, p_yes):
    """Decision values of a saved tune-window LR (server/train_gbm.py) for one prefix."""
    rank = {i: r for r, i in enumerate(sorted(P, key=lambda i: (-p_yes[i], P.index(i))))}
    out = {}
    for i, fd in zip(P, feats):
        p = min(max(p_yes[i], 1e-6), 1 - 1e-6)
        f = {**fd, 'llm_logit': math.log(p / (1 - p)), 'llm_log_rank': math.log1p(rank[i])}
        x = (np.array([f.get(k, 0.0) for k in model['keys']]) - model['mean']) / np.array(model['scale'])
        out[i] = float(x @ model['coef'] + model['intercept'])
    return out


def main():
    data, dev, scores_path, out = map(Path, sys.argv[1:5])
    team = json.loads((PKG / 'team_metrics.json').read_text(encoding='utf-8'))
    cutoff, horizon = team['protocol']['cutoff'], team['protocol']['horizon_days']
    w = json.loads((S / 'outputs' / 'ft' / 'ft_prefix_metrics.json').read_text(encoding='utf-8'))['blend_w_tune']
    lists = {}
    with open(PKG / 'predictions_all_arms.csv', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            lists.setdefault(r['method'], {}).setdefault(r['user_id'], []).append((int(r['rank']), r['ISIN']))
    lists = {m: {u: [i for _, i in sorted(v)] for u, v in d.items()} for m, d in lists.items()}
    users = list(lists['lr_prefix_e5_fill'])
    starter = load_starter()
    assets, _p, _h, truth, _e, _x = starter.load_data(data, cutoff, horizon)
    ids = set(assets)
    windows = {}
    with gzip.open(dev / 'windows.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            x = json.loads(line)
            if x['cutoff'] == cutoff:
                windows[x['user_id']] = x
    score = load_scores(scores_path)
    models = json.loads((S / 'outputs' / 'gbm' / 'gbm_prefix_metrics.json').read_text(encoding='utf-8'))['lr_models']
    feats_of = {u: (P_b, feats) for u, P_b, feats, _t, _F in build(cutoff, load_all(data), horizon)}
    rows, reordered, missing = [], 0, 0
    for u in users:
        rel = truth.get(u, set()) & ids
        base = lists['lr_prefix_e5_fill'][u]
        orders = {'latest_buy': lists['latest_buy'][u], 'lr_prefix_e5_fill': base,
                  'ft_prefix_e5_fill': base, 'blend_prefix_e5_fill': base,
                  'lr_tune_prefix_e5_fill': base, 'lr_tune_llm_prefix_e5_fill': base}
        x = windows.get(u)
        if x and len(x['prefix']) >= 2:
            P, lr, key = x['prefix'], x['lr_prefix'], f'{cutoff}|{u}'
            k = min(K, len(P))
            if base[:k] != lr[:k]:
                raise SystemExit(f'{u}: the package prefix differs from the dev window LR prefix')
            if any((key, i) not in score for i in P):
                missing += 1
            else:
                ft = sorted(P, key=lambda i: (-score[(key, i)], P.index(i)))
                fill = [i for i in base if i not in set(P)]
                orders['ft_prefix_e5_fill'] = (ft + fill)[:K]
                orders['blend_prefix_e5_fill'] = (blend(P, lr, ft, w) + fill)[:K]
                reordered += 1
                if u in feats_of:
                    P_b, feats = feats_of[u]
                    if P_b != P:
                        raise SystemExit(f'{u}: LR feature prefix differs from the dev window prefix')
                    p_yes = {i: score[(key, i)] for i in P}
                    for arm in ('lr_tune', 'lr_tune_llm'):
                        s = lr_scores(models[arm], P, feats, p_yes)
                        orders[f'{arm}_prefix_e5_fill'] = (sorted(P, key=lambda i: (-s[i], P.index(i))) + fill)[:K]
        rows.append({'user_id': u, 'ndcg': {a: starter.ndcg10(o[:K], rel) if rel else 0.0 for a, o in orders.items()},
                     'nonempty': bool(rel)})
    arms = list(rows[0]['ndcg'])
    mean = {a: sum(r['ndcg'][a] for r in rows) / len(rows) for a in arms}
    for a in ('latest_buy', 'lr_prefix_e5_fill'):
        ref = team['metrics'][a]['ndcg_at_10']
        if abs(mean[a] - ref) > 1e-12:
            raise SystemExit(f'{a}: {mean[a]} differs from team_metrics.json {ref}')
    res = {'package': 'FAR_Trans_FKN_Final', 'cutoff': cutoff, 'horizon_days': horizon, 'users': len(rows),
           'nonempty_truth': sum(r['nonempty'] for r in rows), 'blend_w_from_tune': w,
           'users_reordered': reordered, 'users_missing_scores': missing, 'ndcg_at_10': mean,
           'paired': {f'{a}-{b}': paired(rows, a, b) for a, b in
                      (('lr_tune_llm_prefix_e5_fill', 'lr_prefix_e5_fill'),
                       ('lr_tune_llm_prefix_e5_fill', 'lr_tune_prefix_e5_fill'),
                       ('lr_tune_prefix_e5_fill', 'lr_prefix_e5_fill'),
                       ('blend_prefix_e5_fill', 'lr_prefix_e5_fill'), ('ft_prefix_e5_fill', 'lr_prefix_e5_fill'),
                       ('blend_prefix_e5_fill', 'latest_buy'), ('ft_prefix_e5_fill', 'latest_buy'))}}
    out.write_text(json.dumps(res, indent=1), encoding='utf-8')
    for a, v in mean.items():
        print(f'  {a:<22} {v:.5f}')
    for k, v in res['paired'].items():
        print(f"  {k:<44} {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] better {v['better']} worse {v['worse']}")
    print('reordered', reordered, 'missing', missing, 'nonempty', res['nonempty_truth'])


if __name__ == '__main__':
    main()
