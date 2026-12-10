"""Final project (Starchenko): full lists = prefix ranker + fill, paired against the team method.

The prefix (the customer's own past assets) takes the first len(P) slots and the fill (new assets) the
rest, so per window nDCG@10 splits exactly into a prefix part and a fill part:
    nDCG(prefix arm + fill arm) = nDCG(prefix arm + pop fill) + nDCG(latest_buy + fill arm) - nDCG(latest_buy + pop fill)
(the team3 additivity, here per window, so the customer bootstrap covers both parts at once).

Inputs:
  TABLE      gbm_table.jsonl.gz from build_gbm_table.py (prefix features, P, LR prefix, pop fill, truth)
  GBM_JSON   outputs/gbm/gbm_prefix_metrics.json from server/train_gbm.py (lr_models fitted on tune)
  FILL_ROWS  per-window test values from eval_llm_fill.py ROWS_OUT
  OUT_JSON
  TABLE8 GBM_JSON8  optional: the same pair built from the Qwen3-8B LoRA ranker (TAG ft8); adds the
             prefix arm lr_tune_llm8 (same windows, P, fill and truth, only the LLM features differ)
Every prefix arm is first checked against train_gbm.py's macro, and latest_buy + pop fill against the
fill script's pop_fill window by window.
"""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

K = 10
PREFIX = ('recency', 'lr', 'lr_tune', 'lr_tune_llm')
FILL = ('pop_fill', 'e5_blend', 'blftL_blend', 'blftB_blend', 'cooc_blend', 'e5ft_blend', 'q8ft_blend')
METHODS = {                                   # name: (prefix arm, fill arm)
    'team_lr_e5': ('lr', 'e5_blend'),
    'lr_blftL': ('lr', 'blftL_blend'),
    'lr_tune_llm_e5': ('lr_tune_llm', 'e5_blend'),
    'lr_tune_llm_blftL': ('lr_tune_llm', 'blftL_blend'),
    'lr_tune_llm_blftB': ('lr_tune_llm', 'blftB_blend'),
    'lr_tune_llm_cooc': ('lr_tune_llm', 'cooc_blend'),
    'lr_tune_e5': ('lr_tune', 'e5_blend'),
    'lr_tune_cooc': ('lr_tune', 'cooc_blend'),
    'lr_tune_blftL': ('lr_tune', 'blftL_blend'),
    'lr_tune_llm_e5ft': ('lr_tune_llm', 'e5ft_blend'),
    'lr_tune_llm_q8ft': ('lr_tune_llm', 'q8ft_blend'),
    'lr_tune_e5ft': ('lr_tune', 'e5ft_blend'),
    'lr_tune_q8ft': ('lr_tune', 'q8ft_blend'),
}
METHODS8 = {f'lr_tune_llm8_{f}': ('lr_tune_llm8', f'{f}_blend') for f in ('e5', 'blftL', 'cooc', 'e5ft', 'q8ft')}
PAIRS = [('lr_tune_llm_blftL', 'team_lr_e5'), ('lr_tune_llm_e5', 'team_lr_e5'), ('lr_blftL', 'team_lr_e5'),
         ('lr_tune_llm_blftL', 'lr_tune_cooc'), ('lr_tune_llm_blftL', 'lr_tune_e5'),
         ('lr_tune_llm_blftL', 'lr_tune_llm_e5'), ('lr_tune_llm_blftL', 'lr_tune_blftL'),
         ('lr_tune_llm_cooc', 'lr_tune_cooc'), ('lr_tune_cooc', 'team_lr_e5'),
         ('lr_tune_llm_blftB', 'team_lr_e5'),
         ('lr_tune_llm_e5ft', 'team_lr_e5'), ('lr_tune_llm_q8ft', 'team_lr_e5'),
         ('lr_tune_llm_q8ft', 'lr_tune_llm_blftL'), ('lr_tune_llm_e5ft', 'lr_tune_llm_blftL'),
         ('lr_tune_llm_q8ft', 'lr_tune_llm_e5ft'), ('lr_tune_llm_q8ft', 'lr_tune_q8ft'),
         ('lr_tune_llm_q8ft', 'lr_tune_cooc'), ('lr_tune_llm_e5ft', 'lr_tune_e5ft')]
PAIRS8 = [('prefix:lr_tune_llm8', 'prefix:lr_tune_llm'), ('prefix:lr_tune_llm8', 'prefix:lr_tune'),
          ('prefix:lr_tune_llm8', 'prefix:lr'), ('prefix:lr_tune_llm', 'prefix:lr_tune'),
          ('lr_tune_llm8_blftL', 'team_lr_e5'), ('lr_tune_llm8_blftL', 'lr_tune_llm_blftL'),
          ('lr_tune_llm8_blftL', 'lr_tune_cooc'), ('lr_tune_llm8_cooc', 'lr_tune_cooc'),
          ('lr_tune_llm8_q8ft', 'team_lr_e5'), ('lr_tune_llm8_q8ft', 'lr_tune_cooc'),
          ('lr_tune_llm8_e5ft', 'team_lr_e5'), ('lr_tune_llm8_e5ft', 'lr_tune_e5ft'),
          ('lr_tune_llm8_e5ft', 'lr_tune_cooc'), ('lr_tune_llm8_e5ft', 'lr_tune_llm8_blftL')]


def uhash(uid):                                # as hw-module-2-3/src/run_main.py
    return hashlib.sha256(('hw3:' + uid).encode()).hexdigest()[:16]


def ndcg10(ranking, rel):                      # starter formula, as server/train_gbm.py
    if not rel:
        return 0.0
    gain = sum(1 / math.log2(i + 2) for i, x in enumerate(ranking[:K]) if x in rel)
    return gain / sum(1 / math.log2(i + 2) for i in range(min(K, len(rel))))


def lr_order(model, r):
    P = r['P']
    if not r['items']:
        return P
    X = np.array([[{**it['lr'], **it['llm'], **it['emb']}.get(k, 0.0) for k in model['keys']]
                  for it in r['items']])
    s = ((X - model['mean']) / model['scale']) @ np.array(model['coef']) + model['intercept']
    score = {it['isin']: v for it, v in zip(r['items'], s.tolist())}
    return sorted(P, key=lambda i: (-score[i], P.index(i)))


def paired(rows, a, b, reps=2000, seed=0):
    by = {}
    for r in rows:
        s = by.setdefault(r['u'], [0.0, 0])
        s[0] += r[a] - r[b]
        s[1] += 1
    sums = np.array([v[0] for v in by.values()])
    cnt = np.array([v[1] for v in by.values()])
    pick = np.random.default_rng(seed).integers(0, len(sums), size=(reps, len(sums)))
    boots = np.sort(sums[pick].sum(1) / cnt[pick].sum(1))
    d = [r[a] - r[b] for r in rows]
    return {'mean_diff': float(np.mean(d)), 'better': int(sum(x > 1e-12 for x in d)),
            'worse': int(sum(x < -1e-12 for x in d)),
            'ci95': [float(boots[int(0.025 * reps)]), float(boots[int(0.975 * reps) - 1])]}


def main():
    table, gbm_json, fill_rows, out = map(Path, sys.argv[1:5])
    gbm = json.loads(gbm_json.read_text(encoding='utf-8'))
    big = len(sys.argv) > 6
    methods, pairs, prefix = dict(METHODS), list(PAIRS), PREFIX
    if big:
        gbm8 = json.loads(Path(sys.argv[6]).read_text(encoding='utf-8'))
        assert gbm8['test_cutoffs'] == gbm['test_cutoffs']
        model8 = gbm8['lr_models']['lr_tune_llm']
        table8 = {}
        for line in gzip.open(sys.argv[5], 'rt', encoding='utf-8'):
            r = json.loads(line)
            if r['cutoff'] in gbm['test_cutoffs']:
                table8[(r['cutoff'], r['user_id'])] = r
        methods.update(METHODS8)
        pairs += PAIRS8
        prefix = PREFIX + ('lr_tune_llm8',)
    meta = json.loads(Path(str(table).replace('.jsonl.gz', '_meta.json')).read_text(encoding='utf-8'))
    test_cutoffs = gbm['test_cutoffs']
    models = gbm['lr_models']
    fills = {}
    for line in gzip.open(fill_rows, 'rt', encoding='utf-8'):
        f = json.loads(line)
        fills[(f['cutoff'], f['u'])] = f
    rows = []
    for line in gzip.open(table, 'rt', encoding='utf-8'):
        r = json.loads(line)
        if r['cutoff'] not in test_cutoffs:
            continue
        rel, fill = set(r['rel']), r['fill']
        orders = {'recency': r['P'], 'lr': r['lr_prefix'] if r['items'] else r['P'],
                  'lr_tune': lr_order(models['lr_tune'], r), 'lr_tune_llm': lr_order(models['lr_tune_llm'], r)}
        if big:
            r8 = table8.pop((r['cutoff'], r['user_id']))
            for k in ('P', 'lr_prefix', 'fill', 'rel'):
                if r8[k] != r[k]:
                    raise SystemExit(f"{r['cutoff']} {r['user_id']}: {k} differs between the two tables")
            if [it['lr'] for it in r8['items']] != [it['lr'] for it in r['items']]:
                raise SystemExit(f"{r['cutoff']} {r['user_id']}: LR features differ between the two tables")
            orders['lr_tune_llm8'] = lr_order(model8, r8)
        nd = {a: ndcg10((o + fill)[:K], rel) for a, o in orders.items()}
        f = fills.pop((r['cutoff'], uhash(r['user_id'])))
        if abs(f['pop_fill'] - nd['recency']) > 1e-12:
            raise SystemExit(f"{r['cutoff']} {r['user_id']}: latest_buy + pop fill differs between the scripts")
        row = {'cutoff': r['cutoff'], 'u': f['u']}
        for m, (p, fa) in methods.items():
            row[m] = nd[p] + f[fa] - f['pop_fill']
        row.update({f'prefix:{a}': nd[a] for a in prefix})
        rows.append(row)
    if fills:
        raise SystemExit(f'{len(fills)} fill windows without a table record')
    if big and table8:
        raise SystemExit(f'{len(table8)} windows of the second table without a match')

    def macro(key):
        vals = []
        for c in test_cutoffs:
            cut = [r[key] for r in rows if r['cutoff'] == c]
            m = meta['per_cutoff'][c]
            if len(cut) != m['labelled']:
                raise SystemExit(f'{c}: {len(cut)} windows, meta says {m["labelled"]}')
            vals.append(sum(cut) / len(cut) * m['labelled'] / m['warm'])
        return sum(vals) / len(vals)

    for a in PREFIX:                           # reproduce server/train_gbm.py before combining
        if abs(macro(f'prefix:{a}') - gbm['macro_all_warm_pop_fill'][a]) > 1e-9:
            raise SystemExit(f'prefix arm {a} does not reproduce train_gbm.py')
    if big and abs(macro('prefix:lr_tune_llm8') - gbm8['macro_all_warm_pop_fill']['lr_tune_llm']) > 1e-9:
        raise SystemExit('prefix arm lr_tune_llm8 does not reproduce train_gbm.py ft8')
    lb = macro('prefix:recency')
    res = {'test_cutoffs': test_cutoffs, 'labelled_windows': len(rows), 'latest_buy': lb,
           'methods': {m: {'prefix': p, 'fill': fa, 'macro_all_warm': macro(m),
                           'vs_latest_buy_pct': (macro(m) / lb - 1) * 100} for m, (p, fa) in methods.items()},
           'prefix_macro_all_warm_pop_fill': {a: macro(f'prefix:{a}') for a in prefix},
           'paired_labelled': {f'{a}-{b}': paired(rows, a, b) for a, b in pairs}}
    out.write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8')
    for m, v in res['methods'].items():
        print(f"  {m:<20} {v['macro_all_warm']:.5f} ({v['vs_latest_buy_pct']:+.2f}%)")
    for k, v in res['paired_labelled'].items():
        print(f"  {k:<38} {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] "
              f"better {v['better']} worse {v['worse']}")


if __name__ == '__main__':
    main()
