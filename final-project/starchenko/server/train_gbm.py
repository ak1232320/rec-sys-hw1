"""Boosted prefix ranker with and without LLM features (final project, Starchenko).

Usage:  python train_gbm.py [TAG]
Input:  in/gbm_table[_TAG].jsonl.gz and in/gbm_table[_TAG]_meta.json (build_gbm_table.py)
Output: out/gbm/gbm_prefix_metrics[_TAG].json

Training data = the three tune cutoffs (2020-09-01 ... 2021-03-01), where the LoRA scores are out of
sample; test = the six team test cutoffs, untouched until the end. Every arm orders the same past
assets (ties by recency) and keeps the same popularity fill; nDCG@10 by the starter's formula.
  recency        latest_buy
  lr             Session 1 LR (trained 2019-03 ... 2020-06; the team's prefix)
  ft_llm         the LoRA model's P("Yes") alone
  lr_tune        logistic regression on the 13 LR features, trained on the tune windows
                 (control: is a gain just fresher training data?)
  lr_tune_llm    + the LLM features
  gbm            LightGBM LambdaRank on the 13 LR features (control: is a gain just the learner?)
  gbm_llm        + LLM features (logit and in-prefix rank of the LoRA P("Yes"))
  gbm_emb        + mE5 similarity to the rest of the portfolio (encoder feature only)
  gbm_llm_emb    + both
Hyper-parameters per arm by leave-one-tune-cutoff-out (mean labelled nDCG@10 of the held-out
cutoff), then a refit on all three tune cutoffs. Macro all-warm = labelled mean x labelled / warm
per cutoff; the mE5 fill is added by the team3 additivity (meta from llm_fill_metrics.json).
"""
import gzip, itertools, json, math, os, platform, sys, time

import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

W = '/home/mstarchenko/llm_fill'
K = 10
SUFFIX = f'_{sys.argv[1]}' if len(sys.argv) > 1 else ''   # e.g. "ctx": the table built from the context LoRA
recs = [json.loads(l) for l in gzip.open(f'{W}/in/gbm_table{SUFFIX}.jsonl.gz', 'rt', encoding='utf-8')]
meta = json.load(open(f'{W}/in/gbm_table{SUFFIX}_meta.json'))
LR_KEYS = sorted({k for r in recs for it in r['items'] for k in it['lr']})
LLM_KEYS = ['llm_logit', 'llm_log_rank']
EMB_KEYS = ['cos_e5_rest']
GROUPS = {'lr_tune': LR_KEYS, 'lr_tune_llm': LR_KEYS + LLM_KEYS,
          'gbm': LR_KEYS, 'gbm_llm': LR_KEYS + LLM_KEYS, 'gbm_emb': LR_KEYS + EMB_KEYS,
          'gbm_llm_emb': LR_KEYS + LLM_KEYS + EMB_KEYS}
ARMS = ['recency', 'lr', 'ft_llm'] + list(GROUPS)
TUNE = sorted(c for c, m in meta['per_cutoff'].items() if m['split'] == 'tune')
TEST = sorted(c for c, m in meta['per_cutoff'].items() if m['split'] == 'test')
GBM_GRID = [{'num_leaves': nl, 'n_estimators': ne, 'min_child_samples': mc}
            for nl, ne, mc in itertools.product((7, 15, 31), (100, 300, 600), (20, 100))]
LR_GRID = [{'C': c} for c in (0.01, 0.1, 1.0, 10.0)]


def ndcg10(ranking, rel):
    if not rel:
        return 0.0
    gain = sum(1 / math.log2(i + 2) for i, x in enumerate(ranking[:K]) if x in rel)
    return gain / sum(1 / math.log2(i + 2) for i in range(min(K, len(rel))))


def matrix(rs, keys):
    X, y, g = [], [], []
    for r in rs:
        for it in r['items']:
            f = {**it['lr'], **it['llm'], **it['emb']}
            X.append([f.get(k, 0.0) for k in keys])
            y.append(it['label'])
        if r['items']:
            g.append(len(r['items']))
    return np.asarray(X, dtype=np.float64), np.asarray(y), g


def fit(arm, params, rs):
    X, y, g = matrix(rs, GROUPS[arm])
    if arm.startswith('lr'):
        sc = StandardScaler().fit(X)
        m = LogisticRegression(C=params['C'], max_iter=2000).fit(sc.transform(X), y)
        f = lambda Z: m.decision_function(sc.transform(Z))
        f.params = {'keys': GROUPS[arm], 'mean': sc.mean_.tolist(), 'scale': sc.scale_.tolist(),
                    'coef': m.coef_[0].tolist(), 'intercept': float(m.intercept_[0]), 'C': params['C']}
        return f
    m = lgb.LGBMRanker(objective='lambdarank', learning_rate=0.03, subsample=1.0, colsample_bytree=0.8,
                       random_state=0, deterministic=True, n_jobs=4, verbose=-1, **params)
    m.fit(X, y, group=g)
    return m.predict


def orders(rs, arm, predict=None):
    if arm in GROUPS:                      # one batched prediction, rows in table order
        X, _, _ = matrix(rs, GROUPS[arm])
        flat = iter(predict(X).tolist())
    out = {}
    for r in rs:
        P = r['P']
        if arm in GROUPS:
            s = {it['isin']: next(flat) for it in r['items']}
        if arm == 'recency' or not r['items']:
            o = P
        elif arm == 'lr':
            o = r['lr_prefix']
        elif arm == 'ft_llm':
            s = {it['isin']: it['llm']['llm_logit'] for it in r['items']}
            o = sorted(P, key=lambda i: (-s[i], P.index(i)))
        else:
            o = sorted(P, key=lambda i: (-s[i], P.index(i)))
        out[(r['cutoff'], r['user_id'])] = ndcg10((o + r['fill'])[:K], set(r['rel']))
    return out


def labelled_mean(nd, rs, c):
    vals = [nd[(r['cutoff'], r['user_id'])] for r in rs if r['cutoff'] == c]
    return sum(vals) / len(vals)


def paired(rows, a, b, reps=2000, seed=0):
    by = {}
    for r in rows:
        s = by.setdefault(r['user_id'], [0.0, 0])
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


t0 = time.time()
tune = [r for r in recs if r['cutoff'] in TUNE]
test = [r for r in recs if r['cutoff'] in TEST]
cv, chosen = {}, {}
for arm in GROUPS:
    grid = LR_GRID if arm.startswith('lr') else GBM_GRID
    res = []
    for p in grid:
        fold = []
        for hold in TUNE:
            tr = [r for r in tune if r['cutoff'] != hold]
            ho = [r for r in tune if r['cutoff'] == hold]
            fold.append(labelled_mean(orders(ho, arm, fit(arm, p, tr)), ho, hold))
        res.append(sum(fold) / len(fold))
    best = int(np.argmax(res))           # ties -> the first (simplest) setting in the grid order
    cv[arm] = [{'params': p, 'cv_labelled_ndcg': v} for p, v in zip(grid, res)]
    chosen[arm] = grid[best]
    print(time.strftime('%H:%M:%S'), arm, chosen[arm], round(res[best], 5), flush=True)
nd, lr_models = {}, {}
for arm in ARMS:
    predict = fit(arm, chosen[arm], tune) if arm in GROUPS else None
    if arm.startswith('lr_'):
        lr_models[arm] = predict.params   # refit on all tune windows, for use outside this script
    nd[arm] = orders(test, arm, predict)
per, macro, team = {}, {a: 0.0 for a in ARMS}, {a: 0.0 for a in ARMS}
for c in TEST:
    m = meta['per_cutoff'][c]
    per[c] = {a: labelled_mean(nd[a], test, c) for a in ARMS}
    if abs(per[c]['recency'] - m['pop_fill_labelled']) > 1e-12:
        raise SystemExit(f'{c}: recency arm differs from pop_fill labelled mean')
    for a in ARMS:
        macro[a] += per[c][a] * m['labelled'] / m['warm'] / len(TEST)
        team[a] += (per[c][a] + m['e5_blend_labelled'] - m['pop_fill_labelled']) * m['labelled'] / m['warm'] / len(TEST)
rows = [{'user_id': r['user_id'], **{a: nd[a][(r['cutoff'], r['user_id'])] for a in ARMS}} for r in test]
pairs = [('gbm_llm', 'gbm'), ('gbm_llm_emb', 'gbm_emb'), ('gbm_emb', 'gbm'), ('gbm_llm_emb', 'gbm'),
         ('lr_tune_llm', 'lr_tune'), ('gbm', 'lr_tune'), ('lr_tune', 'lr'),
         ('gbm_llm', 'lr'), ('gbm_llm_emb', 'lr'), ('lr_tune_llm', 'lr'), ('lr', 'recency')]
result = {'train_cutoffs': TUNE, 'test_cutoffs': TEST, 'features': {'lr': LR_KEYS, 'llm': LLM_KEYS, 'emb': EMB_KEYS},
          'chosen': chosen, 'cv': cv, 'lr_models': lr_models,
          'macro_all_warm_pop_fill': macro, 'team_macro_with_e5_fill': team,
          'paired_labelled': {f'{a}-{b}': paired(rows, a, b) for a, b in pairs},
          'per_cutoff_labelled': per, 'labelled_windows_test': len(test),
          'seconds': round(time.time() - t0, 1),
          'versions': {'lightgbm': lgb.__version__, 'sklearn': sklearn.__version__, 'numpy': np.__version__,
                       'python': platform.python_version()}}
os.makedirs(f'{W}/out/gbm', exist_ok=True)
result['table'] = f'gbm_table{SUFFIX}'
json.dump(result, open(f'{W}/out/gbm/gbm_prefix_metrics{SUFFIX}.json', 'w'), indent=1)
lb = macro['recency']
for a in ARMS:
    print(f'  {a:<12} {macro[a]:.5f} ({(macro[a] / lb - 1) * 100:+.2f}%)  with mE5 fill {team[a]:.5f} ({(team[a] / lb - 1) * 100:+.2f}%)')
for k, v in result['paired_labelled'].items():
    print(f"  {k:<24} {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] better {v['better']} worse {v['worse']}")
print('done in', result['seconds'], 's')
