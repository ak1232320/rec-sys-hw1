"""Final project (Starchenko): an LLM issuer-group bonus on top of the team's mE5 fill.

Fill score of a candidate i (eligible, not in the latest_buy prefix):
    cos_e5(profile, v_i) + 0.03 * log(1 + buyers_i) + gamma * same_group_i
The first two terms are exactly the team's final fill (lambda = 0.03 chosen in HW3 on the tune
cutoffs). same_group_i = 1 if asset i belongs to the issuer group of an asset the customer already
bought. Groups come from:
  llm   Qwen3-32B-AWQ names the issuer group / fund family of each asset text (issuer.py)
  name  classical twin: the first word of the asset name (no model)
gamma is chosen per group source on the three tune cutoffs (macro all-warm nDCG@10, ties -> smaller)
and every claim uses the six test cutoffs, paired on labelled user-windows with a customer bootstrap.
The LR prefix is combined by the additivity of team3.py.
Run (from the repository root): python final-project/starchenko/eval_issuer_fill.py
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
REPO = S.parent.parent
sys.path.insert(0, str(REPO / 'hw-module-2-2' / 'src'))
sys.path.insert(0, str(REPO / 'hw-module-2-3' / 'src'))
import run_main as rm  # noqa: E402  (Kosychev's HW3 code, unchanged)
from common import DATA, asset_text, text_sha  # noqa: E402
from common3 import DEV_CUTOFFS, HORIZON_DAYS, HW2_EMBED_DIR, TEST_CUTOFFS, TUNE_CUTOFFS  # noqa: E402
from embeddings import load_tables, vectors_for  # noqa: E402
from fill import DenseSpace, prefix_of  # noqa: E402

LAM = 0.03
GAMMAS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
SOURCES = ('llm', 'name')
PILOT = REPO / 'hw-module-2-1' / 'experiments' / 'starchenko' / 'pilot_prefix_lr.json'


def norm(s):
    s = re.sub(r'[^a-z0-9 ]', ' ', s.lower())
    return ' '.join(s.split())


def load_groups():
    llm = {}
    for line in (S / 'embeddings' / 'issuer.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        g = norm(r['group'])
        llm[r['sha256']] = None if g in ('', 'unknown') else g
    return llm


def name_group(text):
    words = re.findall(r'[a-z]{3,}', text.split('|')[0].lower())
    return words[0] if words else None


def run_cutoff(starter, cutoff, e5_table, llm_groups):
    t0 = time.perf_counter()
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, cutoff, HORIZON_DAYS)
    warm = starter.select_users(profiles, history, 'warm', 0, None)
    ids = sorted(assets)
    index = {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    pop_order = starter.order(pop)
    pop_rank = {i: r for r, i in enumerate(pop_order)}
    pop_rank_arr = np.array([pop_rank[i] for i in ids])
    logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
    eligible = set(ids)
    relevant = {u: truth.get(u, set()) & eligible for u in warm}
    labelled = [u for u in warm if relevant[u]]
    features = {i: starter.tokens(r) for i, r in assets.items()}
    contexts, _ = starter.contexts_for(labelled, assets, profiles, history, features, pop, cutoff, 50, False)
    events = starter.scan_recent_events(DATA, cutoff, assets)
    recent = starter.recency_rankings(contexts, pop, events)
    space = DenseSpace(vectors_for(assets, e5_table))
    if space.ids != ids:
        raise AssertionError('row order')
    M = space.matrix
    groups = {'llm': [llm_groups.get(text_sha(asset_text(assets[i]))) for i in ids],
              'name': [name_group(asset_text(assets[i])) for i in ids]}
    coverage = {s: sum(g is not None for g in groups[s]) for s in SOURCES}
    rows = []
    for uid in labelled:
        hist, rel = history[uid], relevant[uid]
        latest = recent[uid]['latest_buy']
        prefix = prefix_of(latest, hist)
        w = np.zeros(len(ids))
        for i, c in hist.items():
            w[index[i]] += c
        prof = w @ M
        n = np.linalg.norm(prof)
        cos = M @ (prof / n) if n else np.zeros(len(ids))
        row = {'u': rm.uhash(uid), 'cutoff': cutoff, 'new': bool(rel - set(hist)), 'grid': {}}
        for s in SOURCES:
            held = {groups[s][index[i]] for i in hist} - {None}
            same = np.array([1.0 if g is not None and g in held else 0.0 for g in groups[s]])
            row['grid'][s] = [starter.ndcg10(rm.blend_fill(prefix, cos + g * same, logpop, pop_rank_arr,
                                                           ids, LAM, index), rel) for g in GAMMAS]
        row['pop'] = starter.ndcg10(latest, rel)
        rows.append(row)
    block = {'cutoff': cutoff, 'warm_users': len(warm), 'labelled_users': len(labelled),
             'eligible_assets': len(ids), 'group_coverage': coverage,
             'distinct_groups': {s: len(set(groups[s]) - {None}) for s in SOURCES},
             'seconds': round(time.perf_counter() - t0, 1)}
    return block, rows


def macro(rows, blocks, cutoffs, value):
    warm = {b['cutoff']: b['warm_users'] for b in blocks}
    return sum(sum(value(r) for r in rows if r['cutoff'] == c) / warm[c] for c in cutoffs) / len(cutoffs)


def paired(rows, a, b, reps=2000, seed=0):
    by = {}
    for r in rows:
        s = by.setdefault(r['u'], [0.0, 0])
        s[0] += a(r) - b(r)
        s[1] += 1
    sums = np.array([v[0] for v in by.values()])
    cnt = np.array([v[1] for v in by.values()])
    pick = np.random.default_rng(seed).integers(0, len(sums), size=(reps, len(sums)))
    boots = np.sort(sums[pick].sum(1) / cnt[pick].sum(1))
    d = [a(r) - b(r) for r in rows]
    return {'mean_diff': float(np.mean(d)), 'better': sum(x > 1e-12 for x in d),
            'worse': sum(x < -1e-12 for x in d),
            'ci95': [float(boots[int(0.025 * reps)]), float(boots[int(0.975 * reps) - 1])]}


def main():
    started = time.perf_counter()
    starter = rm.load_starter()
    e5 = load_tables(HW2_EMBED_DIR)[0]['e5_fill']
    llm_groups = load_groups()
    blocks, rows = [], []
    for c in DEV_CUTOFFS:
        b, rs = run_cutoff(starter, c, e5, llm_groups)
        blocks.append(b)
        rows.extend(rs)
        print(c, b['warm_users'], b['labelled_users'], b['group_coverage'], b['distinct_groups'], flush=True)
    chosen, curves = {}, {}
    for s in SOURCES:
        curves[s] = {split: [macro(rows, blocks, cs, lambda r, k=k: r['grid'][s][k]) for k in range(len(GAMMAS))]
                     for split, cs in (('tune', TUNE_CUTOFFS), ('test', TEST_CUTOFFS))}
        chosen[s] = max(range(len(GAMMAS)), key=lambda k: (round(curves[s]['tune'][k], 12), -k))
    arms = {'pop_fill': lambda r: r['pop'], 'e5_blend': lambda r: r['grid']['llm'][0]}
    for s in SOURCES:
        arms[f'e5+{s}_group'] = (lambda r, s=s: r['grid'][s][chosen[s]])
    test = [r for r in rows if r['cutoff'] in TEST_CUTOFFS]
    res_test = {a: {'all_warm': macro(rows, blocks, TEST_CUTOFFS, f),
                    'labelled': sum(f(r) for r in test) / len(test),
                    'with_new': sum(f(r) for r in test if r['new']) / sum(r['new'] for r in test)}
                for a, f in arms.items()}
    pairs = {f'{a}-{b}': paired(test, arms[a], arms[b]) for a, b in
             (('e5+llm_group', 'e5_blend'), ('e5+name_group', 'e5_blend'), ('e5+llm_group', 'e5+name_group'),
              ('e5_blend', 'pop_fill'), ('e5+llm_group', 'pop_fill'))}
    pilot = {b['cutoff']: b for b in json.loads(PILOT.read_text(encoding='utf-8'))['per_cutoff']}
    team = {}
    for a, f in arms.items():
        vals = []
        for c in TEST_CUTOFFS:
            rs = [r for r in rows if r['cutoff'] == c]
            b = next(x for x in blocks if x['cutoff'] == c)
            pop_lab = sum(r['pop'] for r in rs) / len(rs)
            if pilot[c]['labelled'] != len(rs) or abs(pilot[c]['ndcg_labelled']['repeat_first'] - pop_lab) > 1e-12:
                raise SystemExit(f'{c}: LR pilot baseline differs')
            lab = pilot[c]['ndcg_labelled']['lr_prefix'] + sum(f(r) for r in rs) / len(rs) - pop_lab
            vals.append(lab * len(rs) / b['warm_users'])
        team[f'lr_prefix+{a}'] = sum(vals) / len(vals)
    result = {'lambda': LAM, 'gammas': GAMMAS, 'gamma_star': {s: GAMMAS[k] for s, k in chosen.items()},
              'curves_all_warm_macro': curves, 'test_macro': res_test, 'paired_test_labelled': pairs,
              'team_lr_prefix_macro_test_all_warm': team, 'blocks': blocks,
              'seconds': round(time.perf_counter() - started, 1)}
    out = S / 'outputs'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'issuer_fill_metrics.json').write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    lb = res_test['pop_fill']['all_warm']
    print('gamma*:', result['gamma_star'])
    for a, m in res_test.items():
        print(f"  {a:<18} test all-warm {m['all_warm']:.5f} ({(m['all_warm'] / lb - 1) * 100:+.2f}%)  "
              f"labelled {m['labelled']:.4f}  with-new {m['with_new']:.4f}")
    for k, v in pairs.items():
        print(f"  {k:<28} {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  "
              f"better {v['better']} worse {v['worse']}")
    for k, v in team.items():
        print(f"  {k:<30} {v:.5f} ({(v / lb - 1) * 100:+.2f}%)")
    print('done in', result['seconds'], 's')


if __name__ == '__main__':
    main()
