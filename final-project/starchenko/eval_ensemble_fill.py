"""Final project (Starchenko): an LLM similarity term added to the team's mE5 fill.

Fill score of a candidate i:  cos_e5(profile, v_i) + mu * cos_X(profile, x_i) + 0.03 * log(1 + buyers_i)
with X one LLM space (q8 = Qwen3-Embedding-8B, q8x = the same on Qwen3-32B-enriched text,
llm = Qwen3-Embedding-0.6B). mu = 0 is the team's final fill. mu is chosen per space on the three
tune cutoffs; all claims use the six test cutoffs (paired, customer bootstrap); the LR prefix is
added by the team3.py additivity. Reuses eval_issuer_fill.py helpers (macro, paired) and the
team's code. Run (from the repository root): python final-project/starchenko/eval_ensemble_fill.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
import eval_issuer_fill as base  # noqa: E402  (paths, helpers, Kosychev's modules)
from eval_issuer_fill import (DATA, HORIZON_DAYS, HW2_EMBED_DIR, PILOT, TEST_CUTOFFS, TUNE_CUTOFFS,  # noqa: E402
                              DEV_CUTOFFS, DenseSpace, load_tables, macro, paired, prefix_of, rm, vectors_for)

LAM = 0.03
MUS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
EXTRA = {'q8': 'q8_orig', 'q8x': 'q8_enr'}


def tables():
    hw2 = load_tables(HW2_EMBED_DIR)[0]
    exported = json.loads((S / 'embeddings' / 'manifest.json').read_text(encoding='utf-8'))['texts_sha256']
    t = {'e5': hw2['e5_fill'], 'llm': hw2['llm_fill']}
    for k, f in EXTRA.items():
        t[k] = dict(zip(exported, np.load(S / 'embeddings' / f'{f}.npy')))
    return t


def run_cutoff(starter, cutoff, tabs):
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, cutoff, HORIZON_DAYS)
    warm = starter.select_users(profiles, history, 'warm', 0, None)
    ids = sorted(assets)
    index = {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    pop_order = starter.order(pop)
    pop_rank = {i: r for r, i in enumerate(pop_order)}
    pop_rank_arr = np.array([pop_rank[i] for i in ids])
    logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
    elig = set(ids)
    relevant = {u: truth.get(u, set()) & elig for u in warm}
    labelled = [u for u in warm if relevant[u]]
    features = {i: starter.tokens(r) for i, r in assets.items()}
    contexts, _ = starter.contexts_for(labelled, assets, profiles, history, features, pop, cutoff, 50, False)
    recent = starter.recency_rankings(contexts, pop, starter.scan_recent_events(DATA, cutoff, assets))
    mats = {}
    for name, tab in tabs.items():
        sp = DenseSpace(vectors_for(assets, tab))
        assert sp.ids == ids
        mats[name] = sp.matrix
    rows = []
    for uid in labelled:
        hist, rel = history[uid], relevant[uid]
        latest = recent[uid]['latest_buy']
        prefix = prefix_of(latest, hist)
        w = np.zeros(len(ids))
        for i, c in hist.items():
            w[index[i]] += c
        cos = {}
        for name, M in mats.items():
            p = w @ M
            n = np.linalg.norm(p)
            cos[name] = M @ (p / n) if n else np.zeros(len(ids))
        row = {'u': rm.uhash(uid), 'cutoff': cutoff, 'new': bool(rel - set(hist)), 'grid': {},
               'pop': starter.ndcg10(latest, rel)}
        for x in ('llm',) + tuple(EXTRA):
            row['grid'][x] = [starter.ndcg10(rm.blend_fill(prefix, cos['e5'] + mu * cos[x], logpop,
                                                           pop_rank_arr, ids, LAM, index), rel) for mu in MUS]
        rows.append(row)
    return {'cutoff': cutoff, 'warm_users': len(warm), 'labelled_users': len(labelled)}, rows


def main():
    t0 = time.perf_counter()
    starter = rm.load_starter()
    tabs = tables()
    blocks, rows = [], []
    for c in DEV_CUTOFFS:
        b, rs = run_cutoff(starter, c, tabs)
        blocks.append(b)
        rows.extend(rs)
        print(c, b, flush=True)
    xs = ('llm',) + tuple(EXTRA)
    curves, chosen = {}, {}
    for x in xs:
        curves[x] = {sp: [macro(rows, blocks, cs, lambda r, k=k: r['grid'][x][k]) for k in range(len(MUS))]
                     for sp, cs in (('tune', TUNE_CUTOFFS), ('test', TEST_CUTOFFS))}
        chosen[x] = max(range(len(MUS)), key=lambda k: (round(curves[x]['tune'][k], 12), -k))
    arms = {'pop_fill': lambda r: r['pop'], 'e5_blend': lambda r: r['grid']['llm'][0]}
    for x in xs:
        arms[f'e5+{x}'] = (lambda r, x=x: r['grid'][x][chosen[x]])
    test = [r for r in rows if r['cutoff'] in TEST_CUTOFFS]
    res = {a: macro(rows, blocks, TEST_CUTOFFS, f) for a, f in arms.items()}
    pairs = {f'e5+{x}-e5_blend': paired(test, arms[f'e5+{x}'], arms['e5_blend']) for x in xs}
    out = {'mus': MUS, 'mu_star': {x: MUS[k] for x, k in chosen.items()}, 'curves': curves,
           'test_macro_all_warm': res, 'paired_test_labelled': pairs, 'seconds': round(time.perf_counter() - t0, 1)}
    (S / 'outputs').mkdir(exist_ok=True)
    (S / 'outputs' / 'ensemble_fill_metrics.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    lb = res['pop_fill']
    print('mu*:', out['mu_star'])
    for a, v in res.items():
        print(f'  {a:<12} {v:.5f} ({(v / lb - 1) * 100:+.2f}%)')
    for k, v in pairs.items():
        print(f"  {k:<18} {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] better {v['better']} worse {v['worse']}")
    print('test curve (all-warm macro) per mu:')
    for x in xs:
        print('  ', x, [round(v, 5) for v in curves[x]['test']])


if __name__ == '__main__':
    main()
