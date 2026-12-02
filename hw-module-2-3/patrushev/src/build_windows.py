"""Build label-free ranker inputs and, separately, the labels, for one evaluation set.

Sets (fixed before any comparison; see evidence/preregistration.md):
  demo   the HW2 teaching sample: the starter's first 100 warm users at 2021-06-01, ALL of them
  pilot  one tune cutoff (2021-03-01), labelled user-windows: prompt and parser check only, no claims
  test   Kosychev's six test cutoffs 2021-06-01 ... 2022-09-01, labelled user-windows
Users are the starter's warm as-of customers (select_users 'warm'), never filtered by future
purchases. In 'pilot' and 'test' only labelled windows get lists: an unlabelled window scores 0
under every list, so all-warm means divide the labelled sum by the warm count (as Kosychev does).

Per window (label-free file): the recency prefix, F = 10 - |prefix| free slots, the customer's
dated history facts and three shortlists of SHORT never-bought assets (popularity order; Kosychev's
llm_blend and e5_blend orders with his lambda*). The first F items of each shortlist are checked
to equal the control fill (latest_buy's popularity fill, his blend_fill). Labels and the four
baselines' nDCG@10 go to a separate file that the ranker code never opens.

Run (from hw-module-2-3/patrushev):  python src/build_windows.py demo|pilot|test
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common_p import (DATA, DEMO_CUTOFF, DEMO_USERS, EV, HORIZON_DAYS, HW2_EMBED_DIR, K, KOSYCHEV_MAIN,
                      LAMBDA, OUT, PILOT_CUTOFF, SHORT, TEST_CUTOFFS, describe, load_starter)
from embeddings import load_tables, vectors_for          # Kosychev, hw-module-2-2/src
from fill import DenseSpace, popularity_fill, prefix_of   # Kosychev, hw-module-2-2/src
from run_main import blend_fill, protocol_hash, uhash     # Kosychev, hw-module-2-3/src

SETS = {'demo': (DEMO_CUTOFF,), 'pilot': (PILOT_CUTOFF,), 'test': tuple(TEST_CUTOFFS)}


def build_cutoff(starter, cutoff, demo_mode, tables, data_dir=DATA):
    t0 = time.perf_counter()
    assets, profiles, history, truth, end, _ = starter.load_data(data_dir, cutoff, HORIZON_DAYS)
    warm = starter.select_users(profiles, history, 'warm', 0, None)
    demo = starter.select_users(profiles, history, 'warm', DEMO_USERS, None)
    ids = sorted(assets)
    eligible = set(ids)
    index = {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    pop_order = starter.order(pop)
    pop_rank = {i: r for r, i in enumerate(pop_order)}
    pop_rank_arr = np.array([pop_rank[i] for i in ids])
    logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
    relevant = {u: truth.get(u, set()) & eligible for u in warm}
    users = demo if demo_mode else [u for u in warm if relevant[u]]
    features = {i: starter.tokens(r) for i, r in assets.items()}
    contexts, base = starter.contexts_for(users, assets, profiles, history, features, pop, cutoff, 50, False)
    events = starter.scan_recent_events(data_dir, cutoff, assets)
    recent = starter.recency_rankings(contexts, pop, events)
    mats = {}
    for name, key in (('llm', 'llm_fill'), ('e5', 'e5_fill')):
        space = DenseSpace(vectors_for(assets, tables[key]))
        assert space.ids == ids, 'row order'
        mats[name] = space.matrix
    text = {i: describe(assets[i]) for i in ids}
    windows, labels = [], []
    for uid in users:
        hist = history[uid]
        latest = recent[uid]['latest_buy']
        prefix = prefix_of(latest, hist)
        assert popularity_fill(prefix, pop_order) == latest, 'pop_fill != latest_buy'
        free = K - len(prefix)
        taken = set(prefix)
        if free:
            assert taken == set(hist), 'with free slots the prefix holds every past asset'
        short = {'pop': [i for i in pop_order if i not in taken][:SHORT]} if free else {}
        weights = np.zeros(len(ids))
        for i, c in hist.items():
            weights[index[i]] += c
        for name, m in (mats.items() if free else ()):
            profile = weights @ m
            norm = np.linalg.norm(profile)
            cos = m @ (profile / norm) if norm else np.zeros(len(ids))
            score = np.round(cos + LAMBDA[name] * logpop, 12)
            score[[index[i] for i in prefix]] = -np.inf
            short[name] = [ids[r] for r in np.lexsort((pop_rank_arr, -score))[:SHORT]]
            if free:   # the control fill: Kosychev's blend_fill must equal the shortlist head
                assert blend_fill(prefix, cos, logpop, pop_rank_arr, ids, LAMBDA[name], index) == prefix + short[name][:free]
        for name, lst in short.items():
            assert len(lst) == SHORT and not set(lst) & taken and set(lst) <= eligible
            assert not set(lst) & set(hist), f'{name}: a shortlist item was bought before'
        last_buy, last_sell = {}, {}
        for ts, isin, kind in events.get(uid, ()):
            assert ts < cutoff, 'event at or after the cutoff'
            d = last_buy if kind == 'Buy' else last_sell
            if isin not in d or ts > d[isin]:
                d[isin] = ts
        hist_facts = [{'isin': i, 'text': text[i], 'buys': int(hist[i]), 'last_buy': last_buy.get(i, ''),
                       'last_sell': last_sell.get(i, '')} for i in prefix]
        key = f'{cutoff}|{uhash(uid)}'
        windows.append({'key': key, 'cutoff': cutoff, 'u': uhash(uid), 'demo': uid in demo,
                        'hist_assets': len(hist), 'prefix': prefix, 'free': free, 'history': hist_facts,
                        'shortlists': {s: [{'isin': i, 'text': text[i], 'buyers': int(pop[i]),
                                            'pop_rank': pop_rank[i] + 1} for i in lst] for s, lst in short.items()}})
        rel = relevant[uid]
        lists = {'popularity': base[uid]['popularity'], 'cbf': base[uid]['cbf'], 'latest_buy': latest,
                 'latest_buy_or_sell': recent[uid]['latest_buy_or_sell']}
        for name, ranking in lists.items():
            starter.validate_ranking(ranking, ids)
        labels.append({'key': key, 'uid': uid, 'relevant': sorted(rel), 'new': sorted(rel - set(hist)),
                       'baseline': {n: starter.ndcg10(r, rel) for n, r in lists.items()}})
    block = {'cutoff': cutoff, 'end_exclusive': end, 'eligible_assets': len(ids), 'warm_users': len(warm),
             'labelled_users': sum(1 for u in warm if relevant[u]), 'windows': len(windows),
             'windows_with_free_slot': sum(w['free'] > 0 for w in windows),
             'protocol_hash_all_warm': protocol_hash(starter, cutoff, warm, assets, end) if data_dir == DATA else None,
             'protocol_hash_demo_100': protocol_hash(starter, cutoff, demo, assets, end) if data_dir == DATA else None,
             'preparation_seconds': round(time.perf_counter() - t0, 2)}
    return block, windows, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('set', choices=sorted(SETS))
    name = ap.parse_args().set
    lam = json.loads(KOSYCHEV_MAIN.read_text(encoding='utf-8'))['lambda_star']
    assert lam['llm_blend'] == LAMBDA['llm'] and lam['e5_blend'] == LAMBDA['e5'], f'lambda* changed: {lam}'
    starter = load_starter()
    tables, manifest = load_tables(HW2_EMBED_DIR)
    blocks, windows, labels = [], [], []
    for cutoff in SETS[name]:
        block, w, lab = build_cutoff(starter, cutoff, name == 'demo', tables)
        blocks.append(block)
        windows += w
        labels += lab
        print(name, block, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    with (OUT / f'windows_{name}.jsonl').open('w', encoding='utf-8') as f:
        f.writelines(json.dumps(w, ensure_ascii=False) + '\n' for w in windows)
    with (OUT / f'labels_{name}.jsonl').open('w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in labels)
    summary = {'set': name, 'cutoffs': list(SETS[name]), 'shortlist': SHORT, 'lambda_star': LAMBDA,
               'embedding_models': [{k: m[k] for k in ('key', 'repo', 'revision')} for m in manifest['models']],
               'blocks': blocks}
    (EV / f'windows_{name}.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
