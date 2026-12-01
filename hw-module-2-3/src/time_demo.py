"""Recommendation-generation time of every arm on the HW2 100-user sample (local CPU).

Preparation (data loading, vector spaces, course views) is timed separately from list
generation; model inference happened once on Kaggle and is reported from its manifests.
Each arm builds the Top-10 lists of all 100 users at its lambda*; median of 5 repeats.
Run (from hw-module-2-3/):  python src/time_demo.py     -> outputs/main/timing_demo.json
"""
from __future__ import annotations

import json
import platform
import statistics
import time

import numpy as np

from common3 import DATA, DEMO_CUTOFF, DEMO_USERS, HORIZON_DAYS, HW2_EMBED_DIR, OUT, load_course_encoder, load_starter
from embeddings import load_tables
from fill import prefix_of
import run_main as rm

REPEATS = 5


def main():
    metrics = json.loads((OUT / 'main' / 'main_metrics.json').read_text(encoding='utf-8'))
    lam = metrics['lambda_star']
    starter, encoder = load_starter(), load_course_encoder()
    t = time.perf_counter()
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, DEMO_CUTOFF, HORIZON_DAYS)
    users = starter.select_users(profiles, history, 'warm', DEMO_USERS, None)
    ids = sorted(assets)
    index = {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    pop_order = starter.order(pop)
    pop_rank = {i: r for r, i in enumerate(pop_order)}
    rank_arr = np.array([pop_rank[i] for i in ids])
    logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
    events = starter.scan_recent_events(DATA, DEMO_CUTOFF, assets)
    recent = starter.recency_rankings({u: {'eligible_asset_ids': ids} for u in users}, pop, events)
    data_seconds = time.perf_counter() - t
    tables, _ = load_tables(HW2_EMBED_DIR)
    keys = list(tables['llm_fill'])
    perm = np.random.default_rng(rm.SHUFFLE_SEED).permutation(len(keys))
    shuffled = {k: tables['llm_fill'][keys[p]] for k, p in zip(keys, perm)}
    t = time.perf_counter()
    spaces, course, _ = rm.build_spaces(assets, ids, tables, shuffled, encoder, rm.load_generations())
    space_seconds = time.perf_counter() - t

    def run_space(name, lam_value):
        matrix = spaces[name]
        for u in users:
            hist = history[u]
            prefix = prefix_of(recent[u]['latest_buy'], hist)
            w = np.zeros(len(ids))
            for i, c in hist.items():
                w[index[i]] += c
            p = w @ matrix
            n = np.linalg.norm(p)
            cos = matrix @ (p / n) if n else np.zeros(len(ids))
            rm.blend_fill(prefix, cos, logpop, rank_arr, ids, lam_value, index)

    jobs = {'llm_fill': lambda: run_space('llm', 0.0)}
    for arm, value in lam.items():
        space = arm.replace('_blend', '')
        if space in spaces:
            jobs[arm] = (lambda s, v: (lambda: run_space(s, v)))(space, value)
    if course is not None:
        for name in rm.COURSE_METHODS:
            jobs[name] = (lambda nm: (lambda: [rm.course_rank(history[u], course[nm], ids, pop, encoder)
                                               for u in users]))(name)
    seconds = {}
    for arm, job in jobs.items():
        runs = []
        for _ in range(REPEATS):
            t = time.perf_counter()
            job()
            runs.append(time.perf_counter() - t)
        seconds[arm] = statistics.median(runs)
    out = {'users': len(users), 'repeats': REPEATS, 'statistic': 'median wall-clock seconds',
           'data_and_baseline_inputs_seconds': data_seconds, 'vector_spaces_seconds': space_seconds,
           'list_generation_seconds': seconds,
           'machine': {'python': platform.python_version(), 'numpy': np.__version__,
                       'platform': platform.platform(), 'processor': platform.processor()}}
    (OUT / 'main' / 'timing_demo.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
