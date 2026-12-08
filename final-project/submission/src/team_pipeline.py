"""Team final method v1: Starchenko's logistic-regression prefix + Kosychev's mE5 popularity-prior fill.

    list(user) = top-min(10, |P|) of P ordered by the LR model      (P = the user's past bought assets)
               + free slots filled by cos_mE5(profile, v) + 0.03 * log(1 + buyers)   over eligible assets not in the prefix

Components, all fixed before any official package existed:
  - LR prefix: Starchenko's Session 1 model (hw-module-2-1/experiments/starchenko: pilot_gate.fit_lr,
    pilot_prefix_lr.build, imported unchanged), trained on the six windows with cutoffs 2019-03-01 ...
    2020-06-01 (labels end by 2020-07-01). Features at the evaluation cutoff follow his Session 2
    lr_control.py (commit bb64f11) line by line, with the cutoff and the users as parameters.
  - mE5 fill: Kosychev's HW3 rule and lambda (hw-module-2-3, lambda chosen on development labels that end
    before 2021-04-01), frozen multilingual-e5-base vectors from the HW2 Kaggle run.
Arms for the paper: latest_buy; lr_pop (LR prefix, popularity fill); e5_fill (recency prefix, mE5 fill);
lr_e5 (final); lr_llm (LR prefix, Qwen3-Embedding fill, lambda 0.75: the LLM encoder inside the final pipeline).

Checks (the run stops if one fails): package checksums and frozen protocol; the LR integration reproduces
Starchenko's HW2 result on the 100 teaching users exactly (0.034270535542113255); every P starts with the
latest_buy prefix; per user nDCG(lr_e5) = nDCG(lr_pop) + nDCG(e5_fill) - nDCG(latest_buy); the package
evaluator scores the submitted predictions.csv and every arm exactly as computed here.
Run (from the repo root):
  python final-project/submission/src/team_pipeline.py --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
Outputs: final-project/submission/outputs/<package>/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'final-project' / 'kosychev' / 'src'))
sys.path.insert(0, str(REPO / 'hw-module-2-1' / 'experiments' / 'starchenko'))

from official_run import DATA, load_module, paired_bootstrap, require, sha256  # noqa: E402
import run_main as rm  # noqa: E402  (on sys.path via official_run)
from common3 import HW2_EMBED_DIR, OUT as HW3_OUT  # noqa: E402
from embeddings import load_tables, vectors_for  # noqa: E402
from fill import DenseSpace, popularity_fill, prefix_of  # noqa: E402
from pilot_gate import TRAIN_ONLY, fit_lr, load_all  # noqa: E402  (Starchenko, Session 1, unchanged)
from pilot_prefix_lr import build  # noqa: E402  (Starchenko, Session 1, unchanged)

K = 10
FINAL = 'lr_prefix_e5_fill'
ARMS = ('latest_buy', 'lr_pop', 'e5_fill', FINAL, 'lr_llm')
HW2_LR_RESULT = 0.034270535542113255      # Starchenko, hw-module-2-2/starchenko/results/change_lr/metrics.json @ bb64f11


def train_lr():
    t0 = time.perf_counter()
    data = load_all(DATA)
    X, y = [], []
    for c in TRAIN_ONLY:
        for u, P, feats, t, F in build(c, data):
            for i, f in zip(P, feats):
                X.append(f)
                y.append(1 if i in t else 0)
    predict, weights = fit_lr(X, y, iters=150)
    return predict, {'train_cutoffs': TRAIN_ONLY, 'train_pairs': len(X), 'positive_rate': sum(y) / len(y),
                     'fit_seconds_incl_data_load': time.perf_counter() - t0,
                     'weights_standardized': {k: round(v, 3) for k, v in sorted(weights.items(), key=lambda p: -abs(p[1]))}}


def lr_orders(predict, starter, cutoff, users, assets, history, pop, events):
    """Starchenko's lr_control.py scoring step, parametrised by cutoff and users."""
    cut = date.fromisoformat(cutoff)
    days = lambda d: (cut - date.fromisoformat(d)).days
    orders = {}
    for uid in users:
        buys, sells = {}, {}
        for d, isin, kind in sorted(events.get(uid, ())):
            (buys if kind == 'Buy' else sells).setdefault(isin, []).append(d)
        P = sorted(buys, key=lambda i: (-date.fromisoformat(buys[i][-1]).toordinal(), i))
        require(set(P) == set(history[uid]), f'{uid}: past assets differ from the starter history')
        user_last = max(b[-1] for b in buys.values())
        probs = {}
        for rank, i in enumerate(P):
            b = buys[i]
            n = len(b)
            span = days(b[0]) - days(b[-1])
            f = {'log_days_since_last': math.log1p(days(b[-1])),
                 'log_buy_count': math.log1p(n),
                 'log_days_since_first': math.log1p(days(b[0])),
                 'log_recency_rank': math.log1p(rank),
                 'log_mean_gap': math.log1p(span / (n - 1)) if n > 1 else 0.0,
                 'single_buy': 1.0 if n == 1 else 0.0,
                 'sold_after_last_buy': 1.0 if sells.get(i, [''])[-1] > b[-1] else 0.0,
                 'log_user_days_since_any_buy': math.log1p(days(user_last)),
                 'log_user_distinct': math.log1p(len(P)),
                 'log_asset_popularity': math.log1p(pop[i]),
                 f'cat={assets[i]["assetCategory"]}': 1.0}
            probs[i] = predict(f)
        orders[uid] = (P, sorted(P, key=lambda i: (-probs[i], P.index(i))))
    return orders


def check_hw2(predict, starter):
    """LR prefix + popularity fill on the HW2 100 users must give Starchenko's HW2 value exactly."""
    cutoff = '2021-06-01'
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, cutoff, 30)
    users = starter.select_users(profiles, history, 'warm', 100, None)
    pop = starter.popularity_scores(history, assets)
    pop_order = starter.order(pop)
    events = starter.scan_recent_events(DATA, cutoff, assets)
    orders = lr_orders(predict, starter, cutoff, users, assets, history, pop, events)
    values = []
    for u in users:
        P, lr = orders[u]
        F = [i for i in pop_order if i not in set(P)]
        values.append(starter.ndcg10((lr + F)[:K], truth.get(u, set()) & set(assets)))
    mean = sum(values) / len(values)
    require(abs(mean - HW2_LR_RESULT) < 1e-12, f'LR integration gives {mean}, Starchenko HW2 {HW2_LR_RESULT}')
    return mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    args = parser.parse_args()
    pkg = args.package.resolve()
    out = Path(__file__).resolve().parents[1] / 'outputs' / pkg.name
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((pkg / 'protocol.json').read_text(encoding='utf-8'))
    for name, digest in protocol['source_sha256'].items():
        require(sha256(DATA / name) == digest, f'dataset checksum {name}')
    users_file = pkg / protocol['users_file']
    require(sha256(users_file) == protocol['users_sha256'], 'user-list checksum')
    cutoff, horizon = protocol['cutoff'], protocol['horizon_days']
    require('2021-04-01' <= cutoff, 'the mE5 lambda was chosen on labels that are not before this cutoff')
    require('2020-07-01' <= cutoff, 'the LR was trained on labels that are not before this cutoff')
    lam = json.loads((HW3_OUT / 'main' / 'main_metrics.json').read_text(encoding='utf-8'))['lambda_star']
    starter = load_module('package_starter', pkg / 'far_trans_starter' / 'starter.py')

    predict, lr_meta = train_lr()                                   # training: reported separately
    hw2_check = check_hw2(predict, starter)

    t_total = time.perf_counter()                                   # end-to-end generation for the final method
    t0 = time.perf_counter()
    assets, profiles, history, truth, end, excluded = starter.load_data(DATA, cutoff, horizon)
    users = starter.select_users(profiles, history, protocol['cohort'], None, users_file)
    require(len(users) == protocol['users'] and len(assets) == protocol['eligible_assets']
            and end == protocol['end_exclusive'], 'frozen protocol')
    ids = sorted(assets)
    index = {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    pop_order = starter.order(pop)
    pop_rank = {i: r for r, i in enumerate(pop_order)}
    rank_arr = np.array([pop_rank[i] for i in ids])
    logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
    events = starter.scan_recent_events(DATA, cutoff, assets)
    recent = starter.recency_rankings({u: {'eligible_asset_ids': ids} for u in users}, pop, events)
    data_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    orders = lr_orders(predict, starter, cutoff, users, assets, history, pop, events)
    lr_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    tables, _ = load_tables(HW2_EMBED_DIR)
    spaces = {'e5': DenseSpace(vectors_for(assets, tables['e5_fill'])).matrix,
              'llm': DenseSpace(vectors_for(assets, tables['llm_fill'])).matrix}
    vector_seconds = time.perf_counter() - t0

    def fill(prefix, u, space, lam_value):
        w = np.zeros(len(ids))
        for i, c in history[u].items():
            w[index[i]] += c
        matrix = spaces[space]
        p = w @ matrix
        n = np.linalg.norm(p)
        cos = matrix @ (p / n) if n else np.zeros(len(ids))
        return rm.blend_fill(prefix, cos, logpop, rank_arr, ids, lam_value, index), not n

    preds, fallbacks, fill_seconds = {u: {} for u in users}, {a: 0 for a in ARMS}, 0.0
    for u in users:
        latest = recent[u]['latest_buy']
        P, lr = orders[u]
        rec_prefix = prefix_of(latest, history[u])
        require(rec_prefix == P[:len(rec_prefix)] and popularity_fill(rec_prefix, pop_order) == latest,
                f'{u}: recency prefix differs from latest_buy')
        lr_prefix = lr[:min(K, len(P))]
        preds[u]['latest_buy'] = latest
        preds[u]['lr_pop'] = popularity_fill(lr_prefix, pop_order)
        preds[u]['e5_fill'], _ = fill(rec_prefix, u, 'e5', lam['e5_blend'])
        t0 = time.perf_counter()
        preds[u][FINAL], empty = fill(lr_prefix, u, 'e5', lam['e5_blend'])
        fill_seconds += time.perf_counter() - t0
        fallbacks[FINAL] += empty and len(lr_prefix) < K
        preds[u]['lr_llm'], empty = fill(lr_prefix, u, 'llm', lam['llm_blend'])
        fallbacks['lr_llm'] += empty and len(lr_prefix) < K
    generation_seconds = time.perf_counter() - t_total

    per_user = {a: [] for a in ARMS}
    for u in users:
        rel = truth.get(u, set())
        for a in ARMS:
            starter.validate_ranking(preds[u][a], ids)
            per_user[a].append(starter.ndcg10(preds[u][a], rel))
    worst = max(abs(f - (l + e - b)) for f, l, e, b in
                zip(per_user[FINAL], per_user['lr_pop'], per_user['e5_fill'], per_user['latest_buy']))
    require(worst < 1e-12, f'prefix/fill additivity broken ({worst})')
    labelled = [bool(truth.get(u)) for u in users]
    metrics = {a: starter.aggregate([{'relevant_count': int(l), 'ndcg_at_10': v} for l, v in zip(labelled, per_user[a])])
               for a in ARMS}

    def write(path, methods):
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
            for m in methods:
                for u in users:
                    writer.writerows((m, u, r, i) for r, i in enumerate(preds[u][m], 1))

    write(out / 'predictions.csv', [FINAL])
    write(out / 'predictions_all_arms.csv', list(ARMS))
    evaluate = lambda path, method=None: json.loads(subprocess.run(
        [sys.executable, 'fkn_final_evaluate.py', '--data-dir', str(DATA.resolve()), '--predictions', str(path)]
        + (['--method', method] if method else []), cwd=pkg, check=True, capture_output=True, text=True).stdout)
    submitted = evaluate(out / 'predictions.csv')
    require(submitted['method'] == FINAL and submitted['metrics'] == metrics[FINAL], 'evaluator differs on predictions.csv')
    arms_eval = {a: evaluate(out / 'predictions_all_arms.csv', a) for a in ARMS}
    require(all(arms_eval[a]['metrics'] == metrics[a] for a in ARMS), 'evaluator differs on an arm')
    (out / 'evaluator_output_predictions_csv.json').write_text(json.dumps(submitted, indent=2) + '\n', encoding='utf-8')

    result = {
        'package': pkg.name, 'final_method': FINAL,
        'protocol': {k: protocol[k] for k in ('cutoff', 'end_exclusive', 'horizon_days', 'users', 'eligible_assets', 'nonempty_truth')},
        'protocol_json_sha256': sha256(pkg / 'protocol.json'),
        'label': 'evaluated once with fixed settings; nothing tuned or selected on this package',
        'settings': {'lr': {k: lr_meta[k] for k in ('train_cutoffs', 'train_pairs', 'positive_rate', 'weights_standardized')},
                     'e5_lambda': lam['e5_blend'], 'llm_lambda': lam['llm_blend'],
                     'e5_model': 'intfloat/multilingual-e5-base@835193815a3936a24a0ee7dc9e3d48c1fbb19c55',
                     'llm_embedding_model': 'Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'},
        'metrics': metrics,
        'package_reference_metrics': {m: v for name in ('encoder.json', 'ranker.json')
                                      if (pkg / 'reference_metrics' / name).exists()
                                      for m, v in json.loads((pkg / 'reference_metrics' / name).read_text(encoding='utf-8')).items()},
        'paired_vs': {f'{a}-{b}': paired_bootstrap(per_user[a], per_user[b]) for a, b in
                      ((FINAL, 'latest_buy'), (FINAL, 'e5_fill'), (FINAL, 'lr_pop'), (FINAL, 'lr_llm'),
                       ('lr_pop', 'latest_buy'), ('e5_fill', 'latest_buy'), ('lr_llm', 'lr_pop'))},
        'lr_order_differs_from_recency_users': sum(orders[u][1] != orders[u][0] for u in users),
        'users_with_more_than_10_past_assets': sum(len(orders[u][0]) > K for u in users),
        'fallbacks': {'empty_profile_popularity_fill': fallbacks, 'generated_text': 'none (no generation in the final method)'},
        'checks': {'lr_integration_reproduces_starchenko_hw2': hw2_check, 'additivity_max_abs_diff': worst,
                   'evaluator_equals_internal': True, 'recency_prefix_equals_latest_buy': True},
        'evaluator_output_predictions_csv': submitted,
        'timing_seconds': {'training_lr_once_incl_data_load': lr_meta['fit_seconds_incl_data_load'],
                           'end_to_end_generation_all_arms_500_users': generation_seconds,
                           'of_which_data_loading': data_seconds, 'of_which_lr_scoring': lr_seconds,
                           'of_which_vector_lookup': vector_seconds, 'of_which_final_fill': fill_seconds,
                           'preprocessing_cached': 'mE5 vectors computed once on a Kaggle T4 (1.8 s for 736 texts), stored in the repository',
                           'machine': {'python': platform.python_version(), 'numpy': np.__version__,
                                       'processor': platform.processor()}}}
    (out / 'team_metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for a in ARMS:
        print(f"{a:<20}{metrics[a]['ndcg_at_10']:.4f}  {metrics[a]['ndcg_at_10_nonempty']:.4f}")
    for k, v in result['paired_vs'].items():
        print(f"{k:<32}{v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] {v['better']}/{v['worse']}")
    print('checks', result['checks'], 'final predictions sha256', submitted['predictions_sha256'][:16])


if __name__ == '__main__':
    main()
