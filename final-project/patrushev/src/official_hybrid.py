"""Patrushev's part of the final project: the Hybrid role (an LLM ranker of the fill shortlist) on an
official evaluation package.

The HW3 design (hw-module-2-3/patrushev, protocol fixed in commit 4bf8d34) is applied unchanged to the
package's frozen protocol. The latest_buy prefix stays. For every official user with a free slot, a
shortlist of the 20 never-bought eligible assets, in popularity order or in Kosychev's llm_blend / e5_blend
order (his lambda from HW3, chosen on labels that end before 2021-04-01), is shown to zero-shot Qwen3-1.7B,
which picks and orders the F free slots. The control of each arm is the same shortlist in its initial
order (latest_buy, llm_blend, e5_blend). The only change to the HW3 prompt is the window length, read
from protocol.json (60 days on the official packages instead of 30). Nothing is tuned on the package.

Arms: R_pop, R_llm (main), R_e5, R_llm_blind (no history; ablation), and *_strict sensitivity variants
(repaired answers treated as fallbacks). The supplied LLM Ranker is compared through the package's
reference_metrics (aggregate; the package gives no per-user values).

Run from the repository root:
  python final-project/patrushev/src/official_hybrid.py prepare --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
  for arm in R_llm R_e5 R_pop R_llm_blind; do    # Apple silicon, MLX; any machine with mlx works
    python hw-module-2-3/patrushev/src/run_llm_prompts.py <Qwen3-1.7B snapshot> \\
        final-project/patrushev/outputs/<package>/prompts_$arm.jsonl \\
        final-project/patrushev/outputs/<package>/answers_$arm.jsonl final-project/patrushev/outputs/<package>/run_meta.json
  done
  python final-project/patrushev/src/official_hybrid.py evaluate --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'hw-module-2-3' / 'patrushev' / 'src'))

from common_p import ARMS, HW2_EMBED_DIR, K, LAMBDA, SHORT, describe, parse_answer, prompt_text, ranked_fill  # noqa: E402
from common3 import DATA  # noqa: E402
from embeddings import load_tables, vectors_for  # noqa: E402  (Kosychev, hw-module-2-2/src)
from fill import DenseSpace, popularity_fill, prefix_of  # noqa: E402
from run_main import blend_fill, uhash  # noqa: E402  (Kosychev, hw-module-2-3/src)

CONTROL_NAME = {'pop': 'latest_buy', 'llm': 'llm_blend', 'e5': 'e5_blend'}   # = CONTROLS with pop_fill -> latest_buy
PAIRS = (('R_llm', 'llm_blend'), ('R_e5', 'e5_blend'), ('R_pop', 'latest_buy'), ('R_llm', 'R_llm_blind'),
         ('R_llm_blind', 'llm_blend'), ('R_llm', 'latest_buy'), ('R_e5', 'latest_buy'), ('llm_blend', 'latest_buy'),
         ('e5_blend', 'latest_buy'), ('R_llm_strict', 'llm_blend'), ('R_e5_strict', 'e5_blend'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise SystemExit(f'CHECK FAILED: {message}')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def write_jsonl(path, rows):
    with Path(path).open('w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


def paired_bootstrap(a, b, reps=5000, seed=0):
    """Mean of a - b over all official users, user-level percentile bootstrap (as Kosychev's official_run.py)."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boots = np.sort(d[rng.integers(0, len(d), size=(reps, len(d)))].mean(1))
    return {'mean_diff': float(d.mean()), 'better': int((d > 1e-12).sum()), 'worse': int((d < -1e-12).sum()),
            'ci95': [float(boots[int(0.025 * reps)]), float(boots[int(0.975 * reps) - 1])]}


def package(args):
    pkg = args.package.resolve()
    protocol = json.loads((pkg / 'protocol.json').read_text(encoding='utf-8'))
    for name, digest in protocol['source_sha256'].items():
        require(sha256(args.data_dir / name) == digest, f'dataset checksum {name}')
    require(sha256(pkg / protocol['users_file']) == protocol['users_sha256'], 'user-list checksum')
    out = REPO / 'final-project' / 'patrushev' / 'outputs' / pkg.name
    out.mkdir(parents=True, exist_ok=True)
    starter = load_module('package_starter', pkg / 'far_trans_starter' / 'starter.py')
    return pkg, protocol, out, starter


def prepare(args):
    pkg, protocol, out, starter = package(args)
    cutoff, horizon = protocol['cutoff'], protocol['horizon_days']
    require('2021-04-01' <= cutoff, 'lambda was tuned on labels that are not strictly before the cutoff')
    t0 = time.perf_counter()
    assets, profiles, history, truth, end, _ = starter.load_data(args.data_dir, cutoff, horizon)
    users = starter.select_users(profiles, history, protocol['cohort'], None, pkg / protocol['users_file'])
    require(len(users) == protocol['users'] and len(assets) == protocol['eligible_assets']
            and end == protocol['end_exclusive'] and all(history.get(u) for u in users), 'frozen protocol')
    ids = sorted(assets)
    eligible, index = set(ids), {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    pop_order = starter.order(pop)
    pop_rank = {i: r for r, i in enumerate(pop_order)}
    pop_rank_arr = np.array([pop_rank[i] for i in ids])
    logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
    features = {i: starter.tokens(r) for i, r in assets.items()}
    contexts, _ = starter.contexts_for(users, assets, profiles, history, features, pop, cutoff, 50, False)
    events = starter.scan_recent_events(args.data_dir, cutoff, assets)
    recent = starter.recency_rankings(contexts, pop, events)
    tables, _ = load_tables(HW2_EMBED_DIR)
    mats = {}
    for name, key in (('llm', 'llm_fill'), ('e5', 'e5_fill')):
        space = DenseSpace(vectors_for(assets, tables[key]))       # stops if an eligible asset has no vector
        require(space.ids == ids, 'row order')
        mats[name] = space.matrix
    text = {i: describe(assets[i]) for i in ids}
    windows, labels = [], []
    for uid in users:                                              # users.txt order
        hist = history[uid]
        latest = recent[uid]['latest_buy']
        prefix = prefix_of(latest, hist)
        require(popularity_fill(prefix, pop_order) == latest, 'pop_fill != latest_buy')
        free = K - len(prefix)
        taken = set(prefix)
        short = {}
        if free:
            require(taken == set(hist), 'with free slots the prefix holds every past asset')
            short['pop'] = [i for i in pop_order if i not in taken][:SHORT]
            weights = np.zeros(len(ids))
            for i, c in hist.items():
                weights[index[i]] += c
            for name, m in mats.items():
                profile = weights @ m
                norm = np.linalg.norm(profile)
                cos = m @ (profile / norm) if norm else np.zeros(len(ids))
                score = np.round(cos + LAMBDA[name] * logpop, 12)
                score[[index[i] for i in prefix]] = -np.inf
                short[name] = [ids[r] for r in np.lexsort((pop_rank_arr, -score))[:SHORT]]
                require(blend_fill(prefix, cos, logpop, pop_rank_arr, ids, LAMBDA[name], index) == prefix + short[name][:free],
                        "Kosychev's blend_fill must equal the shortlist head")
            for name, lst in short.items():
                require(len(lst) == SHORT and not set(lst) & set(hist) and set(lst) <= eligible, f'{name} shortlist')
        last_buy, last_sell = {}, {}
        for ts, isin, kind in events.get(uid, ()):
            require(ts < cutoff, 'event at or after the cutoff')
            d = last_buy if kind == 'Buy' else last_sell
            if isin not in d or ts > d[isin]:
                d[isin] = ts
        key = f'{cutoff}|{uhash(uid)}'
        windows.append({'key': key, 'cutoff': cutoff, 'u': uhash(uid), 'hist_assets': len(hist), 'prefix': prefix,
                        'free': free, 'history': [{'isin': i, 'text': text[i], 'buys': int(hist[i]),
                                                   'last_buy': last_buy.get(i, ''), 'last_sell': last_sell.get(i, '')}
                                                  for i in prefix],
                        'shortlists': {s: [{'isin': i, 'text': text[i], 'buyers': int(pop[i]), 'pop_rank': pop_rank[i] + 1}
                                           for i in lst] for s, lst in short.items()}})
        rel = truth.get(uid, set()) & eligible
        labels.append({'key': key, 'uid': uid, 'relevant': sorted(rel), 'new': sorted(rel - set(hist)),
                       'latest_buy': latest})
    write_jsonl(out / 'windows.jsonl', windows)                    # label-free model inputs
    write_jsonl(out / 'labels.jsonl', labels)
    with_free = [w for w in windows if w['free']]
    for arm, (source, with_history) in ARMS.items():
        rows = []
        for w in with_free:
            p = prompt_text(w, source, with_history, horizon)
            rows.append({'key': w['key'], 'arm': arm, 'free': w['free'], 'prompt': p,
                         'prompt_sha256': hashlib.sha256(p.encode()).hexdigest()})
        write_jsonl(out / f'prompts_{arm}.jsonl', rows)
    meta = {'package': pkg.name, 'protocol': {k: protocol[k] for k in ('cutoff', 'end_exclusive', 'horizon_days', 'users',
                                                                       'eligible_assets', 'nonempty_truth')},
            'protocol_json_sha256': sha256(pkg / 'protocol.json'), 'prompt_window_days': horizon,
            'lambda': LAMBDA, 'shortlist': SHORT, 'users': len(windows), 'users_with_free_slot': len(with_free),
            'labelled_users': sum(bool(r['relevant']) for r in labels),
            'labelled_users_with_new_asset': sum(bool(r['new']) for r in labels),
            'prompts_per_arm': len(with_free), 'preparation_seconds': round(time.perf_counter() - t0, 2)}
    (out / 'prepare_meta.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=1))


def evaluate(args):
    pkg, protocol, out, starter = package(args)
    windows, labels = jsonl(out / 'windows.jsonl'), jsonl(out / 'labels.jsonl')
    require([w['key'] for w in windows] == [r['key'] for r in labels], 'windows and labels in the same order')
    answers = {}
    for arm in ARMS:
        prompts = {r['key']: r['prompt_sha256'] for r in jsonl(out / f'prompts_{arm}.jsonl')}
        got = {r['key']: r for r in jsonl(out / f'answers_{arm}.jsonl')}
        require(set(got) == set(prompts), f'{arm}: answers do not cover the prompts exactly')
        require(all(got[k]['prompt_sha256'] == prompts[k] for k in got), f'{arm}: answer for another prompt')
        answers[arm] = got
    assets = starter.load_data(args.data_dir, protocol['cutoff'], protocol['horizon_days'])[0]
    ids = sorted(assets)
    controls = list(CONTROL_NAME.values())
    arms = list(ARMS) + [a + '_strict' for a in ARMS]
    methods = controls + arms
    preds, status, per_user = {}, {a: Counter() for a in ARMS}, {m: [] for m in methods}
    problems = {a: Counter() for a in ARMS}
    diag = {a: Counter() for a in ARMS}
    for w, lab in zip(windows, labels):
        prefix, free = w['prefix'], w['free']
        lists = {}
        for src, ctrl in CONTROL_NAME.items():
            lists[ctrl] = prefix + ([c['isin'] for c in w['shortlists'][src]][:free] if free else [])
        require(lists['latest_buy'] == lab['latest_buy'], 'control latest_buy != the starter latest_buy')
        for arm, (src, _) in ARMS.items():
            if not free:
                lists[arm] = lists[arm + '_strict'] = list(prefix)
                continue
            isins = [c['isin'] for c in w['shortlists'][src]]
            picked, st, probs = parse_answer(answers[arm][w['key']]['text'], SHORT, free)
            status[arm][st] += 1
            problems[arm].update(probs)
            lists[arm] = prefix + ranked_fill(isins, picked, free)
            lists[arm + '_strict'] = prefix + ranked_fill(isins, picked if st == 'valid' else [], free)
            ctrl = lists[CONTROL_NAME[src]]
            diag[arm]['fill_identical_to_control'] += lists[arm] == ctrl
            diag[arm]['answers_skipping_all_initial_slots'] += bool(picked) and all(p >= free for p in picked)
            new = set(lab['new'])
            diag[arm]['new_purchases_gained_vs_control'] += len(new & (set(lists[arm]) - set(ctrl)))
            diag[arm]['new_purchases_lost_vs_control'] += len(new & (set(ctrl) - set(lists[arm])))
        rel = set(lab['relevant'])
        for m in methods:
            starter.validate_ranking(lists[m], ids)
            per_user[m].append(starter.ndcg10(lists[m], rel))
        preds[lab['uid']] = lists
    labelled = [bool(r['relevant']) for r in labels]
    metrics = {m: starter.aggregate([{'relevant_count': int(l), 'ndcg_at_10': v} for l, v in zip(labelled, per_user[m])])
               for m in methods}

    # Kosychev's committed run of the same package: his llm_blend / e5_blend lists must equal my controls
    kos = REPO / 'final-project' / 'kosychev' / 'outputs' / pkg.name / 'predictions_all_methods.csv'
    kos_check = None
    if kos.exists():
        his = {}
        with kos.open(encoding='utf-8', newline='') as f:
            for m, u, r, i in list(csv.reader(f))[1:]:
                if m in ('llm_blend', 'e5_blend', 'latest_buy'):
                    his.setdefault((m, u), {})[int(r)] = i
        kos_check = all([his[(m, u)][r] for r in range(1, K + 1)] == preds[u][m]
                        for u in preds for m in ('llm_blend', 'e5_blend', 'latest_buy'))
        require(kos_check, "controls differ from Kosychev's committed lists for this package")

    path = out / 'predictions_all_methods.csv'
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        for m in methods:
            for r in labels:
                writer.writerows((m, r['uid'], k, i) for k, i in enumerate(preds[r['uid']][m], 1))
    evaluator = {}
    for m in methods:
        done = subprocess.run([sys.executable, 'fkn_final_evaluate.py', '--data-dir', str(args.data_dir.resolve()),
                               '--predictions', str(path), '--method', m], cwd=pkg, check=True, capture_output=True, text=True)
        evaluator[m] = json.loads(done.stdout)
        require(evaluator[m]['metrics'] == metrics[m], f'evaluator score differs for {m}')
    reference = {}
    for name in ('ranker.json', 'encoder.json'):
        if (pkg / 'reference_metrics' / name).exists():
            reference.update(json.loads((pkg / 'reference_metrics' / name).read_text(encoding='utf-8')))
    if (pkg / 'reference_metrics' / 'result.json').exists():                # GSB/FKN v2 packages: one file, no Ranker
        reference.update(json.loads((pkg / 'reference_metrics' / 'result.json').read_text(encoding='utf-8'))['metrics'])
    for m in ('latest_buy',):
        require(abs(metrics[m]['ndcg_at_10'] - reference[m]['ndcg_at_10']) < 1e-12, f'{m} differs from reference_metrics')
    run_meta = json.loads((out / 'run_meta.json').read_text(encoding='utf-8'))
    prep = json.loads((out / 'prepare_meta.json').read_text(encoding='utf-8'))
    result = {
        'package': pkg.name, 'protocol': prep['protocol'], 'protocol_json_sha256': sha256(pkg / 'protocol.json'),
        'label': 'evaluated once with the HW3 settings; nothing tuned or selected on this package',
        'prompt_window_days': prep['prompt_window_days'], 'users_with_free_slot': prep['users_with_free_slot'],
        'labelled_users_with_new_asset': prep['labelled_users_with_new_asset'],
        'metrics': metrics,
        'paired_vs': {f'{a}-{b}': paired_bootstrap(per_user[a], per_user[b]) for a, b in PAIRS},
        'supplied_ranker_reference': {k: reference['llmrank'][k] for k in ('ndcg_at_10', 'ndcg_at_10_nonempty')}
        if 'llmrank' in reference else None,
        'supplied_ranker_candidate_order_reference': {k: reference['candidate_order_first10'][k] for k in ('ndcg_at_10', 'ndcg_at_10_nonempty')}
        if 'candidate_order_first10' in reference else None,
        'answer_status': {a: dict(status[a]) for a in ARMS}, 'answer_problems': {a: dict(problems[a]) for a in ARMS},
        'fallback_policy': 'repaired = ids read from objects or with unknown/duplicate ids dropped, missing slots completed '
                           'from the initial order; fallback = no usable id, initial order; *_strict treats repaired as fallback',
        'diagnostics': {a: dict(diag[a]) for a in ARMS},
        'checks': {'dataset_and_users_checksums': True, 'latest_buy_control_equals_starter': True,
                   'controls_equal_kosychev_committed_lists': kos_check, 'evaluator_equals_internal_for_all_methods': True,
                   'latest_buy_equals_reference_metrics': True},
        'evaluator_outputs': {m: {k: evaluator[m][k] for k in ('method', 'protocol_sha256', 'predictions_sha256', 'metrics')}
                              for m in methods},
        'generation': {'model': run_meta['model'], 'revision': run_meta['revision'], 'runtime': run_meta['runtime'],
                       'versions': run_meta['versions'], 'device': run_meta['device'], 'machine': run_meta.get('machine'),
                       'decoding': run_meta['decoding'], 'max_tokens': run_meta['max_tokens'], 'batch': run_meta['batch'],
                       'seconds_per_arm': {a: v['generation_seconds'] for a, v in run_meta['arms'].items()},
                       'windows_per_arm': {a: v['windows'] for a, v in run_meta['arms'].items()},
                       'model_load_seconds': run_meta['model_load_seconds'], 'preparation_seconds': prep['preparation_seconds']},
    }
    (out / 'official_metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"{'method':<18}{'all users':>11}{'nonempty':>10}")
    for m in methods:
        print(f"{m:<18}{metrics[m]['ndcg_at_10']:>11.4f}{metrics[m]['ndcg_at_10_nonempty']:>10.4f}")
    if result['supplied_ranker_reference']:
        print(f"{'supplied Ranker':<18}{result['supplied_ranker_reference']['ndcg_at_10']:>11.4f}"
              f"{result['supplied_ranker_reference']['ndcg_at_10_nonempty']:>10.4f}  (package reference)")
    for k, v in result['paired_vs'].items():
        print(f"{k:<26} {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] better {v['better']} worse {v['worse']}")
    print('status', result['answer_status'])
    print('diagnostics', result['diagnostics'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=('prepare', 'evaluate'))
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, default=DATA)
    args = ap.parse_args()
    (prepare if args.step == 'prepare' else evaluate)(args)


if __name__ == '__main__':
    main()
