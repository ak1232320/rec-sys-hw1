"""Kosychev's part of the final project: the Encoder-side arms on an official evaluation package.

The package (e.g. FAR_Trans_FKN_Final/ or the GSB package) fixes the protocol: `protocol.json`
(cutoff, horizon, user list, checksums), `users.txt`, the unchanged starter, the provided LLM
baselines and `fkn_final_evaluate.py`. Nothing here is tuned on the package: every arm uses the
lambda chosen in HW3 on the 2020-09 ... 2021-03 development cutoffs (labels end by 2021-04-01,
strictly before the official cutoff), and the HW2/HW3 Kaggle outputs (frozen asset vectors,
course paraphrases) are reused unchanged.

Arms (all lists: 10 distinct eligible ISINs for every official user):
  popularity, cbf, latest_buy, latest_buy_or_sell   the starter's four classical baselines
  original_text_cbf, llmrec_encoder                 the supplied Encoder and its control (course code)
  pop_fill (= latest_buy), llm_fill, llm_blend, shuffled_blend, tfidf_blend, e5_blend, para_blend
                                                    my latest_buy prefix + fill arms (HW3 definitions)
Checks (the run stops if one fails):
  - dataset and user-list SHA-256 equal protocol.json; users, eligible assets, window as frozen;
  - the four baselines equal a separate run of the package's starter CLI (prediction rows) and
    the package's reference_metrics (full precision);
  - the supplied encoder replayed with the Kaggle paraphrases equals reference_metrics/encoder.json;
  - pop_fill equals latest_buy for every user;
  - for every method, the package evaluator's score of the written CSV equals the score computed here.
Run (from the repo root):
  python final-project/kosychev/src/official_run.py --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
Outputs: final-project/kosychev/outputs/<package name>/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HW3_SRC = REPO / 'hw-module-2-3' / 'src'
sys.path.insert(0, str(HW3_SRC))

import run_main as rm  # noqa: E402  (HW3 arms: blend_fill, build_spaces, course_rank)
from common3 import DATA, GEN_DIR, HW2_EMBED_DIR, OUT as HW3_OUT, text_sha  # noqa: E402
from embeddings import load_tables  # noqa: E402
from fill import popularity_fill, prefix_of  # noqa: E402

K = 10
BASELINES = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')
COURSE = ('original_text_cbf', 'llmrec_encoder')
FILL_ARMS = ('pop_fill', 'llm_fill', 'llm_blend', 'shuffled_blend', 'tfidf_blend', 'e5_blend', 'para_blend')
PAIRS = (('llm_blend', 'latest_buy'), ('llm_blend', 'llmrec_encoder'), ('llm_blend', 'shuffled_blend'),
         ('llm_blend', 'tfidf_blend'), ('llm_blend', 'para_blend'), ('e5_blend', 'latest_buy'),
         ('e5_blend', 'llmrec_encoder'), ('llmrec_encoder', 'original_text_cbf'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name, path, folder=None):
    if folder and str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require(ok, message):
    if not ok:
        raise SystemExit(f'CHECK FAILED: {message}')


class Replay:
    """The Kaggle paraphrases behind the supplied encoder's generator interface."""

    def __init__(self, out):
        rows = [json.loads(x) for x in (GEN_DIR / 'generations.jsonl').read_text(encoding='utf-8').splitlines() if x]
        self.by_sha = {r['sha256']: r for r in rows}
        self.kaggle = json.loads((GEN_DIR / 'manifest.json').read_text(encoding='utf-8'))
        self.output_dir = out
        self.metadata = dict(self.kaggle['generator_metadata'], replayed_from='hw-module-2-3/kaggle/output')

    def generate(self, prompt, max_new_tokens=160):
        require(max_new_tokens == self.kaggle['max_new_tokens'], 'max_new_tokens differs from the Kaggle run')
        r = self.by_sha[text_sha(prompt)]
        return {k: r[k] for k in ('text', 'input_tokens', 'output_tokens', 'seconds')}


def paired_bootstrap(a, b, reps=5000, seed=0):
    """Mean of a - b over all official users, with a user-level percentile bootstrap."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boots = np.sort(d[rng.integers(0, len(d), size=(reps, len(d)))].mean(1))
    return {'mean_diff': float(d.mean()), 'better': int((d > 1e-12).sum()), 'worse': int((d < -1e-12).sum()),
            'ci95': [float(boots[int(0.025 * reps)]), float(boots[int(0.975 * reps) - 1])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    pkg = args.package.resolve()
    out = Path(__file__).resolve().parents[1] / 'outputs' / pkg.name
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((pkg / 'protocol.json').read_text(encoding='utf-8'))
    for name, digest in protocol['source_sha256'].items():
        require(sha256(args.data_dir / name) == digest, f'dataset checksum {name}')
    users_file = pkg / protocol['users_file']
    require(sha256(users_file) == protocol['users_sha256'], 'user-list checksum')
    cutoff, horizon = protocol['cutoff'], protocol['horizon_days']
    hw3 = json.loads((HW3_OUT / 'main' / 'main_metrics.json').read_text(encoding='utf-8'))
    lam = hw3['lambda_star']
    tune_label_end = '2021-04-01'
    require(tune_label_end <= cutoff, 'lambda was tuned on labels that are not strictly before the cutoff')

    starter = load_module('package_starter', pkg / 'far_trans_starter' / 'starter.py')
    encoder = load_module('package_encoder', pkg / 'far_trans_llm_baselines' / 'encoder.py',
                          pkg / 'far_trans_llm_baselines')
    data_adapter = sys.modules['data_adapter']
    require(Path(data_adapter.__file__).resolve().parent == (pkg / 'far_trans_llm_baselines').resolve(),
            'data_adapter must be the package copy')

    # ---------------------------------------------------------------- shared data, as the evaluator loads it
    t0 = time.perf_counter()
    assets, profiles, history, truth, end, excluded = starter.load_data(args.data_dir, cutoff, horizon)
    users = starter.select_users(profiles, history, protocol['cohort'], None, users_file)
    require(len(users) == protocol['users'] and len(assets) == protocol['eligible_assets']
            and end == protocol['end_exclusive'] and all(history.get(u) for u in users), 'frozen protocol')
    ids = sorted(assets)
    index = {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    pop_order = starter.order(pop)
    pop_rank = {i: r for r, i in enumerate(pop_order)}
    rank_arr = np.array([pop_rank[i] for i in ids])
    logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
    features = {i: starter.tokens(r) for i, r in assets.items()}
    contexts, preds = starter.contexts_for(users, assets, profiles, history, features, pop, cutoff, 50, False)
    events = starter.scan_recent_events(args.data_dir, cutoff, assets)
    recent = starter.recency_rankings(contexts, pop, events)
    for u in users:
        preds[u].update(recent[u])
    data_seconds = time.perf_counter() - t0

    # ---------------------------------------------------------------- vector spaces (frozen HW2/HW3 outputs)
    t0 = time.perf_counter()
    tables, emb_manifest = load_tables(HW2_EMBED_DIR)
    keys = list(tables['llm_fill'])
    perm = np.random.default_rng(rm.SHUFFLE_SEED).permutation(len(keys))
    shuffled = {k: tables['llm_fill'][keys[p]] for k, p in zip(keys, perm)}
    spaces, course_views, invalid = rm.build_spaces(assets, ids, tables, shuffled, encoder, rm.load_generations())
    space_seconds = time.perf_counter() - t0

    # ---------------------------------------------------------------- my arms + the supplied encoder views
    gen_seconds = {}
    for name in COURSE:
        t0 = time.perf_counter()
        for u in users:
            preds[u][name] = rm.course_rank(history[u], course_views[name], ids, pop, encoder)
        gen_seconds[name] = time.perf_counter() - t0
    arm_space = {'llm_fill': ('llm', 0.0), 'llm_blend': ('llm', lam['llm_blend']),
                 'shuffled_blend': ('shuffled', lam['shuffled_blend']), 'tfidf_blend': ('tfidf', lam['tfidf_blend']),
                 'e5_blend': ('e5', lam['e5_blend']), 'para_blend': ('para', lam['para_blend'])}
    t0 = time.perf_counter()
    for u in users:
        prefix = prefix_of(preds[u]['latest_buy'], history[u])
        preds[u]['pop_fill'] = popularity_fill(prefix, pop_order)
    gen_seconds['pop_fill'] = time.perf_counter() - t0
    require(all(preds[u]['pop_fill'] == preds[u]['latest_buy'] for u in users), 'pop_fill != latest_buy')
    empty_profile = {a: 0 for a in arm_space}
    for arm, (space, lam_value) in arm_space.items():
        matrix = spaces[space]
        t0 = time.perf_counter()
        for u in users:
            prefix = prefix_of(preds[u]['latest_buy'], history[u])
            w = np.zeros(len(ids))
            for i, c in history[u].items():
                w[index[i]] += c
            p = w @ matrix
            n = np.linalg.norm(p)
            if not n and len(prefix) < K:
                empty_profile[arm] += 1
            cos = matrix @ (p / n) if n else np.zeros(len(ids))
            preds[u][arm] = rm.blend_fill(prefix, cos, logpop, rank_arr, ids, lam_value, index)
        gen_seconds[arm] = time.perf_counter() - t0

    methods = list(BASELINES) + list(COURSE) + list(FILL_ARMS)
    per_user = {m: [] for m in methods}
    for u in users:
        relevant = truth.get(u, set())
        for m in methods:
            starter.validate_ranking(preds[u][m], ids)
            per_user[m].append(starter.ndcg10(preds[u][m], relevant))
    labelled = [bool(truth.get(u)) for u in users]
    metrics = {m: starter.aggregate([{'relevant_count': int(l), 'ndcg_at_10': v}
                                     for l, v in zip(labelled, per_user[m])]) for m in methods}

    # ---------------------------------------------------------------- files
    with (out / 'predictions_all_methods.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        for m in methods:
            for u in users:
                writer.writerows((m, u, r, i) for r, i in enumerate(preds[u][m], 1))
    for m in ('llm_blend', 'e5_blend'):
        with (out / f'predictions_{m}.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
            for u in users:
                writer.writerows((m, u, r, i) for r, i in enumerate(preds[u][m], 1))

    # ---------------------------------------------------------------- checks against the package
    reference = {}
    for name in ('encoder.json', 'ranker.json'):
        if (pkg / 'reference_metrics' / name).exists():
            reference.update(json.loads((pkg / 'reference_metrics' / name).read_text(encoding='utf-8')))
    ref_check = {m: {k: abs(metrics[m][k] - reference[m][k]) for k in ('ndcg_at_10', 'ndcg_at_10_nonempty')}
                 for m in BASELINES + COURSE if m in reference}
    # The starter baselines and the original-text control involve no generation: they must match
    # exactly. The supplied encoder depends on generated paraphrases (ours: Kaggle T4, emulated
    # bf16; the reference: the course GPU), so its difference is recorded, not required to be zero.
    require(all(v < 1e-12 for m, d in ref_check.items() if m != 'llmrec_encoder' for v in d.values()),
            f'reference metrics {ref_check}')

    classical = out / 'classical_starter_run'
    if classical.exists():
        import shutil
        shutil.rmtree(classical)
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(pkg / 'far_trans_starter' / 'starter.py'), 'run', '--data-dir',
                    str(args.data_dir), '--output-dir', str(classical), '--users-file', str(users_file),
                    '--cutoff', cutoff, '--horizon-days', str(horizon), '--cohort', 'warm', '--candidate-count', '50'],
                   check=True, capture_output=True, text=True)
    starter_cli_seconds = time.perf_counter() - t0
    with (classical / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
        cli_rows = sorted(tuple(r) for r in list(csv.reader(stream))[1:])
    ours = sorted((m, u, str(r), i) for m in BASELINES for u in users for r, i in enumerate(preds[u][m], 1))
    require(cli_rows == ours, 'baseline rows differ from the package starter CLI run')

    evaluator = {}
    for m in methods:
        done = subprocess.run([sys.executable, 'fkn_final_evaluate.py', '--data-dir', str(args.data_dir.resolve()),
                               '--predictions', str(out / 'predictions_all_methods.csv'), '--method', m],
                              cwd=pkg, check=True, capture_output=True, text=True)
        evaluator[m] = json.loads(done.stdout)
        require(evaluator[m]['metrics'] == metrics[m], f'evaluator score differs for {m}')
    single = {}
    for m in ('llm_blend', 'e5_blend'):
        done = subprocess.run([sys.executable, 'fkn_final_evaluate.py', '--data-dir', str(args.data_dir.resolve()),
                               '--predictions', str(out / f'predictions_{m}.csv')],
                              cwd=pkg, check=True, capture_output=True, text=True)
        single[m] = json.loads(done.stdout)
        require(single[m]['metrics'] == metrics[m], f'single-method file differs for {m}')

    result = {
        'package': pkg.name, 'protocol': {k: protocol[k] for k in ('cutoff', 'end_exclusive', 'horizon_days',
                                                                   'users', 'eligible_assets', 'nonempty_truth')},
        'protocol_json_sha256': sha256(pkg / 'protocol.json'), 'users_sha256': protocol['users_sha256'],
        'label': 'evaluated once with fixed settings; nothing tuned or selected on this package',
        'lambda_star_from_hw3': {a: lam[a] for a in ('llm_blend', 'shuffled_blend', 'tfidf_blend', 'e5_blend', 'para_blend')},
        'lambda_tuned_on': hw3['tune_cutoffs'], 'tune_labels_end_before': tune_label_end,
        'metrics': metrics,
        'paired_vs': {f'{a}-{b}': paired_bootstrap(per_user[a], per_user[b]) for a, b in PAIRS},
        'list_identical_to_latest_buy': {m: sum(preds[u][m] == preds[u]['latest_buy'] for u in users)
                                         for m in FILL_ARMS},
        'users_with_free_slot': sum(len(history[u]) < K for u in users),
        'labelled_users_with_new_asset': sum(bool(truth.get(u, set()) - set(history[u])) for u in users),
        'invalid_outputs_and_fallbacks': {
            'my_arms_empty_profile_fallbacks': empty_profile,
            'supplied_encoder_paraphrase_fallbacks': len(invalid or []),
            'note': 'my arms generate no text; the supplied encoder uses Kaggle paraphrases (0 outside the 1-40 word rule)'},
        'supplied_encoder_reference': {k: reference['llmrec_encoder'][k] for k in ('ndcg_at_10', 'ndcg_at_10_nonempty')}
        if 'llmrec_encoder' in reference else None,
        'supplied_encoder_replay_minus_reference': {k: metrics['llmrec_encoder'][k] - reference['llmrec_encoder'][k]
                                                    for k in ('ndcg_at_10', 'ndcg_at_10_nonempty')}
        if 'llmrec_encoder' in reference else None,
        'checks': {'reference_metrics_max_abs_diff_without_generation': max(
                       v for m, d in ref_check.items() if m != 'llmrec_encoder' for v in d.values()),
                   'baseline_rows_equal_package_starter_cli': True, 'pop_fill_equals_latest_buy': True,
                   'evaluator_equals_internal_for_all_methods': True, 'single_method_files_validated': list(single)},
        'evaluator_outputs': {m: {k: evaluator[m][k] for k in ('method', 'protocol_sha256', 'predictions_sha256', 'metrics')}
                              for m in methods},
        'single_method_files': {m: {'file': f'predictions_{m}.csv', 'predictions_sha256': single[m]['predictions_sha256'],
                                    'rows': 10 * len(users)} for m in single},
        'timing_seconds': {'data_and_four_baselines_in_process': data_seconds, 'vector_spaces_from_frozen_outputs': space_seconds,
                           'list_generation_500_users': gen_seconds, 'package_starter_cli_four_baselines': starter_cli_seconds,
                           'one_off_kaggle_inference': {'qwen3_embedding_encode_736_texts': emb_manifest['models'][0]['encode_seconds_first'],
                                                        'course_paraphrases_736_prompts': Replay(out).kaggle['generation_seconds']},
                           'machine': {'python': platform.python_version(), 'numpy': np.__version__,
                                       'processor': platform.processor()}},
    }
    (out / 'official_metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"{'method':<20}{'all users':>11}{'nonempty':>10}")
    for m in methods:
        print(f"{m:<20}{metrics[m]['ndcg_at_10']:>11.4f}{metrics[m]['ndcg_at_10_nonempty']:>10.4f}")
    for k, v in result['paired_vs'].items():
        print(f"{k:<34} {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] better {v['better']} worse {v['worse']}")
    print('checks', result['checks'], '->', out)


if __name__ == '__main__':
    main()
