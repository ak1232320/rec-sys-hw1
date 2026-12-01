"""HW3 main experiment: a popularity-aware LLM fill, tuned on early cutoffs, tested on later ones.

Method (pre-registered in the HW2 report, Discussion): keep the `latest_buy` recency prefix and
fill its free slots by
        score(i) = cos(profile, v_i) + lambda * log(1 + buyers_i),
v = frozen Qwen3-Embedding-0.6B vectors of the as-of asset text (computed on Kaggle in HW2,
reused unchanged), buyers = the starter's popularity (distinct earlier buyers), profile = the
buy-count-weighted sum of the user's history vectors. Ties: rounded score, then popularity rank.
lambda is chosen per space on TUNE_CUTOFFS (2020-09-01, 2020-12-01, 2021-03-01; their labels end
by 2021-04-01) by the primary metric, mean nDCG@10 over all warm users. Every claim uses
TEST_CUTOFFS (2021-06-01 ... 2022-09-01) and the HW2 100-user sample (cutoff 2021-06-01).

Fill arms (same prefix, same rule; only the vector space or one component changes):
  pop_fill        popularity order (= latest_buy)                               control
  llm_fill        LLM cosine, lambda = 0 (the HW2 method)                       prior removed
  llm_blend       LLM cosine + lambda* prior                                    MAIN
  shuffled_blend  as llm_blend, vectors permuted across texts (seed 0)          ABLATION
  tfidf_blend     same rule, TF-IDF of the same text                            matched control
  e5_blend        same rule, multilingual-e5-base vectors                       non-LLM encoder
  para_blend      same rule, the course LLM-Rec view (original + Qwen3-1.7B paraphrase TF-IDF)
Full-list references: the starter's four baselines, and the course's `llmrec_encoder` and
`original_text_cbf` (provided LLM comparison), scored with the course's own functions.

Users: all warm as-of customers per cutoff (starter select_users 'warm', 0), never filtered by
future purchases. Unlabelled users score 0 under every list, so lists are scored for labelled
users and all-user means divide by the warm count. Development results, not benchmark scores.
Run (from hw-module-2-3/):  python src/run_main.py      -> outputs/main/*.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter

import numpy as np

from common3 import (DATA, DEMO_CUTOFF, DEMO_USERS, DEV_CUTOFFS, GEN_DIR, HORIZON_DAYS,
                     HW2_EMBED_DIR, OUT, PROMPTS_FILE, TEST_CUTOFFS, TUNE_CUTOFFS, asset_text,
                     load_course_encoder, load_starter, text_sha)
from embeddings import load_tables, vectors_for
from fill import DenseSpace, popularity_fill, prefix_of, tfidf_vectors

K = 10
LAMBDAS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0,
           1.5, 2.0, 3.0, 5.0)
SPACES = ('llm', 'shuffled', 'tfidf', 'e5', 'para')
BASELINES = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')
COURSE_METHODS = ('original_text_cbf', 'llmrec_encoder')
SHUFFLE_SEED = 0


# ----------------------------------------------------------------------------- spaces
def dense(sparse, ids):
    """{isin: {term: w}} -> L2-normalised float64 matrix in `ids` order (zero rows stay zero)."""
    vocab = {t: n for n, t in enumerate(sorted({t for v in sparse.values() for t in v}))}
    m = np.zeros((len(ids), len(vocab)))
    for r, isin in enumerate(ids):
        for t, w in sparse.get(isin, {}).items():
            m[r, vocab[t]] = w
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


def load_generations():
    """Kaggle paraphrases keyed by prompt sha256, or None before the notebook has run."""
    path = GEN_DIR / 'generations.jsonl'
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    return {r['sha256']: r['text'] for r in rows}


def course_views(encoder, assets, ids, generations):
    """The course encoder's two views for these assets, built with its own functions.

    Mirrors encoder.main(): documents = source_text; generated = paraphrase, replaced by the
    source text when it breaks the course rule (empty or > 40 words; on_invalid='fallback').
    """
    documents = {i: encoder.source_text(assets[i]) for i in ids}
    generated, invalid = {}, []
    for i, text in documents.items():
        value = generations[text_sha(encoder.paraphrase_prompt(text))].strip()
        if not value or len(value.split()) > 40:
            invalid.append(i)
            value = text
        generated[i] = value
    original = encoder.tfidf(documents)
    combined = encoder.combine_views(original, encoder.tfidf(generated))
    return {'original_text_cbf': original, 'llmrec_encoder': combined}, invalid


def build_spaces(cutoff_assets, ids, tables, shuffled_table, encoder, generations):
    spaces = {'tfidf': dense(tfidf_vectors({i: asset_text(cutoff_assets[i]) for i in ids}), ids)}
    for name, table in (('llm', tables['llm_fill']), ('e5', tables['e5_fill']), ('shuffled', shuffled_table)):
        space = DenseSpace(vectors_for(cutoff_assets, table))
        if space.ids != ids:
            raise AssertionError('row order')
        spaces[name] = space.matrix
    course, invalid = None, None
    if generations is not None:
        course, invalid = course_views(encoder, cutoff_assets, ids, generations)
        spaces['para'] = dense(course['llmrec_encoder'], ids)
    return spaces, course, invalid


# ----------------------------------------------------------------------------- fills
def blend_fill(prefix, cos, logpop, pop_rank_arr, ids, lam, index):
    """prefix + top free slots by (-round(cos + lam*logpop, 12), popularity rank)."""
    free = K - len(prefix)
    if free <= 0:
        return list(prefix[:K])
    score = np.round(cos + lam * logpop, 12)
    score[[index[i] for i in prefix]] = -np.inf
    picked = np.lexsort((pop_rank_arr, -score))[:free]
    return list(prefix) + [ids[r] for r in picked]


def course_rank(hist, vectors, eligible, pop, encoder):
    """The course's predict() for one user and one view (cold profile -> popularity)."""
    scores = encoder.history_scores(hist, vectors)
    if not any(scores.values()):
        scores = pop
    return sorted(eligible, key=lambda i: (-scores.get(i, 0.0), i))[:K]


def protocol_hash(starter, cutoff, users, assets, end):
    """The starter's protocol hash (built as in starter.py main(), via the HW2 helper)."""
    from run_demo import starter_protocol
    args = argparse.Namespace(cutoff=cutoff, data_dir=DATA)
    return starter_protocol(starter, args, users, assets, end)['protocol_hash']


def uhash(uid):
    return hashlib.sha256(('hw3:' + uid).encode()).hexdigest()[:16]


def run_cutoff(starter, encoder, cutoff, tables, shuffled_table, generations, demo_only=False):
    t0 = time.perf_counter()
    assets, profiles, history, truth, end, _ = starter.load_data(DATA, cutoff, HORIZON_DAYS)
    warm = starter.select_users(profiles, history, 'warm', 0, None)
    demo = starter.select_users(profiles, history, 'warm', DEMO_USERS, None)
    ids = sorted(assets)
    eligible_set = set(ids)
    index = {i: r for r, i in enumerate(ids)}
    pop = starter.popularity_scores(history, assets)
    pop_order = starter.order(pop)
    pop_rank = {i: r for r, i in enumerate(pop_order)}
    pop_rank_arr = np.array([pop_rank[i] for i in ids])
    logpop = np.log1p(np.array([pop[i] for i in ids], dtype=float))
    relevant = {u: truth.get(u, set()) & eligible_set for u in warm}
    labelled = [u for u in (demo if demo_only else warm) if relevant[u]]
    features = {i: starter.tokens(r) for i, r in assets.items()}
    contexts, base = starter.contexts_for(labelled, assets, profiles, history, features, pop,
                                          cutoff, 50, False)
    events = starter.scan_recent_events(DATA, cutoff, assets)
    recent = starter.recency_rankings(contexts, pop, events)
    spaces, course, invalid = build_spaces(assets, ids, tables, shuffled_table, encoder, generations)
    prep_seconds = time.perf_counter() - t0

    rows, seconds, empty_profile = [], Counter(), Counter()
    for uid in labelled:
        hist, rel = history[uid], relevant[uid]
        latest = recent[uid]['latest_buy']
        prefix = prefix_of(latest, hist)
        if popularity_fill(prefix, pop_order) != latest:
            raise AssertionError(f'{cutoff}: pop_fill != latest_buy')
        new = {i for i in rel if i not in hist}
        row = {'u': uhash(uid), 'cutoff': cutoff, 'demo': uid in demo, 'hist': len(hist),
               'free': K - len(prefix), 'relevant': len(rel), 'new': sorted(new),
               'baseline': {}, 'course': {}, 'grid': {}, 'same': {}, 'hits': {},
               'pop_hits': len(new & set(latest))}
        lists = {'popularity': base[uid]['popularity'], 'cbf': base[uid]['cbf'],
                 'latest_buy': latest, 'latest_buy_or_sell': recent[uid]['latest_buy_or_sell']}
        for name, ranking in lists.items():
            starter.validate_ranking(ranking, ids)
            row['baseline'][name] = starter.ndcg10(ranking, rel)
        if course is not None:
            for name in COURSE_METHODS:
                t = time.perf_counter()
                ranking = course_rank(hist, course[name], ids, pop, encoder)
                seconds[name] += time.perf_counter() - t
                row['course'][name] = starter.ndcg10(ranking, rel)
        weights = np.zeros(len(ids))
        for i, c in hist.items():
            weights[index[i]] += c
        for name, matrix in spaces.items():
            t = time.perf_counter()
            profile = weights @ matrix
            norm = np.linalg.norm(profile)
            cos = matrix @ (profile / norm) if norm else np.zeros(len(ids))
            if not norm and row['free']:
                empty_profile[name] += 1          # no usable vector: the fill falls back to popularity
            grid, same, hits = [], [], []
            for lam in LAMBDAS:
                ranking = blend_fill(prefix, cos, logpop, pop_rank_arr, ids, lam, index)
                grid.append(starter.ndcg10(ranking, rel))
                same.append(ranking == latest)
                hits.append(len(new & set(ranking)))
            row['grid'][name], row['same'][name], row['hits'][name] = grid, same, hits
            seconds[name] += time.perf_counter() - t
        rows.append(row)
    block = {'cutoff': cutoff, 'end_exclusive': end, 'eligible_assets': len(ids),
             'warm_users': len(warm), 'labelled_users': len(labelled),
             'labelled_with_free_slot': sum(r['free'] > 0 for r in rows),
             'labelled_with_new': sum(bool(r['new']) for r in rows),
             'course_paraphrase_invalid_assets': None if invalid is None else len(invalid),
             'empty_profile_fallbacks': dict(empty_profile),
             'protocol_hash_all_warm': protocol_hash(starter, cutoff, warm, assets, end),
             'protocol_hash_demo_100': protocol_hash(starter, cutoff, demo, assets, end),
             'preparation_seconds': round(prep_seconds, 2),
             'scoring_seconds': {k: round(v, 3) for k, v in seconds.items()}}
    return block, rows, {'assets': assets, 'pop_rank': pop_rank, 'history': history, 'demo': demo}


# ----------------------------------------------------------------------------- summaries
def arm_value(row, arm, lam_index):
    """nDCG@10 of one named arm for one labelled user-window."""
    if arm in BASELINES:
        return row['baseline'][arm]
    if arm in COURSE_METHODS:
        return row['course'].get(arm)
    if arm == 'pop_fill':
        return row['baseline']['latest_buy']
    if arm == 'llm_fill':
        return row['grid']['llm'][0]
    space = arm.replace('_blend', '')
    return row['grid'][space][lam_index[arm]]


def choose_lambdas(blocks, rows):
    """lambda* per space: best macro all-warm nDCG@10 over TUNE_CUTOFFS (ties -> smaller)."""
    curves, chosen = {}, {}
    warm = {b['cutoff']: b['warm_users'] for b in blocks}
    for space in SPACES:
        if not all(space in r['grid'] for r in rows):
            continue
        curve = {}
        for split, cutoffs in (('tune', TUNE_CUTOFFS), ('test', TEST_CUTOFFS)):
            curve[split] = [sum(sum(r['grid'][space][k] for r in rows if r['cutoff'] == c) / warm[c]
                                for c in cutoffs) / len(cutoffs) for k in range(len(LAMBDAS))]
        curves[space] = curve
        best = max(range(len(LAMBDAS)), key=lambda k: (round(curve['tune'][k], 12), -k))
        chosen[space] = best
    return curves, chosen


def clustered(rows, a, b, lam_index, reps=2000, seed=0):
    """Paired a - b over user-windows; 95% CI from a bootstrap that resamples customers."""
    diffs = [(r['u'], arm_value(r, a, lam_index) - arm_value(r, b, lam_index)) for r in rows]
    by_user = {}
    for u, d in diffs:
        s = by_user.setdefault(u, [0.0, 0])
        s[0] += d
        s[1] += 1
    sums = np.array([v[0] for v in by_user.values()])
    counts = np.array([v[1] for v in by_user.values()])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), size=(reps, len(sums)))
    boots = np.sort(sums[pick].sum(1) / counts[pick].sum(1))
    values = [d for _, d in diffs]
    return {'windows': len(values), 'customers': len(sums),
            'better': sum(d > 1e-12 for d in values), 'worse': sum(d < -1e-12 for d in values),
            'equal': sum(abs(d) <= 1e-12 for d in values), 'mean_diff': float(np.mean(values)),
            'ci95_customer_bootstrap': [float(boots[int(0.025 * reps)]), float(boots[int(0.975 * reps) - 1])]}


ARMS_FILL = ('pop_fill', 'llm_fill', 'llm_blend', 'shuffled_blend', 'tfidf_blend', 'e5_blend', 'para_blend')
PAIRS = (('llm_blend', 'pop_fill'), ('llm_blend', 'shuffled_blend'), ('llm_blend', 'llm_fill'),
         ('llm_blend', 'tfidf_blend'), ('llm_blend', 'e5_blend'), ('llm_blend', 'para_blend'),
         ('shuffled_blend', 'pop_fill'), ('tfidf_blend', 'pop_fill'), ('e5_blend', 'pop_fill'),
         ('para_blend', 'pop_fill'))


def summarise(blocks, rows, lam_index, arms):
    warm = {b['cutoff']: b['warm_users'] for b in blocks}
    out = {}
    for split, cutoffs in (('tune', TUNE_CUTOFFS), ('test', TEST_CUTOFFS)):
        per = {}
        for c in cutoffs:
            rs = [r for r in rows if r['cutoff'] == c]
            wn = [r for r in rs if r['new']]
            per[c] = {a: {'all_warm': sum(arm_value(r, a, lam_index) for r in rs) / warm[c],
                          'labelled': sum(arm_value(r, a, lam_index) for r in rs) / len(rs),
                          'with_new': sum(arm_value(r, a, lam_index) for r in wn) / len(wn)}
                      for a in arms}
        macro = {a: {m: sum(per[c][a][m] for c in cutoffs) / len(cutoffs)
                     for m in ('all_warm', 'labelled', 'with_new')} for a in arms}
        span = {a: [min(per[c][a]['all_warm'] for c in cutoffs), max(per[c][a]['all_warm'] for c in cutoffs)]
                for a in arms}
        beats_pop = {a: sum(per[c][a]['all_warm'] > per[c]['pop_fill']['all_warm'] + 1e-12 for c in cutoffs)
                     for a in arms}
        out[split] = {'cutoffs': list(cutoffs), 'warm_user_windows': sum(warm[c] for c in cutoffs),
                      'labelled_user_windows': sum(1 for r in rows if r['cutoff'] in cutoffs),
                      'with_new_user_windows': sum(1 for r in rows if r['cutoff'] in cutoffs and r['new']),
                      'macro': macro, 'range_all_warm': span, 'cutoffs_above_pop_fill': beats_pop,
                      'per_cutoff': per}
    test_rows = [r for r in rows if r['cutoff'] in TEST_CUTOFFS]
    out['test']['paired_labelled'] = {f'{a}-{b}': clustered(test_rows, a, b, lam_index)
                                      for a, b in PAIRS if a in arms and b in arms}
    return out


def demo_table(rows, lam_index, arms, n_users):
    demo = [r for r in rows if r['demo'] and r['cutoff'] == DEMO_CUTOFF]
    table = {}
    for a in arms:
        values = [arm_value(r, a, lam_index) for r in demo]
        if any(v is None for v in values):
            continue
        table[a] = {'users': n_users, 'nonempty_truth_users': len(values),
                    'ndcg_at_10': sum(values) / n_users,
                    'ndcg_at_10_nonempty': sum(values) / len(values)}
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    started = time.perf_counter()
    starter, encoder = load_starter(), load_course_encoder()
    tables, manifest = load_tables(HW2_EMBED_DIR)
    keys = list(tables['llm_fill'])                       # exported text order (manifest)
    perm = np.random.default_rng(SHUFFLE_SEED).permutation(len(keys))
    shuffled_table = {k: tables['llm_fill'][keys[p]] for k, p in zip(keys, perm)}
    generations = load_generations()
    blocks, rows, demo_ctx = [], [], None
    for cutoff in DEV_CUTOFFS:
        block, cut_rows, ctx = run_cutoff(starter, encoder, cutoff, tables, shuffled_table, generations)
        blocks.append(block)
        rows.extend(cut_rows)
        if cutoff == DEMO_CUTOFF:
            demo_ctx = ctx
        print(cutoff, {k: block[k] for k in ('warm_users', 'labelled_users', 'labelled_with_new',
                                             'preparation_seconds')}, flush=True)
    curves, chosen = choose_lambdas(blocks, rows)
    lam_index = {f'{s}_blend': k for s, k in chosen.items()}
    lam_index['shuffled_blend'] = chosen['llm']          # ablation: the main arm's lambda, vectors permuted
    arms = list(BASELINES) + [a for a in ARMS_FILL if a in ('pop_fill', 'llm_fill') or a in lam_index]
    if generations is not None:
        arms += list(COURSE_METHODS)
    summary = summarise(blocks, rows, lam_index, arms)
    result = {
        'method': 'fill score = cos + lambda * log(1 + buyers); lambda per space chosen on tune cutoffs',
        'tune_cutoffs': list(TUNE_CUTOFFS), 'test_cutoffs': list(TEST_CUTOFFS),
        'lambdas': list(LAMBDAS),
        'lambda_star': {a: LAMBDAS[k] for a, k in lam_index.items()},
        'lambda_curves_all_warm_macro': curves,
        'shuffle_seed': SHUFFLE_SEED, 'arms': arms,
        'paraphrases_available': generations is not None,
        'embedding_models': [{k: m[k] for k in ('key', 'repo', 'revision')} for m in manifest['models']],
        'demo_100': demo_table(rows, lam_index, arms, DEMO_USERS),
        'splits': summary, 'per_cutoff_blocks': blocks,
        'seconds': round(time.perf_counter() - started, 1)}
    out = OUT / 'main'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'main_metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    with (out / 'windows.jsonl').open('w', encoding='utf-8') as stream:      # gitignored, for diagnose.py
        for r in rows:
            stream.write(json.dumps(r) + '\n')
    print('lambda*:', result['lambda_star'])
    for a in arms:
        m = summary['test']['macro'][a]
        print(f"  {a:<20} test all-warm {m['all_warm']:.4f}  labelled {m['labelled']:.4f}  with-new {m['with_new']:.4f}")
    print('demo-100:', {a: round(v['ndcg_at_10'], 4) for a, v in result['demo_100'].items()})
    print(f"wrote {out} in {result['seconds']} s")


if __name__ == '__main__':
    main()
