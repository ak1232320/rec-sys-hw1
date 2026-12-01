"""Tests for the HW3 blend fill, its spaces and the course-encoder replay.

Run (from hw-module-2-3/):  python -m unittest discover -s tests -v
Unit tests use synthetic data; integration tests read the FAR-Trans CSVs (skipped if absent).
No test loads or downloads a model.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import run_main as rm  # noqa: E402
from common3 import DATA, DEMO_CUTOFF, HORIZON_DAYS, HW2, load_course_encoder, load_starter  # noqa: E402
from fill import SparseSpace, popularity_fill, score_fill, tfidf_vectors  # noqa: E402

HAVE_DATA = (DATA / 'transactions.csv').exists()
IDS = [f'A{i:02d}' for i in range(30)]
INDEX = {i: r for r, i in enumerate(IDS)}


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    pops = rng.permutation(np.arange(1, 31) * 7)               # distinct popularity counts
    pop = dict(zip(IDS, pops.tolist()))
    pop_order = sorted(IDS, key=lambda i: (-pop[i], i))
    pop_rank = {i: r for r, i in enumerate(pop_order)}
    return pop, pop_order, pop_rank, np.array([pop_rank[i] for i in IDS]), np.log1p(pops.astype(float))


class BlendFill(unittest.TestCase):
    def test_lambda_zero_equals_the_hw2_score_fill(self):
        pop, pop_order, pop_rank, rank_arr, logpop = synthetic()
        rng = random.Random(1)
        for _ in range(50):
            cos = np.round(np.array([rng.choice([0.1, 0.2, 0.3, rng.random()]) for _ in IDS]), 6)
            prefix = rng.sample(IDS, rng.randint(0, 9))
            ours = rm.blend_fill(prefix, cos, logpop, rank_arr, IDS, 0.0, INDEX)
            hw2 = score_fill(prefix, IDS, dict(zip(IDS, cos.tolist())), pop_rank)
            self.assertEqual(ours, hw2)

    def test_large_lambda_is_the_popularity_fill(self):
        pop, pop_order, pop_rank, rank_arr, logpop = synthetic()
        cos = np.linspace(1, 0, len(IDS))
        prefix = ['A05', 'A17']
        self.assertEqual(rm.blend_fill(prefix, cos, logpop, rank_arr, IDS, 1e6, INDEX),
                         popularity_fill(prefix, pop_order))

    def test_prefix_is_kept_and_never_repeated(self):
        pop, pop_order, pop_rank, rank_arr, logpop = synthetic()
        cos = np.ones(len(IDS))
        for prefix in ([], ['A01'], IDS[:9], IDS[:10], IDS[:12]):
            ranking = rm.blend_fill(prefix, cos, logpop, rank_arr, IDS, 0.1, INDEX)
            self.assertEqual(len(ranking), 10)
            self.assertEqual(len(set(ranking)), 10)
            self.assertEqual(ranking[:min(10, len(prefix))], prefix[:10])

    def test_dense_tfidf_cosine_equals_the_hw2_sparse_space(self):
        texts = {i: f'fund {i} {"bond" if n % 3 else "stock"} market{n % 4}' for n, i in enumerate(IDS)}
        vectors = tfidf_vectors(texts)
        matrix = rm.dense(vectors, IDS)
        hist = {'A03': 2, 'A11': 1}
        sparse = SparseSpace(vectors).scores(hist)
        w = np.zeros(len(IDS))
        for i, c in hist.items():
            w[INDEX[i]] = c
        p = w @ matrix
        cos = matrix @ (p / np.linalg.norm(p))
        for i in IDS:
            self.assertAlmostEqual(cos[INDEX[i]], sparse.get(i, 0.0), places=12)


class CourseReplay(unittest.TestCase):
    def test_invalid_paraphrase_falls_back_to_the_source_text(self):
        encoder = load_course_encoder()
        assets = {'X1': {'assetName': 'Alpha Fund', 'assetCategory': 'MTF'},
                  'X2': {'assetName': 'Beta Bond', 'assetCategory': 'Bond'}}
        gens = {}
        for i, long in (('X1', False), ('X2', True)):
            prompt = encoder.paraphrase_prompt(encoder.source_text(assets[i]))
            gens[rm.text_sha(prompt)] = ('word ' * 41) if long else 'A fund called Alpha.'
        views, invalid = rm.course_views(encoder, assets, ['X1', 'X2'], gens)
        self.assertEqual(invalid, ['X2'])
        self.assertIn('generated:alpha', views['llmrec_encoder']['X1'])
        self.assertIn('generated:bond', views['llmrec_encoder']['X2'])   # the source text, not "word"


@unittest.skipUnless(HAVE_DATA, 'FAR-Trans CSVs not found')
class Integration(unittest.TestCase):
    def test_fill_inputs_are_blind_to_rows_at_or_after_the_cutoff(self):
        """History, popularity and as-of asset rows (all the blend reads) are unchanged."""
        starter = load_starter()
        full = starter.load_data(DATA, DEMO_CUTOFF, HORIZON_DAYS)
        with tempfile.TemporaryDirectory() as tmp:
            cut = Path(tmp)
            for name in ('transactions.csv', 'asset_information.csv', 'customer_information.csv',
                         'close_prices.csv'):
                with (DATA / name).open(encoding='utf-8-sig', newline='') as src, \
                        (cut / name).open('w', encoding='utf-8', newline='') as dst:
                    reader = csv.DictReader(src)
                    writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    writer.writerows(r for r in reader if r['timestamp'][:10] < DEMO_CUTOFF)
            blind = starter.load_data(cut, DEMO_CUTOFF, HORIZON_DAYS)
        self.assertEqual(blind[0], full[0])                   # as-of asset rows
        self.assertEqual(blind[2], full[2])                   # history counts
        self.assertEqual(starter.popularity_scores(blind[2], blind[0]),
                         starter.popularity_scores(full[2], full[0]))
        self.assertFalse(any(blind[3].values()))              # no labels survive

    def test_demo_users_reproduce_hw2_at_lambda_zero(self):
        starter, encoder = load_starter(), load_course_encoder()
        tables, _ = rm.load_tables(rm.HW2_EMBED_DIR)
        block, rows, _ = rm.run_cutoff(starter, encoder, DEMO_CUTOFF, tables, tables['llm_fill'], None,
                                       demo_only=True)
        with (HW2 / 'outputs' / 'demo' / 'per_user.csv').open(encoding='utf-8') as stream:
            hw2 = [r for r in csv.DictReader(stream) if int(r['relevant_count'])]
        expect = {m: sorted(float(r['ndcg_at_10']) for r in hw2 if r['method'] == m)
                  for m in ('llm_fill', 'tfidf_fill', 'e5_fill', 'latest_buy', 'popularity', 'cbf')}
        self.assertEqual(len(rows), 11)
        for space, arm in (('llm', 'llm_fill'), ('tfidf', 'tfidf_fill'), ('e5', 'e5_fill')):
            got = sorted(r['grid'][space][0] for r in rows)
            for a, b in zip(got, expect[arm]):
                self.assertAlmostEqual(a, b, places=12)
        for name in ('latest_buy', 'popularity', 'cbf'):
            got = sorted(r['baseline'][name] for r in rows)
            for a, b in zip(got, expect[name]):
                self.assertAlmostEqual(a, b, places=12)
        self.assertTrue(all(r['grid']['shuffled'] == r['grid']['llm'] for r in rows))  # same table


if __name__ == '__main__':
    unittest.main()
