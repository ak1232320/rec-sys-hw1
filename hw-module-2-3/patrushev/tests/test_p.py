"""Tests for Patrushev's Session 3 fill ranker.  Run from hw-module-2-3/patrushev:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from common_p import (DATA, DEMO_CUTOFF, HW2_EMBED_DIR, OUT, SHORT, load_starter, parse_answer,  # noqa: E402
                      prompt_text, ranked_fill, read_jsonl)


class Parser(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_answer('```json\n["C4", "C1"]\n```', SHORT, 2), ([3, 0], 'valid', []))

    def test_object_items_are_repaired(self):
        self.assertEqual(parse_answer('[{"C1": 1}, {"C3": 2}]', SHORT, 2), ([0, 2], 'repaired', ['object items']))

    def test_object_is_repaired(self):
        self.assertEqual(parse_answer('{"C2": 5, "C1": 9}', SHORT, 2), ([1, 0], 'repaired', ['object instead of array']))

    def test_duplicates_unknown_and_too_few(self):
        picked, status, problems = parse_answer('["C2", "C2", "C99", "C9"]', SHORT, 3)
        self.assertEqual((picked, status), ([1, 8], 'repaired'))
        self.assertEqual(problems, ['duplicate id', 'too few ids', 'unknown id'])

    def test_too_many_cut(self):
        self.assertEqual(parse_answer('["C1","C2","C3"]', SHORT, 2), ([0, 1], 'repaired', ['too many ids']))

    def test_fallbacks(self):
        for text in ('no list here', '["C0", "C21"]', '[1, 2]', '[]'):
            self.assertEqual(parse_answer(text, SHORT, 2)[1], 'fallback', text)


class Fill(unittest.TestCase):
    def test_ranked_fill_completes_from_initial_order(self):
        short = [f'A{i}' for i in range(SHORT)]
        self.assertEqual(ranked_fill(short, [5, 2], 4), ['A5', 'A2', 'A0', 'A1'])
        self.assertEqual(ranked_fill(short, [], 3), ['A0', 'A1', 'A2'])
        self.assertEqual(ranked_fill(short, [1, 0, 7], 2), ['A1', 'A0'])


class Windows(unittest.TestCase):
    """Uses outputs/windows_demo.jsonl and labels_demo.jsonl (python src/build_windows.py demo)."""

    @classmethod
    def setUpClass(cls):
        cls.windows = read_jsonl(OUT / 'windows_demo.jsonl')
        if not cls.windows:
            raise unittest.SkipTest('build the demo windows first')

    def test_window_files_hold_no_labels(self):
        for w in self.windows:
            self.assertFalse({'relevant', 'new', 'truth', 'baseline', 'uid'} & set(w))

    def test_prompts_only_show_past_dates_and_never_bought_candidates(self):
        for w in self.windows:
            if not w['free']:
                continue
            hist = {h['isin'] for h in w['history']}
            self.assertEqual(set(w['prefix']), hist)
            for h in w['history']:
                self.assertLess(h['last_buy'], w['cutoff'])
                self.assertTrue(not h['last_sell'] or h['last_sell'] < w['cutoff'])
            for src, lst in w['shortlists'].items():
                self.assertEqual(len(lst), SHORT)
                self.assertFalse({c['isin'] for c in lst} & hist, src)
            text = prompt_text(w, 'llm', True)
            self.assertIn(f"C{SHORT}:", text)
            self.assertNotIn(f"C{SHORT + 1}:", text)
            blind = prompt_text(w, 'llm', False)
            self.assertNotIn('bought before', blind)
            for h in w['history']:
                self.assertNotIn(h['last_buy'], blind)

    def test_future_rows_do_not_change_the_inputs(self):
        """Delete every CSV row dated on or after the cutoff: the label-free windows stay identical."""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
        from build_windows import build_cutoff
        from embeddings import load_tables
        starter = load_starter()
        tables, _ = load_tables(HW2_EMBED_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            for src in DATA.glob('*.csv'):
                with src.open(newline='', encoding='utf-8') as fin, (Path(tmp) / src.name).open(
                        'w', newline='', encoding='utf-8') as fout:
                    reader, writer = csv.reader(fin), csv.writer(fout)
                    header = next(reader)
                    writer.writerow(header)
                    col = header.index('timestamp') if 'timestamp' in header else None
                    for row in reader:
                        if col is None or row[col][:10] < DEMO_CUTOFF:
                            writer.writerow(row)
            _, truncated, labels = build_cutoff(starter, DEMO_CUTOFF, True, tables, data_dir=Path(tmp))
        self.assertEqual(json.dumps(truncated, sort_keys=True), json.dumps(self.windows, sort_keys=True))
        self.assertEqual(sum(len(r['relevant']) for r in labels), 0)   # the truth really is gone


if __name__ == '__main__':
    unittest.main()
