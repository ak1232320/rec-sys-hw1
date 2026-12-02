"""Facts of one test window for the student's hand-worked check -> evidence/hand_check.json

The window is one where R_llm and llm_blend score differently, picked for its short raw history (one asset
before the cutoff, one purchase after it) so that it can be recomputed by hand from transactions.csv.
Everything here is recomputed independently of evaluate.py: the raw rows are read straight from the CSV,
the two lists are rebuilt from the window file and the LLM answer, and nDCG@10 is computed with the
explicit formula; at the end the result is asserted equal to evaluate.py's rows.

Run (from hw-module-2-3/patrushev, after evaluate.py test):  python src/hand_check.py
"""
from __future__ import annotations

import csv
import json
import math

from common_p import DATA, EV, OUT, SHORT, parse_answer, ranked_fill, read_jsonl

KEY = '2021-09-01|ba5849cdc7816a32'


def ndcg10(ranking, relevant):
    dcg = sum(1 / math.log2(r + 1) for r, i in enumerate(ranking[:10], 1) if i in relevant)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(relevant), 10) + 1))
    return dcg / idcg if idcg else 0.0


def main():
    w = next(x for x in read_jsonl(OUT / 'windows_test.jsonl') if x['key'] == KEY)
    lab = next(x for x in read_jsonl(OUT / 'labels_test.jsonl') if x['key'] == KEY)
    ans = next(x for x in read_jsonl(OUT / 'answers_test_R_llm.jsonl') if x['key'] == KEY)
    block = next(b for b in json.loads((EV / 'windows_test.json').read_text())['blocks'] if b['cutoff'] == w['cutoff'])
    with (DATA / 'transactions.csv').open(newline='', encoding='utf-8') as f:
        raw = [{'ISIN': r['ISIN'], 'transactionType': r['transactionType'], 'timestamp': r['timestamp']}
               for r in csv.DictReader(f) if r['customerID'] == lab['uid']]
    raw.sort(key=lambda r: r['timestamp'])
    names = {}
    with (DATA / 'asset_information.csv').open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            names[r['ISIN']] = r['assetName']
    short = [c['isin'] for c in w['shortlists']['llm']]
    free = w['free']
    picked, status, problems = parse_answer(ans['text'], SHORT, free)
    lists = {'llm_blend': w['prefix'] + short[:free], 'R_llm': w['prefix'] + ranked_fill(short, picked, free)}
    rel = set(lab['relevant'])
    out = {'key': KEY, 'customer': lab['uid'], 'cutoff': w['cutoff'], 'window_end_exclusive': block['end_exclusive'],
           'raw_transactions': raw, 'asset_names': {i: names.get(i, '') for i in {r['ISIN'] for r in raw}},
           'prefix': w['prefix'], 'free': free, 'relevant': sorted(rel), 'new': lab['new'],
           'relevant_position_in_shortlist': {i: short.index(i) + 1 for i in rel if i in short},
           'llm_answer_text': ans['text'], 'llm_answer_status': status, 'llm_answer_problems': problems,
           'llm_picked_ids': [f'C{p + 1}' for p in picked],
           'lists': lists,
           'rank_of_relevant': {a: {i: (lst.index(i) + 1 if i in lst else None) for i in sorted(rel)} for a, lst in lists.items()},
           'ndcg_at_10': {a: ndcg10(lst, rel) for a, lst in lists.items()}}
    rows = {r['key']: r for r in read_jsonl(OUT / 'rows_test.jsonl')}
    if KEY in rows:
        for a in lists:
            assert abs(rows[KEY]['ndcg'][a] - out['ndcg_at_10'][a]) < 1e-12, a
            assert rows[KEY]['lists'][a] == lists[a][len(w['prefix']):], a
        out['equals_evaluate_rows'] = True
    (EV / 'hand_check.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
