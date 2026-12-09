"""Cross-hardware check -> evidence/cross_hardware.json

Deviation from the protocol, made to save time: R_e5's test answers come from an NVIDIA A100 (MLX's CUDA
backend, same mlx / mlx-lm versions and code path, src/run_llm_prompts.py) instead of the M5 (Metal). To size
what the hardware alone changes, R_llm was also generated on the A100 and is compared here with its M5 run:
identical answer text and picks, answer status, and nDCG@10 (all-warm macro, and paired over labelled windows
with the customer bootstrap). The R_e5 windows the M5 finished before it was stopped are compared the same way
(text, picks and status).

Run (from hw-module-2-3/patrushev, after evaluate.py test):  python src/cross_hardware.py
"""
from __future__ import annotations

import json
from collections import Counter

from common_p import ARMS, EV, OUT, SHORT, TEST_CUTOFFS, load_starter, parse_answer, ranked_fill, read_jsonl
from evaluate import clustered


def answers(name):
    return {r['key']: r for r in read_jsonl(OUT / name)}


def agreement(a, b):
    common = sorted(set(a) & set(b))
    pa = {k: parse_answer(a[k]['text'], SHORT, a[k]['free']) for k in common}
    pb = {k: parse_answer(b[k]['text'], SHORT, b[k]['free']) for k in common}
    return {'windows': len(common), 'identical_text': sum(a[k]['text'] == b[k]['text'] for k in common),
            'identical_picks': sum(pa[k][0] == pb[k][0] for k in common),
            'status_m5': dict(Counter(pa[k][1] for k in common)), 'status_a100': dict(Counter(pb[k][1] for k in common))}


def ndcg_rows(windows, labels, ans, src, starter):
    rows = []
    for w in windows:
        rel = set(labels[w['key']]['relevant'])
        lst = list(w['prefix'])
        if w['free']:
            isins = [c['isin'] for c in w['shortlists'][src]]
            a = ans.get(w['key'])
            lst += ranked_fill(isins, parse_answer(a['text'], SHORT, w['free'])[0] if a else [], w['free'])
        rows.append({'cutoff': w['cutoff'], 'u': w['u'], 'ndcg': starter.ndcg10(lst, rel)})
    return rows


def main():
    starter = load_starter()
    windows = read_jsonl(OUT / 'windows_test.jsonl')
    labels = {r['key']: r for r in read_jsonl(OUT / 'labels_test.jsonl')}
    warm = {b['cutoff']: b['warm_users'] for b in json.loads((EV / 'windows_test.json').read_text())['blocks']}
    m5, a100 = answers('answers_test_R_llm.jsonl'), answers('answers_test_R_llm_a100.jsonl')
    assert len(m5) == len(a100) == sum(1 for w in windows if w['free']), (len(m5), len(a100))
    out = {'R_llm': agreement(m5, a100)}
    src = ARMS['R_llm'][0]
    rm5, ra = ndcg_rows(windows, labels, m5, src, starter), ndcg_rows(windows, labels, a100, src, starter)
    macro = lambda rows: sum(sum(r['ndcg'] for r in rows if r['cutoff'] == c) / warm[c] for c in TEST_CUTOFFS) / len(TEST_CUTOFFS)
    ev = json.loads((EV / 'eval_test.json').read_text())
    assert abs(macro(rm5) - ev['macro']['R_llm']['all_warm']) < 1e-12, 'M5 R_llm must reproduce eval_test.json'
    paired = [{'u': x['u'], 'ndcg': {'a100': y['ndcg'], 'm5': x['ndcg']}} for x, y in zip(rm5, ra)]
    out['R_llm'].update({'all_warm_macro_m5': macro(rm5), 'all_warm_macro_a100': macro(ra),
                         'paired_a100_minus_m5_labelled': clustered(paired, 'a100', 'm5')})
    out['R_e5_m5_partial_vs_a100'] = agreement(answers('answers_test_R_e5_m5_partial.jsonl'),
                                               answers('answers_test_R_e5.jsonl'))
    (EV / 'cross_hardware.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
