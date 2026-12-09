"""Score every arm on one evaluation set -> evidence/eval_<set>.json (and outputs/rows_<set>.jsonl).

Lists: the unchanged prefix + the free slots of each arm. Controls take the first F shortlist items
(pop_fill = latest_buy's fill, llm_blend / e5_blend = Kosychev's fills); LLM arms take the parsed
answer (common_p.parse_answer) completed from the initial order. `<arm>_strict` treats repaired
answers as fallbacks (sensitivity). nDCG@10 is the starter's ndcg10.

test: per cutoff, all-warm mean = sum over labelled windows / warm users (unlabelled windows score 0
under every list), labelled mean, mean over windows with a new-to-user purchase; macro over the six
cutoffs. Paired differences on labelled windows with Kosychev's customer-clustered bootstrap
(hw-module-2-3/src/run_main.py `clustered`: same algorithm, 2,000 resamples, seed 0, same row order).
demo: mean over the 100 users and over those with purchases.

Run (from hw-module-2-3/patrushev):  python src/evaluate.py demo|test [--allow-partial]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from common_p import (ARMS, CONTROLS, EV, HW3, KOSYCHEV_MAIN, OUT, SHORT, TEST_CUTOFFS, load_starter, parse_answer,
                      ranked_fill, read_jsonl)

BASELINES = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')
PAIRS = (('R_llm', 'llm_blend'), ('R_pop', 'pop_fill'), ('R_e5', 'e5_blend'), ('R_llm', 'R_llm_blind'),
         ('R_llm_blind', 'llm_blend'), ('llm_blend', 'pop_fill'), ('e5_blend', 'pop_fill'), ('R_llm', 'pop_fill'),
         ('R_e5', 'pop_fill'), ('R_llm_strict', 'llm_blend'), ('R_e5_strict', 'e5_blend'), ('R_pop_strict', 'pop_fill'))


def clustered(rows, a, b, reps=2000, seed=0):
    """Paired a - b over windows; 95% CI by resampling customers (Kosychev's `clustered`, unchanged logic)."""
    diffs = [(r['u'], r['ndcg'][a] - r['ndcg'][b]) for r in rows]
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


def build_rows(name, allow_partial):
    starter = load_starter()
    windows = read_jsonl(OUT / f'windows_{name}.jsonl')
    labels = {r['key']: r for r in read_jsonl(OUT / f'labels_{name}.jsonl')}
    answers = {arm: {r['key']: r for r in read_jsonl(OUT / f'answers_{name}_{arm}.jsonl')} for arm in ARMS}
    missing = {arm: sum(1 for w in windows if w['free'] and w['key'] not in answers[arm]) for arm in ARMS}
    if any(missing.values()) and not allow_partial:
        raise SystemExit(f'incomplete answers: {missing}')
    rows = []
    for w in windows:
        lab = labels[w['key']]
        rel = set(lab['relevant'])
        free, prefix = w['free'], w['prefix']
        lists, status = {}, {}
        for src, ctrl in CONTROLS.items():
            lists[ctrl] = prefix + ([c['isin'] for c in w['shortlists'][src]][:free] if free else [])
        for arm, (src, _) in ARMS.items():
            if not free:
                lists[arm] = lists[arm + '_strict'] = list(prefix)
                continue
            isins = [c['isin'] for c in w['shortlists'][src]]
            ans = answers[arm].get(w['key'])
            if ans is None:                                     # only with --allow-partial
                picked, st, probs = [], 'missing', []
            else:
                picked, st, probs = parse_answer(ans['text'], SHORT, free)
            lists[arm] = prefix + ranked_fill(isins, picked, free)
            lists[arm + '_strict'] = prefix + ranked_fill(isins, picked if st == 'valid' else [], free)
            status[arm] = {'status': st, 'problems': probs, 'picked': picked}
        ndcg = {}
        for arm, ranking in lists.items():
            assert len(ranking) == 10 and len(set(ranking)) == 10 and ranking[:len(prefix)] == prefix, arm
            ndcg[arm] = starter.ndcg10(ranking, rel)
        assert abs(ndcg['pop_fill'] - lab['baseline']['latest_buy']) < 1e-12, 'pop_fill != latest_buy'
        ndcg.update(lab['baseline'])
        rows.append({'key': w['key'], 'cutoff': w['cutoff'], 'u': w['u'], 'demo': w['demo'], 'free': free,
                     'relevant': len(rel), 'new': len(lab['new']), 'ndcg': ndcg, 'status': status,
                     'lists': {a: lists[a][len(prefix):] for a in lists}})
    return rows, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('set', choices=('demo', 'test'))
    ap.add_argument('--allow-partial', action='store_true')
    args = ap.parse_args()
    rows, missing = build_rows(args.set, args.allow_partial)
    arms = list(BASELINES) + list(CONTROLS.values()) + list(ARMS) + [a + '_strict' for a in ARMS]
    out = {'set': args.set, 'complete': not any(missing.values()), 'missing_answers': missing}
    status = {arm: dict(Counter(r['status'][arm]['status'] for r in rows if arm in r['status'])) for arm in ARMS}
    out['answer_status'] = status
    if args.set == 'demo':
        n = len(rows)
        lab = [r for r in rows if r['relevant']]
        out['metrics'] = {a: {'users': n, 'nonempty_truth_users': len(lab),
                              'ndcg_at_10': sum(r['ndcg'][a] for r in rows) / n,
                              'ndcg_at_10_nonempty': sum(r['ndcg'][a] for r in lab) / len(lab)} for a in arms}
        out['paired_nonempty'] = {f'{a}-{b}': clustered(lab, a, b) for a, b in PAIRS}
    else:
        blocks = {b['cutoff']: b for b in json.loads((EV / 'windows_test.json').read_text())['blocks']}
        per = {}
        for c in TEST_CUTOFFS:
            rs = [r for r in rows if r['cutoff'] == c]
            wn = [r for r in rs if r['new']]
            per[c] = {a: {'all_warm': sum(r['ndcg'][a] for r in rs) / blocks[c]['warm_users'],
                          'labelled': sum(r['ndcg'][a] for r in rs) / len(rs),
                          'with_new': sum(r['ndcg'][a] for r in wn) / len(wn)} for a in arms}
        out['per_cutoff'] = per
        out['macro'] = {a: {m: sum(per[c][a][m] for c in TEST_CUTOFFS) / len(TEST_CUTOFFS)
                            for m in ('all_warm', 'labelled', 'with_new')} for a in arms}
        out['cutoffs_above_control'] = {a: sum(per[c][a]['all_warm'] > per[c][CONTROLS[ARMS[a.replace('_strict', '')][0]]]['all_warm'] + 1e-12
                                               for c in TEST_CUTOFFS)
                                        for a in list(ARMS) + [x + '_strict' for x in ARMS]}
        out['counts'] = {'warm_user_windows': sum(blocks[c]['warm_users'] for c in TEST_CUTOFFS),
                         'labelled_windows': len(rows), 'with_free_slot': sum(r['free'] > 0 for r in rows),
                         'with_new': sum(r['new'] > 0 for r in rows),
                         'customers': len({r['u'] for r in rows})}
        out['paired_labelled'] = {f'{a}-{b}': clustered(rows, a, b) for a, b in PAIRS}
        # cross-checks against Kosychev's committed results (same rows, same bootstrap)
        kos = json.loads(KOSYCHEV_MAIN.read_text())
        km = kos['splits']['test']
        checks = {f'macro_all_warm_{a}': abs(out['macro'][a]['all_warm'] - km['macro'][a]['all_warm'])
                  for a in ('latest_buy', 'pop_fill', 'llm_blend', 'e5_blend', 'popularity', 'cbf', 'latest_buy_or_sell')}
        for pair in ('e5_blend-pop_fill', 'llm_blend-pop_fill'):
            mine, his = out['paired_labelled'][pair], km['paired_labelled'][pair]
            checks[f'paired_{pair}'] = max(abs(mine['mean_diff'] - his['mean_diff']),
                                           *(abs(x - y) for x, y in zip(mine['ci95_customer_bootstrap'],
                                                                         his['ci95_customer_bootstrap'])))
        hashes = {b['cutoff']: b['protocol_hash_all_warm'] for b in kos['per_cutoff_blocks']}
        checks['protocol_hashes_equal'] = all(blocks[c]['protocol_hash_all_warm'] == hashes[c] for c in TEST_CUTOFFS)
        out['checks_vs_kosychev'] = checks
        team = json.loads((HW3 / 'outputs' / 'team' / 'team3.json').read_text())['macro_all_warm']
        lr = team['lr']['pop_fill']
        out['team_lr_prefix'] = {'lr_prefix_pop_fill': lr,
                                 **{f'lr_prefix_{a}': lr + out['macro'][a]['all_warm'] - out['macro']['pop_fill']['all_warm']
                                    for a in ('llm_blend', 'e5_blend', 'R_pop', 'R_llm', 'R_e5', 'R_llm_blind')},
                                 'check_lr_e5_blend_vs_team3': None}
        out['team_lr_prefix']['check_lr_e5_blend_vs_team3'] = abs(out['team_lr_prefix']['lr_prefix_e5_blend']
                                                                  - team['lr']['e5_blend'])
    (EV / f'eval_{args.set}.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    with (OUT / f'rows_{args.set}.jsonl').open('w', encoding='utf-8') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    show = out['metrics'] if args.set == 'demo' else out['macro']
    for a in arms:
        print(f'{a:<22}', {k: round(v, 4) for k, v in show[a].items()})
    print('status', status)
    if args.set == 'test':
        print('checks', out['checks_vs_kosychev'], out['team_lr_prefix']['check_lr_e5_blend_vs_team3'])


if __name__ == '__main__':
    main()
