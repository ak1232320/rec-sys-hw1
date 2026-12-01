"""Team pipeline on the HW3 test cutoffs: Starchenko's LR prefix x my fill arms.

The prefix and the fill occupy disjoint list positions, so per user-window
    nDCG(prefix A + fill B) = nDCG(A + popularity) + nDCG(recency + B) - nDCG(recency + popularity)
(tested on real lists in HW2, hw-module-2-2/src/team_merge.py and tests). Per cutoff the
labelled means therefore add up too. LR-prefix values: Starchenko's Session 1 pilot
(../hw-module-2-1/experiments/starchenko/pilot_prefix_lr.json; trained on 2019-03 ... 2020-06
windows, so all test cutoffs are out of sample). Its `repeat_first` arm must equal my
`pop_fill` on every cutoff, which is checked here before anything is combined.
Run (from hw-module-2-3/):  python src/team3.py      -> outputs/team/team3.json
"""
from __future__ import annotations

import json

from common3 import OUT, ROOT, TEST_CUTOFFS

PILOT = ROOT.parent / 'hw-module-2-1' / 'experiments' / 'starchenko' / 'pilot_prefix_lr.json'
FILLS = ('pop_fill', 'llm_blend', 'tfidf_blend', 'e5_blend', 'para_blend', 'llm_fill')


def main():
    main_metrics = json.loads((OUT / 'main' / 'main_metrics.json').read_text(encoding='utf-8'))
    pilot = {b['cutoff']: b for b in json.loads(PILOT.read_text(encoding='utf-8'))['per_cutoff']}
    blocks = {b['cutoff']: b for b in main_metrics['per_cutoff_blocks']}
    per = main_metrics['splits']['test']['per_cutoff']
    fills = [f for f in FILLS if f in per[TEST_CUTOFFS[0]]]
    grid = {'recency': {f: [] for f in fills}, 'lr': {f: [] for f in fills}}
    for c in TEST_CUTOFFS:
        mine, his, b = per[c], pilot[c], blocks[c]
        if his['labelled'] != b['labelled_users'] or abs(his['ndcg_labelled']['repeat_first']
                                                         - mine['pop_fill']['labelled']) > 1e-12:
            raise SystemExit(f'{c}: Starchenko baseline differs from my pop_fill')
        share = b['labelled_users'] / b['warm_users']
        for f in fills:
            grid['recency'][f].append(mine[f]['all_warm'])
            lr = his['ndcg_labelled']['lr_prefix'] + mine[f]['labelled'] - mine['pop_fill']['labelled']
            grid['lr'][f].append(lr * share)
    macro = {p: {f: sum(v) / len(v) for f, v in row.items()} for p, row in grid.items()}
    above = {p: {f: sum(a > b + 1e-12 for a, b in zip(row[f], grid['recency']['pop_fill']))
                 for f in fills} for p, row in grid.items()}
    out = {'test_cutoffs': list(TEST_CUTOFFS), 'metric': 'macro mean nDCG@10 over all warm users',
           'check': 'repeat_first == pop_fill (count and labelled nDCG) on every test cutoff',
           'macro_all_warm': macro, 'cutoffs_above_latest_buy': above}
    (OUT / 'team').mkdir(parents=True, exist_ok=True)
    (OUT / 'team' / 'team3.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    for p, row in macro.items():
        print(p, {f: round(v, 4) for f, v in row.items()}, above[p])


if __name__ == '__main__':
    main()
