#!/usr/bin/env python3
"""Evaluate the fine-tuned LLM prefix ranker (Qwen3-4B + LoRA) on the six team test cutoffs.

Arms (prefix order + the same popularity fill, cut to ten; starter nDCG@10, empty truth = 0):
  recency   latest_buy
  lr        Session 1 logistic regression (the matched classical twin: same windows, same facts)
  ft_llm    past assets ordered by the fine-tuned LLM's P(Yes), ties by recency (as for the LR);
            built for labelled windows with >= 2 past assets (any other window scores 0 or
            has nothing to reorder, so the LLM order cannot change its nDCG)
  blend     LR rank + w * LLM rank (ties by the LR rank); w is chosen on the three tune cutoffs
            (2020-09-01 ... 2021-03-01, out of sample for both the LR and the LoRA training) and
            then fixed for the test cutoffs
Then each prefix is combined with the team's mE5 fill by the team3.py additivity (per-cutoff
labelled means from outputs/llm_fill_metrics.json).
Usage: python eval_ft_prefix.py DATA_DIR DEV_DIR SCORES_TEST SCORES_TUNE OUT_JSON
"""
import gzip
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
sys.path.insert(0, str(S.parent.parent / 'hw-module-2-3' / 'starchenko' / 'experiments'))
from common_s3 import DEV_CUTOFFS, HORIZON_DAYS, K, TEAM_TEST_CUTOFFS, load_starter  # noqa: E402
from eval_lr_refine import paired  # noqa: E402

ARMS = ('recency', 'lr', 'ft_llm', 'blend')
TUNE_CUTOFFS = DEV_CUTOFFS[:3]
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)


def load_scores(path):
    score = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            score[(r['key'], r['isin'])] = r['p_yes']
    return score


def blend(P, lr, ft, w):
    rl = {i: k for k, i in enumerate(lr)}
    rf = {i: k for k, i in enumerate(ft)}
    return sorted(P, key=lambda i: (rl[i] + w * rf[i], rl[i]))


class Cutoffs:
    """Starter truth + dev windows for a set of cutoffs, with the LLM order per window."""

    def __init__(self, starter, data, dev, cutoffs, score):
        self.starter, self.cutoffs, self.items, self.missing = starter, cutoffs, {}, 0
        self.changed = {'vs_recency': 0, 'vs_lr': 0, 'scored_users': 0}
        with gzip.open(dev / 'windows.jsonl.gz', 'rt', encoding='utf-8') as f:
            wins = [w for w in map(json.loads, f) if w['cutoff'] in cutoffs]
        for c in cutoffs:
            assets, _p, _h, truth, _e, _x = starter.load_data(data, c, HORIZON_DAYS)
            ids, out = set(assets), []
            for w in (w for w in wins if w['cutoff'] == c):
                P, key = w['prefix'], f"{c}|{w['user_id']}"
                lr = w.get('lr_prefix', P)
                assert set(lr) == set(P), key
                ft = P
                rel = truth.get(w['user_id'], set()) & ids
                if len(P) >= 2 and rel:   # an unlabelled window scores 0 under every order
                    s = {}
                    for i in P:
                        if (key, i) in score:
                            s[i] = score[(key, i)]
                        else:
                            self.missing += 1
                    ft = sorted(P, key=lambda i: (-s.get(i, -1.0), P.index(i)))
                    self.changed['scored_users'] += 1
                    self.changed['vs_recency'] += ft[:K] != P[:K]
                    self.changed['vs_lr'] += ft[:K] != lr[:K]
                out.append({'user_id': w['user_id'], 'P': P, 'lr': lr, 'ft': ft, 'fill': w['fill'], 'rel': rel})
            self.items[c] = out

    def run(self, w):
        rows, per = [], {}
        for c in self.cutoffs:
            sums, n_w, n_l = {a: 0.0 for a in ARMS}, 0, 0
            for x in self.items[c]:
                n_w += 1
                if not x['rel']:
                    continue
                n_l += 1
                orders = {'recency': x['P'], 'lr': x['lr'], 'ft_llm': x['ft'],
                          'blend': blend(x['P'], x['lr'], x['ft'], w)}
                nd = {a: self.starter.ndcg10((o + x['fill'])[:K], x['rel']) for a, o in orders.items()}
                for a in ARMS:
                    sums[a] += nd[a]
                rows.append({'cutoff': c, 'user_id': x['user_id'], 'ndcg': nd, 'n_past': len(x['P'])})
            per[c] = {'warm': n_w, 'labelled': n_l, 'all': {a: sums[a] / n_w for a in ARMS},
                      'labelled_mean': {a: sums[a] / n_l for a in ARMS}}
        macro = {a: sum(per[c]['all'][a] for c in self.cutoffs) / len(self.cutoffs) for a in ARMS}
        return rows, per, macro


def main():
    data, dev, test_path, tune_path, out = map(Path, sys.argv[1:6])
    starter = load_starter()
    tune = Cutoffs(starter, data, dev, TUNE_CUTOFFS, load_scores(tune_path))
    grid = {w: tune.run(w)[2] for w in W_GRID}
    w_best = max(W_GRID, key=lambda w: (grid[w]['blend'], -w))   # ties -> the smaller LLM weight
    print('tune macro by w:', {w: round(m['blend'], 5) for w, m in grid.items()}, '-> w =', w_best)
    print('tune arms:', {a: round(v, 5) for a, v in grid[w_best].items()}, 'missing', tune.missing)

    test = Cutoffs(starter, data, dev, TEAM_TEST_CUTOFFS, load_scores(test_path))
    rows, per, macro = test.run(w_best)
    for c in TEAM_TEST_CUTOFFS:
        print(c, per[c]['warm'], per[c]['labelled'], {a: round(v, 5) for a, v in per[c]['all'].items()}, flush=True)
    fills = json.loads((S / 'outputs' / 'llm_fill_metrics.json').read_text(encoding='utf-8'))
    fp = fills['splits']['test']['per_cutoff']
    for c in TEAM_TEST_CUTOFFS:   # the additivity needs the same labelled windows and baseline
        if abs(per[c]['labelled_mean']['recency'] - fp[c]['pop_fill']['labelled']) > 1e-12:
            raise SystemExit(f'{c}: recency arm differs from the fill evaluation pop_fill')
    team = {}
    for a in ARMS:
        for f in ('pop_fill', 'e5_blend'):
            vals = [(per[c]['labelled_mean'][a] + fp[c][f]['labelled'] - fp[c]['pop_fill']['labelled'])
                    * per[c]['labelled'] / per[c]['warm'] for c in TEAM_TEST_CUTOFFS]
            team[f'{a}+{f}'] = sum(vals) / len(vals)
    test_grid = {w: test.run(w)[2]['blend'] for w in W_GRID}   # reported only, not used to choose w
    res = {'blend_w_tune': w_best, 'tune_macro_by_w': {str(w): m for w, m in grid.items()},
           'tune_missing_scores': tune.missing, 'test_blend_by_w_for_reference': {str(w): v for w, v in test_grid.items()},
           'macro_all_warm_pop_fill': macro, 'team_macro_all_warm': team,
           'paired_labelled': {f'{a}-{b}': paired(rows, a, b) for a, b in
                               (('ft_llm', 'lr'), ('ft_llm', 'recency'), ('lr', 'recency'),
                                ('blend', 'lr'), ('blend', 'recency'))},
           'over_10_past_labelled': {a: sum(r['ndcg'][a] for r in rows if r['n_past'] > 10) /
                                     max(1, sum(r['n_past'] > 10 for r in rows)) for a in ARMS},
           'top10_changed': test.changed, 'missing_scores': test.missing, 'per_cutoff': per}
    out.write_text(json.dumps(res, indent=1), encoding='utf-8')
    lb = macro['recency']
    for a, v in macro.items():
        print(f'  {a:<8} {v:.5f} ({(v / lb - 1) * 100:+.2f}% vs latest_buy)')
    for k, v in res['paired_labelled'].items():
        print(f"  {k:<16} {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] better {v['better']} worse {v['worse']}")
    for k, v in team.items():
        print(f'  {k:<22} {v:.5f} ({(v / lb - 1) * 100:+.2f}%)')
    print('test blend by w (reference only):', {w: round(v, 5) for w, v in test_grid.items()})
    print('over 10 past:', {a: round(v, 4) for a, v in res['over_10_past_labelled'].items()},
          'changed:', test.changed, 'missing:', test.missing)


if __name__ == '__main__':
    main()
