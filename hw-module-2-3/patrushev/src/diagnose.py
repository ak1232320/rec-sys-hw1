"""Failure analysis of the fill ranker -> evidence/diagnose_<set>.json

For every LLM arm, over windows with a free slot: answer status and repairs; whether the final fill
equals the control fill (exact copy of the initial order), is a reordering of it, or swaps assets in;
the shortlist positions the LLM picks and Kendall's tau to the initial order; popularity ranks of the
assets it swaps in and out; whether swapped-in assets share a subcategory / sector with the customer's
history (does it read the history?); new-to-user purchases gained and lost against the control;
catalog coverage of the fills; how often the same answer recurs across windows and how many answers skip
every initial slot; and agreement between the main arm and its history-blind ablation.
demo also gets the stability checks on the A100 runs: batch 8 against batch 32 on the same GPU, and the A100
against the M5 at batch 32 (same prompts, same code path).
Exploratory, not pre-registered: `headroom_exploratory` = the score of a perfect reordering of each shortlist
and where the new-to-user purchases sit in it (first F slots / tail / not in the shortlist).

Run (from hw-module-2-3/patrushev):  python src/diagnose.py demo|test   (after evaluate.py)
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict

from common_p import ARMS, CONTROLS, DATA, EV, HORIZON_DAYS, OUT, SHORT, load_starter, parse_answer, read_jsonl


def kendall_tau(seq):
    """Kendall tau between the order of `seq` (shortlist positions as picked) and ascending order."""
    n = len(seq)
    if n < 2:
        return None
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            conc += seq[i] < seq[j]
            disc += seq[i] > seq[j]
    return (conc - disc) / (n * (n - 1) / 2)


def asset_meta(cutoffs):
    starter = load_starter()
    meta = {}
    for c in cutoffs:
        assets = starter.load_data(DATA, c, HORIZON_DAYS)[0]
        meta[c] = {i: (r.get('assetSubCategory', ''), r.get('sector', '')) for i, r in assets.items()}
    return meta


def summarise_arm(arm, windows, rows, labels, meta):
    src = ARMS[arm][0]
    ctrl = CONTROLS[src]
    out = Counter()
    status, problems, taus, pos, within, ins_rank, out_rank = Counter(), Counter(), [], [], [], [], []
    ins_match, rem_match, fills, ctrl_fills = [], [], Counter(), Counter()
    seqs, skip_head = Counter(), 0
    gained = lost = 0
    for w in windows:
        if not w['free']:
            continue
        r = rows[w['key']]
        free = w['free']
        st = r['status'][arm]
        status[st['status']] += 1
        problems.update(st['problems'])
        arm_fill, ctrl_fill = r['lists'][arm], r['lists'][ctrl]
        fills.update(arm_fill)
        ctrl_fills.update(ctrl_fill)
        if arm_fill == ctrl_fill:
            out['identical_to_control'] += 1
        elif set(arm_fill) == set(ctrl_fill):
            out['reordered_only'] += 1
        else:
            out['assets_swapped'] += 1
        picked = st['picked']
        if picked:
            seqs[(free, tuple(picked))] += 1
            skip_head += all(p >= free for p in picked)
            pos.extend(p + 1 for p in picked)
            within.extend(p < free for p in picked)
            t = kendall_tau(picked)
            if t is not None:
                taus.append(t)
        short = {c['isin']: c for c in w['shortlists'][src]}
        sub_hist = {meta[w['cutoff']][h['isin']][0] for h in w['history']} - {''}
        sec_hist = {meta[w['cutoff']][h['isin']][1] for h in w['history']} - {''}
        match = lambda i: (meta[w['cutoff']][i][0] in sub_hist) or (meta[w['cutoff']][i][1] in sec_hist)
        for i in set(arm_fill) - set(ctrl_fill):
            ins_rank.append(short[i]['pop_rank'])
            ins_match.append(match(i))
        for i in set(ctrl_fill) - set(arm_fill):
            rem_match.append(match(i))
            out_rank.append(short[i]['pop_rank'])
        new = set(labels[w['key']]['new'])
        gained += len(new & set(arm_fill) - set(ctrl_fill))
        lost += len(new & set(ctrl_fill) - set(arm_fill))
    n = sum(status.values())
    share = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    med = lambda xs: statistics.median(xs) if xs else None
    top = seqs.most_common(1)
    return {'windows_with_free_slot': n, 'status': dict(status), 'problems': dict(problems),
            'distinct_answers': len(seqs),
            'most_common_answer': ({'free': top[0][0][0], 'ids': [f'C{p + 1}' for p in top[0][0][1]], 'windows': top[0][1]}
                                   if top else None),
            'windows_whose_answer_recurs_10_plus_times': sum(v for v in seqs.values() if v >= 10),
            'answers_skipping_all_initial_slots': skip_head,
            'fill_identical_to_control': out['identical_to_control'], 'fill_reordered_only': out['reordered_only'],
            'fill_assets_swapped': out['assets_swapped'],
            'picked_position_mean': round(statistics.mean(pos), 2) if pos else None,
            'picked_within_initial_slots_share': share(within),
            'kendall_tau_to_initial_mean': round(statistics.mean(taus), 4) if taus else None,
            'kendall_tau_equal_1_share': share([t == 1 for t in taus]),
            'swapped_in': {'n': len(ins_rank), 'pop_rank_median': med(ins_rank),
                           'share_matching_history_subcategory_or_sector': share(ins_match)},
            'swapped_out': {'n': len(out_rank), 'pop_rank_median': med(out_rank),
                            'share_matching_history_subcategory_or_sector': share(rem_match)},
            'new_purchases_gained_vs_control': gained, 'new_purchases_lost_vs_control': lost,
            'distinct_assets_in_fills': len(fills), 'distinct_assets_in_control_fills': len(ctrl_fills)}


def examples(windows, rows, labels):
    """Example windows for the report, chosen by rule: the first window in key order where R_llm loses to llm_blend,
    and the first valid answer that copies llm_blend's fill although a new-to-user purchase sits in the shortlist tail."""
    out = {}
    for w in sorted(windows, key=lambda x: x['key']):
        if not w['free']:
            continue
        r, lab = rows[w['key']], labels[w['key']]
        st = r['status']['R_llm']
        d = r['ndcg']['R_llm'] - r['ndcg']['llm_blend']
        short = [c['isin'] for c in w['shortlists']['llm']]
        new_pos = sorted(short.index(i) + 1 for i in lab['new'] if i in short)
        kind = ('loss' if d < -1e-12 else
                'missed' if (st['status'] == 'valid' and r['lists']['R_llm'] == r['lists']['llm_blend']
                             and any(p > w['free'] for p in new_pos)) else None)
        if kind and kind not in out:
            out[kind] = {'key': w['key'], 'free': w['free'], 'past_assets': len(w['history']),
                         'new_purchase_shortlist_positions': new_pos, 'picked': [f'C{p + 1}' for p in st['picked']],
                         'status': st['status'], 'ndcg_llm_blend': r['ndcg']['llm_blend'], 'ndcg_R_llm': r['ndcg']['R_llm']}
    return out


def headroom(name, windows, rows, labels, starter):
    """Exploratory, not pre-registered: the score of a perfect reordering of each shortlist (its purchased assets
    first, then the initial order) against its control, and where the new-to-user purchases sit in the shortlist."""
    warm = ({b['cutoff']: b['warm_users'] for b in json.loads((EV / 'windows_test.json').read_text())['blocks']}
            if name == 'test' else None)
    out = {}
    for src, ctrl in CONTROLS.items():
        per, where = defaultdict(lambda: [0.0, 0.0]), Counter()
        for w in windows:
            r, lab = rows[w['key']], labels[w['key']]
            rel, new = set(lab['relevant']), set(lab['new'])
            best = r['ndcg'][ctrl]
            if w['free']:
                isins = [c['isin'] for c in w['shortlists'][src]]
                fill = ([i for i in isins if i in rel] + [i for i in isins if i not in rel])[:w['free']]
                best = starter.ndcg10(w['prefix'] + fill, rel)
                if new:
                    where['windows_with_new_purchase'] += 1
                    if new & set(isins[:w['free']]):
                        where['new_in_initial_slots'] += 1
                    elif new & set(isins):
                        where['new_only_in_shortlist_tail'] += 1
                    else:
                        where['new_not_in_shortlist'] += 1
            per[w['cutoff']][0] += best
            per[w['cutoff']][1] += r['ndcg'][ctrl]
        if warm:
            mean = lambda k: sum(per[c][k] / warm[c] for c in per) / len(per)
        else:
            mean = lambda k: sum(per[c][k] for c in per) / len(windows)
        out[src] = {'control': ctrl, 'control_all_warm': mean(1), 'oracle_reorder_all_warm': mean(0), **where}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('set', choices=('demo', 'test'))
    name = ap.parse_args().set
    windows = read_jsonl(OUT / f'windows_{name}.jsonl')
    rows = {r['key']: r for r in read_jsonl(OUT / f'rows_{name}.jsonl')}
    labels = {r['key']: r for r in read_jsonl(OUT / f'labels_{name}.jsonl')}
    meta = asset_meta(sorted({w['cutoff'] for w in windows}))
    out = {'set': name, 'arms': {a: summarise_arm(a, windows, rows, labels, meta) for a in ARMS}}
    out['headroom_exploratory'] = headroom(name, windows, rows, labels, load_starter())
    out['examples_R_llm'] = examples(windows, rows, labels)
    # history ablation: does removing the history change the main arm's fill?
    keys = [w['key'] for w in windows if w['free']]
    same = sum(rows[k]['lists']['R_llm'] == rows[k]['lists']['R_llm_blind'] for k in keys)
    changed = [k for k in keys if rows[k]['lists']['R_llm'] != rows[k]['lists']['llm_blend']]
    out['ablation'] = {'windows': len(keys), 'R_llm_fill_equals_R_llm_blind_fill': same,
                       'R_llm_changed_vs_control': len(changed),
                       'of_which_blind_makes_same_fill': sum(rows[k]['lists']['R_llm'] == rows[k]['lists']['R_llm_blind']
                                                             for k in changed)}
    if name == 'demo':          # stability: batch size on one GPU, and A100 against M5 (src/run_llm_prompts.py)
        pairs = {'batch8_vs_batch32_a100': ('answers_demo_R_llm_a100_b8.jsonl', 'answers_demo_R_llm_a100.jsonl'),
                 'a100_vs_m5_batch32': ('answers_demo_R_llm_a100.jsonl', 'answers_demo_R_llm.jsonl')}
        out['stability'] = {}
        for label, (fa, fb) in pairs.items():
            if (OUT / fa).exists() and (OUT / fb).exists():
                ra, rb = ({r['key']: r for r in read_jsonl(OUT / f)} for f in (fa, fb))
                common = sorted(set(ra) & set(rb))
                pick = lambda r: parse_answer(r['text'], SHORT, r['free'])[0]
                out['stability'][label] = {'windows': len(common),
                                           'identical_text': sum(ra[k]['text'] == rb[k]['text'] for k in common),
                                           'identical_picks': sum(pick(ra[k]) == pick(rb[k]) for k in common)}
    (EV / f'diagnose_{name}.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=1)[:4000])


if __name__ == '__main__':
    main()
