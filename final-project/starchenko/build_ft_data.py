#!/usr/bin/env python3
"""Text pairs for the fine-tuned LLM prefix ranker (final project, Starchenko).

One example per (customer, eligible past asset): a short text with the same facts the Session 1
logistic regression uses (days since the last and first buy, buy count, mean gap, a sale after the
last buy, recency rank, number of past assets, days since any buy, asset popularity and category)
plus the asset name and dates, and the question whether the customer buys the asset again within
30 days. Data rules are the starter's (load_data, scan_recent_events, warm users).
  train: the six LR training windows (cutoffs 2019-03-01 ... 2020-06-01, labels end by 2020-07-01),
         labelled customers only (as the LR), label = bought again in the window
  test:  the six team test cutoffs, every warm customer with >= 2 past assets, no labels written
  tune:  the three tune cutoffs (2020-09-01 ... 2021-03-01), labelled customers with >= 2 past
         assets, no labels written; used only to pick the LR + LLM blend weight (an unlabelled
         window scores 0 under every order, so leaving it out changes no metric)
  testl: the test cutoffs, labelled customers with >= 2 past assets only (same reason; cheaper)
--context adds one line with the customer's five other most recent buys by name and category
(information the LR does not have); files are then named ctx_<split>.jsonl.gz instead of ft_.
Usage: python build_ft_data.py DATA_DIR OUT_DIR [--context] [SPLIT ...]   (default: train test)
"""
import gzip
import json
import sys
from datetime import date
from pathlib import Path

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S.parent.parent / 'hw-module-2-3' / 'starchenko' / 'experiments'))
from common_s3 import DEV_CUTOFFS, HORIZON_DAYS, TEAM_TEST_CUTOFFS, load_starter  # noqa: E402

TRAIN = ('2019-03-01', '2019-06-01', '2019-09-01', '2019-12-01', '2020-03-01', '2020-06-01')
TUNE = DEV_CUTOFFS[:3]
# split -> (cutoffs, labelled customers only, write the label, need >= 2 past assets)
SPLITS = {'train': (TRAIN, True, True, False), 'test': (TEAM_TEST_CUTOFFS, False, False, True),
          'tune': (TUNE, True, False, True), 'testl': (TEAM_TEST_CUTOFFS, True, False, True)}
MISSING = ('', 'Not_Available', 'nan')
QUESTION = 'Will the customer buy this asset again within 30 days after the cutoff? Answer Yes or No.'


def field(row, key):
    v = (row.get(key) or '').strip()
    return None if v in MISSING else v


def pair_text(cutoff, row, buys, sells, rank, n_assets, user_days, pop):
    cut = date.fromisoformat(cutoff)
    days = lambda d: (cut - date.fromisoformat(d)).days
    desc = ' | '.join(v for v in (field(row, k) for k in ('assetName', 'assetCategory', 'assetSubCategory',
                                                         'sector', 'industry')) if v)
    n = len(buys)
    hist = f'{n} buy' + ('s' if n > 1 else '') + f'; first buy {buys[0]}; last buy {buys[-1]} ({days(buys[-1])} days before the cutoff)'
    if n > 1:
        hist += f'; mean gap between buys {round((days(buys[0]) - days(buys[-1])) / (n - 1))} days'
        hist += '; recent buy dates ' + ', '.join(buys[-6:])
    last_sell = sells[-1] if sells else None
    sale = ('never sold' if last_sell is None else
            f'last sale {last_sell} (after the last buy)' if last_sell > buys[-1] else
            f'last sale {last_sell} (before the last buy)')
    return (f'Cutoff date: {cutoff}.\nAsset: {desc}.\n'
            f"This customer's history with the asset: {hist}; {sale}.\n"
            f'Customer: {n_assets} assets bought before the cutoff; this asset is number {rank} by most '
            f'recent buy; the latest buy of any asset was {user_days} days before the cutoff.\n'
            f'Asset popularity: bought by {pop} customers before the cutoff.\n{QUESTION}')


def context_line(cutoff, assets, buys, P, isin, n=5):
    """The customer's other most recent buys by name (what the LR cannot read)."""
    cut = date.fromisoformat(cutoff)
    parts = []
    for j in [j for j in P if j != isin][:n]:
        desc = ', '.join(v for v in (field(assets[j], 'assetName'), field(assets[j], 'assetCategory')) if v)
        k = len(buys[j])
        parts.append(f"{desc} ({k} buy{'s' if k > 1 else ''}, last {(cut - date.fromisoformat(buys[j][-1])).days} days before)")
    return "The customer's other most recent buys: " + ('; '.join(parts) if parts else 'none') + '.\n'


def build(starter, data, cutoff, labelled_only, write_label, multi_only, context=False):
    assets, profiles, history, truth, end, _ = starter.load_data(data, cutoff, HORIZON_DAYS)
    warm = starter.select_users(profiles, history, 'warm', 0, None)
    pop = starter.popularity_scores(history, assets)
    events = starter.scan_recent_events(data, cutoff, assets)
    cut = date.fromisoformat(cutoff)
    out = []
    for uid in warm:
        rel = truth.get(uid, set()) & set(assets)
        if labelled_only and not rel:
            continue
        buys, sells = {}, {}
        for d, isin, kind in sorted(events.get(uid, ())):
            (buys if kind == 'Buy' else sells).setdefault(isin, []).append(d)
        P = sorted(buys, key=lambda i: (-date.fromisoformat(buys[i][-1]).toordinal(), i))
        if multi_only and len(P) < 2:
            continue
        user_days = (cut - date.fromisoformat(max(b[-1] for b in buys.values()))).days
        for rank, isin in enumerate(P, 1):
            text = pair_text(cutoff, assets[isin], buys[isin], sells.get(isin, []), rank, len(P), user_days, pop[isin])
            if context:   # insert before the question line
                text = text.replace(QUESTION, context_line(cutoff, assets, buys, P, isin) + QUESTION)
            ex = {'key': f'{cutoff}|{uid}', 'isin': isin, 'rank': rank, 'text': text}
            if write_label:
                ex['label'] = int(isin in rel)
            out.append(ex)
    return out


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    context = '--context' in sys.argv[3:]
    names = [a for a in sys.argv[3:] if not a.startswith('--')] or ['train', 'test']
    prefix = 'ctx' if context else 'ft'
    out.mkdir(parents=True, exist_ok=True)
    starter = load_starter()
    sp = out / 'ft_summary.json'
    summary = json.loads(sp.read_text(encoding='utf-8')) if sp.exists() else {}
    for name in names:
        cutoffs, labelled_only, write_label, multi_only = SPLITS[name]
        n = pos = 0
        with gzip.open(out / f'{prefix}_{name}.jsonl.gz', 'wt', encoding='utf-8') as f:
            for c in cutoffs:
                rows = build(starter, data, c, labelled_only, write_label, multi_only, context)
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
                n += len(rows)
                pos += sum(r.get('label', 0) for r in rows)
                print(name, c, len(rows), flush=True)
        summary[f'{prefix}_{name}'] = {'pairs': n, 'positives': pos, 'cutoffs': list(cutoffs)}
    (out / 'ft_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
