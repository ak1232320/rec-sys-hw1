#!/usr/bin/env python3
"""Training pairs for fine-tuning BLaIR on FAR-Trans, and the classical twin built from the same pairs.

Events: the starter's row policy (exact duplicate rows dropped, negative transaction IDs dropped), Buy
rows strictly before TRAIN_END = 2020-07-01 (the LR's label end), assets eligible as of TRAIN_END.
A pair (anchor i, target j) is written each time a customer buys asset j for the first time on a day
when they already had earlier buys: the anchors are their (up to) three most recently bought distinct
assets before that day. Texts are the as-of (TRAIN_END) asset texts used by every text fill.
Each distinct (i, j) pair is kept at most CAP times (popular pairs would otherwise dominate).

Outputs (OUT_DIR):
  blair_pairs.jsonl.gz       {anchor, target, anchor_isin, target_isin, day}
  cooc_orig.npy               classical twin, rows aligned with the exported asset texts
                              (hw-module-2-2/kaggle/input/asset_texts.json): for the text's ISIN,
                              its unit-normalised PPMI co-purchase row over the same pairs plus a
                              unit self-entry, L2-normalised (ItemKNN on the same information); a
                              text shared by several ISINs gets the normalised sum of their rows
  blair_pairs_summary.json   counts, cap, hashes
Usage: python build_blair_pairs.py DATA_DIR OUT_DIR
"""
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
REPO = S.parent.parent
sys.path.insert(0, str(REPO / 'hw-module-2-2' / 'src'))
from common import DEV_CUTOFFS, TEXTS_FILE, asset_text, load_starter, text_sha  # noqa: E402

TRAIN_END = '2020-07-01'
ANCHORS, CAP = 3, 5


def eligible(starter, data, cutoff):
    assets = starter.latest_before(data / 'asset_information.csv', 'ISIN', cutoff)
    priced = {r['ISIN'] for r in starter.rows(data / 'close_prices.csv')
              if r['timestamp'][:10] < cutoff and float(r['closePrice']) > 0}
    return {k: v for k, v in assets.items() if k in priced}


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    starter = load_starter()
    assets = eligible(starter, data, TRAIN_END)
    text = {i: asset_text(r) for i, r in assets.items()}
    seen, buys = set(), defaultdict(list)
    for row in starter.rows(data / 'transactions.csv'):
        key = tuple(sorted(row.items()))
        if key in seen:
            continue
        seen.add(key)
        if int(row['transactionID']) < 0 or row['transactionType'] != 'Buy':
            continue
        day = row['timestamp'][:10]
        if day < TRAIN_END and row['ISIN'] in assets:
            buys[row['customerID']].append((day, row['ISIN']))
    raw = []
    for uid in sorted(buys):
        last = {}                       # isin -> last buy day, for days strictly before the current one
        for day, group in groupby(sorted(buys[uid]), key=lambda e: e[0]):
            today = sorted({i for _, i in group})
            if last:
                anchors = sorted(last, key=lambda i: (-int(last[i].replace('-', '')), i))[:ANCHORS]
                for j in today:
                    if j not in last:
                        raw.extend((i, j, day) for i in anchors)
            for j in today:
                last[j] = day
    kept, count = [], Counter()
    for i, j, day in raw:
        if count[(i, j)] < CAP:
            count[(i, j)] += 1
            kept.append((i, j, day))
    lines = ''.join(json.dumps({'anchor': text[i], 'target': text[j], 'anchor_isin': i, 'target_isin': j,
                                'day': day}, ensure_ascii=False) + '\n' for i, j, day in kept)
    with open(out / 'blair_pairs.jsonl.gz', 'wb') as raw_f, \
            gzip.GzipFile(fileobj=raw_f, mode='wb', mtime=0) as f:   # mtime 0: the hash is reproducible
        f.write(lines.encode('utf-8'))

    # classical twin: ItemKNN-style vectors from the same kept pairs
    exported = [t['sha256'] for t in json.loads(TEXTS_FILE.read_text(encoding='utf-8'))['texts']]
    sha_isin = defaultdict(set)   # a few texts are shared by two ISINs: their rows are summed
    for c in DEV_CUTOFFS:
        for i, r in eligible(starter, data, c).items():
            sha_isin[text_sha(asset_text(r))].add(i)
    vocab = sorted(set().union(*sha_isin.values()) | set(assets))
    col = {i: n for n, i in enumerate(vocab)}
    C = np.zeros((len(vocab), len(vocab)))
    for i, j, _ in kept:
        C[col[i], col[j]] += 1
        C[col[j], col[i]] += 1
    total, rs = C.sum(), C.sum(1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        pmi = np.log(C * total / (rs @ rs.T))
    ppmi = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
    norms = np.linalg.norm(ppmi, axis=1, keepdims=True)
    V = np.divide(ppmi, norms, out=np.zeros_like(ppmi), where=norms > 0) + np.eye(len(vocab))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    M = np.stack([V[[col[i] for i in sorted(sha_isin[s])]].sum(0) for s in exported])
    M = (M / np.linalg.norm(M, axis=1, keepdims=True)).astype(np.float32)
    np.save(out / 'cooc_orig.npy', M)
    summary = {'train_end': TRAIN_END, 'anchors_per_target': ANCHORS, 'cap_per_pair': CAP,
               'customers_with_buys': len(buys), 'raw_pairs': len(raw), 'kept_pairs': len(kept),
               'distinct_pairs': len(count), 'targets': len({j for _, j, _ in kept}),
               'assets_as_of_train_end': len(assets), 'cooc_vocab': len(vocab),
               'cooc_assets_with_pairs': int((norms[:, 0] > 0).sum()),
               'texts_shared_by_several_isins': {s: sorted(v) for s, v in sha_isin.items() if len(v) > 1},
               'pairs_sha256': hashlib.sha256((out / 'blair_pairs.jsonl.gz').read_bytes()).hexdigest(),
               'texts_sha256': exported}
    (out / 'blair_pairs_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'texts_sha256'}, indent=1))


if __name__ == '__main__':
    main()
