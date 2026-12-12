#!/usr/bin/env python3
"""Print one customer-window for a hand check: listed assets with their last Buy, the raw
answer for each listing, the resulting Top-10 lists and the purchases in the window.

Usage: python show_case.py DATA_DIR DEV_DIR RAW_DIR CUTOFF USER_ID
       python show_case.py DATA_DIR DEV_DIR RAW_DIR find      (prints candidate windows)
"""
import gzip
import json
import math
import sys
from pathlib import Path

from common_s3 import HORIZON_DAYS, K, load_starter
from llm_parse import parse_llm
from prompt_format import LISTINGS


def raw_answers(raw_dir, key):
    out = {}
    for L in LISTINGS:
        p = raw_dir / f'raw_{L}.jsonl.gz'
        if p.exists():
            for line in gzip.open(p, 'rt', encoding='utf-8'):
                if line.startswith('{"key": "' + key + '"'):
                    out[L] = json.loads(line)
                    break
    return out


def main():
    data, dev, raw_dir = map(Path, sys.argv[1:4])
    if sys.argv[4] == 'find':
        rows = [json.loads(l) for l in gzip.open(dev.parent / 'dev' / 'per_window_labelled.jsonl.gz',
                                                   'rt', encoding='utf-8')]
        for r in rows:
            nd = r['ndcg']
            if 4 <= r['n_past'] <= 6 and r['n_rel'] == 1 and r['status'].get('isin') == 'ok' \
                    and nd['recency'] > nd['llm_isin'] + 0.2 and not r['new']:
                print(r['cutoff'], r['user_id'], r['n_past'],
                      {a: round(v, 4) for a, v in nd.items() if a in ('recency', 'lr', 'list_isin', 'llm_isin')})
        return
    cutoff, uid = sys.argv[4], sys.argv[5]
    w = next(json.loads(l) for l in gzip.open(dev / 'windows.jsonl.gz', 'rt', encoding='utf-8')
             if f'"cutoff": "{cutoff}", "user_id": "{uid}"' in l)
    pay = next(json.loads(l) for l in gzip.open(dev / 'payloads.jsonl.gz', 'rt', encoding='utf-8')
               if l.startswith('{"key": "' + f'{cutoff}|{uid}' + '"'))
    starter = load_starter()
    assets, _p, _h, truth, end, _ = starter.load_data(data, cutoff, HORIZON_DAYS)
    rel = truth.get(uid, set()) & set(assets)
    print(f'cutoff {cutoff}, window ends {end} (exclusive), customer {uid}')
    print('purchases in the window (eligible):', sorted(rel))
    print('recency prefix (latest_buy):', w['prefix'])
    for isin in w['prefix'][:30]:
        f = pay['payload']['facts'][isin]
        print(f'  {isin}  last_buy {f["last_buy"]}  buys {f["buy_count"]}  {f["category"]}')
    answers = raw_answers(raw_dir, f'{cutoff}|{uid}')
    shown = set(w['listings']['isin'])
    rest = [i for i in w['prefix'] if i not in shown]
    lists = {'recency': (w['prefix'] + w['fill'])[:K]}
    for L, r in answers.items():
        alias = {f'A{k + 1}': isin for k, isin in enumerate(w['listings'][L])}
        ordered, st = parse_llm(r['raw_text'], alias)
        print(f'\n[{L}] listing:', ' '.join(f'{a}={i}' for a, i in alias.items()))
        print(f'[{L}] raw answer: {r["raw_text"]!r}  -> {st}')
        lists[f'llm_{L}'] = ((ordered or w['prefix']) + rest + w['fill'])[:K]
    print()
    for name, ranking in lists.items():
        pos = [k + 1 for k, i in enumerate(ranking) if i in rel]
        dcg = sum(1 / math.log2(p + 1) for p in pos)
        idcg = sum(1 / math.log2(k + 2) for k in range(min(len(rel), K)))
        print(f'{name:10s} positions of purchases {pos}  nDCG@10 = {dcg / idcg if idcg else 0:.4f}'
              f'  (starter: {starter.ndcg10(ranking, rel):.4f})')


if __name__ == '__main__':
    main()
