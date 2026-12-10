#!/usr/bin/env python3
"""Inputs for the LLM refiner of the LR prefix (final project, Starchenko).

From the Session 3 development inputs (label-free: windows.jsonl.gz and payloads.jsonl.gz built by
hw-module-2-3/starchenko/experiments/build_dev.py), write one row per customer-window with >= 2
past assets: the as-of facts of the shown assets (the 30 most recent) and their listing in the
Session 1 LR order. The LLM may reorder that list; copying it reproduces the LR prefix.
Usage: python build_lr_payloads.py DEV_DIR OUT_GZ CUTOFF[,CUTOFF...]
"""
import gzip
import json
import sys


def main():
    dev, out, cutoffs = sys.argv[1], sys.argv[2], set(sys.argv[3].split(','))
    lr = {}
    with gzip.open(f'{dev}/windows.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            w = json.loads(line)
            if w['cutoff'] in cutoffs and len(w['prefix']) >= 2:
                lr[f"{w['cutoff']}|{w['user_id']}"] = w['lr_prefix']
    n = 0
    with gzip.open(f'{dev}/payloads.jsonl.gz', 'rt', encoding='utf-8') as f, \
            gzip.open(out, 'wt', encoding='utf-8') as g:
        for line in f:
            p = json.loads(line)
            if p['key'] not in lr:
                continue
            shown = set(p['payload']['facts'])
            order = [i for i in lr[p['key']] if i in shown]
            assert len(order) == len(shown)
            g.write(json.dumps({'key': p['key'], 'payload': p['payload'], 'listings': {'lr': order}},
                               ensure_ascii=False) + '\n')
            n += 1
    print(n, 'payloads for', sorted(cutoffs))


if __name__ == '__main__':
    main()
