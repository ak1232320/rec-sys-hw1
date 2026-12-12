#!/usr/bin/env python3
"""Leakage test, second half: compare inputs built from the full and the truncated data.

truncate_future.py (Session 2, unchanged) keeps only rows dated before CUTOFF. For every
development cutoff up to CUTOFF, windows (prefix, fill, LR order, listings) and prompt payloads
built from the truncated copy must be identical to those built from the full data.
Usage: python compare_truncated.py FULL_DEV_DIR TRUNC_DEV_DIR CUTOFF OUT_JSON
"""
import gzip
import json
import sys
from pathlib import Path


def rows(path, cutoffs, key):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        out = {}
        for line in f:
            r = json.loads(line)
            c = r['cutoff'] if 'cutoff' in r else r['key'].split('|')[0]
            if c in cutoffs:
                out[key(r)] = line
        return out


def main():
    full, trunc, cutoff, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    from common_s3 import DEV_CUTOFFS
    cutoffs = [c for c in DEV_CUTOFFS if c <= cutoff]
    res = {'truncation_cutoff': cutoff, 'cutoffs_compared': cutoffs}
    for name, key in (('windows.jsonl.gz', lambda r: (r['cutoff'], r['user_id'])),
                      ('payloads.jsonl.gz', lambda r: r['key'])):
        a, b = rows(full / name, cutoffs, key), rows(trunc / name, cutoffs, key)
        res[name] = {'rows_full': len(a), 'rows_truncated': len(b),
                     'identical_rows': sum(a[k] == b.get(k) for k in a)}
    out.write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
