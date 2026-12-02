#!/usr/bin/env python3
"""Write the Session 3 outputs for the HW2 teaching sample in the format of the Session 2
starter plugin (hw-module-2-2/starchenko/experiments/prefix_plugin.py, unchanged), one folder
per listing order, so that the unchanged starter CLI scores them (--candidate-count 767).

Usage: python make_demo_plugin_inputs.py DEV_DIR RAW_DIR OUT_DIR
"""
import gzip
import json
import sys
from pathlib import Path

from common_s3 import DEMO_CUTOFF
from prompt_format import LISTINGS


def main():
    dev, raw_dir, out = map(Path, sys.argv[1:4])
    build = json.loads((dev / 'build_summary.json').read_text(encoding='utf-8'))
    phash = build['demo_100']['protocol_hash_767']
    with gzip.open(dev / 'windows.jsonl.gz', 'rt', encoding='utf-8') as f:
        demo = [r for r in map(json.loads, f) if r['cutoff'] == DEMO_CUTOFF and r['demo']]
    for L in LISTINGS:
        path = raw_dir / f'raw_{L}.jsonl.gz'
        if not path.exists():
            continue
        raw = {}
        for line in gzip.open(path, 'rt', encoding='utf-8'):
            r = json.loads(line)
            if r['key'].startswith(DEMO_CUTOFF + '|'):
                raw[r['key'].split('|', 1)[1]] = r
        d = out / L
        d.mkdir(parents=True, exist_ok=True)
        with (d / 'prefix_inputs.jsonl').open('w', encoding='utf-8') as fi, \
                (d / 'lr_orders.jsonl').open('w', encoding='utf-8') as fl, \
                (d / 'prompts.jsonl').open('w', encoding='utf-8') as fp, \
                (d / 'raw_outputs.jsonl').open('w', encoding='utf-8') as fr:
            for w in demo:
                uid = w['user_id']
                fi.write(json.dumps({'user_id': uid, 'prefix': w['prefix'], 'fill': w['fill'],
                                     'n_past_assets': len(w['prefix'])}) + '\n')
                fl.write(json.dumps({'user_id': uid,
                                     'lr_prefix': w.get('lr_prefix', w['prefix'])}) + '\n')
                if len(w['prefix']) < 2:
                    continue
                alias = {f'A{k + 1}': isin for k, isin in enumerate(w['listings'][L])}
                fp.write(json.dumps({'user_id': uid, 'protocol_hash': phash,
                                     'alias_to_isin': alias}) + '\n')
                r = raw[uid]
                fr.write(json.dumps({'user_id': uid, 'protocol_hash': phash,
                                     'raw_text': r['raw_text'],
                                     'finish_reason': r['finish_reason']},
                                    ensure_ascii=False) + '\n')
        print(L, len(demo), 'users')


if __name__ == '__main__':
    main()
