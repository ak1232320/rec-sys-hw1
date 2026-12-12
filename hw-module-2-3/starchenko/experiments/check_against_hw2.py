#!/usr/bin/env python3
"""Check the Session 3 inputs against the Session 2 run on the HW2 teaching sample.

For the 100 users at 2021-06-01: the prefix and fill equal Session 2's prefix_inputs.jsonl,
the LR order equals Session 2's lr_orders.jsonl, and the 'isin' prompt rebuilt from the new
payload is byte-identical to the Session 2 prompt. The protocol hash of the 100 users with 767
candidates equals the starter's own protocol.json of the HW2 run.
Usage: python check_against_hw2.py DEV_DIR HW2_INPUTS_DIR HW2_PROTOCOL_JSON OUT_JSON
"""
import gzip
import json
import sys
from pathlib import Path

from common_s3 import DEMO_CUTOFF
from prompt_format import make_prompt


def jl(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    dev, hw2, proto_path, out = map(Path, sys.argv[1:5])
    windows = {r['user_id']: r for r in jl(dev / 'windows.jsonl.gz')
               if r['cutoff'] == DEMO_CUTOFF and r['demo']}
    payloads = {r['key'].split('|', 1)[1]: r for r in jl(dev / 'payloads.jsonl.gz')
                if r['key'].startswith(DEMO_CUTOFF + '|')}
    old_inputs = {r['user_id']: r for r in jl(hw2 / 'prefix_inputs.jsonl')}
    old_lr = {r['user_id']: r['lr_prefix'] for r in jl(hw2 / 'lr_orders.jsonl')}
    old_prompts = {r['user_id']: r for r in jl(hw2 / 'prompts.jsonl')}
    summary = json.loads((dev / 'build_summary.json').read_text(encoding='utf-8'))
    proto = json.loads(proto_path.read_text(encoding='utf-8'))
    res = {'demo_users': len(windows),
           'same_user_set': set(windows) == set(old_inputs),
           'prefix_equal': sum(windows[u]['prefix'] == old_inputs[u]['prefix'] for u in old_inputs),
           'fill_equal': sum(windows[u]['fill'] == old_inputs[u]['fill'] for u in old_inputs),
           'lr_equal': sum(windows[u].get('lr_prefix', windows[u]['prefix']) == old_lr[u]
                           for u in old_lr),
           'prompts_old': len(old_prompts), 'prompts_new': len(payloads)}
    same_text = same_alias = 0
    for u, p in old_prompts.items():
        alias, text = make_prompt(payloads[u]['payload'], payloads[u]['listings']['isin'])
        same_text += text == p['prompt']
        same_alias += alias == p['alias_to_isin']
    res.update({'isin_prompt_text_identical': same_text, 'alias_maps_identical': same_alias,
                'protocol_hash_767_new': summary['demo_100']['protocol_hash_767'],
                'protocol_hash_767_starter_hw2': proto['protocol_hash'],
                'protocol_hash_equal': summary['demo_100']['protocol_hash_767'] == proto['protocol_hash']})
    out.write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1))
    bad = [k for k in ('prefix_equal', 'fill_equal', 'lr_equal') if res[k] != len(old_inputs)]
    if bad or same_text != len(old_prompts) or not res['protocol_hash_equal']:
        raise SystemExit(f'mismatch: {bad}')


if __name__ == '__main__':
    main()
