"""Export the exact prompts that run_llm.py builds -> outputs/prompts_<set>_<arm>.jsonl

For a run on another machine (src/run_llm_prompts.py): the same windows (free slot, key order), the same
prompt_text and the same sha256 that run_llm.py records, so the answers files are interchangeable.

Run (from hw-module-2-3/patrushev):  python src/export_prompts.py test R_e5,R_llm
"""
from __future__ import annotations

import argparse
import hashlib
import json

from common_p import ARMS, OUT, prompt_text, read_jsonl


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('set')
    ap.add_argument('arms')
    args = ap.parse_args()
    windows = [w for w in read_jsonl(OUT / f'windows_{args.set}.jsonl') if w['free'] > 0]
    windows.sort(key=lambda w: w['key'])                      # as in run_llm.py
    for arm in args.arms.split(','):
        source, with_history = ARMS[arm]
        path = OUT / f'prompts_{args.set}_{arm}.jsonl'
        with path.open('w', encoding='utf-8') as f:
            for w in windows:
                p = prompt_text(w, source, with_history)
                f.write(json.dumps({'key': w['key'], 'arm': arm, 'free': w['free'], 'prompt': p,
                                    'prompt_sha256': hashlib.sha256(p.encode()).hexdigest()}, ensure_ascii=False) + '\n')
        print(path.name, len(windows))


if __name__ == '__main__':
    main()
