"""Run the zero-shot fill ranker (Qwen3-1.7B, mlx-lm, greedy, thinking off) for one set and arm(s).

Reads only the label-free windows file. Writes raw answers to outputs/answers_<set>_<arm>.jsonl
(resumable: windows already answered are skipped) and timing to evidence/run_meta_<set>.json.
Windows without a free slot are skipped: their list is the prefix under every arm.

Run (from hw-module-2-3/patrushev):
  python src/run_llm.py demo R_pop,R_llm,R_e5,R_llm_blind
  python src/run_llm.py pilot R_llm,R_llm_blind --limit 160
  python src/run_llm.py test R_llm,R_pop,R_llm_blind,R_e5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version

from common_p import ARMS, EV, MAX_TOKENS, MODEL, OUT, REVISION, SNAPSHOT, prompt_text, read_jsonl


def chat_ids(tok, text):
    return tok.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True,
                                   enable_thinking=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('set')
    ap.add_argument('arms')
    ap.add_argument('--limit', type=int, default=0, help='first N windows with a free slot (pilot)')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--tag', default='', help='suffix for a repeated run (stability check)')
    args = ap.parse_args()
    arms = args.arms.split(',')
    assert all(a in ARMS for a in arms), arms
    windows = [w for w in read_jsonl(OUT / f'windows_{args.set}.jsonl') if w['free'] > 0]
    windows.sort(key=lambda w: w['key'])
    if args.limit:
        windows = windows[:args.limit]

    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    t0 = time.perf_counter()
    model, tok = load(str(SNAPSHOT))
    load_s = time.perf_counter() - t0
    sampler = make_sampler(temp=0.0)                      # greedy

    meta_path = EV / f'run_meta_{args.set}{args.tag}.json'
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {'arms': {}}
    meta.update({'model': MODEL, 'revision': REVISION, 'runtime': 'mlx-lm batch_generate',
                 'versions': {p: version(p) for p in ('mlx', 'mlx-lm', 'transformers', 'numpy')},
                 'device': str(mx.default_device()), 'platform': platform.platform(),
                 'machine': 'Apple M5, 24 GB unified memory', 'decoding': 'greedy (temp 0), thinking off',
                 'max_tokens': MAX_TOKENS, 'batch': args.batch, 'completion_batch_size': 32,
                 'prefill_batch_size': 8, 'model_load_seconds': round(load_s, 1)})
    for arm in arms:
        source, with_history = ARMS[arm]
        path = OUT / f'answers_{args.set}_{arm}{args.tag}.jsonl'
        done = {r['key'] for r in read_jsonl(path)}
        todo = [w for w in windows if w['key'] not in done]
        prompts = [(w, prompt_text(w, source, with_history)) for w in todo]
        ids = [chat_ids(tok, p) for _, p in prompts]
        order = sorted(range(len(prompts)), key=lambda k: len(ids[k]))       # similar lengths per batch
        gen_s, n_done = 0.0, 0
        with path.open('a', encoding='utf-8') as out:
            for b in range(0, len(order), args.batch):
                chunk = order[b:b + args.batch]
                t = time.perf_counter()
                res = batch_generate(model, tok, [ids[k] for k in chunk], max_tokens=MAX_TOKENS, sampler=sampler,
                                     completion_batch_size=32, prefill_batch_size=8)
                dt = time.perf_counter() - t
                gen_s += dt
                mx.clear_cache()                                  # free Metal buffers between batches
                for k, text in zip(chunk, res.texts):
                    w, p = prompts[k]
                    rec = {'key': w['key'], 'arm': arm, 'free': w['free'], 'text': text,
                           'prompt_sha256': hashlib.sha256(p.encode()).hexdigest(),
                           'prompt_tokens': len(ids[k]), 'output_tokens': len(tok.encode(text)),
                           'seconds_share': round(dt / len(chunk), 4)}
                    if args.set == 'demo':
                        rec['prompt'] = p
                    out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                out.flush()
                n_done += len(chunk)
                print(f'{args.set} {arm}: {n_done}/{len(order)} in {gen_s:.0f} s', flush=True)
        prev = meta['arms'].get(arm, {'windows': 0, 'generation_seconds': 0.0})
        meta['arms'][arm] = {'windows': prev['windows'] + n_done,
                             'generation_seconds': round(prev['generation_seconds'] + gen_s, 1)}
        meta_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
