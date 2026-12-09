"""Generate answers from an exported prompts file with the code path of run_llm.py, on any machine.

Standalone (no team code, no data): reads prompts_<set>_<arm>.jsonl from src/export_prompts.py, applies the
chat template with thinking off, sorts prompts by token length, runs mlx-lm batch_generate greedily with the
same batch sizes and max tokens as run_llm.py, and writes the same answer records (resumable). Used for the
NVIDIA A100 run with MLX's CUDA backend (mlx[cuda12]); the meta file records the GPU and the versions.

Run:  CUDA_VISIBLE_DEVICES=0 python run_llm_prompts.py <snapshot dir> <prompts.jsonl> <answers.jsonl> <meta.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for a in ('snapshot', 'prompts', 'answers', 'meta'):
        ap.add_argument(a)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--max-tokens', type=int, default=96)       # common_p.MAX_TOKENS
    ap.add_argument('--memory-limit-gb', type=float, default=0, help='cap MLX memory on a shared GPU (0 = default)')
    ap.add_argument('--cache-limit-gb', type=float, default=-1, help='cap the MLX buffer cache (-1 = default)')
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    if args.memory_limit_gb:
        mx.set_memory_limit(int(args.memory_limit_gb * 2**30))
    if args.cache_limit_gb >= 0:
        mx.set_cache_limit(int(args.cache_limit_gb * 2**30))

    recs = [json.loads(x) for x in Path(args.prompts).read_text(encoding='utf-8').splitlines() if x.strip()]
    out_path = Path(args.answers)
    done = ({json.loads(x)['key'] for x in out_path.read_text(encoding='utf-8').splitlines() if x.strip()}
            if out_path.exists() else set())
    todo = [r for r in recs if r['key'] not in done]
    for r in todo:
        assert hashlib.sha256(r['prompt'].encode()).hexdigest() == r['prompt_sha256'], r['key']
    arms = sorted({r['arm'] for r in recs})
    assert len(arms) == 1, arms

    t0 = time.perf_counter()
    model, tok = load(args.snapshot)
    load_s = time.perf_counter() - t0
    sampler = make_sampler(temp=0.0)                             # greedy
    ids = [tok.apply_chat_template([{'role': 'user', 'content': r['prompt']}], add_generation_prompt=True,
                                   enable_thinking=False) for r in todo]
    order = sorted(range(len(todo)), key=lambda k: len(ids[k]))   # similar lengths per batch, as run_llm.py
    gen_s = 0.0
    with out_path.open('a', encoding='utf-8') as out:
        for b in range(0, len(order), args.batch):
            chunk = order[b:b + args.batch]
            t = time.perf_counter()
            res = batch_generate(model, tok, [ids[k] for k in chunk], max_tokens=args.max_tokens, sampler=sampler,
                                 completion_batch_size=32, prefill_batch_size=8)
            dt = time.perf_counter() - t
            gen_s += dt
            mx.clear_cache()
            for k, text in zip(chunk, res.texts):
                r = todo[k]
                out.write(json.dumps({'key': r['key'], 'arm': r['arm'], 'free': r['free'], 'text': text,
                                      'prompt_sha256': r['prompt_sha256'], 'prompt_tokens': len(ids[k]),
                                      'output_tokens': len(tok.encode(text)), 'seconds_share': round(dt / len(chunk), 4)},
                                     ensure_ascii=False) + '\n')
            out.flush()
            print(f'{arms[0]}: {b + len(chunk)}/{len(order)} in {gen_s:.0f} s', flush=True)

    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    try:                                                         # NVIDIA machine
        smi = subprocess.run(['nvidia-smi', *(['-i', gpu] if gpu else []), '--query-gpu=name,memory.total,driver_version',
                              '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:                                    # Apple silicon (Metal)
        sysctl = lambda k: subprocess.run(['sysctl', '-n', k], capture_output=True, text=True).stdout.strip()
        smi = f"{sysctl('machdep.cpu.brand_string')}, {int(sysctl('hw.memsize') or 0) // 2**30} GB unified memory"
    meta_path = Path(args.meta)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {'arms': {}}
    prev = meta['arms'].get(arms[0], {'windows': 0, 'generation_seconds': 0.0})
    meta['arms'][arms[0]] = {'windows': prev['windows'] + len(todo),
                             'generation_seconds': round(prev['generation_seconds'] + gen_s, 1)}
    meta.update({'model': 'Qwen/Qwen3-1.7B', 'revision': Path(args.snapshot).name, 'runtime': 'mlx-lm batch_generate',
                 'versions': {p: version(p) for p in ('mlx', 'mlx-lm', 'transformers', 'numpy')},
                 'device': str(mx.default_device()), 'platform': platform.platform(), 'machine': smi,
                 'decoding': 'greedy (temp 0), thinking off', 'max_tokens': args.max_tokens, 'batch': args.batch,
                 'completion_batch_size': 32, 'prefill_batch_size': 8, 'model_load_seconds': round(load_s, 1),
                 'mlx_memory_limit_gb': args.memory_limit_gb or None,
                 'mlx_cache_limit_gb': args.cache_limit_gb if args.cache_limit_gb >= 0 else None})
    meta.setdefault('peak_memory_gb', {})[arms[0]] = round(mx.get_peak_memory() / 2**30, 2)
    meta_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
