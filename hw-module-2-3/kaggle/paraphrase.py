"""Generate the provided encoder's paraphrases on a Kaggle GPU with the provided runtime.

Input : the unique paraphrase prompts exported by src/export_prompts.py (public asset metadata
        only) and the course's runtime.py (project/far-trans-llm, unchanged). build_kernel.py
        inlines both below, so the kernel needs no dataset and no customer data.
Model : Qwen/Qwen3-1.7B @ 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e through the course's
        LocalGenerator (chat template, thinking off, greedy, max 160 new tokens, bfloat16 on CUDA),
        with transformers pinned to the course's 4.57.6.
Output: generations.jsonl (one line per prompt: sha256, text, tokens, seconds), manifest.json.
A sample of prompts is generated twice to record run-to-run stability.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

EMBEDDED_PROMPTS_B64 = None  # filled in by build_kernel.py
EMBEDDED_RUNTIME_B64 = None  # filled in by build_kernel.py
RUNTIME_SHA256 = None        # filled in by build_kernel.py

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
TRANSFORMERS = '4.57.6'
MAX_NEW_TOKENS = 160
REPEAT_SAMPLE = 40


def main():
    out = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('output')
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    pip = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', f'transformers=={TRANSFORMERS}'],
                         capture_output=True, text=True)
    install_seconds = time.perf_counter() - started
    print('pip', pip.returncode, pip.stderr[-2000:], flush=True)

    runtime_source = gzip.decompress(base64.b64decode(EMBEDDED_RUNTIME_B64))
    if hashlib.sha256(runtime_source).hexdigest() != RUNTIME_SHA256:
        raise ValueError('runtime.py differs from the course file')
    course = out / 'course_runtime'
    course.mkdir(exist_ok=True)
    (course / 'runtime.py').write_bytes(runtime_source)
    sys.path.insert(0, str(course))
    payload = json.loads(gzip.decompress(base64.b64decode(EMBEDDED_PROMPTS_B64)))
    prompts = payload['prompts']
    for item in prompts:
        if hashlib.sha256(item['prompt'].encode('utf-8')).hexdigest() != item['sha256']:
            raise ValueError('Prompt does not match its sha256')

    import torch
    import transformers
    from runtime import LocalGenerator
    try:
        bf16_native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        bf16_native = None
    env = {'python': platform.python_version(), 'platform': platform.platform(),
           'torch': torch.__version__, 'transformers': transformers.__version__,
           'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
           'compute_capability': '.'.join(map(str, torch.cuda.get_device_capability(0))),
           'bf16_supported_native': bf16_native, 'pip_install_seconds': round(install_seconds, 1)}
    print(json.dumps(env), flush=True)
    started = time.perf_counter()
    generator = LocalGenerator(MODEL, REVISION, 'cuda', allow_download=True)
    load_seconds = time.perf_counter() - started

    texts = {}
    started = time.perf_counter()
    with (out / 'generations.jsonl').open('w', encoding='utf-8') as stream:
        for n, item in enumerate(prompts, 1):
            result = generator.generate(item['prompt'], max_new_tokens=MAX_NEW_TOKENS)
            texts[item['sha256']] = result['text']
            stream.write(json.dumps(dict(result, sha256=item['sha256']), ensure_ascii=False) + '\n')
            stream.flush()
            if n % 50 == 0:
                print(f'{n}/{len(prompts)} {time.perf_counter() - started:.0f}s', flush=True)
    generation_seconds = time.perf_counter() - started

    repeat_same = 0
    for item in prompts[:REPEAT_SAMPLE]:
        again = generator.generate(item['prompt'], max_new_tokens=MAX_NEW_TOKENS)['text']
        repeat_same += again == texts[item['sha256']]
    words = [len(t.strip().split()) for t in texts.values()]
    manifest = {'model': MODEL, 'revision': REVISION, 'generator_metadata': generator.metadata,
                'environment': env, 'max_new_tokens': MAX_NEW_TOKENS, 'prompts': len(prompts),
                'prompts_sha256': [p['sha256'] for p in prompts],
                'runtime_py_sha256': RUNTIME_SHA256,
                'load_seconds': round(load_seconds, 1),
                'generation_seconds': round(generation_seconds, 1),
                'seconds_per_prompt': round(generation_seconds / len(prompts), 3),
                'words_max': max(words), 'words_mean': sum(words) / len(words),
                'outside_course_rule_1_to_40_words': sum(not 1 <= w <= 40 for w in words),
                'repeat_sample': REPEAT_SAMPLE, 'repeat_identical': repeat_same}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'prompts_sha256'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
