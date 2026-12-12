"""Seven more sets of Qwen3-1.7B card paraphrases on a Kaggle T4 (see ../generation_protocol.md).

The prompts (public asset metadata only) are inlined by build_kernel.py; no customer data leaves the laptop.
Greedy runs go one prompt at a time, as the course runtime does. Sampled runs go in left-padded batches.
"""
import base64
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

PROMPTS_B64 = None  # filled in by build_kernel.py
MODEL, REVISION = 'Qwen/Qwen3-1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
TRANSFORMERS, MAX_NEW_TOKENS, BATCH = '4.57.6', 160, 32
SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', f'transformers=={TRANSFORMERS}'], check=True)
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

out = Path('/kaggle/working')
prompts = json.loads(gzip.decompress(base64.b64decode(PROMPTS_B64)))['prompts']
assert all(hashlib.sha256(p['prompt'].encode()).hexdigest() == p['sha256'] for p in prompts)
tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side='left')
chat = [tok.apply_chat_template([{'role': 'user', 'content': p['prompt']}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=False) for p in prompts]
runs = {}


def run(name, model, batch, seed=None, **kwargs):
    started = time.perf_counter()
    order = sorted(range(len(chat)), key=lambda i: (len(chat[i]), i)) if batch > 1 else range(len(chat))
    order, texts = list(order), {}
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        enc = tok([chat[i] for i in idx], return_tensors='pt', padding=batch > 1).to('cuda')
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.eos_token_id, **kwargs)
        for i, row in zip(idx, gen[:, enc['input_ids'].shape[1]:]):
            texts[prompts[i]['sha256']] = tok.decode(row, skip_special_tokens=True)
        if (k // batch) % 100 == 0:
            print(name, k, f'{time.perf_counter() - started:.0f}s', flush=True)
    with (out / f'generations_{name}.jsonl').open('w', encoding='utf-8') as f:
        for p in prompts:
            f.write(json.dumps({'sha256': p['sha256'], 'text': texts[p['sha256']]}, ensure_ascii=False) + '\n')
    runs[name] = {'dtype': str(model.dtype), 'batch': batch, 'seed': seed, 'decoding': kwargs,
                  'seconds': round(time.perf_counter() - started, 1)}
    manifest = {'model': MODEL, 'revision': REVISION, 'resolved_revision': model.config._commit_hash, 'prompts': len(prompts),
                'max_new_tokens': MAX_NEW_TOKENS, 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                'transformers': transformers.__version__, 'python': platform.python_version(), 'runs': runs}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(name, runs[name], flush=True)


load = lambda dtype: AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=dtype).to('cuda').eval()
m = load(torch.float32)
for s in range(1, 6):
    run(f'sample{s}_float32', m, BATCH, seed=s, **SAMPLING)
run('greedy_float32', m, 1, do_sample=False)
del m
torch.cuda.empty_cache()
run('greedy_float16', load(torch.float16), 1, do_sample=False)
