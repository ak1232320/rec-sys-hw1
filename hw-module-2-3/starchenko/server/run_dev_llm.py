"""Zero-shot prefix reranking with Qwen3-1.7B on the development protocol (vLLM, greedy).

Usage: python run_dev_llm.py PAYLOADS.jsonl.gz OUT_DIR LISTING[,LISTING...]
For each listing order (isin, perm1, perm2, perm3) the prompt is built by prompt_format.py
(same instruction and JSON as Session 2) and generated with the Session 2 decoding settings.
Raw text is written untouched to OUT_DIR/raw_<listing>.jsonl, chunk by chunk, so a stopped
run resumes by key. Between chunks the script waits while the GPU is at 87 C or hotter and
exits with code 75 if a process outside this run appears on the GPU (the server is shared).
"""
import gzip, json, os, platform, subprocess, sys, time

t_start = time.time()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_format import make_prompt  # noqa: E402

import psutil, torch, transformers, vllm  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

MODEL_DIR = '/home/mstarchenko/xai_x/models/qwen3-1.7b'
SETTINGS = {'temperature': 0.0, 'top_p': 1.0, 'max_tokens': 512, 'seed': 0,
            'max_model_len': 8192, 'dtype': 'bfloat16', 'gpu_memory_utilization': 0.60,
            'enable_thinking': False, 'chat_template': 'model default (tokenizer_config.json)'}
CHUNK, HOT = 2000, 87

payload_path, out_dir, listings = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
os.makedirs(out_dir, exist_ok=True)
rows = [json.loads(l) for l in gzip.open(payload_path, 'rt', encoding='utf-8') if l.strip()]


def smi(query):
    return subprocess.run(['nvidia-smi', f'--query-{query}', '--format=csv,noheader,nounits'],
                          capture_output=True, text=True).stdout.strip()


def guard(log):
    mine = {p.pid for p in psutil.Process().children(recursive=True)} | {os.getpid()}
    apps = [int(x.split(',')[0]) for x in smi('compute-apps=pid').splitlines() if x.strip()]
    foreign = [p for p in apps if p not in mine]
    if foreign:
        log(f'foreign GPU process {foreign}; stopping')
        sys.exit(75)
    while True:
        temp = max(int(t) for t in smi('gpu=temperature.gpu').splitlines())
        if temp < HOT:
            return temp
        log(f'GPU at {temp} C, waiting 60 s')
        time.sleep(60)


progress = open(os.path.join(out_dir, 'progress.log'), 'a', encoding='utf-8')


def log(msg):
    line = f'{time.strftime("%H:%M:%S")} {msg}'
    print(line, flush=True)
    progress.write(line + '\n')
    progress.flush()


t_load = time.time()
llm = LLM(model=MODEL_DIR, dtype=SETTINGS['dtype'], max_model_len=SETTINGS['max_model_len'],
          gpu_memory_utilization=SETTINGS['gpu_memory_utilization'], seed=SETTINGS['seed'])
load_s = time.time() - t_load
tok = llm.get_tokenizer()
sp = SamplingParams(temperature=SETTINGS['temperature'], top_p=SETTINGS['top_p'],
                    max_tokens=SETTINGS['max_tokens'], seed=SETTINGS['seed'])
log(f'model loaded in {load_s:.1f} s; {len(rows)} payloads')

meta_path = os.path.join(out_dir, 'run_meta.json')
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {'listings': {}}
for name in listings:
    path = os.path.join(out_dir, f'raw_{name}.jsonl')
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)['key'] for l in open(path, encoding='utf-8') if l.strip()}
    todo = [r for r in rows if r['key'] not in done]
    stat = meta['listings'].get(name, {'generation_seconds': 0.0, 'prompt_tokens': 0,
                                       'output_tokens': 0, 'calls': 0})
    log(f'{name}: {len(done)} done, {len(todo)} to go')
    for s in range(0, len(todo), CHUNK):
        temp = guard(log)
        chunk = todo[s:s + CHUNK]
        texts = []
        for r in chunk:
            _alias, prompt = make_prompt(r['payload'], r['listings'][name])
            texts.append(tok.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                 tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False))
        t = time.time()
        outs = llm.generate(texts, sp, use_tqdm=False)
        dt = time.time() - t
        with open(path, 'a', encoding='utf-8') as f:
            for r, o in zip(chunk, outs):
                c = o.outputs[0]
                f.write(json.dumps({'key': r['key'], 'listing': name, 'raw_text': c.text,
                                    'finish_reason': c.finish_reason,
                                    'prompt_tokens': len(o.prompt_token_ids),
                                    'output_tokens': len(c.token_ids)},
                                   ensure_ascii=False) + '\n')
        stat['generation_seconds'] += dt
        stat['prompt_tokens'] += sum(len(o.prompt_token_ids) for o in outs)
        stat['output_tokens'] += sum(len(o.outputs[0].token_ids) for o in outs)
        stat['calls'] += len(chunk)
        meta['listings'][name] = stat
        json.dump(meta, open(meta_path, 'w'), indent=1)
        log(f'{name}: {s + len(chunk)}/{len(todo)} in {dt:.1f} s, GPU {temp} C')

manifest = json.load(open(os.path.join(MODEL_DIR, 'download_manifest.json')))
meta.update({'model': 'Qwen/Qwen3-1.7B', 'revision': manifest['revision'],
             'resolved_sha': manifest['resolved_sha'], 'settings': SETTINGS,
             'versions': {'vllm': vllm.__version__, 'torch': torch.__version__,
                          'transformers': transformers.__version__,
                          'python': platform.python_version()},
             'hardware': {'nvidia_smi': smi('gpu=name,driver_version'),
                          'device': torch.cuda.get_device_name(0),
                          'note': 'A100-SXM4-80GB in MIG mode, one 3g.40gb slice, 60% of its memory'},
             'payloads': len(rows), 'chunk_size': CHUNK,
             'model_load_seconds_last_start': round(load_s, 1)})
meta.setdefault('script_seconds_per_start', []).append(round(time.time() - t_start, 1))
json.dump(meta, open(meta_path, 'w'), indent=1)
log('finished')
