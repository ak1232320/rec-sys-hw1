"""LLM issuer-group extraction: Qwen3-32B-AWQ names the issuer group or fund family of each asset.

Input: in/asset_texts.json (736 as-of asset texts). Output: out/issuer.jsonl (sha256, text, group,
finish_reason) and out/issuer_meta.json. Greedy, thinking off, a few words per answer.
"""
import json, platform, time

t0 = time.time()
import torch, transformers, vllm  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

W = '/home/mstarchenko/llm_fill'
SETTINGS = {'temperature': 0.0, 'max_tokens': 24, 'seed': 0, 'max_model_len': 2048,
            'gpu_memory_utilization': 0.75, 'enable_thinking': False}
INSTRUCTION = (
    'Below are the fields of one financial asset (name | category | subcategory | sector | industry | '
    'market) from a bank\'s records; some fields may be missing.\n'
    'Name the issuer group of this asset: for a stock or a bond, the company or corporate group that '
    'issues it; for a fund or an ETF, the fund family or asset manager brand. Different spellings and '
    'transliterations of the same group must get the same name.\n'
    'Answer with the short common English name of the group only (for example: National Bank of Greece, '
    'Mytilineos, BlackRock, Eurobank, Delos). If you cannot tell, answer: unknown\n'
    'Asset: ')
texts = json.load(open(f'{W}/in/asset_texts.json', encoding='utf-8'))['texts']
llm = LLM(model=f'{W}/models/qwen3-32b-awq', max_model_len=SETTINGS['max_model_len'],
          gpu_memory_utilization=SETTINGS['gpu_memory_utilization'], seed=0)
load_s = time.time() - t0
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template([{'role': 'user', 'content': INSTRUCTION + t['text']}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False) for t in texts]
t1 = time.time()
outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=SETTINGS['max_tokens'], seed=0),
                    use_tqdm=False)
gen_s = time.time() - t1
with open(f'{W}/out/issuer.jsonl', 'w', encoding='utf-8') as f:
    for t, o in zip(texts, outs):
        f.write(json.dumps({'sha256': t['sha256'], 'text': t['text'], 'group': o.outputs[0].text.strip(),
                            'finish_reason': o.outputs[0].finish_reason}, ensure_ascii=False) + '\n')
meta = {'model': json.load(open(f'{W}/models/download_manifest.json'))['qwen3-32b-awq'],
        'settings': SETTINGS, 'instruction': INSTRUCTION, 'texts': len(texts),
        'model_load_seconds': round(load_s, 1), 'generation_seconds': round(gen_s, 1),
        'versions': {'vllm': vllm.__version__, 'torch': torch.__version__,
                     'transformers': transformers.__version__, 'python': platform.python_version()}}
json.dump(meta, open(f'{W}/out/issuer_meta.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in meta.items() if k != 'instruction'}, indent=1))
