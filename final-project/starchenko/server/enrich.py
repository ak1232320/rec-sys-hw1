"""LLM enrichment of the asset texts: Qwen3-32B-AWQ writes a short identity description per asset.

Input:  in/asset_texts.json (the 736 as-of asset texts of all nine development cutoffs, the same
        file the team's embeddings were computed from).
Output: out/enriched.jsonl, one row per text: sha256, text, description, finish_reason, tokens;
        out/enrich_meta.json (model, revision, settings, versions, timings).
The prompt asks for stable identity only (issuer, business, industry, country, fund family or
issuer group, asset class) and forbids prices, returns, news, events and dates, so that knowledge
from after the data period is not written into the descriptions. Greedy decoding, thinking off.
"""
import json, os, platform, subprocess, sys, time

t0 = time.time()
import torch, transformers, vllm  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

W = '/home/mstarchenko/llm_fill'
MODEL = f'{W}/models/qwen3-32b-awq'
SETTINGS = {'temperature': 0.0, 'max_tokens': 160, 'seed': 0, 'max_model_len': 2048,
            'gpu_memory_utilization': 0.75, 'enable_thinking': False}
INSTRUCTION = (
    'You help build an offline recommender of financial assets on historical data from 2018 to 2022.\n'
    'Below are the fields of one asset (name | category | subcategory | sector | industry | market), '
    'as a bank stores them; some fields may be missing.\n'
    'Write one short factual description of this asset in English, at most 50 words: who the issuer '
    'or company is and its main business, its industry and country, and for funds and bonds the fund '
    'family or issuer group and the asset class.\n'
    'Describe only the stable identity of the issuer. Do not mention prices, returns, ratings, news, '
    'events, mergers, renamings or any dates. If you do not recognise the issuer, describe only what '
    'the fields say, without guessing.\n'
    'Output only the description.\n'
    'Asset: ')

texts = json.load(open(f'{W}/in/asset_texts.json', encoding='utf-8'))['texts']
llm = LLM(model=MODEL, max_model_len=SETTINGS['max_model_len'],
          gpu_memory_utilization=SETTINGS['gpu_memory_utilization'], seed=SETTINGS['seed'])
load_s = time.time() - t0
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template([{'role': 'user', 'content': INSTRUCTION + t['text']}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
           for t in texts]
sp = SamplingParams(temperature=0.0, max_tokens=SETTINGS['max_tokens'], seed=0)
t1 = time.time()
outs = llm.generate(prompts, sp, use_tqdm=False)
gen_s = time.time() - t1
with open(f'{W}/out/enriched.jsonl', 'w', encoding='utf-8') as f:
    for t, o in zip(texts, outs):
        c = o.outputs[0]
        f.write(json.dumps({'sha256': t['sha256'], 'text': t['text'], 'description': c.text.strip(),
                            'finish_reason': c.finish_reason, 'prompt_tokens': len(o.prompt_token_ids),
                            'output_tokens': len(c.token_ids)}, ensure_ascii=False) + '\n')
manifest = json.load(open(f'{W}/models/download_manifest.json'))
smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip()
meta = {'model': manifest['qwen3-32b-awq'], 'settings': SETTINGS, 'instruction': INSTRUCTION,
        'texts': len(texts), 'model_load_seconds': round(load_s, 1),
        'generation_seconds': round(gen_s, 1),
        'output_tokens_total': sum(len(o.outputs[0].token_ids) for o in outs),
        'finish_reasons': {r: sum(o.outputs[0].finish_reason == r for o in outs)
                           for r in {o.outputs[0].finish_reason for o in outs}},
        'versions': {'vllm': vllm.__version__, 'torch': torch.__version__,
                     'transformers': transformers.__version__, 'python': platform.python_version()},
        'hardware': {'nvidia_smi': smi, 'device': torch.cuda.get_device_name(0)}}
json.dump(meta, open(f'{W}/out/enrich_meta.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in meta.items() if k != 'instruction'}, indent=1))
