"""Score a pair file with the trained LoRA adapter (same prompt and two-way softmax as train_ft.py).

Usage: python score_ft.py SRC DST [TAG]   e.g. in/ft_tune.jsonl.gz out/ft/scores_tune.jsonl ft
TAG (default ft) is the data tag: max length / truncation side of that run, and the adapter
out/TAG/adapter unless RUN is set. Environment as train_ft.py: MODEL_KEY (default qwen3-4b), RUN.
Output lines: {key, isin, p_yes}
"""
import gzip, json, os, sys, time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

W = '/home/mstarchenko/llm_fill'
MODEL = f'{W}/models/' + os.environ.get('MODEL_KEY', 'qwen3-4b')
src, dst = sys.argv[1], sys.argv[2]
TAG = sys.argv[3] if len(sys.argv) > 3 else 'ft'
ADAPTER = f'{W}/out/' + os.environ.get('RUN', TAG) + '/adapter'
BATCH, MAX_LEN = 64, {'ft': 384}.get(TAG, 640)
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = 'left'
if TAG != 'ft':
    tok.truncation_side = 'left'
YES = tok.encode('Yes', add_special_tokens=False)[0]
NO = tok.encode('No', add_special_tokens=False)[0]
rows = [json.loads(l) for l in gzip.open(src, 'rt', encoding='utf-8') if l.strip()]
for r in rows:
    r['prompt'] = tok.apply_chat_template([{'role': 'user', 'content': r['text']}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
    r['n_tok'] = len(tok(r['prompt'])['input_ids'])
rows.sort(key=lambda r: r['n_tok'])
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to('cuda')
model = PeftModel.from_pretrained(model, ADAPTER).eval()
t = time.time()
with torch.inference_mode(), open(dst, 'w', encoding='utf-8') as f:
    for k in range(0, len(rows), BATCH):
        g = rows[k:k + BATCH]
        enc = tok([r['prompt'] for r in g], return_tensors='pt', padding=True, truncation=True, max_length=MAX_LEN)
        out = model(input_ids=enc['input_ids'].to('cuda'), attention_mask=enc['attention_mask'].to('cuda'),
                    logits_to_keep=1)
        last = out.logits[:, -1, :]
        p = torch.softmax(torch.stack([last[:, YES], last[:, NO]], dim=1).float(), dim=1)[:, 0].tolist()
        for r, pv in zip(g, p):
            f.write(json.dumps({'key': r['key'], 'isin': r['isin'], 'p_yes': pv}) + '\n')
        if (k // BATCH) % 50 == 0:
            print(f'{time.strftime("%H:%M:%S")} scored {k}/{len(rows)}', flush=True)
print(f'done {len(rows)} pairs in {time.time() - t:.0f} s', flush=True)
