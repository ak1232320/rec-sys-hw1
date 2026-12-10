"""LoRA fine-tuning of Qwen3-4B as a pointwise prefix ranker, then scoring the test pairs.

Usage: python train_ft.py [TAG [TEST_SPLIT]]   (defaults: ft test)
  TAG=ft   the first run: in/ft_train.jsonl.gz, in/ft_test.jsonl.gz -> out/ft/
  TAG=ctx  the same facts plus the customer's other recent buys by name:
           in/ctx_train.jsonl.gz, in/ctx_testl.jsonl.gz (TEST_SPLIT=testl) -> out/ctx/
Output: out/RUN/adapter/ (LoRA weights), out/RUN/scores_test.jsonl (key, isin, p_yes),
        out/RUN/train_log.json (losses, settings, timings, versions)
Environment: MODEL_KEY (default qwen3-4b) picks models/MODEL_KEY; RUN (default TAG) names the output
folder, e.g. MODEL_KEY=qwen3-8b RUN=ft8 python train_ft.py ft testl (same data and settings, larger model).
MICRO (default = batch 16) splits every batch into micro-batches whose gradients are summed before the
optimizer step (same loss and update up to rounding; for models whose activations do not fit, e.g. 14B).
The model reads the chat-formatted text (thinking off); the score is the softmax over the two
answer tokens "Yes" / "No" at the generation position. Training minimises the cross-entropy of
that two-way choice against the label. One epoch, seed 0, length-bucketed batches.
"""
import gzip, json, math, os, platform, random, sys, time

import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

TAG = sys.argv[1] if len(sys.argv) > 1 else 'ft'
TEST_SPLIT = sys.argv[2] if len(sys.argv) > 2 else 'test'
W = '/home/mstarchenko/llm_fill'
MODEL_KEY = os.environ.get('MODEL_KEY', 'qwen3-4b')
MODEL = f'{W}/models/{MODEL_KEY}'
RUN = os.environ.get('RUN', TAG)
OUT = f'{W}/out/{RUN}'
CFG = {'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05,
       'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
       'lr': 1e-4, 'epochs': 1, 'batch': 16, 'score_batch': 64, 'warmup_steps': 50, 'seed': 0,
       'max_len': {'ft': 384}.get(TAG, 640), 'dtype': 'bfloat16'}
CFG['micro_batch'] = int(os.environ.get('MICRO', CFG['batch']))
os.makedirs(OUT, exist_ok=True)
random.seed(0)
torch.manual_seed(0)
dev = 'cuda'
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = 'left'
if TAG != 'ft':
    tok.truncation_side = 'left'   # a too-long text loses its start, never the question
YES = tok.encode('Yes', add_special_tokens=False)
NO = tok.encode('No', add_special_tokens=False)
assert len(YES) == 1 and len(NO) == 1, (YES, NO)
YES, NO = YES[0], NO[0]


def prompt(text):
    return tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def load(path):
    return [json.loads(l) for l in gzip.open(path, 'rt', encoding='utf-8') if l.strip()]


def batches(rows, size, shuffle):
    rows = sorted(rows, key=lambda r: r['n_tok'])
    groups = [rows[i:i + size] for i in range(0, len(rows), size)]
    if shuffle:
        random.shuffle(groups)
    return groups


def encode(group):
    enc = tok([g['prompt'] for g in group], return_tensors='pt', padding=True, truncation=True,
              max_length=CFG['max_len'])
    return enc['input_ids'].to(dev), enc['attention_mask'].to(dev)


def two_way_logits(model, ids, mask):
    out = model(input_ids=ids, attention_mask=mask, logits_to_keep=1)   # only the last position
    last = out.logits[:, -1, :]
    return torch.stack([last[:, YES], last[:, NO]], dim=1).float()


t0 = time.time()
train = load(f'{W}/in/{TAG}_train.jsonl.gz')
test = load(f'{W}/in/{TAG}_{TEST_SPLIT}.jsonl.gz')
for r in train + test:
    r['prompt'] = prompt(r['text'])
    r['n_tok'] = len(tok(r['prompt'])['input_ids'])
prep_s = time.time() - t0
n_tok = sorted(r['n_tok'] for r in train + test)
tok_stats = {'max': n_tok[-1], 'p99': n_tok[int(len(n_tok) * 0.99)],
             'over_max_len': sum(n > CFG['max_len'] for n in n_tok)}
print('tokens', tok_stats, flush=True)

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=CFG['lora_r'], lora_alpha=CFG['lora_alpha'],
                                         lora_dropout=CFG['lora_dropout'],
                                         target_modules=CFG['target_modules'], task_type='CAUSAL_LM'))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG['lr'])
groups = batches(train, CFG['batch'], shuffle=True)
total = len(groups) * CFG['epochs']
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / CFG['warmup_steps']) * max(0.0, (total - s) / max(1, total - CFG['warmup_steps'])))
losses, step = [], 0
t1 = time.time()
model.train()
for epoch in range(CFG['epochs']):
    for g in groups:
        loss = 0.0
        for k in range(0, len(g), CFG['micro_batch']):   # one chunk = the whole batch unless MICRO is set
            part = g[k:k + CFG['micro_batch']]
            ids, mask = encode(part)
            y = torch.tensor([0 if r['label'] else 1 for r in part], device=dev)   # class 0 = "Yes"
            l = torch.nn.functional.cross_entropy(two_way_logits(model, ids, mask), y, reduction='sum') / len(g)
            l.backward()
            loss += float(l)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        losses.append(loss)
        step += 1
        if step % 50 == 0:
            print(f'{time.strftime("%H:%M:%S")} step {step}/{total} loss {sum(losses[-50:]) / 50:.4f}', flush=True)
train_s = time.time() - t1
model.save_pretrained(f'{OUT}/adapter')

model.eval()
t2 = time.time()
with torch.inference_mode(), open(f'{OUT}/scores_test.jsonl', 'w', encoding='utf-8') as f:
    for k, g in enumerate(batches(test, CFG['score_batch'], shuffle=False)):
        ids, mask = encode(g)
        p = torch.softmax(two_way_logits(model, ids, mask), dim=1)[:, 0].tolist()
        for r, pv in zip(g, p):
            f.write(json.dumps({'key': r['key'], 'isin': r['isin'], 'p_yes': pv}) + '\n')
        if k % 200 == 0:
            print(f'{time.strftime("%H:%M:%S")} scored {k * CFG["score_batch"]}/{len(test)}', flush=True)
score_s = time.time() - t2
manifest = json.load(open(f'{W}/models/download_manifest.json'))
log = {'tag': TAG, 'run': RUN, 'test_split': TEST_SPLIT, 'tokens': tok_stats,
       'model': manifest[MODEL_KEY], 'model_key': MODEL_KEY, 'config': CFG, 'train_pairs': len(train),
       'train_positive_rate': sum(r['label'] for r in train) / len(train), 'test_pairs': len(test),
       'steps': step, 'loss_first_100': sum(losses[:100]) / max(1, len(losses[:100])),
       'loss_last_100': sum(losses[-100:]) / max(1, len(losses[-100:])),
       'loss_every_50': [sum(losses[i:i + 50]) / len(losses[i:i + 50]) for i in range(0, len(losses), 50)],
       'seconds': {'tokenise': round(prep_s, 1), 'train': round(train_s, 1), 'score_test': round(score_s, 1)},
       'versions': {'torch': torch.__version__, 'transformers': transformers.__version__,
                    'python': platform.python_version()},
       'device': torch.cuda.get_device_name(0)}
json.dump(log, open(f'{OUT}/train_log.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in log.items() if k != 'loss_every_50'}, indent=1))
