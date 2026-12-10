"""Fine-tune a text encoder on FAR-Trans purchase pairs: train_blair.py generalised to other encoders.

Usage: python train_emb_ft.py MODEL_KEY TAG POOL MODE [REF_KEY]
  MODEL_KEY  folder under models/ (me5-base, qwen3-emb-8b, ...)
  POOL       cls | mean | last    (BLaIR | mE5, with the "query: " prefix as in HW2 | Qwen3-Embedding)
  MODE       full | lora          (all weights | LoRA r 16 on every linear layer, base frozen in bf16)
  REF_KEY    out/emb/<REF_KEY>.npy written by embed.py for the same frozen model: before any training
             the script must reproduce it (min cosine >= 0.99), otherwise it stops; this checks the
             pooling, prefix and special tokens
  e.g. python train_emb_ft.py me5-base e5ft mean full e5_orig
       python train_emb_ft.py qwen3-emb-8b q8ft last lora q8_orig
Input / protocol / output as train_blair.py: in/blair_pairs.jsonl.gz, in/asset_texts.json; symmetric
InfoNCE with in-batch negatives (same-asset columns masked), temperature 0.05; pass 1 trains on pairs
before 2020-05-01 for up to 3 epochs and picks the epoch count by Recall@10 on May-June 2020
(0 = frozen); pass 2 retrains from the original checkpoint on all pairs (all before 2020-07-01).
Optional env PASS1_CURVE="r0,r1,r2,r3": the val Recall@10 curve of an earlier pass 1 of the same
command (copied from its log); pass 1 is then skipped and the epoch count taken from that curve.
Output: out/emb/<TAG>_orig.npy (L2-normalised, rows aligned with asset_texts.json),
        out/emb_ft/<TAG>_log.json
"""
import gc, gzip, json, math, os, platform, random, sys, time

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

W = '/home/mstarchenko/llm_fill'
MODEL_KEY, TAG, POOL, MODE = sys.argv[1:5]
REF = sys.argv[5] if len(sys.argv) > 5 else None
MODEL = f'{W}/models/{MODEL_KEY}'
SPLIT, MAX_EPOCHS = '2020-05-01', 3
CFG = {'batch': 64, 'lr': 1e-4 if MODE == 'lora' else 2e-5, 'warmup_frac': 0.1, 'temperature': 0.05,
       'max_len': 128, 'seed': 0, 'weight_decay': 0.01, 'pool': POOL, 'mode': MODE,
       'prefix': 'query: ' if POOL == 'mean' else '',
       'lora': {'r': 16, 'alpha': 32, 'dropout': 0.05, 'targets': 'all-linear'} if MODE == 'lora' else None,
       'dtype': 'bfloat16 weights' if MODE == 'lora' else 'float32 weights, bfloat16 autocast'}
dev = 'cuda'
pairs = [json.loads(l) for l in gzip.open(f'{W}/in/blair_pairs.jsonl.gz', 'rt', encoding='utf-8')]
exported = [t['text'] for t in json.load(open(f'{W}/in/asset_texts.json', encoding='utf-8'))['texts']]
tok = AutoTokenizer.from_pretrained(MODEL)
SUFFIX = ''        # the tokenizer as embed.py (sentence-transformers) used it; REF checks this
if POOL == 'last':
    tok.padding_side = 'left'
CFG['suffix'] = SUFFIX
CFG['last_token_id_of_a'] = tok('a')['input_ids'][-1]


def enc(texts):
    return tok([CFG['prefix'] + t + SUFFIX for t in texts], padding=True, truncation=True,
               max_length=CFG['max_len'], return_tensors='pt').to(dev)


def pool(model, e):
    h = model(**e).last_hidden_state
    if POOL == 'cls':
        v = h[:, 0]
    elif POOL == 'mean':
        m = e['attention_mask'].unsqueeze(-1).to(h.dtype)
        v = (h * m).sum(1) / m.sum(1)
    else:
        v = h[:, -1]                       # left padding: the last position is the last real token
    return torch.nn.functional.normalize(v.float(), dim=1)


def embed(model, texts, bs=32):
    model.eval()
    out = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(texts), bs):
            out.append(pool(model, enc(texts[i:i + bs])).cpu())
    return torch.cat(out)


def recall10(model, val):
    pool_t = sorted(set(exported) | {p['anchor'] for p in pairs} | {p['target'] for p in pairs})
    idx = {t: n for n, t in enumerate(pool_t)}
    E = embed(model, pool_t)
    hits = 0
    for p in val:
        s = E @ E[idx[p['anchor']]]
        s[idx[p['anchor']]] = -2
        hits += idx[p['target']] in set(torch.topk(s, 10).indices.tolist())
    return hits / len(val)


def load_model():
    if MODE == 'full':
        return AutoModel.from_pretrained(MODEL).to(dev)
    from peft import LoraConfig, get_peft_model
    m = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    m.enable_input_require_grads()
    return get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules='all-linear',
                                        task_type='FEATURE_EXTRACTION'))


def train(rows, epochs, val=None):
    random.seed(CFG['seed'])
    torch.manual_seed(CFG['seed'])
    model = load_model()
    curve = [recall10(model, val)] if val else []
    if epochs == 0:
        return model, curve, []
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    steps = epochs * math.ceil(len(rows) / CFG['batch'])
    warm = max(1, int(CFG['warmup_frac'] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    losses, t = [], time.time()
    for ep in range(epochs):
        model.train()
        order = rows[:]
        random.shuffle(order)
        for k in range(0, len(order), CFG['batch']):
            b = order[k:k + CFG['batch']]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                a = pool(model, enc([p['anchor'] for p in b]))
                tg = pool(model, enc([p['target'] for p in b]))
            logits = a @ tg.T / CFG['temperature']
            tgt = [p['target_isin'] for p in b]
            anc = [p['anchor_isin'] for p in b]
            same_t = torch.tensor([[x == y for y in tgt] for x in tgt], device=dev)
            same_a = torch.tensor([[x == y for y in anc] for x in anc], device=dev)
            eye = torch.eye(len(b), dtype=torch.bool, device=dev)
            lab = torch.arange(len(b), device=dev)
            loss = (torch.nn.functional.cross_entropy(logits.masked_fill(same_t & ~eye, -1e4), lab) +
                    torch.nn.functional.cross_entropy(logits.T.masked_fill(same_a & ~eye, -1e4), lab)) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(round(loss.item(), 4))
            if len(losses) % 50 == 0:
                print(f'{time.strftime("%H:%M:%S")} step {len(losses)}/{steps} loss {np.mean(losses[-50:]):.4f} '
                      f'{(time.time() - t) / len(losses):.2f} s/step', flush=True)
        if val:
            curve.append(recall10(model, val))
            print(f'{time.strftime("%H:%M:%S")} epoch {ep + 1} loss {np.mean(losses[-50:]):.4f} '
                  f'val R@10 {curve[-1]:.4f}', flush=True)
    return model, curve, losses


def release():
    # call after `del` of the caller's last reference: a del inside a helper would drop only its own name
    gc.collect()
    torch.cuda.empty_cache()


t0 = time.time()
n_tok = [len(tok(CFG['prefix'] + x + SUFFIX)['input_ids']) for x in exported]
tok_stats = {'max': max(n_tok), 'over_max_len': sum(n > CFG['max_len'] for n in n_tok)}
print('tokens', tok_stats, 'suffix', repr(SUFFIX), flush=True)
sanity = None
if REF:
    m0 = load_model()
    E0 = embed(m0, exported).numpy()
    R = np.load(f'{W}/out/emb/{REF}.npy')
    cos = (E0 * R).sum(1)
    sanity = {'ref': REF, 'min_cosine': float(cos.min()), 'mean_cosine': float(cos.mean())}
    print('sanity', sanity, flush=True)
    del m0
    release()
    if sanity['min_cosine'] < 0.99:
        raise SystemExit('frozen vectors do not reproduce the reference: pooling / prefix / tokens differ')
tr = [p for p in pairs if p['day'] < SPLIT]
va = [p for p in pairs if p['day'] >= SPLIT]
if os.environ.get('PASS1_CURVE'):
    curve = [float(x) for x in os.environ['PASS1_CURVE'].split(',')]
    assert len(curve) == MAX_EPOCHS + 1
    pass1_source = 'env PASS1_CURVE, copied from the log of an earlier pass 1 of the same command'
else:
    m1, curve, _ = train(tr, MAX_EPOCHS, va)
    del m1
    release()
    pass1_source = 'this run'
best = int(np.argmax(curve))          # ties -> fewer epochs
print('val R@10 by epoch (0 = frozen):', [round(x, 4) for x in curve], '-> epochs', best, flush=True)
t1 = time.time()
model, _, losses = train(pairs, best)
M = embed(model, exported).numpy().astype(np.float32)
assert np.isfinite(M).all() and M.shape[0] == len(exported)
np.save(f'{W}/out/emb/{TAG}_orig.npy', M)
os.makedirs(f'{W}/out/emb_ft', exist_ok=True)
dl = json.load(open(f'{W}/models/download_manifest.json'))
json.dump({'model': dl.get(MODEL_KEY, MODEL_KEY), 'model_key': MODEL_KEY, 'tag': TAG, 'config': CFG,
           'tokens': tok_stats, 'sanity': sanity, 'split_day': SPLIT,
           'train_pairs_pass1': len(tr), 'val_pairs': len(va), 'all_pairs': len(pairs),
           'val_recall10_by_epoch': curve, 'pass1_source': pass1_source, 'chosen_epochs': best, 'final_losses': losses,
           'seconds': {'pass1': round(t1 - t0, 1), 'pass2_and_embed': round(time.time() - t1, 1)},
           'versions': {'torch': torch.__version__, 'transformers': transformers.__version__,
                        'python': platform.python_version()},
           'device': torch.cuda.get_device_name(0)},
          open(f'{W}/out/emb_ft/{TAG}_log.json', 'w'), indent=1)
print('done', M.shape, round(time.time() - t0), 's', flush=True)
