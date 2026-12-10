"""Fine-tune BLaIR on FAR-Trans purchase pairs (anchor asset text -> next new asset text).

Usage: python train_blair.py MODEL_DIR TAG       e.g. models/blair-roberta-large blftL
Input:  in/blair_pairs.jsonl.gz (build_blair_pairs.py), in/asset_texts.json (the fill texts)
Output: out/emb/<TAG>_orig.npy (exported texts, CLS pooled, L2-normalised, as embed_blair.py),
        out/blair_ft/<TAG>_log.json (validation curve, chosen epochs, losses, timings, versions)

Contrastive training as in BLaIR's pre-training: one shared encoder, CLS pooling, in-batch
negatives, symmetric InfoNCE with temperature 0.05. Columns that hold the same asset as the
row's positive are masked (popular targets repeat inside a batch).
Two passes, both on data before 2020-07-01 only:
  1. train on pairs with day < 2020-05-01 for up to 3 epochs; after each epoch, Recall@10 of the
     May-June pairs (anchor text -> target text among all candidate texts, the anchor excluded);
     the frozen model is epoch 0; the epoch count with the best Recall@10 is chosen (0 = do not
     fine-tune, the frozen vectors are written);
  2. re-train from the original checkpoint on all pairs for that many epochs, then embed.
"""
import gzip, json, math, platform, random, sys, time

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

W = '/home/mstarchenko/llm_fill'
MODEL, TAG = f'{W}/{sys.argv[1]}', sys.argv[2]
SPLIT, MAX_EPOCHS = '2020-05-01', 3
CFG = {'batch': 64, 'lr': 2e-5, 'warmup_frac': 0.1, 'temperature': 0.05, 'max_len': 64, 'seed': 0,
       'weight_decay': 0.01, 'dtype': 'bfloat16 autocast'}
dev = 'cuda'
pairs = [json.loads(l) for l in gzip.open(f'{W}/in/blair_pairs.jsonl.gz', 'rt', encoding='utf-8')]
exported = [t['text'] for t in json.load(open(f'{W}/in/asset_texts.json', encoding='utf-8'))['texts']]
tok = AutoTokenizer.from_pretrained(MODEL)


def embed(model, texts, bs=128):
    model.eval()
    out = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=CFG['max_len'],
                      return_tensors='pt').to(dev)
            e = model(**enc).last_hidden_state[:, 0].float()
            out.append(torch.nn.functional.normalize(e, dim=1).cpu())
    return torch.cat(out)


def recall10(model, val):
    pool = sorted(set(exported) | {p['anchor'] for p in pairs} | {p['target'] for p in pairs})
    idx = {t: n for n, t in enumerate(pool)}
    E = embed(model, pool)
    hits = 0
    for p in val:
        s = E @ E[idx[p['anchor']]]
        s[idx[p['anchor']]] = -2
        hits += idx[p['target']] in set(torch.topk(s, 10).indices.tolist())
    return hits / len(val)


def train(rows, epochs, val=None):
    random.seed(CFG['seed'])
    torch.manual_seed(CFG['seed'])
    model = AutoModel.from_pretrained(MODEL).to(dev)
    curve = [recall10(model, val)] if val else []
    if epochs == 0:
        return model, curve, []
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    steps = epochs * math.ceil(len(rows) / CFG['batch'])
    warm = max(1, int(CFG['warmup_frac'] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    losses = []
    for ep in range(epochs):
        model.train()
        order = rows[:]
        random.shuffle(order)
        for k in range(0, len(order), CFG['batch']):
            b = order[k:k + CFG['batch']]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                enc_a = tok([p['anchor'] for p in b], padding=True, truncation=True,
                            max_length=CFG['max_len'], return_tensors='pt').to(dev)
                enc_t = tok([p['target'] for p in b], padding=True, truncation=True,
                            max_length=CFG['max_len'], return_tensors='pt').to(dev)
                a = torch.nn.functional.normalize(model(**enc_a).last_hidden_state[:, 0].float(), dim=1)
                t = torch.nn.functional.normalize(model(**enc_t).last_hidden_state[:, 0].float(), dim=1)
            logits = a @ t.T / CFG['temperature']
            tgt = [p['target_isin'] for p in b]
            anc = [p['anchor_isin'] for p in b]
            same_t = torch.tensor([[x == y for y in tgt] for x in tgt], device=dev)
            same_a = torch.tensor([[x == y for y in anc] for x in anc], device=dev)
            eye = torch.eye(len(b), dtype=torch.bool, device=dev)
            lab = torch.arange(len(b), device=dev)
            loss = (torch.nn.functional.cross_entropy(logits.masked_fill(same_t & ~eye, -1e4), lab) +
                    torch.nn.functional.cross_entropy(logits.T.masked_fill(same_a & ~eye, -1e4), lab)) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(round(loss.item(), 4))
        if val:
            curve.append(recall10(model, val))
            print(f'{time.strftime("%H:%M:%S")} epoch {ep + 1} loss {np.mean(losses[-50:]):.4f} '
                  f'val R@10 {curve[-1]:.4f}', flush=True)
    return model, curve, losses


t0 = time.time()
tr = [p for p in pairs if p['day'] < SPLIT]
va = [p for p in pairs if p['day'] >= SPLIT]
_, curve, _ = train(tr, MAX_EPOCHS, va)
best = int(np.argmax(curve))          # ties -> fewer epochs
print('val R@10 by epoch (0 = frozen):', [round(x, 4) for x in curve], '-> epochs', best, flush=True)
t1 = time.time()
model, _, losses = train(pairs, best)
M = embed(model, exported).numpy().astype(np.float32)
assert np.isfinite(M).all() and M.shape[0] == len(exported)
np.save(f'{W}/out/emb/{TAG}_orig.npy', M)
import os
os.makedirs(f'{W}/out/blair_ft', exist_ok=True)
json.dump({'model_dir': sys.argv[1], 'tag': TAG, 'config': CFG, 'split_day': SPLIT,
           'train_pairs_pass1': len(tr), 'val_pairs': len(va), 'all_pairs': len(pairs),
           'val_recall10_by_epoch': curve, 'chosen_epochs': best, 'final_losses': losses,
           'seconds': {'pass1': round(t1 - t0, 1), 'pass2_and_embed': round(time.time() - t1, 1)},
           'versions': {'torch': torch.__version__, 'transformers': transformers.__version__,
                        'python': platform.python_version()},
           'device': torch.cuda.get_device_name(0)},
          open(f'{W}/out/blair_ft/{TAG}_log.json', 'w'), indent=1)
print('done', M.shape, flush=True)
