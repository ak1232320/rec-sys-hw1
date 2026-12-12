"""BLaIR item vectors for the fill (a recommendation-specific text encoder, Hou et al. 2024,
arXiv:2403.03952, pre-trained on Amazon Reviews 2023 item metadata and reviews).

Pooling as in the model card: last_hidden_state[:, 0] (CLS), L2-normalised, max_length 512, no prefix.
Rows aligned with in/asset_texts.json (same texts and order as embed.py). Keys in out/emb/:
  blb_orig   blair-roberta-base,  original text
  bll_orig   blair-roberta-large, original text
  bll_enr    blair-roberta-large, original text + " | " + the Qwen3-32B description (as e5_enr)
Writes out/emb/manifest_blair.json (model revisions, text hashes, timings).
"""
import hashlib, json, time

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModel, AutoTokenizer

W = '/home/mstarchenko/llm_fill'
texts = json.load(open(f'{W}/in/asset_texts.json', encoding='utf-8'))['texts']
enr = {r['sha256']: r for r in map(json.loads, open(f'{W}/out/enriched.jsonl', encoding='utf-8'))}
orig = [t['text'] for t in texts]
views = {'orig': orig, 'enr': [o + ' | ' + enr[t['sha256']]['description'] for o, t in zip(orig, texts)]}
manifest = {'texts_sha256': [t['sha256'] for t in texts],
            'enriched_sha256': hashlib.sha256('\n'.join(views['enr']).encode()).hexdigest(),
            'pooling': 'CLS (last_hidden_state[:, 0]), L2-normalised, max_length 512',
            'models': {}, 'keys': {}}


def run(repo, keys):
    sha = HfApi().model_info(repo).sha
    t = time.time()
    local = snapshot_download(repo, revision=sha, local_dir=f'{W}/models/{repo.split("/")[1]}')
    dl = time.time() - t
    tok = AutoTokenizer.from_pretrained(local)
    model = AutoModel.from_pretrained(local).to('cuda').eval()
    manifest['models'][repo] = {'revision': sha, 'download_seconds': round(dl, 1)}
    for key, view in keys:
        t = time.time()
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), 32):
                enc = tok(views[view][i:i + 32], padding=True, truncation=True, max_length=512,
                          return_tensors='pt').to('cuda')
                e = model(**enc, return_dict=True).last_hidden_state[:, 0].float()
                out.append((e / e.norm(dim=1, keepdim=True)).cpu().numpy())
        m = np.concatenate(out).astype(np.float32)
        assert np.isfinite(m).all() and m.shape[0] == len(texts)
        np.save(f'{W}/out/emb/{key}.npy', m)
        manifest['keys'][key] = {'model': repo, 'view': view, 'dim': int(m.shape[1]),
                                 'encode_seconds': round(time.time() - t, 2)}
        print(key, m.shape, round(time.time() - t, 1), 's', flush=True)
    del model
    torch.cuda.empty_cache()


run('hyp1231/blair-roberta-base', [('blb_orig', 'orig')])
run('hyp1231/blair-roberta-large', [('bll_orig', 'orig'), ('bll_enr', 'enr')])
json.dump(manifest, open(f'{W}/out/emb/manifest_blair.json', 'w'), indent=1)
print('done')
