"""Embed the asset texts for the fill arms (rows aligned with in/asset_texts.json).

Keys written to out/emb/<key>.npy (float32, L2-normalised):
  e5_orig   mE5-base on the original text ("query: " prefix, as in HW2) -> sanity check against
            the team's Kaggle vectors (must match closely)
  e5_enr    mE5-base on original text + " | " + the LLM description           (LLM enrichment)
  e5_shuf   mE5-base on original text + " | " + the description of another asset (seeded
            permutation): same length and style, wrong content                  (ablation)
  q8_orig   Qwen3-Embedding-8B on the original text (documents, no instruction) (bigger LLM encoder)
  q8_enr    Qwen3-Embedding-8B on the enriched text
"""
import hashlib, json, time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

W = '/home/mstarchenko/llm_fill'
SEED = 0
texts = json.load(open(f'{W}/in/asset_texts.json', encoding='utf-8'))['texts']
enr = {r['sha256']: r for r in map(json.loads, open(f'{W}/out/enriched.jsonl', encoding='utf-8'))}
orig = [t['text'] for t in texts]
desc = [enr[t['sha256']]['description'] for t in texts]
perm = np.random.default_rng(SEED).permutation(len(texts))
views = {'orig': orig,
         'enr': [o + ' | ' + d for o, d in zip(orig, desc)],
         'shuf': [o + ' | ' + desc[p] for o, p in zip(orig, perm)]}
manifest = {'texts_sha256': [t['sha256'] for t in texts], 'shuffle_seed': SEED,
            'enriched_sha256': hashlib.sha256('\n'.join(views['enr']).encode()).hexdigest(),
            'models': {}, 'keys': {}}
dl = json.load(open(f'{W}/models/download_manifest.json'))
import os
os.makedirs(f'{W}/out/emb', exist_ok=True)


def run(name, local, prefix, keys, **kw):
    t = time.time()
    model = SentenceTransformer(f'{W}/models/{local}', device='cuda', **kw)
    load = time.time() - t
    for key, view in keys:
        t = time.time()
        m = model.encode([prefix + x for x in views[view]], batch_size=16,
                         normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        assert np.isfinite(m).all() and m.shape[0] == len(texts)
        np.save(f'{W}/out/emb/{key}.npy', m)
        manifest['keys'][key] = {'model': name, 'view': view, 'prefix': prefix, 'dim': int(m.shape[1]),
                                 'encode_seconds': round(time.time() - t, 2)}
        print(key, m.shape, round(time.time() - t, 1), 's', flush=True)
    manifest['models'][name] = dict(dl[local], load_seconds=round(load, 1))
    del model
    torch.cuda.empty_cache()


run('multilingual-e5-base', 'me5-base', 'query: ',
    [('e5_orig', 'orig'), ('e5_enr', 'enr'), ('e5_shuf', 'shuf')])
run('Qwen3-Embedding-8B', 'qwen3-emb-8b', '', [('q8_orig', 'orig'), ('q8_enr', 'enr')],
    model_kwargs={'torch_dtype': torch.bfloat16}, tokenizer_kwargs={'padding_side': 'left'})
json.dump(manifest, open(f'{W}/out/emb/manifest.json', 'w'), indent=1)
print('done')
