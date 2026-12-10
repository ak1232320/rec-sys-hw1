"""Download the models one after another (the link is ~6-11 MB/s) and record the resolved revisions.

Usage: python download.py                       the three models of the first runs
       python download.py NAME=REPO [...]        others, e.g. qwen3-8b=Qwen/Qwen3-8B
"""
import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

W = Path('/home/mstarchenko/llm_fill')
MODELS = [  # (local name, repo): the generator first, it is needed first
    ('qwen3-32b-awq', 'Qwen/Qwen3-32B-AWQ'),
    ('me5-base', 'intfloat/multilingual-e5-base'),
    ('qwen3-emb-8b', 'Qwen/Qwen3-Embedding-8B'),
]
if len(sys.argv) > 1:
    MODELS = [tuple(a.split('=', 1)) for a in sys.argv[1:]]
PINNED = {'intfloat/multilingual-e5-base': '835193815a3936a24a0ee7dc9e3d48c1fbb19c55'}  # as in HW2

api = HfApi()
manifest_path = W / 'models' / 'download_manifest.json'
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
for name, repo in MODELS:
    revision = PINNED.get(repo) or api.model_info(repo).sha
    t = time.time()
    path = snapshot_download(repo, revision=revision, local_dir=W / 'models' / name,
                             allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model',
                                             '*.py', 'tokenizer*', '1_Pooling/*', 'modules.json',
                                             'sentence_*'])
    manifest[name] = {'repo': repo, 'revision': revision, 'seconds': round(time.time() - t, 1)}
    manifest_path.write_text(json.dumps(manifest, indent=1))
    (W / 'models' / name / '.ok').write_text(revision)
    print(name, revision, manifest[name]['seconds'], 's', flush=True)
print('all downloads done', flush=True)
