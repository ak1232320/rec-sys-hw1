"""Download Qwen3-30B-A3B (MoE, ~3B active parameters) in 4-bit GPTQ, the faster generator."""
import json
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

W = Path('/home/mstarchenko/llm_fill')
api = HfApi()
for repo in ('Qwen/Qwen3-30B-A3B-GPTQ-Int4',):
    info = api.model_info(repo, files_metadata=True)
    size = sum((s.size or 0) for s in info.siblings) / 1e9
    print(repo, info.sha, f'{size:.1f} GB', flush=True)
    t = time.time()
    snapshot_download(repo, revision=info.sha, local_dir=W / 'models' / 'qwen3-30b-a3b-gptq')
    m_path = W / 'models' / 'download_manifest.json'
    m = json.loads(m_path.read_text())
    m['qwen3-30b-a3b-gptq'] = {'repo': repo, 'revision': info.sha, 'seconds': round(time.time() - t, 1)}
    m_path.write_text(json.dumps(m, indent=1))
    (W / 'models' / 'qwen3-30b-a3b-gptq' / '.ok').write_text(info.sha)
    print('done', round(time.time() - t), 's', flush=True)
