#!/bin/bash
# Free the unused MoE model, add peft, download Qwen3-4B for LoRA fine-tuning.
W=/home/mstarchenko/llm_fill
cd $W
rm -rf models/qwen3-30b-a3b-gptq
. venv/bin/activate
/home/mstarchenko/.local/bin/uv pip install -q peft > logs/install_peft.log 2>&1
python - <<'EOF' > logs/download_4b.log 2>&1
import json, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
W = Path('/home/mstarchenko/llm_fill')
repo = 'Qwen/Qwen3-4B'
sha = HfApi().model_info(repo).sha
t = time.time()
snapshot_download(repo, revision=sha, local_dir=W / 'models' / 'qwen3-4b')
m = json.loads((W / 'models' / 'download_manifest.json').read_text())
m.pop('qwen3-30b-a3b-gptq', None)
m['qwen3-4b'] = {'repo': repo, 'revision': sha, 'seconds': round(time.time() - t, 1)}
(W / 'models' / 'download_manifest.json').write_text(json.dumps(m, indent=1))
(W / 'models' / 'qwen3-4b' / '.ok').write_text(sha)
print('done', sha, round(time.time() - t), 's')
EOF
python -c "import peft; print('peft', peft.__version__)" >> logs/versions.txt
df -h /home | tail -1
