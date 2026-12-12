"""Inline the HW3 prompts into generate.py and write the kernel folder.

  python final-project/gsb/kaggle/build_kernel.py
  kaggle kernels push -p final-project/gsb/kaggle/kernel
  kaggle kernels output alekseykosychev/far-trans-paraphrase-runs -p final-project/gsb/kaggle/output
"""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
prompts = json.loads((HERE.parents[2] / 'hw-module-2-3/kaggle/input/paraphrase_prompts.json').read_text(encoding='utf-8'))['prompts']
packed = base64.b64encode(gzip.compress(json.dumps({'prompts': prompts}, ensure_ascii=False).encode(), mtime=0)).decode()
marker = 'PROMPTS_B64 = None  # filled in by build_kernel.py'
source = (HERE / 'generate.py').read_text(encoding='utf-8')
assert source.count(marker) == 1
(HERE / 'kernel').mkdir(exist_ok=True)
(HERE / 'kernel/generate.py').write_text(source.replace(marker, f'PROMPTS_B64 = "{packed}"'), encoding='utf-8', newline='\n')
slug = 'far-trans-paraphrase-runs'
meta = {'id': f'alekseykosychev/{slug}', 'title': slug, 'code_file': 'generate.py', 'language': 'python', 'kernel_type': 'script',
        'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': True, 'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
(HERE / 'kernel/kernel-metadata.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
print(len(prompts), 'prompts ->', HERE / 'kernel')
