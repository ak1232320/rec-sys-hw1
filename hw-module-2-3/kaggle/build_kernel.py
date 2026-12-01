"""Build the Kaggle kernel folder: paraphrase.py with the prompts and the course runtime inlined.

Run (from hw-module-2-3/):  python kaggle/build_kernel.py
Then:  kaggle kernels push -p kaggle/kernel
       kaggle kernels status alekseykosychev/far-trans-paraphrases
       kaggle kernels output alekseykosychev/far-trans-paraphrases -p kaggle/output
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL = HERE / 'kernel'
SLUG = 'far-trans-paraphrases'
OWNER = 'alekseykosychev'
RUNTIME = HERE.parent / 'course' / 'far-trans-llm' / 'runtime.py'


def pack(data):
    return base64.b64encode(gzip.compress(data, mtime=0)).decode('ascii')


def main():
    prompts = json.loads((HERE / 'input' / 'paraphrase_prompts.json').read_text(encoding='utf-8'))
    slim = json.dumps({'prompts': prompts['prompts']}, ensure_ascii=False).encode('utf-8')
    runtime = RUNTIME.read_bytes()
    source = (HERE / 'paraphrase.py').read_text(encoding='utf-8')
    fills = {'EMBEDDED_PROMPTS_B64 = None  # filled in by build_kernel.py': f'EMBEDDED_PROMPTS_B64 = "{pack(slim)}"',
             'EMBEDDED_RUNTIME_B64 = None  # filled in by build_kernel.py': f'EMBEDDED_RUNTIME_B64 = "{pack(runtime)}"',
             'RUNTIME_SHA256 = None        # filled in by build_kernel.py':
                 f"RUNTIME_SHA256 = '{hashlib.sha256(runtime).hexdigest()}'"}
    for marker, value in fills.items():
        if source.count(marker) != 1:
            raise ValueError(f'Marker not found exactly once: {marker}')
        source = source.replace(marker, value)
    KERNEL.mkdir(exist_ok=True)
    (KERNEL / 'paraphrase.py').write_text(source, encoding='utf-8')
    metadata = {'id': f'{OWNER}/{SLUG}', 'title': SLUG, 'code_file': 'paraphrase.py',
                'language': 'python', 'kernel_type': 'script', 'is_private': True,
                'enable_gpu': True, 'enable_tpu': False, 'enable_internet': True,
                'machine_shape': 'NvidiaTeslaT4',
                'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [],
                'model_sources': []}
    (KERNEL / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n', encoding='utf-8')
    print(f'kernel folder ready: {KERNEL} ({len(prompts["prompts"])} prompts, runtime sha256 '
          f'{hashlib.sha256(runtime).hexdigest()[:12]})')


if __name__ == '__main__':
    main()
