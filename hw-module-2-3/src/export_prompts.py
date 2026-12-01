"""Export the provided encoder's paraphrase prompts for every eligible asset of the nine cutoffs.

The prompts are built by the course's own `encoder.source_text` and `encoder.paraphrase_prompt`
(project/far-trans-llm, unchanged) from as-of asset rows loaded by the unchanged starter.
They hold only public asset metadata: no customer, transaction, date or label field.
The Kaggle notebook (kaggle/paraphrase.py) generates one paraphrase per unique prompt with
the provided runtime; src/course_encoder.py replays the provided pipeline from those outputs.

Run (from hw-module-2-3/):  python src/export_prompts.py
Output: kaggle/input/paraphrase_prompts.json
"""
from __future__ import annotations

import json

from common3 import (DATA, DEMO_CUTOFF, DEV_CUTOFFS, HORIZON_DAYS, PROMPTS_FILE, file_sha,
                     load_course_encoder, load_starter, text_sha)


def main():
    starter, encoder = load_starter(), load_course_encoder()
    prompts, per_cutoff = {}, {}
    for cutoff in DEV_CUTOFFS:
        assets = starter.load_data(DATA, cutoff, HORIZON_DAYS)[0]
        rows = {}
        for isin in sorted(assets):
            prompt = encoder.paraphrase_prompt(encoder.source_text(assets[isin]))
            sha = text_sha(prompt)
            prompts[sha] = prompt
            rows[isin] = sha
        per_cutoff[cutoff] = rows
        print(cutoff, len(rows), 'eligible assets', flush=True)
    payload = {'built_by': 'course encoder.source_text + encoder.paraphrase_prompt (unchanged)',
               'max_new_tokens': 160, 'demo_cutoff': DEMO_CUTOFF,
               'asset_information_sha256': file_sha(DATA / 'asset_information.csv'),
               'encoder_py_sha256': file_sha(load_course_encoder.__globals__['COURSE_LLM'] / 'encoder.py'),
               'per_cutoff': per_cutoff,
               'prompts': [{'sha256': s, 'prompt': prompts[s]} for s in sorted(prompts)]}
    PROMPTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROMPTS_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(len(prompts), 'unique prompts ->', PROMPTS_FILE)


if __name__ == '__main__':
    main()
