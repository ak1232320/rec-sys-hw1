"""Render paper/encoder_section.md from paper/section_template.md and outputs/<package>/official_metrics.json.

Placeholders: {{path.to.value|fmt}} (fmt: .4f default, d, +.4f, .1f, .2f) and {{table:main}}, {{table:paired}}.
Every number in the rendered section therefore comes from the run that the package evaluator checked.
Run (from the repo root):  python final-project/kosychev/src/build_section.py --package-name FAR_Trans_FKN_Final
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
NAMES = {'popularity': 'Popularity', 'cbf': 'CBF', 'latest_buy': 'Latest buy', 'latest_buy_or_sell': 'Latest buy or sell',
         'original_text_cbf': 'Original-text TF-IDF (supplied Encoder control)',
         'llmrec_encoder': 'Supplied LLM Encoder, our replay (T4 paraphrases)',
         'pop_fill': 'Popularity fill (= Latest buy)', 'llm_fill': 'LLM fill, λ = 0 (HW2)',
         'llm_blend': '**LLM fill + popularity prior (main arm)**', 'shuffled_blend': 'Ablation: LLM vectors shuffled',
         'tfidf_blend': 'TF-IDF fill + prior (original text)', 'para_blend': 'Supplied-Encoder view fill + prior',
         'e5_blend': 'mE5 fill + prior (non-LLM)'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-name', default='FAR_Trans_FKN_Final')
    args = parser.parse_args()
    data = json.loads((HERE / 'outputs' / args.package_name / 'official_metrics.json').read_text(encoding='utf-8'))
    data['derived'] = {'llm_blend_lists_differ': data['protocol']['users']
                       - data['list_identical_to_latest_buy']['llm_blend']}
    m, t = data['metrics'], data['timing_seconds']['list_generation_500_users']
    lam = data['lambda_star_from_hw3']
    fallbacks = data['invalid_outputs_and_fallbacks']

    def main_table():
        rows = ['| Method | λ | nDCG@10, all 500 | nDCG@10, 71 with purchases | List generation, 500 users | Invalid / fallbacks |',
                '|---|---:|---:|---:|---:|---:|']
        ref = data.get('supplied_encoder_reference')
        for name in ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell', 'original_text_cbf'):
            rows.append(f"| {NAMES[name]} | — | {m[name]['ndcg_at_10']:.4f} | {m[name]['ndcg_at_10_nonempty']:.4f} | "
                        f"{'starter run' if name != 'original_text_cbf' else f'{t[name]:.2f} s'} | 0 |")
        if ref:
            rows.append(f"| Supplied LLM Encoder, package reference | — | {ref['ndcg_at_10']:.4f} | {ref['ndcg_at_10_nonempty']:.4f} | "
                        f"not timed here | see package |")
        rows.append(f"| {NAMES['llmrec_encoder']} | — | {m['llmrec_encoder']['ndcg_at_10']:.4f} | "
                    f"{m['llmrec_encoder']['ndcg_at_10_nonempty']:.4f} | {t['llmrec_encoder']:.2f} s | "
                    f"{fallbacks['supplied_encoder_paraphrase_fallbacks']} |")
        rows.append('| *Same `latest_buy` prefix, fill changed (λ fixed in HW3):* | | | | | |')
        for name in ('pop_fill', 'llm_fill', 'llm_blend', 'shuffled_blend', 'tfidf_blend', 'para_blend', 'e5_blend'):
            lv = '—' if name == 'pop_fill' else ('0' if name == 'llm_fill' else f'{lam[name]:g}')
            fb = fallbacks['my_arms_empty_profile_fallbacks'].get(name, 0)
            rows.append(f"| {NAMES[name]} | {lv} | {m[name]['ndcg_at_10']:.4f} | {m[name]['ndcg_at_10_nonempty']:.4f} | "
                        f"{t[name]:.2f} s | {fb} |")
        return '\n'.join(rows)

    def paired_table():
        rows = ['| Paired over all 500 official users | Better | Worse | Mean diff. | 95% CI (user bootstrap) |',
                '|---|---:|---:|---:|---|']
        for key, p in data['paired_vs'].items():
            a, b = key.split('-')
            rows.append(f"| `{a}` − `{b}` | {p['better']} | {p['worse']} | {p['mean_diff']:+.4f} | "
                        f"[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] |")
        return '\n'.join(rows)

    def lookup(path):
        value = data
        for key in path.split('.'):
            value = value[int(key)] if isinstance(value, list) else value[key]
        return value

    def fmt(value, spec):
        if isinstance(value, str):
            return value
        return f'{value:,}' if spec == 'd' else format(value, spec)

    text = (HERE / 'paper' / 'section_template.md').read_text(encoding='utf-8')
    text = text.replace('{{table:main}}', main_table()).replace('{{table:paired}}', paired_table())
    text = re.sub(r'\{\{([^|}]+)(?:\|([^}]+))?\}\}', lambda x: fmt(lookup(x.group(1)), x.group(2) or '.4f'), text)
    (HERE / 'paper' / 'encoder_section.md').write_text(text, encoding='utf-8')
    print('wrote', HERE / 'paper' / 'encoder_section.md')


if __name__ == '__main__':
    main()
