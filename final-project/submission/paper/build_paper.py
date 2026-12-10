"""Render the team's short paper from the exact runs cited in paper.md."""
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / 'final-project/llm-fill-study'
OUT = HERE.parent / 'outputs'
BRANCH = '8be3b4800d94459e22264b018744dcd17dffdae0'
FKN = OUT / 'FAR_Trans_FKN_Final'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    a, c, b = [read(STUDY / 'outputs' / (name + '.json')) for name in ('metrics', 'card_controls', 'branch_metrics')]
    for result, code, protocol in [(a, 'run', 'protocol'), (c, 'card_controls', 'card_controls'),
                                   (b, 'branch_prefix', 'branch_protocol')]:
        if result['code_sha256'] != sha(STUDY / (code + '.py')) or result['protocol_sha256'] != sha(STUDY / (protocol + '.md')):
            raise ValueError(f'Run provenance differs for {code}. Regenerate its metrics before printing.')
    ev, team = read(FKN / 'evaluator_output_predictions_csv.json'), read(FKN / 'team_metrics.json')
    if (sha(FKN / 'predictions.csv') != ev['predictions_sha256'] or ev != team['evaluator_output_predictions_csv']
            or ev['method'] != team['final_method'] or ev['metrics'] != team['metrics'][ev['method']]):
        raise ValueError('FKN evaluator and prediction file disagree.')
    if b['branch_commit'] != BRANCH:
        raise ValueError('Unexpected source branch.')
    ref = f'{BRANCH}:final-project/starchenko/outputs/final_combined_metrics.json'
    mark = json.loads(subprocess.check_output(['git', '-C', str(ROOT), 'show', ref]))
    first = a['additional']
    follow = c['summary']
    change = first['contrasts']['generated_card']
    second = follow['contrasts']['qwen_vs_raw']
    credit = c['credit_decomposition']['contrasts']
    m = mark['methods']
    derived = dict(first_relative=change['delta'] / first['ndcg']['full_raw'],
                   repeat_share=credit['repeat_qwen_vs_raw']['delta'] / second['delta'],
                   dates_better=sum(v > 0 for v in change['per_window']+second['per_window']),
                   mark_delta=m['lr_tune_llm8_e5ft']['macro_all_warm'] - m['lr_tune_e5ft']['macro_all_warm'])
    return dict(a=first, f=follow, cr=credit, b=b['additional'], mark=mark, derived=derived,
                main=a, off=team, ev=ev, examples=read(STUDY / 'outputs/examples.json')['examples'],
                dev=read(OUT / 'dev_summary.json'), gen=read(ROOT / 'hw-module-2-3/kaggle/output/manifest.json'))


def official_table(data):
    refs = data['off']['package_reference_metrics']
    ev = data['main']['evaluator']
    rows = [('Popularity', refs['popularity']), ('Content-based filtering', refs['cbf']),
            ('Latest Buy', refs['latest_buy']), ('Latest Buy or Sell', refs['latest_buy_or_sell']),
            ('Supplied original-text TF-IDF', refs['original_text_cbf']), ('Supplied LLM Encoder', refs['llmrec_encoder']),
            ('Supplied LLM Ranker', refs['llmrank']), ('Our original card TF-IDF', ev['full_raw']['metrics']),
            ('Our TF-IDF with Qwen cards', ev['full_para']['metrics']),
            ('**Team regression + frozen mE5**', data['ev']['metrics'])]
    return '\n'.join(['| Method | All 500 FKN customers | 71 with purchases |', '|---|---:|---:|'] +
                     [f"| {label} | {metrics['ndcg_at_10']:.6f} | {metrics['ndcg_at_10_nonempty']:.6f} |"
                      for label, metrics in rows])


def render(template, data):
    def replace(match):
        source, path, spec = match.groups()
        value = data[source]
        for key in path.split('/'):
            value = value[int(key)] if isinstance(value, list) else value[key]
        if spec == 'interval':
            return '[' + ', '.join(f'{number:+.6f}' for number in value) + ']'
        return str(value) if spec is None else format(value, spec)

    resolved = re.sub(r'\{\{(\w+):([^|}]+)(?:\|([^}]+))?\}\}', replace,
                      template.replace('{{table:official}}', official_table(data)))
    if '{{' in resolved or '}}' in resolved:
        raise ValueError('Unresolved paper fields')
    return markdown.markdown(resolved, extensions=['tables', 'fenced_code'])


CSS = """
@page { size: A4; }
body { font-family: Georgia, serif; color: #20323a; font-size: 10.6pt; line-height: 1.36; margin: 0; }
h1,h2,h3,.byline,table,footer { font-family: 'Segoe UI', Arial, sans-serif; }
h1 { color:#15323b; font-size:24pt; line-height:1.07; margin:0 0 9pt; }
h2 { font-size:16pt; line-height:1.18; margin:12pt 0 6pt; color:#125b56; break-after:avoid; }
h3 { font-size:12pt; margin:9pt 0 4pt; color:#16343b; break-after:avoid; }
p { margin:0 0 6pt; } .byline {font-size:10pt; color:#48605d; margin:0 0 12pt;}
.break { break-before:page; height:0; } .break+h2 {margin-top:0;}
table {border-collapse:collapse; width:100%; font-size:9.7pt; margin:6pt 0 9pt;}
tr {break-inside:avoid;} th,td {border-bottom:1px solid #cfdbd5; text-align:left; padding:3pt 4pt;}
th {background:#e7f2ed; color:#19483e;} th:not(:first-child),td:not(:first-child){font-variant-numeric:tabular-nums;}
code { font-family:Consolas,monospace; font-size:8.7pt; overflow-wrap:anywhere; }
pre {background:#f0f4f1; padding:5pt 7pt; margin:5pt 0 8pt; white-space:pre-wrap;}
a {color:#126661;} blockquote { margin:5pt 0 9pt; border-left:3px solid #358478; padding:2pt 9pt;}
ol {font-size:9.7pt; line-height:1.24; margin:3pt 0 2pt; padding-left:16pt;}
"""


def main():
    body = render((HERE / 'paper.md').read_text(encoding='utf-8'), sources())
    with tempfile.TemporaryDirectory() as tmp:
        temp_pdf = Path(tmp) / 'team_paper.pdf'
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel='chrome')
            page = browser.new_page()
            page.set_content(f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
                             f'<title>GSB Final Project — Team 4 — Asset card paraphrases and purchase retrieval</title>'
                             f'<style>{CSS}</style></head><body>{body}</body></html>')
            page.pdf(path=str(temp_pdf), format='A4', print_background=True, display_header_footer=True,
                     header_template='<span></span>',
                     footer_template='<div style="font:9px Arial;width:100%;text-align:center;color:#546966">'
                                     'GSB Final Project  /  Team 4 &nbsp; · &nbsp; <span class="pageNumber"></span>'
                                     ' / <span class="totalPages"></span></div>',
                     margin={'top':'15mm', 'right':'18mm', 'bottom':'16mm', 'left':'18mm'})
            browser.close()
        dest = HERE / 'team_paper.pdf'
        dest.write_bytes(temp_pdf.read_bytes())
        print('Saved', dest)


if __name__ == '__main__':
    main()
