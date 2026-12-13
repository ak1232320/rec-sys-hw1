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
GSB = ROOT / 'final-project/gsb'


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
    card, pick, ev, official, run = [read(GSB / 'outputs' / (name + '.json')) for name in
                                     ('card_pair', 'selection', 'evaluator_output', 'official', 'run')]
    hashes = {sha(GSB / 'outputs/predictions.csv'), ev['predictions_sha256'], official['predictions_sha256'], run['predictions_sha256']}
    if len(hashes) != 1 or ev['method'] != run['method'] or run['chosen_in_selection'] != pick['chosen']:
        raise ValueError('GSB prediction file, evaluator output and selection disagree.')
    if sha(GSB / 'src/card_pair.py') != card['code_sha256'] or sha(GSB / 'outputs/predictions_card_arms.csv') != card['card_arms_predictions_sha256']:
        raise ValueError('Card comparison was not produced by the current code.')
    for name, digest in pick['code_sha256'].items():
        if sha(GSB / 'src' / name) != digest or run['code_sha256'][name] != digest:
            raise ValueError(f'{name} changed after the selection or the final run.')
    if b['branch_commit'] != BRANCH:
        raise ValueError('Unexpected source branch.')
    ref = f'{BRANCH}:final-project/starchenko/outputs/final_combined_metrics.json'
    mark = json.loads(subprocess.check_output(['git', '-C', str(ROOT), 'show', ref]))
    first = a['additional']
    follow = c['summary']
    change = first['contrasts']['generated_card']
    second = follow['contrasts']['qwen_vs_raw']
    credit = c['credit_decomposition']['contrasts']
    runs = read(GSB / 'outputs/generation_runs.json')
    if runs['code_sha256'] != sha(GSB / 'src/generation_runs.py') or len(runs['runs']) != 8:
        raise ValueError('Generation runs were not scored by the current code.')
    lsel, lrun, lev, loff = [read(GSB / 'outputs' / (name + '.json')) for name in
                             ('llm_selection', 'llm_run', 'llm_evaluator_output', 'llm_official')]
    sub = lrun['files'][lrun['method']]
    hashes = {sha(GSB / 'outputs' / sub['file']), sub['predictions_sha256'], lev['predictions_sha256'], loff['predictions_sha256']}
    if len(hashes) != 1 or lev['method'] != lrun['method'] or lrun['chosen_in_selection'] != lsel['chosen']:
        raise ValueError('LLM-based prediction file, evaluator output and LLM selection disagree.')
    for name, digest in lsel['code_sha256'].items():
        if sha(GSB / 'src' / name) != digest or lrun['code_sha256'][name] != digest or loff['code_sha256'][name] != digest:
            raise ValueError(f'{name} changed after the LLM selection or the LLM run.')
    if read(GSB / 'outputs/llm_timing.json')['method'] != lrun['method']:
        raise ValueError('Timing was measured for another method.')
    gate = pick['contrasts'][pick['chosen'] + '-lr_prefix_e5_fill']
    derived = dict(first_relative=change['delta'] / first['ndcg']['full_raw'],
                   repeat_share=credit['repeat_qwen_vs_raw']['delta'] / second['delta'],
                   dates_better=sum(v > 0 for v in change['per_window']+second['per_window']),
                   cards_changed=sum(card['cards_changed_by_qwen'].values()),
                   cards_copied=785 - sum(card['cards_changed_by_qwen'].values()),
                   gate=gate['mean_diff'], gate_ci=gate['ci95'], gate_months=gate['months_better'],
                   runs_clear=sum(x['official']['ci95'][0] > 0 for x in runs['runs'].values()),
                   permuted_gain=-card['contrasts']['our_qwen_vs_permuted']['total']['mean_diff'],
                   permuted_ci=[-x for x in card['contrasts']['our_qwen_vs_permuted']['total']['ci95'][::-1]])
    return dict(a=first, f=follow, cr=credit, b=b['additional'], mark=mark, derived=derived,
                g=card, s=pick, e=ev, o=official, r=run, gr=runs, t=read(GSB / 'outputs/timing.json'),
                ls=lsel, lr=lrun, le=lev, lo=loff, lt=read(GSB / 'outputs/llm_timing.json'),
                kp=read(ROOT / 'final-project/patrushev/outputs/FAR_Trans_GSB_Final_433_v2/official_metrics.json'),
                main=a, examples=read(STUDY / 'outputs/examples.json')['examples'],
                dev=read(OUT / 'dev_summary.json'), gen=read(ROOT / 'hw-module-2-3/kaggle/output/manifest.json'))


def signed(x, ci):
    return f'{x:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]'.replace('-', '−')


def runs_figure(data):
    """Forest plot: gain of every generation run over the original card, two customer sets, 95% intervals."""
    rows = [('Package text (course run)', data['g']['contrasts']['course_qwen_vs_original']['total'], None)]
    labels = {'greedy_bfloat16': 'Greedy, bfloat16 (pair B)', 'greedy_float32': 'Greedy, float32', 'greedy_float16': 'Greedy, float16',
              **{f'sample{k}_float32': f'Sampled, seed {k}' for k in range(1, 6)}}
    rows += [(text, data['gr']['runs'][key]['official'], data['gr']['runs'][key]['validation']) for key, text in labels.items()]
    panels = [('Official list, 433 customers', 1, 178), ('Seven validation months, earlier customers', 2, 432)]
    ci = [v for row in rows for x in row[1:] if x for v in x['ci95']]
    lo, hi, width, top, step = min(0, min(ci)) - .001, max(ci) + .001, 232, 34, 17
    bottom = top + step * len(rows)
    out = [f'<svg viewBox="0 0 680 {bottom + 32}" width="100%" role="img" aria-label="Gain of each generation run over the original card">']
    for k, row in enumerate(rows):
        out.append(f'<text x="0" y="{top + step * k + 11}" class="lab">{row[0]}</text>')
    for title, col, x0 in panels:
        x = lambda v: x0 + (v - lo) / (hi - lo) * width
        out.append(f'<text x="{x0}" y="14" class="head">{title}</text>')
        for tick in [t / 1000 for t in range(-10, 40, 5) if lo <= t / 1000 <= hi]:
            out.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top - 6}" y2="{bottom}" stroke="{"#60736f" if tick == 0 else "#dfe7e3"}"/>'
                       f'<text x="{x(tick):.1f}" y="{bottom + 13}" class="tick">{f"{tick:+.3f}".replace("-", "−") if tick else "0"}</text>')
        for k, row in enumerate(rows):
            y, e = top + step * k + 7, row[col]
            if not e:
                out.append(f'<rect x="{x0}" y="{y - 7}" width="150" height="14" fill="#fff"/>'
                           f'<text x="{x0 + 2}" y="{y + 4}" class="tick" style="text-anchor:start">text not in the package</text>')
                continue
            out.append(f'<line x1="{x(e["ci95"][0]):.1f}" x2="{x(e["ci95"][1]):.1f}" y1="{y}" y2="{y}" stroke="#1f7a70" stroke-width="2"/>'
                       f'<circle cx="{x(e["mean_diff"]):.1f}" cy="{y}" r="4.2" fill="#1f7a70" stroke="#fff" stroke-width="1.5"/>')
    out.append(f'<text x="178" y="{bottom + 28}" class="tick" style="text-anchor:start">Change in nDCG@10 against the original card, 95% interval</text></svg>')
    return '<div class="fig">' + ''.join(out) + '</div>'


def cards_table(data):
    refs, ours, c = data['g']['course_references'], data['g']['our_card_arms'], data['g']['contrasts']
    diff = lambda key: signed(c[key]['total']['mean_diff'], c[key]['total']['ci95'])
    rows = [('**A** · original card, course control', refs['original_text_cbf'], ''),
            ('**A** · original + Qwen, course Encoder', refs['llmrec_encoder'], diff('course_qwen_vs_original')),
            ('**B** · original card, our control', ours['card_original'], ''),
            ('**B** · **original + Qwen, our generation**', ours['card_qwen'], '**' + diff('our_qwen_vs_original') + '**'),
            ('Original + literal template on the cards Qwen changed', ours['card_template_on_qwen_edits'], ''),
            ('Original + Qwen text shuffled within category', ours['card_qwen_permuted'], ''),
            ('Original + the asset’s own ISIN', ours['card_isin_identity'], '')]
    return '\n'.join(['| Card text seen by the same recommender | nDCG@10 | Repeat part | Treatment minus control |', '|---|---:|---:|---|'] +
                     [f"| {n} | {m['ndcg_at_10']:.6f} | {m['repeat_part']:.6f} | {d} |" for n, m, d in rows])


def official_table(data):
    o, name = data['lo'], data['lo']['final_method']
    diff = lambda key: signed(o['contrasts'][f'{name}-{key}']['total']['mean_diff'], o['contrasts'][f'{name}-{key}']['total']['ci95'])
    rows = [('Popularity', 'popularity', ''), ('Content-based filtering', 'cbf', ''), ('Course Encoder (Qwen3-1.7B)', 'llmrec_encoder', diff('llmrec_encoder')),
            ('Latest Buy or Sell', 'latest_buy_or_sell', ''), ('Latest Buy', 'latest_buy', diff('latest_buy')),
            ('Our method of 9 December', 'lr_prefix_e5_fill', diff('lr_prefix_e5_fill')),
            ('Ranker, no generated text (`team4_ranker`, non-LLM baseline)', 'team4_ranker', diff('team4_ranker')),
            ('Ranker + original-card similarity (matched control)', 'team4_ranker_original_card', diff('team4_ranker_original_card'))]
    return '\n'.join(['| Method | nDCG@10 | Hits in top ten | Submitted file minus this method |', '|---|---:|---:|---|'] +
                     [f"| {n} | {o['methods'][k]['ndcg_at_10']:.6f} | {o['methods'][k]['hits_per_customer']:.2f} | {d} |" for n, k, d in rows] +
                     [f"| **Submitted: ranker + Qwen paraphrase (`{name}`)** | **{o['methods'][name]['ndcg_at_10']:.6f}** | "
                      f"**{o['methods'][name]['hits_per_customer']:.2f}** | |"])


def llm_table(data):
    s = data['ls']
    m, c = s['ndcg_at_10'], s['contrasts']
    rows = []
    for cand, loss in (('rank_qwen', 'LambdaRank'), ('binary_qwen', 'Cross-entropy'), ('blend_qwen', 'Both (sum of z-scores)')):
        ctrl = cand.replace('_qwen', '_original')
        mark = '**' if cand == s['chosen'] else ''
        rows.append(f"| {mark}{loss}{mark} | {m[ctrl]:.4f} | {mark}{m[cand]:.4f}{mark} | "
                    f"{signed(c[f'{cand}-{ctrl}']['mean_diff'], c[f'{cand}-{ctrl}']['ci95'])} | {c[f'{cand}-{ctrl}']['months_better']} of 7 |")
    return '\n'.join(['| Loss of the ranker | Original card only | + Qwen paraphrase | Paraphrase minus original | Months better |',
                      '|---|---:|---:|---|---:|'] + rows)


def ablation_table(data):
    c = data['s']['contrasts']
    rows = [('What other customers buy', 'rank-rank_no_market'), ('The customer’s own trades in the asset', 'rank-rank_no_own_history'),
            ('mE5 similarity to past assets', 'rank-rank_no_text'), ('Price history', 'rank-rank_no_prices'),
            ('TF-IDF similarity, original card', 'rank_card_original-rank'),
            ('**Qwen paraphrase, on top of the original card**', 'rank_card_original_qwen-rank_card_original'),
            ('Qwen paraphrase instead of the literal template', 'rank_card_original_qwen-rank_card_original_template')]
    if 'rank_llm8-rank' in c:
        rows.append(('Fine-tuned Qwen3-8B purchase score', 'rank_llm8-rank'))
    return '\n'.join(['| Information added to the ranker | Change in validation nDCG@10 | Months better |', '|---|---|---:|'] +
                     [f"| {n} | {signed(c[k]['mean_diff'], c[k]['ci95'])} | {c[k]['months_better']} of {c[k]['months']} |" for n, k in rows])


def render(template, data):
    def replace(match):
        source, path, spec = match.groups()
        if source == 'table':
            return {'cards': cards_table, 'official': official_table, 'ablation': ablation_table, 'runs': runs_figure,
                    'llm': llm_table}[path](data)
        value = data[source]
        for key in path.split('/'):
            value = value[int(key)] if isinstance(value, list) else value[key]
        if spec == 'interval':
            return ('[' + ', '.join(f'{number:+.6f}' for number in value) + ']').replace('-', '−')
        if spec == 'ci4':
            return ('[' + ', '.join(f'{number:+.4f}' for number in value) + ']').replace('-', '−')
        return str(value) if spec is None else format(value, spec).replace('-', '−')

    resolved = re.sub(r'\{\{(\w+):([^|}]+)(?:\|([^}]+))?\}\}', replace,
                      template)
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
.fig {margin:4pt 0 7pt; break-inside:avoid;} .fig text {font-family:'Segoe UI', Arial, sans-serif; fill:#20323a;}
.fig .lab {font-size:11.5px;} .fig .head {font-size:11.5px; font-weight:600;} .fig .tick {font-size:10px; fill:#546966; text-anchor:middle;}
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
                             f'<title>GSB Final Project — Team 4 — Asset card paraphrases in a TF-IDF recommender</title>'
                             f'<style>{CSS}</style></head><body>{body}</body></html>')
            page.pdf(path=str(temp_pdf), format='A4', print_background=True, display_header_footer=True,
                     header_template='<span></span>',
                     footer_template='<div style="font:9px Arial;width:100%;text-align:center;color:#546966">'
                                     'GSB Final Project  /  Team 4 &nbsp; · &nbsp; <span class="pageNumber"></span>'
                                     ' / <span class="totalPages"></span></div>',
                     margin={'top':'14mm', 'right':'18mm', 'bottom':'14mm', 'left':'18mm'})
            browser.close()
        dest = HERE / 'team_paper.pdf'
        dest.write_bytes(temp_pdf.read_bytes())
        print('Saved', dest)


if __name__ == '__main__':
    main()
