"""Build team_paper_v1.pdf from paper.md (Markdown -> HTML -> PDF via headless Chrome).

Numbers come from the run outputs, never typed by hand:
  {{src:path|fmt}}   value from a JSON source: dev (outputs/dev_summary.json), off (team pipeline on the
                     package), offk (Kosychev's package run), offp (Patrushev's package run);
                     fmt: .4f default, d, +.4f, .1f, pct
  {{table:dev}}, {{table:official}}, {{table:paired}}
Run:  py -3.12 final-project/submission/paper/build_paper.py   (needs `markdown` and `playwright`)
"""
import json
import re
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SUB = HERE.parent
PACKAGE = 'FAR_Trans_FKN_Final'
OUT_PDF = HERE / 'team_paper_v1.pdf'
SOURCES = {'dev': SUB / 'outputs' / 'dev_summary.json',
           'off': SUB / 'outputs' / PACKAGE / 'team_metrics.json',
           'offk': SUB.parent / 'kosychev' / 'outputs' / PACKAGE / 'official_metrics.json',
           'offp': SUB.parent / 'patrushev' / 'outputs' / PACKAGE / 'official_metrics.json'}
DATA = {k: json.loads(p.read_text(encoding='utf-8')) for k, p in SOURCES.items()}


def lookup(source, path):
    value = DATA[source]
    for key in path.split('.'):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def fmt(value, spec='.4f'):
    if isinstance(value, str):
        return value
    if spec == 'd':
        return f'{value:,}'
    if spec == 'pct':
        return f'{100 * value:.0f}%'
    return format(value, spec)


def dev_table():
    r = DATA['dev']['rows']
    rows = ['| Role | Arm (same users, cutoffs and labels) | nDCG@10, all warm |', '|---|---|---:|']
    spec = [('Classical', 'Popularity', 'popularity'), ('Classical', 'CBF', 'cbf'),
            ('Classical', 'Latest buy', 'latest_buy'), ('Classical', 'Latest buy or sell', 'latest_buy_or_sell'),
            ('Supplied', 'Supplied LLM Encoder (LLM-Rec, full list)', 'supplied_encoder'),
            ('Supplied', 'its original-text TF-IDF control', 'supplied_encoder_control'),
            ('Ranker (prefix, S)', 'LLM reorders own past assets, Qwen3-1.7B', 'S_llm_prefix'),
            ('Ranker (prefix, S)', 'matched control: LR on the same facts', 'S_lr_prefix'),
            ('Encoder (fill, K)', 'LLM-embedding fill, no prior (HW2)', 'K_llm_fill_no_prior'),
            ('Encoder (fill, K)', 'LLM-embedding fill + popularity prior', 'K_llm_fill'),
            ('Encoder (fill, K)', 'ablation: LLM vectors shuffled', 'K_llm_fill_shuffled'),
            ('Encoder (fill, K)', 'matched control: mE5 (non-LLM) fill + prior', 'K_e5_fill'),
            ('Hybrid (fill, P)', 'LLM reranks the LLM-fill shortlist', 'P_llm_ranker_on_llm_fill'),
            ('Hybrid (fill, P)', 'LLM reranks the mE5-fill shortlist', 'P_llm_ranker_on_e5_fill'),
            ('Team pipeline', 'LR prefix + LLM-embedding fill', 'team_lr_llm'),
            ('Team pipeline', '**LR prefix + mE5 fill (final method)**', 'team_lr_e5')]
    for role, name, key in spec:
        rows.append(f'| {role} | {name} | {r[key]:.4f} |')
    return '\n'.join(rows)


def paired_table():
    p = DATA['dev']['paired_labelled']
    names = {'S_llm_prefix-latest_buy': 'LLM prefix − latest buy', 'S_lr_prefix-latest_buy': 'LR prefix − latest buy',
             'K_llm_fill-latest_buy': 'LLM fill + prior − latest buy', 'K_llm_fill-shuffled': 'LLM fill − shuffled (ablation)',
             'K_e5_fill-latest_buy': 'mE5 fill + prior − latest buy',
             'P_ranker_on_llm_fill-llm_fill': 'LLM ranker on LLM fill − that fill',
             'P_ranker_on_e5_fill-e5_fill': 'LLM ranker on mE5 fill − that fill'}
    rows = ['| Paired on labelled user-windows | Mean diff. | 95% CI (customer bootstrap) | Scope |', '|---|---:|---|---|']
    for key, label in names.items():
        d = p[key]
        rows.append(f"| {label} | {d['mean_diff']:+.4f} | [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {d['scope']} |")
    return '\n'.join(rows)


def official_table():
    m, ref, k = DATA['off']['metrics'], DATA['off']['package_reference_metrics'], DATA['offk']['metrics']
    p = DATA['offp']['metrics']
    t = DATA['off']['timing_seconds']
    rows = ['| Method | nDCG@10, all 500 | nDCG@10, 71 with purchases | Source |', '|---|---:|---:|---|']
    spec = [('Popularity', ref['popularity'], 'package reference = our run'), ('CBF', ref['cbf'], 'package reference = our run'),
            ('Latest buy', m['latest_buy'], 'our run = package reference'),
            ('Latest buy or sell', ref['latest_buy_or_sell'], 'package reference = our run'),
            ('Supplied LLM Encoder', ref['llmrec_encoder'], 'package reference'),
            ('Supplied Encoder control (original-text TF-IDF)', ref['original_text_cbf'], 'package reference = our run'),
            ('Supplied LLM Ranker on CBF candidates', ref['llmrank'], 'package reference (not re-run)'),
            ('Ranker control: unchanged candidate order', ref['candidate_order_first10'], 'package reference'),
            ('LLM-embedding fill + prior (K)', k['llm_blend'], 'our run'),
            ('Hybrid (P): LLM ranker on the LLM-fill shortlist (control: the row above)', p['R_llm'], 'our run'),
            ('Hybrid (P): LLM ranker on the mE5-fill shortlist (control: recency prefix + mE5 fill)', p['R_e5'], 'our run'),
            ('Hybrid (P): LLM ranker on the popularity shortlist (control: Latest buy)', p['R_pop'], 'our run'),
            ('ablation: LR prefix + popularity fill (fill change removed)', m['lr_pop'], 'our run'),
            ('ablation: recency prefix + mE5 fill (prefix change removed)', m['e5_fill'], 'our run'),
            ('ablation: LR prefix + LLM-embedding fill (mE5 → LLM)', m['lr_llm'], 'our run'),
            ('**LR prefix + mE5 fill (final method, submitted file)**', m['lr_prefix_e5_fill'], 'evaluator on predictions.csv')]
    for name, v, src in spec:
        rows.append(f"| {name} | {v['ndcg_at_10']:.4f} | {v['ndcg_at_10_nonempty']:.4f} | {src} |")
    return '\n'.join(rows)


TABLES = {'dev': dev_table, 'paired': paired_table, 'official': official_table}


def render(md_text):
    md_text = re.sub(r'\{\{table:(\w+)\}\}', lambda x: TABLES[x.group(1)](), md_text)
    return re.sub(r'\{\{(\w+):([^|}]+)(?:\|([^}]+))?\}\}',
                  lambda x: fmt(lookup(x.group(1), x.group(2)), x.group(3) or '.4f'), md_text)


CSS = """
@page { size: A4; }
body { font-family: 'Times New Roman', Times, serif; font-size: 9.4pt; line-height: 1.17; color: #111; }
h1 { font-size: 14pt; text-align: center; margin: 0 0 5px; line-height: 1.18; }
.meta { text-align: center; font-style: italic; font-size: 9pt; margin-bottom: 6px; }
h2 { font-size: 11pt; margin: 9px 0 3px; color: #1f3b63; border-bottom: 1px solid #c9d3e0; break-after: avoid; }
h3 { font-size: 9.8pt; margin: 7px 0 2px; break-after: avoid; }
p { margin: 2px 0 4px; text-align: justify; }
ul, ol { margin: 2px 0 4px; padding-left: 16px; }
li { margin: 1px 0; }
blockquote { margin: 3px 12px; padding: 2px 8px; border-left: 3px solid #1f3b63; background: #f2f4f7; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.2pt; background: #f2f4f7; padding: 0 2px; }
pre { font-family: Consolas, 'Courier New', monospace; font-size: 7.8pt; background: #f2f4f7; padding: 4px 6px; white-space: pre-wrap; }
table { border-collapse: collapse; width: 100%; font-size: 8.2pt; margin: 3px 0 5px; }
tr { break-inside: avoid; }
th, td { border: 1px solid #8fa3bf; padding: 1px 4px; text-align: left; vertical-align: top; }
th { background: #dde6f2; }
.todo { background: #fff3b0; border: 1px solid #e0b000; padding: 3px 6px; margin: 4px 0; }
.draft { background: #fde2e1; border: 1px solid #d9534f; padding: 3px 6px; margin: 0 0 6px; text-align: center; font-size: 8.6pt; }
"""


def main():
    body = markdown.markdown(render((HERE / 'paper.md').read_text(encoding='utf-8')),
                             extensions=['tables', 'fenced_code', 'md_in_html', 'attr_list'])
    html_path = HERE / 'team_paper_v1.html'
    html_path.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Team name — final project v1'
                         f'</title><style>{CSS}</style></head><body>{body}</body></html>', encoding='utf-8')
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='chrome')
        page = browser.new_page()
        page.goto(html_path.as_uri(), wait_until='networkidle')
        page.pdf(path=str(OUT_PDF), format='A4', print_background=True, display_header_footer=True,
                 header_template='<span></span>',
                 footer_template='<div style="font-size:8px;width:100%;text-align:center">'
                                 '<span class="pageNumber"></span> / <span class="totalPages"></span></div>',
                 margin={'top': '15mm', 'bottom': '15mm', 'left': '16mm', 'right': '16mm'})
        browser.close()
    print('Saved', OUT_PDF)


if __name__ == '__main__':
    main()
