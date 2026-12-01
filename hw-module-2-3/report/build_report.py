"""Build kosychev_session3_report.pdf from report.md (Markdown -> HTML -> PDF via headless Chrome).

Every measured number is pulled from the run outputs, never typed by hand:
  {{src:path.to.value|fmt}}  value from a JSON source (fmt: .4f default, d, .1f, .2f, +.4f, pct)
  {{table:name}}             a generated table (demo, test, paired, team)
Run:  py -3.12 report/build_report.py        (needs `markdown` and `playwright`)
"""
import json
import re
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HW2 = ROOT.parent / 'hw-module-2-2'
OUT_PDF = HERE / 'kosychev_session3_report.pdf'
SOURCES = {'main': ROOT / 'outputs' / 'main' / 'main_metrics.json',
           'diag': ROOT / 'outputs' / 'main' / 'diagnose.json',
           'time': ROOT / 'outputs' / 'main' / 'timing_demo.json',
           'course': ROOT / 'outputs' / 'course_encoder' / 'reproduction.json',
           'cmetrics': ROOT / 'outputs' / 'course_encoder' / 'metrics.json',
           'kag': ROOT / 'kaggle' / 'output' / 'manifest.json',
           'emb': HW2 / 'kaggle' / 'output' / 'manifest.json',
           'base': HW2 / 'outputs' / 'baseline' / 'timing.json',
           'team': ROOT / 'outputs' / 'team' / 'team3.json'}
DATA = {k: json.loads(p.read_text(encoding='utf-8')) for k, p in SOURCES.items() if p.exists()}

M = DATA['main']
TEST = M['splits']['test']
PAIRED = TEST['paired_labelled']


def _rel(arm):
    return TEST['macro'][arm]['all_warm'] / TEST['macro']['pop_fill']['all_warm'] - 1


blocks = M['per_cutoff_blocks']
DATA['derived'] = {
    'test_n': len(TEST['cutoffs']),
    'llm_blend_rel': _rel('llm_blend'),
    'llm_fill_rel': _rel('llm_fill'),
    'e5_blend_rel': _rel('e5_blend'),
    'test_labelled_share': TEST['labelled_user_windows'] / TEST['warm_user_windows'],
    'demo_protocol_hash': next(b['protocol_hash_demo_100'] for b in blocks if b['cutoff'] == '2021-06-01')[:12],
    'empty_profile_fallbacks': sum(sum(b['empty_profile_fallbacks'].values()) for b in blocks),
    'para_invalid_total': max((b['course_paraphrase_invalid_assets'] or 0) for b in blocks),
}

NAMES = {'popularity': 'Popularity', 'cbf': 'CBF', 'latest_buy': 'Latest buy',
         'latest_buy_or_sell': 'Latest buy or sell',
         'original_text_cbf': 'Original-text TF-IDF CBF (course control)',
         'llmrec_encoder': 'LLM-Rec encoder (course, Qwen3-1.7B paraphrase)',
         'pop_fill': 'Popularity fill (= Latest buy)', 'llm_fill': 'LLM fill, λ = 0 (HW2)',
         'llm_blend': '**LLM fill + popularity prior — mine**',
         'shuffled_blend': 'Ablation: same, LLM vectors shuffled',
         'tfidf_blend': 'TF-IDF fill + prior (original text)', 'e5_blend': 'mE5 fill + prior (non-LLM)',
         'para_blend': 'LLM-Rec view fill + prior'}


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
    if spec == 'pct1':
        return f'{100 * value:+.1f}%'
    return format(value, spec)


def demo_table():
    demo, t = M['demo_100'], DATA['time']
    gen = t['list_generation_seconds']
    runtime = {b: f"{DATA['base']['wall_clock_seconds']:.1f} s (one starter run, all four)"
               for b in ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')}
    for arm, sec in gen.items():
        runtime[arm] = f'{sec:.2f} s'
    if 'kag' in DATA:
        k = DATA['kag']
        runtime['llmrec_encoder'] = (f"{gen.get('llmrec_encoder', 0):.2f} s + {k['generation_seconds'] / 60:.0f} min "
                                     f"paraphrasing {k['prompts']} texts (T4, once)")
    emb = DATA['emb']['models'][0]
    runtime['llm_blend'] = f"{gen['llm_blend']:.2f} s + {emb['encode_seconds_first']:.1f} s embedding (T4, once)"
    failed = {a: 0 for a in demo}
    if 'course' in DATA:
        failed['llmrec_encoder'] = f"{DATA['course']['paraphrase_fallbacks']} paraphrase fallbacks"
    order = ['popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell', 'original_text_cbf', 'llmrec_encoder',
             'llm_fill', 'llm_blend', 'shuffled_blend', 'tfidf_blend', 'e5_blend', 'para_blend']
    rows = ['| Method | Users | Users with purchases | nDCG@10 all users | nDCG@10 nonempty | '
            'Runtime (100 users) | Failed cases |', '|---|---:|---:|---:|---:|---|---:|']
    for name in order:
        if name not in demo:
            continue
        b = demo[name]
        if name == 'llm_fill':
            rows.append('| *Same `latest_buy` prefix, fill changed:* | | | | | | |')
        rows.append(f"| {NAMES[name]} | {b['users']} | {b['nonempty_truth_users']} | {b['ndcg_at_10']:.4f} | "
                    f"{b['ndcg_at_10_nonempty']:.4f} | {runtime.get(name, '')} | {failed.get(name, 0)} |")
    return '\n'.join(rows)


def test_table():
    lam = M['lambda_star']
    rows = ['| Method | λ* | nDCG@10 all warm (min–max over cutoffs) | '
            'labelled | with-new | Cutoffs above latest buy |', '|---|---:|---:|---:|---:|---:|']
    for arm in ('popularity', 'cbf', 'latest_buy_or_sell', 'original_text_cbf', 'llmrec_encoder',
                'pop_fill', 'llm_fill', 'llm_blend', 'shuffled_blend', 'tfidf_blend', 'e5_blend', 'para_blend'):
        if arm not in TEST['macro']:
            continue
        if arm == 'pop_fill':
            rows.append('| *Same `latest_buy` prefix, fill changed:* | | | | | |')
        if arm in ('popularity', 'cbf', 'latest_buy_or_sell', 'original_text_cbf', 'llmrec_encoder'):
            m, (lo, hi) = TEST['macro'][arm], TEST['range_all_warm'][arm]
            rows.append(f"| {NAMES[arm]} | — | {m['all_warm']:.4f} ({lo:.4f}–{hi:.4f}) | {m['labelled']:.4f} | "
                        f"{m['with_new']:.4f} | {TEST['cutoffs_above_pop_fill'][arm]}/{len(TEST['cutoffs'])} |")
            continue
        m, (lo, hi) = TEST['macro'][arm], TEST['range_all_warm'][arm]
        lam_txt = '—' if arm == 'pop_fill' else ('0' if arm == 'llm_fill' else f'{lam[arm]:g}')
        above = '—' if arm == 'pop_fill' else f"{TEST['cutoffs_above_pop_fill'][arm]}/{len(TEST['cutoffs'])}"
        rows.append(f"| {NAMES[arm]} | {lam_txt} | {m['all_warm']:.4f} ({lo:.4f}–{hi:.4f}) | {m['labelled']:.4f} | "
                    f"{m['with_new']:.4f} | {above} |")
    return '\n'.join(rows)


def paired_table():
    rows = ['| Paired on test labelled user-windows | Better | Worse | Mean diff. | 95% CI (customer bootstrap) |',
            '|---|---:|---:|---:|---|']
    for key, p in PAIRED.items():
        a, b = key.split('-')
        lo, hi = p['ci95_customer_bootstrap']
        rows.append(f"| `{a}` − `{b}` | {p['better']:,} | {p['worse']:,} | {p['mean_diff']:+.4f} | "
                    f"[{lo:+.4f}, {hi:+.4f}] |")
    return '\n'.join(rows)


def team_table():
    t = DATA['team']
    fills = [f for f in ('pop_fill', 'llm_blend', 'tfidf_blend', 'e5_blend', 'para_blend') if f in t['macro_all_warm']['lr']]
    names = {'pop_fill': 'popularity fill', 'llm_blend': 'LLM + prior (mine)', 'tfidf_blend': 'TF-IDF + prior',
             'e5_blend': 'mE5 + prior', 'para_blend': 'LLM-Rec view + prior'}
    rows = ['| Prefix (Starchenko) ↓ / fill (mine) → | ' + ' | '.join(names[f] for f in fills) + ' |',
            '|---|' + '---:|' * len(fills)]
    for p, label in (('recency', 'Recency (= `latest_buy`)'), ('lr', 'Logistic regression')):
        rows.append(f'| {label} | ' + ' | '.join(f"{t['macro_all_warm'][p][f]:.4f}" for f in fills) + ' |')
    return '\n'.join(rows)


TABLES = {'demo': demo_table, 'test': test_table, 'paired': paired_table, 'team': team_table}


def render(md_text):
    md_text = re.sub(r'\{\{table:(\w+)\}\}', lambda m: TABLES[m.group(1)](), md_text)
    return re.sub(r'\{\{(\w+):([^|}]+)(?:\|([^}]+))?\}\}',
                  lambda m: fmt(lookup(m.group(1), m.group(2)), m.group(3) or '.4f'), md_text)


CSS = """
@page { size: A4; }
body { font-family: 'Times New Roman', Times, serif; font-size: 9.4pt; line-height: 1.17; color: #111; }
h1 { font-size: 14pt; text-align: center; margin: 0 0 5px; line-height: 1.18; }
.meta { text-align: center; font-style: italic; font-size: 9pt; margin-bottom: 8px; }
h2 { font-size: 11pt; margin: 9px 0 3px; color: #1f3b63; border-bottom: 1px solid #c9d3e0; }
h3 { font-size: 9.8pt; margin: 7px 0 2px; break-after: avoid; }
p { margin: 2px 0 4px; text-align: justify; }
ul, ol { margin: 2px 0 4px; padding-left: 16px; }
li { margin: 1px 0; }
blockquote { margin: 3px 12px; padding: 2px 8px; border-left: 3px solid #1f3b63; background: #f2f4f7; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.2pt; background: #f2f4f7; padding: 0 2px; }
table { border-collapse: collapse; width: 100%; font-size: 8.2pt; margin: 3px 0 5px; }
tr, .keep, figure { break-inside: avoid; }
th, td { border: 1px solid #8fa3bf; padding: 1px 4px; text-align: left; vertical-align: top; }
th { background: #dde6f2; }
figure { margin: 4px 0 6px; text-align: center; }
figure img { width: 100%; }
figcaption { font-size: 8.4pt; text-align: justify; }
.todo { background: #fff3b0; border: 1px solid #e0b000; padding: 3px 6px; margin: 4px 0; }
.draft { background: #fde2e1; border: 1px solid #d9534f; padding: 3px 6px; margin: 0 0 6px;
         text-align: center; font-size: 8.6pt; }
"""


def main():
    md_text = render((HERE / 'report.md').read_text(encoding='utf-8'))
    body = markdown.markdown(md_text, extensions=['tables', 'fenced_code', 'md_in_html', 'attr_list'])
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Session 3 report — Aleksei Kosychev</title><style>{CSS}</style></head>
<body>{body}</body></html>"""
    html_path = HERE / 'report.html'
    html_path.write_text(html, encoding='utf-8')
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='chrome')
        page = browser.new_page()
        page.goto(html_path.as_uri(), wait_until='networkidle')
        page.pdf(path=str(OUT_PDF), format='A4', print_background=True,
                 display_header_footer=True, header_template='<span></span>',
                 footer_template='<div style="font-size:8px;width:100%;text-align:center">'
                                 '<span class="pageNumber"></span> / <span class="totalPages"></span></div>',
                 margin={'top': '15mm', 'bottom': '15mm', 'left': '16mm', 'right': '16mm'})
        browser.close()
    print(f'Saved {OUT_PDF}')


if __name__ == '__main__':
    main()
