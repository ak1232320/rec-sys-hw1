"""Render the Session 3 report from evidence/ -> report/report.html and the PDF.

Run (from hw-module-2-3/patrushev):  python report/build_report.py [--pdf] [--commit <sha>]
Every number comes from evidence/*.json (written by src/evaluate.py, src/diagnose.py, src/run_llm.py,
src/build_windows.py) or from the team's committed files read by those scripts.
"""
from __future__ import annotations

import argparse
import html
import json
import pathlib
import subprocess
from decimal import ROUND_HALF_UP, Decimal

ROOT = pathlib.Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence'
REP = ROOT / 'report'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
PDF_NAME = 'patrushev_konstantin_session3_report.pdf'
REPO = 'https://github.com/ak1232320/rec-sys-hw1'
COURSE_RANKER = {'published': (0.0201, 0.1827, 22), 'starchenko': (0.0201, 0.1827, 23)}   # HW2_RESULTS.md; [12]
COURSE_ENCODER = {'published': (0.0254, 0.2306)}                                         # HW2_RESULTS.md


def j(name):
    return json.loads((EV / name).read_text(encoding='utf-8'))


def rnd(x, d):
    if x is None:                       # a statistic with no cases (e.g. no swaps) is shown as a dash
        return '&ndash;'
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


f4 = lambda x: rnd(x, 4)
f2 = lambda x: rnd(x, 2)
sg = lambda x: ('+' if x >= 0 else '&minus;') + rnd(abs(x), 4)
n0 = lambda x: f'{int(x):,}'
pct = lambda a, b: '&ndash;' if a is None else rnd(100 * a / b, 0) + '%'
esc = lambda s: html.escape(str(s))
mark = lambda t: f'<span class="todo">{esc(t)}</span>' if str(t).startswith('[') else esc(t)

NAMES = {'popularity': 'Popularity', 'cbf': 'CBF', 'latest_buy': 'Latest buy', 'latest_buy_or_sell': 'Latest buy or sell',
         'pop_fill': 'pop_fill (= Latest buy)', 'llm_blend': 'llm_blend: LLM-encoder fill [11]', 'e5_blend': 'e5_blend: mE5 fill [11]',
         'R_pop': 'R_pop: ranker on popularity list', 'R_llm': '<b>R_llm: ranker on llm_blend list (main)</b>',
         'R_e5': 'R_e5: ranker on e5_blend list', 'R_llm_blind': 'R_llm_blind: R_llm without history (ablation)'}


def ci(p):
    lo, hi = p['ci95_customer_bootstrap']
    return f"[{sg(lo)}, {sg(hi)}]"


num_g = lambda x: '&ndash;' if x is None else f'{x:g}'      # medians: 16.0 -> 16, 15.5 -> 15.5


def ranges(ids):
    """['C11', 'C12', 'C13', 'C19', 'C20'] -> 'C11-C13, C19, C20' (runs of consecutive ascending ids)."""
    nums = [int(i[1:]) for i in ids]
    parts, start = [], 0
    for k in range(1, len(nums) + 1):
        if k == len(nums) or nums[k] != nums[k - 1] + 1:
            run = nums[start:k]
            parts.append(f'C{run[0]}&ndash;C{run[-1]}' if len(run) > 2 else ', '.join(f'C{x}' for x in run))
            start = k
    return ', '.join(parts) if parts else '(no usable id)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf', action='store_true')
    ap.add_argument('--commit', default='[commit]')
    args = ap.parse_args()
    demo, test = j('eval_demo.json'), j('eval_test.json')
    dd, dt = j('diagnose_demo.json'), j('diagnose_test.json')
    meta_demo, meta_test = j('run_meta_demo.json'), j('run_meta_test.json')
    wt = j('windows_test.json')
    team = j('team_p.json')
    lit = j('literature.json')
    num = {r['key']: n for n, r in enumerate(lit['references'], 1)}
    assert (num['kosychev3'], num['starchenko3']) == (11, 12), 'NAMES and the table captions cite [11] and [12] literally'
    c = lambda *ks: '[' + '], ['.join(str(num[k]) for k in ks) + ']'
    refs = ''.join(f"<p>[{num[r['key']]}] {r['ieee']}</p>" for r in lit['references'])
    M, P, D = test['macro'], test['paired_labelled'], dt['arms']
    DM = demo['metrics']
    cnt = test['counts']
    gen = dict(meta_test['arms'])                       # M5 runs; R_e5 on the test cutoffs ran on the A100
    # the A100 run of R_e5 resumed once after a CUDA out-of-memory error, so its time is summed from the answers file
    e5 = [json.loads(x) for x in (ROOT / 'outputs' / 'answers_test_R_e5.jsonl').read_text(encoding='utf-8').splitlines() if x]
    gen['R_e5'] = {'windows': len(e5), 'generation_seconds': sum(r['seconds_share'] for r in e5), 'where': 'A100'}
    T = prose(test, demo, dt, dd, meta_test, team, c)

    # ---- Table 1: teaching sample
    rows1 = []
    for k in ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell'):
        rows1.append((NAMES[k], DM[k], '&ndash;', '&ndash;'))
    rows1.append((f"Course LLMRank {c('course')} (published; Starchenko&rsquo;s re-run {c('starchenko3')})",
                  {'users': 100, 'nonempty_truth_users': 11, 'ndcg_at_10': COURSE_RANKER['published'][0],
                   'ndcg_at_10_nonempty': COURSE_RANKER['published'][1]}, '&ndash;',
                  f"{COURSE_RANKER['published'][2]} / {COURSE_RANKER['starchenko'][2]} invalid"))
    rows1.append((f"Course LLM-Rec encoder {c('course')} (published)", {'users': 100, 'nonempty_truth_users': 11,
                  'ndcg_at_10': COURSE_ENCODER['published'][0], 'ndcg_at_10_nonempty': COURSE_ENCODER['published'][1]},
                  '&ndash;', '&ndash;'))
    for k in ('llm_blend', 'e5_blend', 'R_pop', 'R_llm', 'R_e5', 'R_llm_blind'):
        st = demo['answer_status'].get(k)
        fail = f"{st.get('repaired', 0)} rep. / {st.get('fallback', 0)} fb." if st else '&ndash;'
        sec = f"{rnd(meta_demo['arms'][k]['generation_seconds'], 0)} s" if k in meta_demo['arms'] else '&ndash;'
        rows1.append((NAMES[k], DM[k], sec, fail))
    t1 = ''.join(f"<tr><td>{name}</td><td class=n>{m['users']}</td><td class=n>{m['nonempty_truth_users']}</td>"
                 f"<td class=n>{f4(m['ndcg_at_10'])}</td><td class=n>{f4(m['ndcg_at_10_nonempty'])}</td>"
                 f"<td class=n>{sec}</td><td class=n>{fail}</td></tr>" for name, m, sec, fail in rows1)

    # ---- Table 2: development test cutoffs
    rows2 = ['popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell', 'llm_blend', 'e5_blend', 'R_pop', 'R_llm', 'R_e5',
             'R_llm_blind']
    t2 = ''.join(f"<tr><td>{NAMES[a]}</td><td class=n>{f4(M[a]['all_warm'])}</td><td class=n>{f4(M[a]['labelled'])}</td>"
                 f"<td class=n>{f4(M[a]['with_new'])}</td>"
                 f"<td class=n>{(n0(gen[a]['generation_seconds']) + ' s' + (' (A100)' if gen[a].get('where') else '')) if a in gen else '&ndash;'}</td></tr>"
                 for a in rows2)
    # ---- Table 3: paired differences
    pairs = [('R_llm-llm_blend', 'Ranker on the LLM-encoder list (main)'), ('R_pop-pop_fill', 'Ranker on the popularity list'),
             ('R_e5-e5_blend', 'Ranker on the mE5 list (A100)'), ('R_llm-R_llm_blind', 'History in the prompt (ablation)'),
             ('R_llm_blind-llm_blend', 'Ranker without history'), ('llm_blend-pop_fill', 'LLM encoder, no ranker [11]'),
             ('e5_blend-pop_fill', 'mE5 encoder, no ranker [11]'), ('R_llm-pop_fill', 'Encoder + ranker vs Latest buy'),
             ('R_llm_strict-llm_blend', 'Main, strict output policy')]
    t3 = ''.join(f"<tr><td>{lab}</td><td><code>{esc(k.replace('-', ' &minus; ')).replace('&amp;minus;', '&minus;')}</code></td>"
                 f"<td class=n>{sg(P[k]['mean_diff'])}</td><td class=n>{ci(P[k])}</td>"
                 f"<td class=n>{P[k]['better']} / {P[k]['worse']}</td></tr>" for k, lab in pairs)
    # ---- Table 4: failure analysis
    arms4 = ('R_pop', 'R_llm', 'R_e5', 'R_llm_blind')
    t4 = ''.join(
        f"<tr><td>{a}{' (A100)' if a == 'R_e5' else ''}</td><td class=n>{D[a]['status'].get('valid', 0)} / {D[a]['status'].get('repaired', 0)} / {D[a]['status'].get('fallback', 0)}</td>"
        f"<td class=n>{pct(D[a]['fill_identical_to_control'], D[a]['windows_with_free_slot'])}</td>"
        f"<td class=n>{D[a]['fill_assets_swapped']}</td><td class=n>{f2(D[a]['kendall_tau_to_initial_mean'])}</td>"
        f"<td class=n>{pct(D[a]['picked_within_initial_slots_share'], 1)}</td>"
        f"<td class=n>{num_g(D[a]['swapped_in']['pop_rank_median'])} / {num_g(D[a]['swapped_out']['pop_rank_median'])}</td>"
        f"<td class=n>{pct(D[a]['swapped_in']['share_matching_history_subcategory_or_sector'], 1)} / "
        f"{pct(D[a]['swapped_out']['share_matching_history_subcategory_or_sector'], 1)}</td>"
        f"<td class=n>{D[a]['new_purchases_gained_vs_control']} / {D[a]['new_purchases_lost_vs_control']}</td></tr>"
        for a in arms4)
    # ---- Table 6: example windows (the hand-worked gain, then the rule-chosen loss and copy from diagnose_test.json)
    hc, ex = j('hand_check.json'), dt['examples_R_llm']
    (h_isin, h_pos), = hc['relevant_position_in_shortlist'].items()
    cases = [('Gain (hand-worked, 4.4)', hc['key'], hc['free'], len(hc['prefix']), [h_pos], hc['llm_picked_ids'],
              hc['ndcg_at_10']['llm_blend'], hc['ndcg_at_10']['R_llm'])]
    for kind, label in (('loss', 'Loss'), ('missed', 'Copy, purchase in tail')):
        if kind in ex:
            e = ex[kind]
            cases.append((label, e['key'], e['free'], e['past_assets'], e['new_purchase_shortlist_positions'], e['picked'],
                          e['ndcg_llm_blend'], e['ndcg_R_llm']))
    t6 = ''.join(f"<tr><td>{lab}</td><td><code>{esc(k.split('|')[0])} / {esc(k.split('|')[1][:8])}</code></td><td class=n>{fr}</td>"
                 f"<td class=n>{npast}</td><td class=n>{', '.join(f'C{p}' for p in poss)}</td><td>{ranges(ids)}</td>"
                 f"<td class=n>{f4(n_ctrl)} &rarr; {f4(n_arm)}</td></tr>"
                 for lab, k, fr, npast, poss, ids, n_ctrl, n_arm in cases)

    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Session 3 Report &mdash; an LLM fill ranker on FAR-Trans</title>
<style>
 a {{ color:#000; text-decoration:none; }} @page {{ size:A4; margin:12mm 13mm; }}
 body {{ font-family:"Times New Roman","Liberation Serif",serif; font-size:9.6pt; line-height:1.22; margin:0; }}
 h1 {{ font-size:13.5pt; text-align:center; margin:0 0 4pt; line-height:1.2; }}
 .meta {{ text-align:center; font-size:9pt; margin-bottom:5pt; }}
 h2 {{ font-size:10.2pt; margin:5pt 0 2pt; text-transform:uppercase; letter-spacing:.3pt; break-after:avoid; }}
 h3 {{ font-size:9.7pt; margin:3.5pt 0 1.5pt; font-style:italic; font-weight:normal; break-after:avoid; }}
 p {{ margin:0 0 2.8pt; text-align:justify; }} ul {{ margin:0 0 2.8pt; padding-left:14pt; }} li {{ margin-bottom:.8pt; text-align:justify; }}
 .abstract {{ font-size:9.1pt; margin:0 5mm 3pt; }}
 code, pre {{ font-family:"DejaVu Sans Mono","Menlo",monospace; font-size:7.5pt; }}
 pre {{ border:1px solid #000; padding:3pt 5pt; margin:2pt 0 3pt; white-space:pre-wrap; }}
 table {{ border-collapse:collapse; margin:2pt auto 1.5pt; font-size:8.1pt; }}
 th, td {{ border-top:1px solid #000; border-bottom:1px solid #000; padding:1pt 3.2pt; text-align:left; vertical-align:top; }}
 td.n, th.n {{ text-align:right; white-space:nowrap; }} .cap {{ font-size:8pt; text-align:center; margin:1pt 0 4pt; }}
 .refs p {{ text-align:left; padding-left:18pt; text-indent:-18pt; font-size:8.3pt; margin-bottom:1.5pt; }}
 .avoid {{ break-inside:avoid; }} .todo {{ background:#fff3a8; }} .nw {{ white-space:nowrap; }}
</style></head><body>
<h1>{T['title']}</h1>
<div class="meta">Student: Konstantin Patrushev &nbsp;&nbsp; Team: {esc(team['name'])} ({esc(team['members'])}) &nbsp;&nbsp; Email: kapatrushev@edu.hse.ru &nbsp;&nbsp; <span class=nw>Date: 2026-12-02</span><br>
Repository: <a href="{REPO}">{REPO}</a>, branch <code>patrushev/session3</code>, folder <code>hw-module-2-3/patrushev</code> &nbsp;&nbsp; <span class=nw>Experiment commit: <code>{esc(args.commit)}</code></span><br>
LLM4Rec project, Session 3 / Homework 3 &mdash; Test Your Project Idea &nbsp;&middot;&nbsp; Track: Hybrid; this homework modifies the <b>Ranker</b> (encoder reused from {c('kosychev3')}) &nbsp;&middot;&nbsp; development results, not benchmark scores</div>

<h2>Abstract</h2>
<p class="abstract">{T['abstract']}</p>

<h2>1. Introduction</h2>
{T['intro']}

<h2>2. Related Work</h2>
{T['related']}

<h2>3. Method</h2>
{T['method']}
<div class="avoid"><table>
<tr><th>Arm</th><th>Shortlist (initial order)</th><th>Ranker</th><th>Role</th></tr>
<tr><td>pop_fill</td><td>popularity</td><td>&ndash;</td><td>control (= Latest buy)</td></tr>
<tr><td>llm_blend / e5_blend</td><td>Kosychev&rsquo;s LLM-encoder / mE5 fill [11]</td><td>&ndash;</td><td>encoder only; controls</td></tr>
<tr><td>R_pop</td><td>popularity</td><td>Qwen3-1.7B</td><td>ranker only</td></tr>
<tr><td><b>R_llm</b></td><td>llm_blend</td><td>Qwen3-1.7B</td><td><b>main: encoder + ranker</b></td></tr>
<tr><td>R_e5</td><td>e5_blend</td><td>Qwen3-1.7B</td><td>ranker on the team&rsquo;s best fill</td></tr>
<tr><td>R_llm_blind</td><td>llm_blend</td><td>Qwen3-1.7B, no history</td><td>ablation</td></tr></table>
<p class="cap">Table 1. Arms. Every arm keeps the Latest-buy prefix; only the F = 10 &minus; |prefix| free slots differ.</p></div>
{T['protocol']}

<h2>4. Experiments</h2>
<h3>4.1 HW2 teaching setup: 100 users, cutoff 2021-06-01, 30 days</h3>
<div class="avoid"><table>
<tr><th>Method</th><th class=n>Users</th><th class=n>With purchases</th><th class=n>nDCG@10 all</th><th class=n>nDCG@10 nonempty</th>
<th class=n>Generation</th><th class=n>Repaired / fallback</th></tr>{t1}</table>
<p class="cap">Table 2. Teaching sample (<code>eval_demo.json</code>). Generation: wall-clock LLM time for the {demo['answer_status']['R_llm'].get('valid', 0) + demo['answer_status']['R_llm'].get('repaired', 0) + demo['answer_status']['R_llm'].get('fallback', 0)} users
with a free slot (model load {meta_demo['model_load_seconds']} s, preparation in Section 3). Repaired and fallback answers stay in the scores.</p></div>
{T['demo_text']}
<h3>4.2 Development: Kosychev&rsquo;s six test cutoffs, all warm users</h3>
<div class="avoid"><table>
<tr><th>Method</th><th class=n>All warm</th><th class=n>Labelled</th><th class=n>With new purchase</th><th class=n>Generation</th></tr>{t2}</table>
<p class="cap">Table 3. Macro mean nDCG@10 over 2021-06-01 &hellip; 2022-09-01 ({n0(cnt['warm_user_windows'])} warm user-windows,
{n0(cnt['labelled_windows'])} labelled, {n0(cnt['with_new'])} with a new-to-user purchase; <code>eval_test.json</code>). Generation: LLM time
for the {n0(cnt['with_free_slot'])} labelled windows with a free slot. The course&rsquo;s encoder and its original-text control reach 0.0430 and
0.0424 here [11].</p></div>
<div class="avoid"><table>
<tr><th>Comparison</th><th>Difference</th><th class=n>Mean</th><th class=n>95% CI (customers)</th><th class=n>Better / worse</th></tr>{t3}</table>
<p class="cap">Table 4. Paired differences of nDCG@10 on the {n0(cnt['labelled_windows'])} labelled test windows ({n0(cnt['customers'])} customers;
bootstrap over customers, 2,000 resamples, as in [11]).</p></div>
{T['test_text']}
<h3>4.3 Failure analysis</h3>
<div class="avoid"><table>
<tr><th>Arm</th><th class=n>Valid / rep. / fb.</th><th class=n>Fill = control</th><th class=n>Swapped</th><th class=n>&tau; to initial</th>
<th class=n>Picks in first F</th><th class=n>Pop. rank in / out</th><th class=n>History match in / out</th><th class=n>New gained / lost</th></tr>{t4}</table>
<p class="cap">Table 5. Test windows with a free slot (<code>diagnose_test.json</code>). &tau;: Kendall&rsquo;s tau between the picked order and the shortlist
order. Pop. rank: median popularity rank of assets the LLM swaps in / out. History match: share of those assets that share a subcategory or
sector with a past asset. New gained / lost: new-to-user purchases moved into / out of the Top-10 against the control.</p></div>
<div class="avoid"><table>
<tr><th>Case</th><th>Cutoff / customer</th><th class=n>F</th><th class=n>Past assets</th><th class=n>New purchase at</th><th>LLM answer</th>
<th class=n>nDCG@10 llm_blend &rarr; R_llm</th></tr>{t6}</table>
<p class="cap">Table 6. Example windows of R_llm against llm_blend: the hand-worked window, then the first loss and the first valid answer
that copies the initial order although a new purchase sits in the shortlist tail (in key order; <code>diagnose_test.json</code>).
&ldquo;New purchase at&rdquo;: its position in the 20-asset shortlist.</p></div>
{T['failure_text']}
<h3>4.4 Checks</h3>
{T['checks_text']}

<h2>5. Discussion</h2>
{T['discussion']}
<p><b>Team discussion and individual contribution.</b> {esc(team['documented'])} {mark(team['todo'])}</p>
<ul><li><b>My work:</b> {esc(team['mine'])}</li><li><b>Shared:</b> {esc(team['shared'])}</li></ul>
{T['threats']}

<h2>6. AI Usage Disclosure</h2>
<p><b>Tools.</b> Claude Code 2.1.333 (VS Code extension) with Claude Opus 5.5, one session. <b>Use.</b> The AI read the HW3 statement, the
course code and my teammates&rsquo; reports and code, reproduced Kosychev&rsquo;s main run, wrote all code in <code>hw-module-2-3/patrushev</code>,
ran the pilot, the generation (on the M5, and for R_e5 and the hardware check on an A100 server), the evaluation and the tests, and
drafted this report; every number is rendered from <code>evidence/</code>.
<b>My decisions.</b> Continue the team&rsquo;s order of work and evaluate on Kosychev&rsquo;s protocol; run the model locally, and move
the last arm, R_e5, to an A100 server to save time.
<b>What I personally verified.</b> {mark(team['verified'])} <b>Trusted without verification.</b> {mark(team['trusted'])}
<b>Session log.</b> <code>patrushev_konstantin_session3_session.jsonl</code>: the unmodified session lines from the start of this homework
(the same session earlier holds HW7 and HW8), with a JSON wrapper as a fallback upload.</p>

<h2>References</h2><div class="refs">{refs}</div>
</body></html>"""
    REP.mkdir(exist_ok=True)
    (REP / 'report.html').write_text(doc, encoding='utf-8')
    print('report.html written')
    if args.pdf:
        subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer',
                        f'--print-to-pdf={REP / PDF_NAME}', (REP / 'report.html').as_uri()], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print('pdf:', REP / PDF_NAME)


def prose(test, demo, dt, dd, meta, team, c):
    """Report text. Static parts first; result-dependent sentences take their numbers from the evidence."""
    out = {}
    wt = j('windows_test.json')
    prep = sum(b['preparation_seconds'] for b in wt['blocks'])
    M, P, D, H = test['macro'], test['paired_labelled'], dt['arms'], dt['headroom_exploratory']
    DM, cnt, chk, lr = demo['metrics'], test['counts'], test['checks_vs_kosychev'], test['team_lr_prefix']
    hc = j('hand_check.json')
    pd = lambda k: f"{sg(P[k]['mean_diff'])} {ci(P[k])}"
    share = lambda a, key: pct(D[a][key], D[a]['windows_with_free_slot'])
    out['intro'] = f"""<p><b>Problem.</b> Each evaluated FAR-Trans customer {c('fartrans', 'dataset')} gets a Top-10 list of assets, scored by
binary nDCG@10 against the purchases of the next 30 days under the course protocol {c('course')}. The provided Latest-buy list is a
<i>prefix</i> of the customer&rsquo;s own past assets, most recent first, followed by a <i>fill</i> of the most popular assets the customer never
bought. Most future purchases repeat an earlier buy (61% for warm customers at 2021-06-01 in my Session 1 profile), so the prefix carries most
of the score and only the fill can reach a new asset.</p>
<p><b>Track and what changed since HW2.</b> My Session 1 question is a Hybrid: an LLM encoder proposes never-bought candidates and an LLM
ranker orders them. In HW2 the ranker ordered past and new assets together and lost to Latest buy because it dropped past assets that
customers buy again. In Session 3 my teammates settled the two halves of that design: a popularity prior makes the LLM-embedding fill safe,
but a non-LLM encoder fills better {c('kosychev3')}; and the same LLM reorders past assets by their listing order, not by the facts
{c('starchenko3')}. Following the team&rsquo;s order of work, I keep the prefix fixed and test the remaining piece: the LLM as a
<b>ranker of the fill only</b>, on top of the encoder shortlists.</p>
<p><b>Question.</b> Does a zero-shot Qwen3-1.7B ranker that reads a warm customer&rsquo;s dated purchase history, reranking a shortlist of 20
never-bought assets into the free slots behind the unchanged Latest-buy prefix, improve nDCG@10 on the next 30 days&rsquo; purchases over the
shortlist&rsquo;s own order, for warm FAR-Trans customers? <b>Contributions:</b> (i) the fill ranker evaluated on the team&rsquo;s development
protocol (six test cutoffs, all warm users), with the encoder and ranker contributions separated; (ii) an ablation that removes the
customer&rsquo;s history from the prompt; (iii) a failure analysis of what the ranker changes; (iv) the team-pipeline number with the
logistic-regression (LR) prefix.</p>"""
    out['related'] = f"""<p>LLMRank {c('llmrank')} showed that LLMs can rank recommendation candidates zero-shot but are sensitive to the order in
which candidates are presented and to their popularity; the course adapted it to rerank 50 CBF candidates {c('course')}, where it equals
its candidate-order control (0.0201) with 22 of 100 answers invalid. Repeat purchases carry much of next-item accuracy {c('li23')}, and
LLM scores of repurchase candidates lose to supervised rankers {c('cao26')}. On FAR-Trans, FLARKO fine-tunes Qwen3 models to generate
assets {c('flarko')}; I found no FAR-Trans study of a zero-shot LLM that ranks only the new-asset slots. Inside the team, Kosychev
{c('kosychev3')} tunes a popularity-aware fill in the Qwen3-Embedding {c('qwen3emb')} and mE5 {c('me5')} spaces, and Starchenko
{c('starchenko3')} shows that Qwen3-1.7B {c('qwen3')} copies the listing order when it reorders past assets. The nearest prior work is
therefore the course LLMRank and Starchenko&rsquo;s test; my ranker differs in what it ranks (only never-bought assets, behind a fixed prefix)
and in its candidates (the encoder shortlists of {c('kosychev3')}).</p>"""
    out['method'] = f"""<p><b>Pipeline.</b> history &rarr; Latest-buy prefix (unchanged) &rarr; shortlist = the first 20 never-bought eligible assets of a
source order &rarr; the LLM picks and orders F = 10 &minus; |prefix| of them &rarr; Top-10 &rarr; the starter&rsquo;s nDCG@10. Source orders:
popularity, or Kosychev&rsquo;s fill score cos(profile, v<sub>i</sub>) + &lambda;&middot;log(1 + buyers<sub>i</sub>) in the Qwen3-Embedding-0.6B
(LLM encoder) or mE5-base space, with his &lambda;* = 0.75 and 0.03 tuned on three earlier cutoffs and his vectors and code reused unchanged
{c('kosychev3')}. The control of each ranked arm is the same shortlist in its initial order, i.e. its first F items: Latest buy for
popularity, Kosychev&rsquo;s <code>llm_blend</code> and <code>e5_blend</code> fills for the two spaces (Table 1). Encoder contribution =
llm_blend &minus; pop_fill; ranker contribution = R &minus; its control; history contribution = R_llm &minus; R_llm_blind.</p>
<p><b>Ranker.</b> Qwen/Qwen3-1.7B at the course revision <code>70d244cc</code> {c('qwen3')}, zero-shot, greedy, thinking off, at most 96
new tokens; mlx-lm 0.32.2 and mlx 0.32.5 with the published bfloat16 weights on a fanless MacBook Air (Apple M5, 24 GB), batches of 32
prompts; times are wall-clock and show scale, not speed. <b>Deviation from the protocol:</b> to save time, R_e5&rsquo;s test answers were
generated on an NVIDIA A100 (80 GB) with MLX&rsquo;s CUDA backend, with the same versions, prompts, code path and batches; Section 4.4
sizes what the hardware changes. The prompt lists
the customer&rsquo;s past assets, most recent first (name, category, subcategory, sector, industry, market, Buy count, last Buy and last Sell
dates, all before the cutoff), then candidates C1&ndash;C20 in the shortlist order with the same facts and the as-of number of earlier
buyers, and asks for the F most likely candidates as a JSON array of ids. No profile, price, amount or label enters the prompt.
<b>Output policy:</b> <i>valid</i> = a JSON array of F distinct known ids; <i>repaired</i> = ids read from objects such as
<code>[{{"C1": 1}}]</code>, unknown or duplicate ids dropped, missing slots completed from the initial order; <i>fallback</i> = no usable
id, so the initial order. Every case stays in the scores; a strict variant (repaired treated as fallback) is reported. The ablation
deletes the history block and keeps everything else.</p>"""
    out['protocol'] = f"""<p><b>Evaluation sets and fairness.</b> (1) The HW2 teaching sample: the starter&rsquo;s first 100 warm users at 2021-06-01
(protocol hash <code>50efd4ae&hellip;</code>, as in HW2). (2) Development: Kosychev&rsquo;s six test cutoffs 2021-06-01 &hellip; 2022-09-01 with all
warm as-of users of the starter ({n0(test['counts']['warm_user_windows'])} user-windows; every protocol hash equals his). No user is selected by
future purchases or by scores. An unlabelled window scores 0 under every list, so lists, and LLM calls, are produced only for the
{n0(test['counts']['with_free_slot'])} labelled windows with a free slot, and all-warm means divide by the warm count. This is exact for every
metric; invalid-output rates are therefore measured on labelled windows and on all 91 teaching users with a free slot. Arms, prompt, output
policy, sets and analysis were fixed in <code>evidence/preregistration.md</code> (commit <code>4bf8d34</code>) after a pilot on the tune
cutoff 2021-03-01 and before any test generation; the two deviations are R_e5&rsquo;s hardware (above) and the exploratory headroom
analysis (Section 4.3). <b>Metrics:</b> macro mean over the cutoffs of mean nDCG@10 over all warm users (primary),
over labelled windows and over windows with a new-to-user purchase, and paired differences with a customer-bootstrap 95% interval.
<b>Preparation vs generation:</b> the embedding vectors were computed once on Kaggle in HW2 {c('kosychev3')}; building the six test
cutoffs&rsquo; inputs took {rnd(prep, 0)} s on the M5 CPU and loading the model {meta['model_load_seconds']} s; LLM generation time is in
Tables 2&ndash;3. <b>Team pipeline:</b> Starchenko&rsquo;s logistic-regression (LR) prefix {c('starchenko3')} reorders the same past assets,
so prefix and fill effects add exactly {c('kosychev3')}: LR + X = (LR + pop_fill) + (X &minus; pop_fill), with LR + pop_fill from the
team&rsquo;s file and LR + e5_blend there as a check.</p>"""

    # ---- result-dependent text: every number below is read from evidence/
    gain = H['llm']['oracle_reorder_all_warm'] - H['llm']['control_all_warm']
    e5a, bl, ab = D['R_e5'], D['R_llm_blind'], dt['ablation']
    out['title'] = ('Does an LLM help when it may only rank the new-asset slots? A development test of a zero-shot fill ranker on '
                    'FAR-Trans')
    out['abstract'] = (
        f"Warm FAR-Trans customers mostly re-buy assets they already hold, so the Latest-buy list scores through its prefix of past assets, "
        f"and only its free slots can reach a new asset. Continuing my team&rsquo;s Session 3 work, I keep that prefix fixed and change the "
        f"<b>ranker</b>: a zero-shot Qwen3-1.7B reads the customer&rsquo;s dated history and fills the free slots from a 20-asset shortlist "
        f"ordered by popularity or by Kosychev&rsquo;s popularity-aware LLM-embedding and mE5 fills. On his six test cutoffs "
        f"({n0(cnt['warm_user_windows'])} warm user-windows; development results) the ranker does not help. Paired over the labelled windows, "
        f"it changes nDCG@10 by {pd('R_llm-llm_blend')} on the LLM-encoder shortlist (main arm) and by {pd('R_pop-pop_fill')} on popularity, "
        f"but by {pd('R_e5-e5_blend')} on the team&rsquo;s best fill, mE5, where it loses {e5a['new_purchases_lost_vs_control']} new "
        f"purchases to gain {e5a['new_purchases_gained_vs_control']} (generated on an A100, Section 4.4). The gain over Latest buy stays the "
        f"encoder&rsquo;s ({pd('llm_blend-pop_fill')}). The model returns the initial order in {share('R_llm', 'fill_identical_to_control')} "
        f"of windows; when it departs, it often skips the whole head of the list, and a ranker that never sees the history swaps in "
        f"history-like assets at least as often. A perfect reordering of the same shortlist would add {sg(gain)} all-warm nDCG@10, so the "
        f"candidates leave room that this ranker does not use.")

    hd, ad = dd['headroom_exploratory']['llm'], dd['arms']['R_llm']
    out['demo_text'] = (
        f"<p>The four baselines reproduce the course&rsquo;s HW2 numbers, and the course LLMRank, which reranks 50 CBF candidates without a "
        f"fixed prefix, ends at its CBF control and below Latest buy. My arms keep the Latest-buy prefix and differ only in the fill, but only "
        f"{DM['latest_buy']['nonempty_truth_users']} of the 100 users buy anything in the window and only {hd['windows_with_new_purchase']} of "
        f"the {ad['windows_with_free_slot']} with a free slot buy a new asset. Every ranked arm therefore scores as its control except R_e5, "
        f"which loses one user ({sg(DM['R_e5']['ndcg_at_10'] - DM['e5_blend']['ndcg_at_10'])}), although the LLM changes "
        f"{ad['windows_with_free_slot'] - ad['fill_identical_to_control']} of the {ad['windows_with_free_slot']} R_llm fills. These are "
        f"anecdotes; the test cutoffs carry the comparison.</p>")

    out['test_text'] = (
        f"<p>The encoder half reproduces Kosychev&rsquo;s results (Section 4.4): over Latest buy, llm_blend adds {pd('llm_blend-pop_fill')} "
        f"and e5_blend {pd('e5_blend-pop_fill')} {c('kosychev3')}. The ranker half adds nothing on two shortlists and loses on the third. "
        f"R_llm &minus; llm_blend = {pd('R_llm-llm_blend')}, with {P['R_llm-llm_blend']['better']} windows better, "
        f"{P['R_llm-llm_blend']['worse']} worse and {n0(P['R_llm-llm_blend']['equal'])} unchanged, above its control in "
        f"{test['cutoffs_above_control']['R_llm']} of 6 cutoffs, and {pd('R_llm_strict-llm_blend')} under the strict output policy; "
        f"R_pop &minus; pop_fill = {pd('R_pop-pop_fill')}. On the mE5 shortlist R_e5 &minus; e5_blend = {pd('R_e5-e5_blend')} "
        f"({P['R_e5-e5_blend']['better']} better, {P['R_e5-e5_blend']['worse']} worse, above the control in "
        f"{test['cutoffs_above_control']['R_e5']} of 6 cutoffs; strict {pd('R_e5_strict-e5_blend')}), which erases the mE5 fill&rsquo;s gain "
        f"(R_e5 &minus; pop_fill = {pd('R_e5-pop_fill')}). Without the history the ranker falls below its control "
        f"(R_llm_blind &minus; llm_blend = {pd('R_llm_blind-llm_blend')}); with it, the main arm is {pd('R_llm-R_llm_blind')} above the "
        f"blind one, an interval that includes zero. With Starchenko&rsquo;s LR prefix the team pipeline scores "
        f"{f4(lr['lr_prefix_pop_fill'])} alone, {f4(lr['lr_prefix_e5_blend'])} with the mE5 fill, {f4(lr['lr_prefix_R_llm'])} with my main "
        f"arm and {f4(lr['lr_prefix_R_e5'])} with my ranker on the mE5 fill.</p>")

    a = D['R_llm']
    mc = a['most_common_answer']
    top_problem = max(a['problems'], key=a['problems'].get) if a['problems'] else 'none'
    out['failure_text'] = (
        f"<p><b>No-change cases dominate.</b> The R_llm fill equals llm_blend&rsquo;s in {share('R_llm', 'fill_identical_to_control')} of "
        f"the {n0(a['windows_with_free_slot'])} windows with a free slot; the most common answer, in {n0(mc['windows'])} windows, is "
        f"{mc['ids'][0]}&ndash;{mc['ids'][-1]} (F = {mc['free']}). <b>Departures are positional.</b> In "
        f"{n0(a['answers_skipping_all_initial_slots'])} windows the model skips all of the first F candidates, as in the hand-worked window "
        f"(Section 4.4; R_e5: {n0(e5a['answers_skipping_all_initial_slots'])}), and "
        f"{share('R_llm', 'windows_whose_answer_recurs_10_plus_times')} of windows get an answer that at least ten windows share verbatim "
        f"(Table 6 shows a loss where the tail comes first). <b>No sign that it uses the history.</b> Swapped-in assets are less popular than those they "
        f"replace (median rank {num_g(a['swapped_in']['pop_rank_median'])} vs {num_g(a['swapped_out']['pop_rank_median'])}) and match the "
        f"history&rsquo;s subcategory or sector more often ({pct(a['swapped_in']['share_matching_history_subcategory_or_sector'], 1)} vs "
        f"{pct(a['swapped_out']['share_matching_history_subcategory_or_sector'], 1)}), but the blind ranker, which never sees the history, "
        f"shows the same gap ({pct(bl['swapped_in']['share_matching_history_subcategory_or_sector'], 1)} vs "
        f"{pct(bl['swapped_out']['share_matching_history_subcategory_or_sector'], 1)}): the match reflects what sits in the shortlist tail. "
        f"Without the history the model departs more often (fill unchanged in {share('R_llm_blind', 'fill_identical_to_control')} of "
        f"windows) and repeats only {ab['of_which_blind_makes_same_fill']} of R_llm&rsquo;s {n0(ab['R_llm_changed_vs_control'])} "
        f"departures. <b>Why R_e5 loses:</b> the mE5 head already holds history-like assets "
        f"({pct(e5a['swapped_out']['share_matching_history_subcategory_or_sector'], 1)} of the assets the LLM removes match the history); "
        f"the LLM replaces them by tail assets (median popularity rank {num_g(e5a['swapped_in']['pop_rank_median'])} vs "
        f"{num_g(e5a['swapped_out']['pop_rank_median'])}) and loses {e5a['new_purchases_lost_vs_control']} new purchases while gaining "
        f"{e5a['new_purchases_gained_vs_control']}; for R_llm gains and losses nearly cancel ({a['new_purchases_gained_vs_control']} / "
        f"{a['new_purchases_lost_vs_control']}). The ranked R_llm fills use {a['distinct_assets_in_fills']} distinct assets against "
        f"{a['distinct_assets_in_control_fills']} for the control. "
        f"<b>Invalid outputs:</b> R_llm repaired {n0(a['status'].get('repaired', 0))} answers (most often &lsquo;{top_problem}&rsquo;, "
        f"{n0(a['problems'].get(top_problem, 0))}) and fell back in {a['status'].get('fallback', 0)}; all stay in the scores, and the strict "
        f"policy changes little (Table 4). <b>Headroom</b> "
        f"(exploratory, not pre-registered): a perfect reordering of the llm_blend shortlist would raise the all-warm score from "
        f"{f4(H['llm']['control_all_warm'])} to {f4(H['llm']['oracle_reorder_all_warm'])}; of the "
        f"{n0(H['llm']['windows_with_new_purchase'])} windows with a new purchase, {n0(H['llm'].get('new_only_in_shortlist_tail', 0))} have it "
        f"in the shortlist tail, where only reordering can reach it, {n0(H['llm'].get('new_in_initial_slots', 0))} in the first F and "
        f"{n0(H['llm'].get('new_not_in_shortlist', 0))} outside the shortlist.</p>")

    macro_max = max(v for k, v in chk.items() if k.startswith('macro'))
    paired_max = max(v for k, v in chk.items() if k.startswith('paired'))
    b8 = dd['stability']['batch8_vs_batch32_a100']
    xh = j('cross_hardware.json')
    xl, xe = xh['R_llm'], xh['R_e5_m5_partial_vs_a100']
    xp = xl['paired_a100_minus_m5_labelled']
    raw, names = hc['raw_transactions'], hc['asset_names']
    show = lambda rs: '; '.join(f"{r['transactionType']} {r['ISIN']} ({esc(names.get(r['ISIN'], ''))}) on {r['timestamp']}" for r in rs)
    before = [r for r in raw if r['timestamp'] < hc['cutoff']]
    after = [r for r in raw if hc['cutoff'] <= r['timestamp'] < hc['window_end_exclusive']]
    (truth, pos), = hc['relevant_position_in_shortlist'].items()
    rank = hc['rank_of_relevant']['R_llm'][truth]
    out['checks_text'] = (
        f"<p>(1) All six protocol hashes {'equal' if chk['protocol_hashes_equal'] else 'DO NOT equal'} Kosychev&rsquo;s, and the macro scores "
        f"of the seven methods we share and his two paired intervals "
        f"{'equal his exactly' if max(macro_max, paired_max) == 0 else f'differ from his by at most {max(macro_max, paired_max):.0e}'}; "
        f"the additive LR + e5_blend matches the team file to {lr['check_lr_e5_blend_vs_team3']:.0e}. (2) In every window pop_fill equals "
        f"Latest buy and Kosychev&rsquo;s own fill function equals the prefix plus the first F shortlist items (asserted in code). (3) Ten unit "
        f"tests pass: parser cases, label-free inputs, only past dates and never-bought candidates in prompts, no history in the blind prompt, "
        f"and a truncation test (deleting every CSV row dated on or after the cutoff leaves the inputs identical). (4) <b>Batch size and "
        f"hardware</b> (<code>cross_hardware.json</code>): on the A100, batches of 8 instead of 32 keep the answer text in {b8['identical_text']} "
        f"of {b8['windows']} teaching-sample windows. On the test set the A100 reproduces {n0(xl['identical_text'])} of the "
        f"{n0(xl['windows'])} M5 answers of R_llm verbatim ({n0(xl['identical_picks'])} with the same picks) and scores "
        f"{f4(xl['all_warm_macro_a100'])} against {f4(xl['all_warm_macro_m5'])} (paired {sg(xp['mean_diff'])} {ci(xp)}); on the "
        f"{n0(xe['windows'])} R_e5 windows the M5 finished before it was stopped, {n0(xe['identical_text'])} answers are identical. "
        f"(5) <b>Hand-worked window</b> (<code>hand_check.json</code>, recomputed from the raw "
        f"CSV by a separate script): customer <code>{hc['customer']}</code> at {hc['cutoff']}. Before the cutoff: {show(before)}; in the 30 "
        f"days after it: {show(after)}, an asset new to the customer. The prefix has one asset, so F = {hc['free']}; the new asset is C{pos} "
        f"of the llm_blend shortlist, outside its first F, so llm_blend scores {f4(hc['ndcg_at_10']['llm_blend'])}. The LLM answered "
        f"{', '.join(hc['llm_picked_ids'])} and put it at rank {rank}: nDCG@10 = (1/log<sub>2</sub>{rank + 1})/1 = "
        f"{f4(hc['ndcg_at_10']['R_llm'])}. {mark(team['hand_check'])}</p>")

    out['discussion'] = (
        f"<p><b>Answer.</b> No, by the pre-declared reading. On the development cutoffs a zero-shot Qwen3-1.7B that may only reorder the "
        f"never-bought slots does not raise nDCG@10 over the shortlist&rsquo;s own order on any of the three shortlists, and on the best one, "
        f"mE5, it lowers it; what remains of the gain over Latest buy is the encoder&rsquo;s. The behaviour matches Starchenko&rsquo;s finding for "
        f"the prefix {c('starchenko3')} and the order sensitivity reported for LLMRank {c('llmrank')}: the model mostly returns the list as "
        f"given, its departures follow positions and recur across customers, and the history in the prompt mainly makes it copy more often. "
        f"Read across the three shortlists, a departure is about as likely to help as to hurt when the head of the list is generic "
        f"(popularity, LLM-encoder fill) and mostly hurts when the head already holds the right kind of asset (mE5). A perfect reordering of "
        f"the same shortlist would add {sg(gain)}, so the room exists, but this ranker does not use it. <b>For the team</b>, my results argue "
        f"against a zero-shot ranker in the final list: the LR prefix with the mE5 fill ({f4(lr['lr_prefix_e5_blend'])}) beats every "
        f"combination with it ({f4(lr['lr_prefix_R_llm'])} with my main arm, {f4(lr['lr_prefix_R_e5'])} on the mE5 fill). "
        f"<b>Unresolved:</b> whether permutation-averaged prompts {c('llmrank')}, a larger model or a ranker trained on the tune cutoffs can "
        f"use the headroom, and whether the final list keeps any LLM component.</p>")
    out['threats'] = (
        f"<p><b>Threats to validity.</b> Development results on one dataset: customers recur across the six cutoffs (the bootstrap resamples "
        f"customers), and &lambda;* was tuned by Kosychev on earlier cutoffs. One model, one prompt and greedy decoding were tested. Single "
        f"answers depend on the hardware and the batch (Section 4.4); R_e5 ran on the A100, so its loss mixes the ranker with the hardware, "
        f"but the same switch moves R_llm by only {sg(xp['mean_diff'])} {ci(xp)}, an order of magnitude less than R_e5&rsquo;s loss. The "
        f"course&rsquo;s transformers runs would differ again. The headroom holds for a 20-asset shortlist only, and invalid-output rates "
        f"come from labelled windows.</p>")
    return out


if __name__ == '__main__':
    main()
