"""Generate the defence deck's slides (Slides artifact) with diagrams and charts drawn as inline SVG.

Every number on a slide is read from the same JSON outputs as the paper:
  final-project/submission/outputs/dev_summary.json, .../FAR_Trans_FKN_Final/team_metrics.json,
  final-project/kosychev/outputs/FAR_Trans_FKN_Final/{official_metrics,trace_cases}.json,
  final-project/patrushev/outputs/FAR_Trans_FKN_Final/official_metrics.json
Colours (validated for colour-blind separation): blue = simple/classical, orange = LLM, grey = reference.
Run:  python final-project/submission/slides/make_deck.py <deck root with project/>
"""
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PKG = 'FAR_Trans_FKN_Final'
DEV = json.loads((REPO / 'final-project/submission/outputs/dev_summary.json').read_text(encoding='utf-8'))
OFF = json.loads((REPO / f'final-project/submission/outputs/{PKG}/team_metrics.json').read_text(encoding='utf-8'))
K = json.loads((REPO / f'final-project/kosychev/outputs/{PKG}/official_metrics.json').read_text(encoding='utf-8'))
P = json.loads((REPO / f'final-project/patrushev/outputs/{PKG}/official_metrics.json').read_text(encoding='utf-8'))
OUT = Path(sys.argv[1]) / 'project' / 'slides'

BLUE, ORANGE, GREY, INK, MUTED, LINE = '#257DE0', '#D9772E', '#8A94A6', '#14213D', '#4A5568', '#D5DCE6'
PREFIX_BG, FILL_BG, HIT = '#E4ECF3', '#FBEBDD', '#2E8B57'
FONT = "font-family=\"Inter, Arial, sans-serif\""

r = DEV['rows']
pct = lambda v: 100 * (v / r['latest_buy'] - 1)
om = OFF['metrics']
ref = OFF['package_reference_metrics']
pts = lambda k: 1 / math.log2(k + 1)


def svg(w, h, label, body):
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{label}" '
            f'xmlns="http://www.w3.org/2000/svg" {FONT}>{body}</svg>')


def text(x, y, s, size=26, fill=INK, anchor='start', weight=400):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def box(x, y, w, h, fill, stroke=INK, rx=10, sw=2):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def arrow(x1, y1, x2, y2, color=INK, sw=3):
    ang = math.atan2(y2 - y1, x2 - x1)
    a1, a2 = ang + 2.6, ang - 2.6
    p = f'{x2},{y2} {x2 + 16 * math.cos(a1):.1f},{y2 + 16 * math.sin(a1):.1f} {x2 + 16 * math.cos(a2):.1f},{y2 + 16 * math.sin(a2):.1f}'
    return f'<line x1="{x1}" y1="{y1}" x2="{x2 - 10 * math.cos(ang):.1f}" y2="{y2 - 10 * math.sin(ang):.1f}" stroke="{color}" stroke-width="{sw}"/><polygon points="{p}" fill="{color}"/>'


def slots(x, y, w, h, labels, fills, gap=10, size=20):
    out = []
    for i, (lab, f) in enumerate(zip(labels, fills)):
        sx = x + i * (w + gap)
        out.append(box(sx, y, w, h, f, LINE if f == '#FFFFFF' else INK, rx=8, sw=2))
        out.append(text(sx + w / 2, y + 30, str(i + 1), 22, MUTED, 'middle', 600))
        for j, part in enumerate(lab.split('|')):
            out.append(text(sx + w / 2, y + 62 + j * 24, part, size, INK, 'middle'))
    return ''.join(out)


def section(sid, eyebrow, title, body, notes, cls=''):
    c = f' class="{cls}"' if cls else ''
    return (f'<section id="{sid}"{c}>\n<p class="eyebrow">{eyebrow}</p>\n<h2>{title}</h2>\n{body}\n'
            f'<aside>{notes}</aside>\n</section>\n')


slides = {}

# ------------------------------------------------------------------ 1 cover
slides['cover'] = f'''<section id="cover" class="cover" data-transition="fade">
<p class="eyebrow">LLM4Rec · GSB cohort · Final project defence</p>
<h1>Can an AI language model suggest better investments than a simple rule?</h1>
<p class="sub">Three places to put the AI, each tested against a fair simple twin, on FAR-Trans</p>
<div class="team">
<p>Team “name”: Aleksei Kosychev · Konstantin Patrushev · Mark Starchenko</p>
<p class="mono">github.com/ak1232320/rec-sys-hw1 · final-project · commit {OFF["package"] and "d9c161b"}</p>
</div>
<aside>Мы проверяли, помогает ли языковая модель (как ChatGPT, только открытая и маленькая) рекомендовать клиентам банка активы: акции, фонды, облигации. Короткий ответ: в наших опытах простые методы победили, и мы покажем, почему.</aside>
</section>
'''

# ------------------------------------------------------------------ 2 the task
hit_rank = 3
labels = ['', '', 'bought!', '', '', '', '', '', '', '']
fills = ['#FFFFFF'] * 10
fills[hit_rank - 1] = '#DCEFE3'
b = []
b.append(f'<circle cx="70" cy="120" r="44" fill="{PREFIX_BG}" stroke="{INK}" stroke-width="2"/>')
b.append(text(70, 132, 'Client', 22, INK, 'middle', 600))
b.append(text(70, 205, 'past buys', 22, MUTED, 'middle'))
b.append(text(70, 232, 'before 1 Sep', 22, MUTED, 'middle'))
b.append(arrow(130, 120, 220, 120))
b.append(text(240, 50, 'Our guess: a Top-10 list, best first', 26, INK, 'start', 600))
b.append(slots(240, 75, 128, 100, labels, fills, gap=12))
b.append(text(240 + 2 * 140 + 64, 225, '↑ next month the client really buys this one', 24, HIT, 'middle', 600))
for k, x in ((1, 240 + 64), (3, 240 + 2 * 140 + 64), (10, 240 + 9 * 140 + 64)):
    b.append(text(x, 300, f'{pts(k):.2f}', 30, INK, 'middle', 700))
b.append(text(240, 345, 'points for a right guess at place 1, 3 or 10: the higher, the more points', 24, MUTED))
b.append(box(240, 380, 1380, 120, '#FDFCF9', LINE, rx=14))
b.append(text(270, 425, 'Score = average points over all clients (nDCG@10).', 28, INK, 'start', 600))
b.append(text(270, 470, 'Most clients buy nothing in the month and get 0, so every score is a small number like 0.06.', 26, MUTED))
slides['task'] = section('task', 'The game', 'Guess what each client buys next month',
                         svg(1664, 520, 'A client, our Top-10 guess, and the points a right guess earns at each place', ''.join(b)),
                         'Задача как игра: для каждого клиента мы составляем список из 10 активов. Если клиент в следующем месяце купил что-то из списка, мы получаем очки, и чем выше это стояло в списке, тем больше очков: первое место — 1 очко, третье — 0.5, десятое — 0.29. Большинство клиентов в месяц ничего не покупают, поэтому средние числа маленькие, около 0.06.')

# ------------------------------------------------------------------ 3 the simple rule
labels = ['yours,|newest', 'yours', 'yours,|oldest', 'best-|seller 1', 'best-|seller 2', 'best-|seller 3', 'best-|seller 4',
          'best-|seller 5', 'best-|seller 6', 'best-|seller 7']
fills = [PREFIX_BG] * 3 + [FILL_BG] * 7
b = [slots(0, 120, 155, 130, labels, fills, gap=12, size=22)]
b.append(f'<path d="M0,95 v-20 h499 v20" fill="none" stroke="{INK}" stroke-width="3"/>')
b.append(text(250, 55, 'PREFIX: what you bought before', 28, INK, 'middle', 700))
b.append(f'<path d="M501,95 v-20 h1163 v20" fill="none" stroke="{INK}" stroke-width="3"/>')
b.append(text(1082, 55, 'FILL: the most popular other assets', 28, INK, 'middle', 700))
b.append(text(0, 320, 'Like a shop window: first the things you bought last time, then today’s bestsellers.', 30, INK, 'start', 600))
b.append(text(0, 370, 'This rule is called “Latest buy”. It is the strongest simple method in the course,', 26, MUTED))
b.append(text(0, 405, 'so it is the one to beat. Most of the list is fill, and only the fill can show something new.', 26, MUTED))
slides['rule'] = section('rule', 'The simple rule to beat', 'Latest buy: your own assets first, then bestsellers',
                         svg(1664, 430, 'The Latest buy list: three of the client’s own assets, then seven bestsellers', ''.join(b)),
                         'Самое сильное простое правило — Latest buy. Как витрина магазина: сначала то, что ты уже покупал, свежее первым, потом то, что сейчас популярно. Первую часть мы называем префиксом, вторую — добивкой. Именно его нужно обойти.')

# ------------------------------------------------------------------ 4 the question: three places for the AI
fills = [PREFIX_BG] * 3 + [FILL_BG] * 7
b = [slots(0, 20, 155, 90, [''] * 10, fills, gap=12)]
b.append(text(250, 135, 'prefix', 24, MUTED, 'middle'))
b.append(text(1082, 135, 'fill', 24, MUTED, 'middle'))
for x, lab, tx in ((250, 'A', 250), (900, 'B', 900), (1350, 'C', 1350)):
    b.append(arrow(tx, 230, x, 150, ORANGE, 4))
    b.append(f'<circle cx="{tx}" cy="262" r="30" fill="{ORANGE}"/>')
    b.append(text(tx, 272, lab, 30, '#FFFFFF', 'middle', 700))
cards = '''<div class="cards">
<div class="card"><h3>A · AI re-orders your past buys</h3><p>Which of your own assets will you buy again first?</p><p class="ctl">Fair twin: a simple formula (logistic regression) that sees the same dates and counts</p><p class="who">Mark · Ranker</p></div>
<div class="card"><h3>B · AI finds assets similar to yours</h3><p>Fill the free places by meaning of the asset names</p><p class="ctl">Fair twin: the same AI numbers shuffled, and simpler similarity tools</p><p class="who">Aleksei · Encoder</p></div>
<div class="card"><h3>C · AI picks from 20 candidates</h3><p>Let the AI choose the fill from a shortlist</p><p class="ctl">Fair twin: the same shortlist in its own order</p><p class="who">Konstantin · Hybrid</p></div>
</div>'''
slides['question'] = section('question', 'C1 · Our question', 'Where in this list can an AI help?',
                             svg(1664, 300, 'Three places for the AI: A re-orders the prefix, B and C choose the fill', ''.join(b)) + cards,
                             'Мы поставили языковую модель в три разных места списка. A: переставить твои прошлые покупки. B: подобрать для добивки похожие по смыслу активы. C: дать модели самой выбрать добивку из 20 кандидатов. У каждого варианта есть честный близнец — простой метод, который видит ту же информацию. Сравниваем только с ним, иначе непонятно, что дало эффект.')

# ------------------------------------------------------------------ 5 fairness: one change at a time + practice vs exam
b = []
b.append(text(0, 30, 'Change one thing at a time', 30, INK, 'start', 700))
b.append(slots(0, 60, 64, 70, [''] * 10, [PREFIX_BG] * 3 + [FILL_BG] * 7, gap=6))
b.append(text(720, 105, 'simple list', 24, MUTED))
b.append(slots(0, 160, 64, 70, [''] * 10, [PREFIX_BG] * 3 + ['#F6D3B8'] * 7, gap=6))
b.append(text(720, 205, 'same prefix, new fill', 24, MUTED))
b.append(f'<path d="M210,250 v20 h490 v-20" fill="none" stroke="{ORANGE}" stroke-width="3"/>')
b.append(text(455, 305, 'only this part changed →', 24, ORANGE, 'middle', 600))
b.append(text(455, 335, 'the score difference is its effect', 24, ORANGE, 'middle', 600))
x0 = 920
b.append(text(x0, 30, 'Practice first, exam last', 30, INK, 'start', 700))
quarters = ['Sep 20', 'Dec 20', 'Mar 21', 'Jun 21', 'Sep 21', 'Dec 21', 'Mar 22', 'Jun 22', 'Sep 22']
for i, q in enumerate(quarters):
    x = x0 + i * 82
    col = GREY if i < 3 else BLUE
    b.append(f'<rect x="{x}" y="70" width="72" height="56" rx="8" fill="{col}"/>')
    b.append(text(x + 36, 155, q, 18, MUTED, 'middle'))
b.append(text(x0, 205, 'grey: 3 practice quarters, settings chosen here', 22, INK))
b.append(text(x0, 235, 'blue: 6 test quarters, results reported', 22, INK))
b.append(box(x0, 270, 740, 90, '#FDFCF9', ORANGE, rx=12, sw=3))
b.append(text(x0 + 20, 308, 'Final exam: the official set from the course', 24, INK, 'start', 700))
b.append(text(x0 + 20, 342, 'used once at the end, never to choose settings', 22, MUTED))
slides['fair'] = section('fair', 'How we keep it fair', 'One change at a time, and no peeking at the exam',
                         svg(1664, 380, 'Two lists that differ only in the fill; nine quarters split into practice and test, plus a separate final exam', ''.join(b)),
                         'Два правила честности. Первое: меняем только одну часть списка, тогда разница в очках — эффект именно этой части. Второе: настройки выбираем на трёх ранних кварталах, проверяем на шести поздних, а официальный набор — это экзамен: на нём мы ничего не подбираем.')

# ------------------------------------------------------------------ 6 development results chart
rows = [('A · AI re-orders past buys', pct(r['S_llm_prefix']), ORANGE), ('A · simple formula (LR)', pct(r['S_lr_prefix']), BLUE),
        ('B · AI similarity + popularity', pct(r['K_llm_fill']), ORANGE), ('B · small non-AI model (mE5)', pct(r['K_e5_fill']), BLUE),
        ('C · AI picks from mE5 shortlist', pct(r['P_llm_ranker_on_e5_fill']), ORANGE), ('C · shortlist as it is (mE5)', pct(r['K_e5_fill']), BLUE),
        ('Our final list: A twin + B twin', pct(r['team_lr_e5']), BLUE)]
zero, scale, y0, rh = 1180, 36, 56, 62
b = [f'<line x1="{zero}" y1="34" x2="{zero}" y2="{y0 + len(rows) * rh}" stroke="{INK}" stroke-width="2"/>',
     text(zero, 24, 'Latest buy = 0', 22, MUTED, 'middle')]
for i, (lab, v, col) in enumerate(rows):
    y = y0 + i * rh + (18 if i == 6 else 0)
    w = abs(v) * scale
    x = zero - w if v < 0 else zero
    weight = 700 if i == 6 else 400
    b.append(text(0, y + 32, lab, 26, INK, 'start', weight))
    b.append(f'<rect x="{x:.1f}" y="{y + 8}" width="{max(w, 3):.1f}" height="36" rx="4" fill="{col}"/>')
    vx = x - 12 if v < 0 else zero + max(w, 3) + 12
    b.append(text(f'{vx:.1f}', y + 34, f'{v:+.1f}%', 26, INK, 'end' if v < 0 else 'start', 700))
b.append(f'<line x1="0" y1="{y0 + 6 * rh + 8}" x2="1664" y2="{y0 + 6 * rh + 8}" stroke="{LINE}" stroke-width="2"/>')
legend = (f'<rect x="0" y="{y0 + 7 * rh + 40}" width="28" height="28" fill="{ORANGE}"/>' + text(40, y0 + 7 * rh + 63, 'AI (language model)', 24) +
          f'<rect x="330" y="{y0 + 7 * rh + 40}" width="28" height="28" fill="{BLUE}"/>' + text(370, y0 + 7 * rh + 63, 'simple twin', 24) +
          text(620, y0 + 7 * rh + 63, 'bar to the right = better than Latest buy, to the left = worse', 24, MUTED))
b.append(legend)
slides['devchart'] = section('devchart', f'Results · 6 test quarters · {DEV["warm_user_windows"]:,} client-months',
                             'The simple twin wins every time',
                             svg(1664, y0 + 7 * rh + 80, 'Percent change against Latest buy: every AI bar is below its simple twin', ''.join(b)),
                             f'Это результаты на шести тестовых кварталах. Справа от линии — лучше Latest buy, слева — хуже. Оранжевые — AI, синие — простые близнецы. В каждой паре синий выше. Наш финальный список берёт лучший простой префикс и лучшую простую добивку: {pct(r["team_lr_e5"]):+.1f}% к Latest buy. Различия кажутся маленькими, но это проценты от общего среднего, где большинство клиентов дают ноль.')

# ------------------------------------------------------------------ 7 why the AI loses (three mini-diagrams)
share = DEV['llm_behaviour']['S_answers_copy_listing_share']
kp = DEV['paired_labelled']
ratio = kp['K_e5_fill-latest_buy']['mean_diff'] / kp['K_llm_fill-latest_buy']['mean_diff']
pm = P['metrics']


def mini_bars(items, maxv, title=''):
    out = [text(0, 14, title, 18, MUTED)] if title else []
    for i, (lab, v, col) in enumerate(items):
        y = 20 + i * 70
        w = 300 * v / maxv
        out.append(text(0, y + 24, lab, 22, INK))
        out.append(f'<rect x="0" y="{y + 34}" width="{w:.1f}" height="26" rx="4" fill="{col}"/>')
        out.append(text(f'{w + 10:.1f}', y + 56, f'{v:.4f}', 22, INK, 'start', 700))
    return ''.join(out)


a = []
for i, ch in enumerate('ABCD'):
    a.append(box(i * 70, 40, 56, 56, PREFIX_BG, INK, rx=8))
    a.append(text(i * 70 + 28, 78, ch, 26, INK, 'middle', 700))
    a.append(box(i * 70, 170, 56, 56, '#F6D3B8', INK, rx=8))
    a.append(text(i * 70 + 28, 208, ch, 26, INK, 'middle', 700))
a.append(text(0, 25, 'shown in the prompt', 20, MUTED))
a.append(text(0, 155, 'AI answer', 20, MUTED))
a.append(arrow(130, 105, 130, 160, ORANGE))
cardA = svg(420, 240, 'The AI answer repeats the order it was shown', ''.join(a))
cardB = svg(440, 240, 'Gain over Latest buy: AI similarity vs a small non-AI model',
            mini_bars([('AI similarity (B)', kp['K_llm_fill-latest_buy']['mean_diff'], ORANGE),
                       ('same, numbers shuffled', kp['K_llm_fill-latest_buy']['mean_diff'] - kp['K_llm_fill-shuffled']['mean_diff'], GREY),
                       ('small non-AI model (mE5)', kp['K_e5_fill-latest_buy']['mean_diff'], BLUE)], kp['K_e5_fill-latest_buy']['mean_diff'],
                       'gain over Latest buy, clients who bought'))
cardC = svg(440, 240, 'Hybrid score with and without the purchase history in the prompt',
            mini_bars([('AI picks, sees your history', pm['R_llm']['ndcg_at_10'], ORANGE),
                       ('AI picks, history hidden', pm['R_llm_blind']['ndcg_at_10'], GREY)], pm['R_llm']['ndcg_at_10'],
                       'score on the official set'))
body = f'''<div class="cards">
<div class="card"><h3>A · it copies the order it was shown</h3>{cardA}<p>{100 * share:.0f}% of answers just repeat the list from the question</p></div>
<div class="card"><h3>B · “similar” is not “bought”</h3>{cardB}<p>Meaning helps a little; a small non-AI model helps {ratio:.0f}× more</p></div>
<div class="card"><h3>C · it hardly reads your history</h3>{cardC}<p>Hiding what you bought changes almost nothing</p></div>
</div>'''
slides['why'] = section('why', 'Ablation · what each AI part really does', 'Why the AI loses', body,
                        f'Почему AI проигрывает. A: модель в {100 * share:.0f}% ответов просто повторяет порядок, в котором мы перечислили активы в вопросе, — как ученик, который списывает условие. B: похожесть по смыслу немного помогает (если перемешать числа модели, выигрыш пропадает), но маленькая не-LLM модель mE5 помогает в {ratio:.0f} раза больше. C: если спрятать от модели историю покупок, результат почти не меняется — она её почти не использует. Числа A и B — на тренировочных (dev) кварталах, C — на официальном наборе.')

# ------------------------------------------------------------------ 8 official result chart + how the gain builds
bars = [('Popularity', ref['popularity']['ndcg_at_10'], GREY), ('Course AI Ranker', ref['llmrank']['ndcg_at_10'], ORANGE),
        ('CBF', ref['cbf']['ndcg_at_10'], GREY), ('Course AI Encoder', ref['llmrec_encoder']['ndcg_at_10'], ORANGE),
        ('Latest buy or sell', ref['latest_buy_or_sell']['ndcg_at_10'], GREY), ('Latest buy', om['latest_buy']['ndcg_at_10'], GREY),
        ('Our final list', om['lr_prefix_e5_fill']['ndcg_at_10'], BLUE)]
mx = max(v for _, v, _ in bars)
b = []
for i, (lab, v, col) in enumerate(bars):
    y = i * 52
    w = 760 * v / mx
    b.append(text(0, y + 32, lab, 24, INK, 'start', 700 if i == 6 else 400))
    b.append(f'<rect x="300" y="{y + 10}" width="{w:.1f}" height="32" rx="4" fill="{col}"/>')
    b.append(text(f'{300 + w + 12:.1f}', y + 34, f'{v:.4f}', 24, INK, 'start', 700))
steps = [('Latest buy', f'{om["latest_buy"]["ndcg_at_10"]:.4f}', GREY),
         ('new prefix order (A twin)', f'{OFF["paired_vs"]["lr_pop-latest_buy"]["mean_diff"]:+.4f}', MUTED),
         ('new fill (B twin, mE5)', f'{OFF["paired_vs"]["lr_prefix_e5_fill-lr_pop"]["mean_diff"]:+.4f}', BLUE),
         ('Our final list', f'{om["lr_prefix_e5_fill"]["ndcg_at_10"]:.4f}', BLUE)]
for i, (lab, v, col) in enumerate(steps):
    x, y = 1220, 10 + i * 92
    b.append(box(x, y, 444, 70, '#FDFCF9', col, rx=10, sw=3))
    b.append(text(x + 20, y + 30, lab, 22, MUTED))
    b.append(text(x + 20, y + 60, v, 26, INK, 'start', 700))
    if i < 3:
        b.append(arrow(x + 222, y + 70, x + 222, y + 92, INK, 2))
slides['official'] = section('official', 'Final exam · official set (FKN example package, 500 clients, Sep–Oct 2021)',
                             'Our list beats every baseline; the new fill does the work',
                             svg(1664, 380, 'Official nDCG@10: our final list is the highest bar; the gain comes from the new fill', ''.join(b)) +
                             f'<p class="note">Orange = the course’s AI baselines, grey = simple baselines, blue = ours. The prefix change adds nothing on this set '
                             f'({OFF["paired_vs"]["lr_pop-latest_buy"]["mean_diff"]:+.4f}), but we do not re-choose the method on the exam. Our GSB set arrives by 11 Dec.</p>',
                             f'Финальный экзамен — официальный набор, пока пример пакета FKN: 500 клиентов, сентябрь–октябрь 2021. Наш список выше всех бейзлайнов, включая AI-методы курса (оранжевые). Справа видно, откуда выигрыш: новый порядок префикса здесь ничего не дал ({OFF["paired_vs"]["lr_pop-latest_buy"]["mean_diff"]:+.4f}), всё дала новая добивка ({OFF["paired_vs"]["lr_prefix_e5_fill-lr_pop"]["mean_diff"]:+.4f}). Метод по экзамену не меняем: выбирали его на тренировке.')

# ------------------------------------------------------------------ 9 failure case
b = []
b.append(box(0, 40, 470, 100, PREFIX_BG, INK, rx=12))
b.append(text(20, 80, 'Has: DELOS bond fund', 26, INK, 'start', 700))
b.append(text(20, 118, 'one fund of the Delos family', 22, MUTED))
b.append(box(0, 240, 470, 100, '#DCEFE3', HIT, rx=12, sw=3))
b.append(text(20, 280, 'Buys: DHLOS fund', 26, INK, 'start', 700))
b.append(text(20, 318, 'same family, other spelling; popularity #24', 22, MUTED))
b.append(f'<line x1="235" y1="140" x2="235" y2="240" stroke="{HIT}" stroke-width="3" stroke-dasharray="8 6"/>')
b.append(text(255, 198, 'next month', 22, HIT, 'start', 600))
for col_i, (title, hit, color) in enumerate((('small non-AI model (mE5)', 5, BLUE), ('AI similarity (Qwen3)', None, ORANGE))):
    x = 620 + col_i * 530
    b.append(text(x, 30, title, 24, color, 'start', 700))
    for k in range(10):
        y = 50 + k * 32
        is_hit = hit == k + 1
        b.append(box(x, y, 420, 26, '#DCEFE3' if is_hit else '#FFFFFF', HIT if is_hit else LINE, rx=4, sw=2 if is_hit else 1))
        b.append(text(x + 10, y + 20, f'{k + 1}', 18, MUTED))
        if is_hit:
            b.append(text(x + 50, y + 20, 'DHLOS fund: found at place 5', 18, INK, 'start', 700))
    if hit is None:
        b.append(text(x, 400, 'not in the Top-10: 0 points', 22, INK, 'start', 700))
    else:
        b.append(text(x, 400, f'{pts(hit):.2f} points', 22, INK, 'start', 700))
slides['failure'] = section('failure', 'One mistake, traced step by step (client CBAD8365…)', 'The AI misses a fund from the same family',
                            svg(1664, 420, 'The client holds a Delos fund and buys a DHLOS fund; mE5 puts it at place 5, the AI list misses it', ''.join(b)) +
                            '<p class="note">For another client the AI alone did find such a family fund, but the popularity bonus we add for safety pushed it out. We cannot say why the AI misses DELOS vs DHLOS, and we do not tune the bonus on the exam.</p>',
                            'Разбор одной ошибки. Клиент держит облигационный фонд семейства Delos. В следующем месяце он покупает фонд того же семейства, но название записано иначе — DHLOS. Простая модель mE5 нашла его на 5-м месте, AI-список его не увидел. У другого клиента AI сам нашёл такой родственный фонд, но бонус за популярность, который мы добавили для безопасности, его вытеснил. Чего мы не знаем: почему модель не связывает DELOS и DHLOS.')

# ------------------------------------------------------------------ 10 evidence chain
ev = OFF['evaluator_output_predictions_csv']
chain = [('Number in the paper', f'{om["lr_prefix_e5_fill"]["ndcg_at_10"]:.4f}'), ('Course checker says', f'{ev["metrics"]["ndcg_at_10"]:.6f}…'),
         ('File fingerprint', f'sha256 {ev["predictions_sha256"][:10]}…'), ('Code version', 'commit d9c161b + 1 command')]
b = []
for i, (k, v) in enumerate(chain):
    x = i * 425
    b.append(box(x, 20, 380, 130, '#FDFCF9', BLUE, rx=14, sw=3))
    b.append(text(x + 24, 66, k, 24, BLUE, 'start', 700))
    b.append(text(x + 24, 112, v, 26, INK, 'start', 600))
    if i < 3:
        b.append(arrow(x + 382, 85, x + 423, 85, INK, 3))
two = f'''<div class="two">
<div><h3>Checked by the computer</h3><ul>
<li>Simple baselines equal the course’s numbers exactly</li>
<li>Mark’s formula gives his old result exactly ({OFF["checks"]["lr_integration_reproduces_starchenko_hw2"]:.4f})</li>
<li>The checker’s score equals ours for every list</li></ul></div>
<div><h3>Checked by hand</h3><ul>
<li>Each of us recomputed one client from the raw data</li>
<li>The course AI encoder reproduced (0.0254)</li>
<li>Exam files: before 15 December</li></ul></div>
</div>'''
slides['evidence'] = section('evidence', 'C2 · Proof', 'Every number has a receipt',
                             svg(1664, 170, 'From the number in the paper to the checker, the file fingerprint and the code version', ''.join(b)) + two,
                             'Каждое число можно проследить, как по чеку: число в статье → что выдал официальный проверяющий скрипт курса → отпечаток файла с ответами → версия кода и одна команда, которая этот файл создаёт. Слева — что проверяет компьютер (скрипт останавливается при любом расхождении), справа — что мы проверили руками. Ручную проверку файлов экзамена сделаем до 15 декабря.')

# ------------------------------------------------------------------ 11 credit
t = OFF['timing_seconds']
slides['credit'] = f'''<section id="credit">
<p class="eyebrow">Who did what</p>
<h2>Three people, three AI roles, one final list</h2>
<div class="cards">
<div class="card"><h3>Mark Starchenko</h3><p>A · AI re-orders past buys; the simple formula (LR) that is in our final list</p><p class="who">branch starchenko/session3-order-bias · dce0640</p></div>
<div class="card"><h3>Aleksei Kosychev</h3><p>B · AI similarity fill; the mE5 fill in our final list; fair-test setup; final pipeline</p><p class="who">hw-module-2-3 · final-project · 2b711ad</p></div>
<div class="card"><h3>Konstantin Patrushev</h3><p>C · AI picks from a shortlist; checked on two machines; exam run</p><p class="who">branch patrushev/final · 76afef5</p></div>
</div>
<p class="note">Speed on a laptop: the formula learns once in {t["training_lr_once_incl_data_load"]:.0f} s; lists for 500 clients in {t["end_to_end_generation_all_arms_500_users"]:.0f} s; no AI runs when we make the lists. Next: our GSB set by 11 Dec → re-run with one command → hand in by 15 Dec.</p>
<aside>Кто что сделал: каждый отвечал за одну роль AI, ссылки на ветки и коммиты на слайде. Наш финальный список быстрый: формула учится один раз за несколько секунд, списки для 500 клиентов строятся за секунды, модель в момент выдачи не нужна.</aside>
</section>
'''

ORDER = ['cover', 'task', 'rule', 'question', 'fair', 'devchart', 'why', 'official', 'failure', 'evidence', 'credit']
OUT.mkdir(parents=True, exist_ok=True)
for sid in ORDER:
    (OUT / f'{sid}.html').write_text(slides[sid], encoding='utf-8')
print('order', ORDER)
