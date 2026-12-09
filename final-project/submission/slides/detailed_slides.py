# Detailed, step-by-step slides, executed inside make_deck.py (shares its helpers and data).
# One real client (the HW3 hand-checked customer 739E2AA7...) is followed through every step.
import csv as _csv

H = json.loads((REPO / 'hw-module-2-3/manual/handcheck.json').read_text(encoding='utf-8'))
DATA_DIR = REPO / 'hw-module-2-1/data_raw/FAR-Trans'
_need = set(H['latest_buy_list']) | set(H['llm_blend_list'])
NAME = {}
with (DATA_DIR / 'asset_information.csv').open(encoding='utf-8-sig') as _f:
    for _r in _csv.DictReader(_f):
        if _r['ISIN'] in _need and _r['timestamp'][:10] < H['cutoff']:
            if _r['ISIN'] not in NAME or _r['timestamp'] > NAME[_r['ISIN']][0]:
                NAME[_r['ISIN']] = (_r['timestamp'], _r['assetName'], _r['assetCategory'])
SHORT = {'AEGEAN AIRLINES': 'Aegean|Airlines', 'JUMBO S.A. (CR)': 'Jumbo|(toys)', 'COCA COLA HELLENIC BOTTLING CO AG': 'Coca-Cola|HBC',
         'NATIONAL BANK OF GREECE': 'National|Bank', 'ALPHA SERVICES AND HOLDINGS S.A.': 'Alpha|Bank',
         'PIRAEUS FINANCIAL HOLDINGS S.A.': 'Piraeus|Bank', 'MOTOR OIL HELLAS CORINTH REFINERIES SA': 'Motor Oil|(bond)',
         'EUROBANK ERGASIAS SERVICES AND HOLDINGS S.A.': 'Eurobank', 'PPC SA': 'PPC|(power)', 'MYTILINAIOS SA': 'Mytilineos',
         'OPAP SA': 'OPAP|(lottery)'}
short = lambda isin: SHORT.get(NAME[isin][1], NAME[isin][1][:10])
N_TX = N_CLIENTS = 0
_dates, _clients = [], set()
with (DATA_DIR / 'transactions.csv').open(encoding='utf-8-sig') as _f:
    for _r in _csv.DictReader(_f):
        _dates.append(_r['timestamp'][:10])
        _clients.add(_r['customerID'])
N_TX, N_CLIENTS, FIRST, LAST = len(_dates), len(_clients), min(_dates)[:4], max(_dates)[:4]
bought = H['relevant_in_window'][0]
lb, blend = H['latest_buy_list'], H['llm_blend_list']
place_lb, place_blend = lb.index(bought) + 1, blend.index(bought) + 1
prefix_n = len(H['prefix'])
GREEN_BG = '#DCEFE3'


def list_row(x, y, isins, w=150, h=96, gap=10, mark=None, prefix=prefix_n):
    out = []
    for i, isin in enumerate(isins):
        sx = x + i * (w + gap)
        fill = GREEN_BG if isin == mark else (PREFIX_BG if i < prefix else FILL_BG)
        out.append(box(sx, y, w, h, fill, HIT if isin == mark else INK, rx=8, sw=3 if isin == mark else 2))
        out.append(text(sx + w / 2, y + 26, str(i + 1), 20, MUTED, 'middle', 600))
        for j, part in enumerate(short(isin).split('|')):
            out.append(text(sx + w / 2, y + 54 + j * 24, part, 20, INK, 'middle', 600 if isin == mark else 400))
    return ''.join(out)


def compare_bars(items, title):
    """Small horizontal % bars around zero (Latest buy = 0)."""
    zero, sc, out = 300, 12, [text(0, 22, title + ' (Latest buy = line)', 22, MUTED)]
    out.append(f'<line x1="{zero}" y1="40" x2="{zero}" y2="{44 + len(items) * 78}" stroke="{INK}" stroke-width="2"/>')
    for i, (lab, v, col) in enumerate(items):
        y = 44 + i * 78
        wv = abs(v) * sc
        xv = zero - wv if v < 0 else zero
        out.append(text(zero + 12 if v < 0 else 0, y + 22, lab, 22, INK) if v < 0 else text(0, y + 22, lab, 22, INK))
        out.append(f'<rect x="{xv:.1f}" y="{y + 32}" width="{max(wv, 3):.1f}" height="28" rx="4" fill="{col}"/>')
        out.append(text(f'{(xv - 8) if v < 0 else (zero + max(wv, 3) + 8):.1f}', y + 54, f'{v:+.1f}%', 22, INK, 'end' if v < 0 else 'start', 700))
    return ''.join(out)


# ---------------------------------------------------------------- data: one real client's diary
rows = [t for t in H['customer_transactions_raw'] if t['timestamp'] < H['window_end_exclusive']]
b = []
b.append(text(0, 30, f'One real client (ID {H["customer_id"][:8]}…), every trade in the data:', 26, INK, 'start', 700))
y = 60
for t in rows:
    after = t['timestamp'] >= H['cutoff']
    if after and not any(r['timestamp'] >= H['cutoff'] for r in rows[:rows.index(t)]):
        b.append(f'<line x1="0" y1="{y + 6}" x2="980" y2="{y + 6}" stroke="{ORANGE}" stroke-width="4" stroke-dasharray="12 8"/>')
        b.append(text(0, y + 40, f'{H["cutoff"]}: we must make our guess here. Everything below is hidden from us.', 22, ORANGE, 'start', 700))
        y += 60
    name = NAME.get(t['ISIN'], ('', t['ISIN'], ''))[1].title()
    col = HIT if after else INK
    b.append(box(0, y + 10, 980, 44, GREEN_BG if after else '#FFFFFF', HIT if after else LINE, rx=6, sw=2 if after else 1))
    b.append(text(16, y + 40, t['timestamp'], 22, MUTED))
    b.append(text(180, y + 40, t['transactionType'], 22, col, 'start', 700))
    b.append(text(270, y + 40, name, 22, col, 'start', 700 if after else 400))
    y += 52
for i, (big, small) in enumerate(((f'{N_TX:,}', 'trades (buy or sell)'), (f'{N_CLIENTS:,}', 'clients'), (f'{FIRST}–{LAST}', 'years covered'))):
    b.append(box(1060, 50 + i * 130, 600, 110, '#FDFCF9', LINE, rx=14))
    b.append(text(1090, 105 + i * 130, big, 44, INK, 'start', 700))
    b.append(text(1090, 140 + i * 130, small, 22, MUTED))
slides['data'] = section('data', 'Step 1 · The data', 'A real bank’s diary: who bought what, and when',
                         svg(1664, max(y + 70, 450), 'One real client’s trades before and after the cutoff date, and the size of the dataset', ''.join(b)),
                         f'Данные — настоящий дневник сделок греческого банка (FAR-Trans), анонимный: {N_TX:,} сделок, {N_CLIENTS:,} клиентов, {FIRST}–{LAST}. Слева один реальный клиент: он покупал Coca-Cola, Jumbo и Aegean, потом продал их. В день среза мы должны угадать, что он купит дальше, и всё, что после среза, нам не видно. Через три недели он купил Mytilineos — это и есть правильный ответ, который мы проверяем.')

# ---------------------------------------------------------------- score: worked example on this client
b = [text(0, 30, f'The simple list for this client (rule “Latest buy”, explained on step 4):', 26, INK, 'start', 700)]
b.append(list_row(0, 50, lb, mark=bought))
b.append(text(0, 200, f'He really bought {short(bought).replace("|", " ")} → it is on place {place_lb} of our list.', 28, HIT, 'start', 700))
b.append(text(0, 262, 'Points for one right guess = 1 / log₂(place + 1):', 26, INK, 'start', 600))
for i, k in enumerate((1, 2, 3, 5, 10)):
    x = i * 330
    hl = k == place_lb
    b.append(box(x, 285, 300, 100, GREEN_BG if hl else '#FDFCF9', HIT if hl else LINE, rx=12, sw=3 if hl else 2))
    b.append(text(x + 150, 325, f'place {k}', 24, MUTED, 'middle'))
    b.append(text(x + 150, 368, f'{pts(k):.2f} points', 30, INK, 'middle', 700))
b.append(text(0, 440, f'So this client gives {H["ndcg_latest_buy"]:.2f} points to this list. Higher place = more points; not in the list = 0.', 26, MUTED))
b.append(text(0, 480, 'Name of this score: nDCG@10 (with several purchases, it is scaled so that a perfect list = 1).', 24, MUTED))
slides['score'] = section('score', 'Step 2 · How a list gets points', 'A right guess near the top is worth more',
                          svg(1664, 500, 'The client’s list with his purchase at place 10, and the points for each place', ''.join(b)),
                          f'Как считаются очки. Для этого клиента простое правило дало список из 10 активов. Он купил Mytilineos, а тот стоит на {place_lb}-м месте, поэтому список получает {H["ndcg_latest_buy"]:.2f} очка. На первом месте было бы 1 очко, на втором 0.63, на третьем 0.5. Формула: 1 делить на логарифм по основанию 2 от (место + 1). Это называется nDCG@10.')

# ---------------------------------------------------------------- tiny: why scores are small numbers
nb, nall = OFF['protocol']['nonempty_truth'], OFF['protocol']['users']
fm = om['lr_prefix_e5_fill']
b = []
for i in range(nall):
    cx, cy = 12 + (i % 50) * 19, 14 + (i // 50) * 19
    b.append(f'<circle cx="{cx}" cy="{cy}" r="7" fill="{HIT if i < nb else "#D5DCE6"}"/>')
b.append(text(1020, 40, f'{nall} clients in the exam', 30, INK, 'start', 700))
b.append(f'<circle cx="1032" cy="80" r="9" fill="{HIT}"/>' + text(1052, 88, f'{nb} bought something in the 2 months', 24, INK))
b.append(f'<circle cx="1032" cy="120" r="9" fill="#D5DCE6"/>' + text(1052, 128, f'{nall - nb} bought nothing → 0 points', 24, INK))
b.append(text(1020, 200, 'for every method, always', 24, MUTED))
b.append(box(0, 220, 1664, 150, '#FDFCF9', BLUE, rx=14, sw=3))
b.append(text(30, 270, f'Our list earns {fm["ndcg_at_10_nonempty"]:.4f} points per buyer.', 30, INK, 'start', 700))
b.append(text(30, 320, f'Average over all {nall}:  {fm["ndcg_at_10_nonempty"]:.4f} × {nb} / {nall} = {fm["ndcg_at_10"]:.4f}  ← this is the official score', 28, INK))
b.append(text(30, 355, 'So 0.0678 is not “6.8% good”: on the clients who did buy, almost half the points are collected.', 24, MUTED))
slides['tiny'] = section('tiny', 'Step 3 · Why all scores look tiny', 'Most clients buy nothing, and they count as zero',
                         svg(1664, 380, f'{nb} of {nall} clients bought something; the score is the buyers’ average scaled by {nb}/{nall}', ''.join(b)),
                         f'Почему все числа такие маленькие. В экзамене {nall} клиентов, но за два месяца что-то купил только {nb}. Остальные {nall - nb} дают ноль любому методу. Наш список набирает {fm["ndcg_at_10_nonempty"]:.2f} очка на покупателя; умножаем на {nb}/{nall} — получается {fm["ndcg_at_10"]:.4f}, это и есть официальный балл.')

# ---------------------------------------------------------------- rule: Latest buy on the real client
b = [list_row(0, 120, lb, w=155, gap=12, mark=bought)]
pw = prefix_n * 167 - 12
b.append(f'<path d="M0,95 v-20 h{pw} v20" fill="none" stroke="{INK}" stroke-width="3"/>')
b.append(text(pw / 2, 55, 'PART 1 (“prefix”): what HE bought, newest first', 26, INK, 'middle', 700))
b.append(f'<path d="M{pw + 12},95 v-20 h{1664 - pw - 12} v20" fill="none" stroke="{INK}" stroke-width="3"/>')
b.append(text(pw + 12 + (1664 - pw - 12) / 2, 55, 'PART 2 (“fill”): what MOST people bought (bestsellers)', 26, INK, 'middle', 700))
b.append(text(0, 290, 'Like a shop window: first the things you bought last time, then today’s bestsellers.', 30, INK, 'start', 700))
b.append(text(0, 340, f'Here his 3 own stocks take places 1–3; places 4–10 are the 7 most popular assets he does not have.', 26, MUTED))
b.append(text(0, 380, 'Our whole project asks: can an AI make part 1 or part 2 better?', 26, MUTED))
slides['rule'] = section('rule', 'Step 4 · The simple rule to beat: “Latest buy”', 'Your own assets first, then bestsellers',
                         svg(1664, 400, 'Latest buy for the real client: his three stocks, then seven bestsellers; Mytilineos is at place 10', ''.join(b)),
                         'Самое сильное простое правило курса — Latest buy. Для нашего клиента: места 1–3 — его собственные акции (Aegean, Jumbo, Coca-Cola), самая свежая покупка первой. Места 4–10 — самые популярные активы, которых у него нет. Первая часть называется префиксом, вторая — добивкой. Весь проект — о том, может ли AI улучшить одну из этих частей.')

# ---------------------------------------------------------------- llm: what the AI tools are
b = []
b.append(box(0, 10, 800, 360, '#FDFCF9', ORANGE, rx=14, sw=3))
b.append(text(30, 60, 'Tool 1 · a chat model (Qwen3-1.7B)', 28, ORANGE, 'start', 700))
b.append(text(30, 100, 'Reads a question, writes an answer.', 24, INK))
b.append(box(30, 130, 740, 80, '#FFFFFF', LINE, rx=8))
b.append(text(50, 165, 'Q: “He bought A1, A2, A3 on these dates.', 22, INK))
b.append(text(50, 195, 'Which will he buy again first?”', 22, INK))
b.append(arrow(400, 215, 400, 255, ORANGE))
b.append(box(30, 260, 740, 60, '#FFFFFF', LINE, rx=8))
b.append(text(50, 298, 'A: “A1, A2, A3”', 22, INK, 'start', 700))
b.append(text(30, 352, 'Used in roles A and C', 22, MUTED))
b.append(box(864, 10, 800, 360, '#FDFCF9', ORANGE, rx=14, sw=3))
b.append(text(894, 60, 'Tool 2 · an embedding model (Qwen3-Embedding)', 28, ORANGE, 'start', 700))
b.append(text(894, 100, 'Turns a description into a point on a “map of meaning”.', 24, INK))
pts_map = [(1010, 210, 'Alpha Bank'), (1080, 240, 'Piraeus Bank'), (1040, 280, 'Eurobank'), (1420, 180, 'Aegean Airlines'), (1500, 290, 'PPC (power)')]
for px, py, lab in pts_map:
    b.append(f'<circle cx="{px}" cy="{py}" r="9" fill="{ORANGE}"/>' + text(px + 16, py + 8, lab, 20, INK))
b.append(f'<ellipse cx="1060" cy="245" rx="120" ry="70" fill="none" stroke="{MUTED}" stroke-dasharray="6 6"/>')
b.append(text(940, 345, 'close points = similar descriptions (picture is a sketch)', 20, MUTED))
b.append(text(894, 372, 'Used in role B', 22, MUTED))
b.append(box(0, 400, 1664, 100, '#FDFCF9', BLUE, rx=14, sw=3))
b.append(text(30, 440, 'Simple “twins” we compare with: LR = a small formula learned from older years (no AI); mE5 = an older, smaller', 24, INK))
b.append(text(30, 475, 'map-of-meaning model that is not a chat-type LLM; popularity = how many people bought an asset before.', 24, INK))
slides['llm'] = section('llm', 'Step 5 · What “AI” means here', 'Two kinds of open AI models, both run once, frozen',
                        svg(1664, 510, 'A chat model answers questions; an embedding model puts descriptions on a map of meaning', ''.join(b)),
                        'Что такое AI в нашем проекте. Два инструмента. Первый — чат-модель Qwen3-1.7B, как маленький ChatGPT: читает вопрос и пишет ответ; используется в ролях A и C. Второй — модель эмбеддингов Qwen3-Embedding: превращает описание актива в точку на «карте смыслов», похожие описания оказываются рядом; используется в роли B. Простые близнецы: LR — маленькая формула, выученная на старых годах, и mE5 — более старая и маленькая модель «карты смыслов», не LLM. Картинка карты — схема, не реальные координаты.')

# ---------------------------------------------------------------- role A in detail
order_isin = sorted(H['prefix'])
b = []
b.append(text(0, 30, 'How the question lists his stocks (by code, not by date):', 24, INK, 'start', 700))
for i, isin in enumerate(order_isin):
    b.append(box(i * 260, 50, 240, 70, PREFIX_BG, INK, rx=8))
    b.append(text(i * 260 + 120, 95, f'A{i + 1} = {short(isin).replace("|", " ")}', 22, INK, 'middle', 600))
b.append(text(0, 170, 'If the AI copies this order (it does in 81% of answers):', 24, INK, 'start', 700))
for i, isin in enumerate(order_isin):
    b.append(box(i * 260, 190, 240, 70, '#F6D3B8', INK, rx=8))
    b.append(text(i * 260 + 120, 235, short(isin).replace('|', ' '), 22, INK, 'middle', 600))
b.append(text(0, 310, 'Newest-first would be:', 24, INK, 'start', 700))
for i, isin in enumerate(H['prefix']):
    b.append(box(i * 260, 330, 240, 70, PREFIX_BG, INK, rx=8))
    b.append(text(i * 260 + 120, 375, short(isin).replace('|', ' '), 22, INK, 'middle', 600))
b.append(text(0, 445, 'The AI answer ignores the dates: it repeats the list it was shown.', 24, ORANGE, 'start', 700))
b.append(f'<g transform="translate(860,40)">{compare_bars([("AI re-orders", pct(r["S_llm_prefix"]), ORANGE), ("simple formula (LR)", pct(r["S_lr_prefix"]), BLUE)], "vs Latest buy, 6 test quarters")}</g>')
slides['roleA'] = section('roleA', 'Role A · the AI re-orders your own past buys (Mark)', 'The AI copies the order it was shown',
                          svg(1664, 470, 'The prompt lists stocks by code; the AI copies that order instead of using dates; it loses to a simple formula', ''.join(b)),
                          'Роль A. Мы спрашиваем чат-модель: вот твои прошлые покупки с датами, какую купишь снова первой? В вопросе активы перечислены по коду, а не по дате. В 81% ответов модель просто повторяет этот порядок, то есть даты не читает. Схема — иллюстрация этого поведения на нашем клиенте. В итоге AI на 15% хуже простого правила, а простая формула LR, которая видит те же даты, на 1.3% лучше.')

# ---------------------------------------------------------------- role B in detail (real numbers)
lost, gained = H['assets_only_in_latest_buy'][0], H['assets_only_in_llm_blend'][0]
lam = H['lambda_star']
b = []
b.append(text(0, 30, 'For each free place: score = similarity to his stocks + bonus for popularity', 26, INK, 'start', 700))
for i, a in enumerate((lost, gained)):
    y = 60 + i * 150
    win = a is gained
    b.append(box(0, y, 820, 130, GREEN_BG if win else '#FFFFFF', HIT if win else LINE, rx=12, sw=3 if win else 2))
    b.append(text(20, y + 40, SHORT.get(a['name'], a['name']).replace('|', ' '), 26, INK, 'start', 700))
    b.append(text(20, y + 80, f'similarity {a["cosine"]:.3f}  +  {lam:g} × ln(1 + {a["buyers_before_cutoff"]:,} buyers)', 24, INK))
    b.append(text(20, y + 115, f'= {a["cosine"]:.3f} + {lam * a["log1p_buyers"]:.3f} = {a["score = cosine + lambda*log1p"]:.3f}', 24, INK, 'start', 700))
b.append(text(0, 380, f'OPAP is more similar to his stocks, so it takes PPC’s place, and Mytilineos moves up: place {place_lb} → {place_blend}.', 24, HIT, 'start', 700))
b.append(text(0, 420, 'Without the popularity bonus the AI picked rare, similar-sounding assets that almost nobody buys.', 24, MUTED))
b.append(f'<g transform="translate(900,40)">{compare_bars([("AI similarity + bonus", pct(r["K_llm_fill"]), ORANGE), ("AI similarity, no bonus", pct(r["K_llm_fill_no_prior"]), ORANGE), ("mE5 (not an LLM) + bonus", pct(r["K_e5_fill"]), BLUE)], "vs Latest buy, 6 test quarters")}</g>')
slides['roleB'] = section('roleB', 'Role B · the AI picks “similar” assets for part 2 (Aleksei)', 'Similar helps a little; a simpler model helps more',
                          svg(1664, 440, 'Real calculation for the client: OPAP beats PPC on similarity plus popularity bonus', ''.join(b)),
                          f'Роль B. Для свободных мест (добивки) считаем балл: похожесть актива на акции клиента плюс бонус за популярность. Реальный расчёт для нашего клиента: у PPC похожесть {lost["cosine"]:.3f}, у OPAP {gained["cosine"]:.3f}; бонусы почти равны; OPAP выигрывает на шесть тысячных и занимает место PPC, а Mytilineos поднимается с {place_lb}-го на {place_blend}-е место. Без бонуса AI выбирал редкие активы с похожими названиями, которые почти никто не покупает, и это было {pct(r["K_llm_fill_no_prior"]):+.1f}% к Latest buy. С бонусом {pct(r["K_llm_fill"]):+.1f}%, но не-LLM модель mE5 даёт {pct(r["K_e5_fill"]):+.1f}%.')

# ---------------------------------------------------------------- role C in detail
b = []
b.append(text(0, 30, 'Part 2 again, but now the chat model chooses:', 26, INK, 'start', 700))
for i in range(10):
    b.append(box(i * 82, 60, 70, 56, FILL_BG, INK, rx=6))
    b.append(text(i * 82 + 35, 96, f'#{i + 1}', 20, INK, 'middle'))
b.append(text(830, 96, '… 20 candidates', 22, MUTED))
b.append(arrow(400, 125, 400, 175, ORANGE))
b.append(box(0, 180, 1000, 70, '#FFFFFF', LINE, rx=8))
b.append(text(20, 222, 'Q: “Here is his history and 20 candidates. Pick the best for him.”', 22, INK))
b.append(arrow(400, 255, 400, 300, ORANGE))
for i in range(7):
    b.append(box(i * 82, 305, 70, 56, '#F6D3B8', INK, rx=6))
    b.append(text(i * 82 + 35, 341, f'#{i + 1}', 20, INK, 'middle'))
b.append(text(600, 341, 'mostly the same order back', 22, ORANGE, 'start', 700))
b.append(text(0, 410, f'Test: hide his history from the question → score {pm["R_llm_blind"]["ndcg_at_10"]:.4f} instead of {pm["R_llm"]["ndcg_at_10"]:.4f}. Almost no difference.', 24, INK, 'start', 600))
b.append(f'<g transform="translate(1060,40)">{compare_bars([("AI picks", pct(r["P_llm_ranker_on_e5_fill"]), ORANGE), ("list as it is", pct(r["K_e5_fill"]), BLUE)], "mE5 list, 6 test quarters")}</g>')
slides['roleC'] = section('roleC', 'Role C · the AI chooses part 2 from a shortlist (Konstantin)', 'The AI barely uses what the client bought',
                          svg(1664, 440, 'The chat model gets 20 candidates and mostly returns the same order; hiding the history changes almost nothing', ''.join(b)),
                          'Роль C. Берём 20 кандидатов для добивки и просим чат-модель выбрать лучших для клиента, показав его историю. Модель в основном возвращает тот же порядок. Проверка: если спрятать историю покупок, балл почти не меняется — значит, модель её почти не использует. На кандидатах mE5 AI хуже, чем сам список без AI.')

# ---------------------------------------------------------------- glossary
gl = [('nDCG@10', 'points for right guesses in a Top-10 list, more for higher places; average over all clients'),
      ('Latest buy', 'simple rule: your own past assets (newest first), then bestsellers'),
      ('prefix / fill', 'part 1 (your own assets) / part 2 (the free places after them)'),
      ('LLM', 'large language model: a program trained on lots of text (here Qwen3)'),
      ('embedding', 'a description turned into numbers, like a point on a map of meaning'),
      ('LR', 'logistic regression: a small formula learned from older years'),
      ('mE5', 'a smaller, older embedding model that is not a chat-type LLM'),
      ('ablation', 'switch off or change one part and see what changes'),
      ('dev / official', 'practice quarters where we chose settings / the exam set, used once')]
rows_html = ''.join(f'<tr><td><b>{k}</b></td><td>{v}</td></tr>' for k, v in gl)
slides['glossary'] = (f'<section id="glossary">\n<p class="eyebrow">Cheat sheet</p>\n<h2>Words used in this talk</h2>\n'
                      f'<table><tr><th>Word</th><th>Plain meaning</th></tr>{rows_html}</table>\n'
                      '<aside>Шпаргалка по терминам — можно показать в начале или держать для вопросов.</aside>\n</section>\n')

DETAILED_ORDER = ['cover', 'data', 'score', 'tiny', 'rule', 'llm', 'question', 'roleA', 'roleB', 'roleC', 'fair',
                  'devchart', 'official', 'failure', 'evidence', 'credit', 'glossary']
