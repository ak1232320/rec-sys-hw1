"""Build the team's editable English defence and Russian speaking notes from the study outputs."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STUDY = ROOT / "final-project/llm-fill-study/outputs"
FKN = ROOT / "FAR_Trans_FKN_Final/FAR_Trans_FKN_Final/reference_metrics"
REV = "8be3b4800d94459e22264b018744dcd17dffdae0"
CREAM, WHITE, INK, GRAY = "F8F7F1", "FFFFFF", "152E37", "465D61"
TEAL, MINT, PALE, EDGE, RED = "00655E", "A4E3C9", "E3F1E9", "CCD6CF", "AC4735"
SANS, SERIF = "Segoe UI", "Georgia"
W, H = 13.333333, 7.5


def read(p):
    return json.loads(p.read_bytes())


def git_json(name):
    content = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REV}:final-project/starchenko/{name}"])
    return json.loads(content)


def rgb(hex_value):
    return RGBColor.from_string(hex_value)


def rect(s, x, y, w, h, colour):
    shape = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(colour)
    shape.line.fill.background()
    shape.shadow.inherit = False
    shape._element.xpath("./p:style/a:effectRef")[0].set("idx", "0")
    return shape


def label(s, x, y, w, h, value, size=19, color=INK, bold=False, font=SANS, align=None, center=False):
    shape = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE if center else MSO_ANCHOR.TOP
    for i, line in enumerate(value.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = p.space_before = Pt(0)
        if align:
            p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.name, run.font.size = font, Pt(size)
        run.font.bold, run.font.color.rgb = bold, rgb(color)
    return shape


def rule(s, x, y, w, col=EDGE):
    rect(s, x, y, w, .016, col)


def dot(s, x, y, r, col):
    shape = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x-r), Inches(y-r), Inches(2*r), Inches(2*r))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(col)
    shape.line.fill.background()
    shape.shadow.inherit = False
    shape._element.xpath("./p:style/a:effectRef")[0].set("idx", "0")


def new_slide(deck, section, title=None, dark=False, appendix=False):
    s = deck.slides.add_slide(deck.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(INK if dark else CREAM)
    label(s, .66, .36, 10, .29, section.upper(), 13, MINT if dark else TEAL, True)
    if title:
        label(s, .63, .83, 12.1, .83, title, 36, WHITE if dark else INK, font=SERIF)
    rule(s, .66, 7.02, 12.0, "49616A" if dark else EDGE)
    label(s, .66, 7.09, 10, .23, "TEAM 4   /   FAR-TRANS" + ("   /   BACKUP" if appendix else ""),
          10, MINT if dark else GRAY, True)
    label(s, 11.77, 7.075, .87, .25, f"{len(deck.slides):02}", 11, MINT if dark else GRAY, align=PP_ALIGN.RIGHT)
    return s


def table_rows(s, x, y, w, rows, height=.57, font=18, highlight=None, value_w=1.65):
    for i, (name, value) in enumerate(rows):
        top = y + i * height
        if i == highlight:
            rect(s, x, top, w, height, PALE)
        label(s, x+.13, top+.035, w-value_w-.28, height-.07, name, font, bold=i == highlight, center=True)
        label(s, x+w-value_w-.12, top+.035, value_w, height-.07, value, font, TEAL if i == highlight else INK,
              bold=True, align=PP_ALIGN.RIGHT, center=True)
        rule(s, x, top+height, w)


def fmt(v):
    return f"{v:.6f}"


def signed(v):
    return f"{v:+.6f}".replace("-", "−")


def ci(values):
    return f"[{signed(values[0])}, {signed(values[1])}]"


def cards_panel(s, x, title, subtitle, dates, delta, interval, tag):
    width = 5.83
    label(s, x, 1.77, width, .33, title, 19, INK, True)
    label(s, x, 2.19, width, .33, subtitle, 15, GRAY)
    rule(s, x, 2.76, width)
    for j, (date, diff) in enumerate(dates):
        y = 3.11+j*.36
        label(s, x, y-.12, 1.25, .27, date, 12.5, GRAY)
        start, span = x+1.36, 2.95
        rect(s, start, y+.026, span, .010, EDGE)
        rect(s, start, y+.006, span*diff/.0009, .049, TEAL)
        dot(s, start+span*diff/.0009, y+.032, .052, TEAL)
        label(s, x+4.34, y-.13, 1.48, .29, signed(diff), 14.5, INK, align=PP_ALIGN.RIGHT)
    rule(s, x, 5.39, width)
    label(s, x, 5.54, 3.2, .64, signed(delta), 30, TEAL, True)
    label(s, x, 6.28, width, .33, tag+" CI  "+ci(interval), 15, GRAY)


# Timings are suggestions. The appendix is for audience questions.
NOTES = [
    ("Марк", "0:00–0:30", "Исследовательский вопрос",
     "Мы предсказываем, какие бумаги купит клиент банка в ближайшие тридцать дней. Возьмём его историю и каталог доступных активов. Помогает ли Qwen коротко пересказать карточку каждой бумаги, если алгоритм поиска остаётся прежним? На двенадцати датах качество выросло. Самый интересный вопрос — какие покупки дали прибавку. Начнём с того, что именно мы меняли.",
     "Вход и результат — рекомендации покупок. Оценок доходности здесь нет."),
    ("Марк", "0:30–1:20", "Что получает модель",
     "У нас шесть полей, известных на дату прогноза: название, категория, подкатегория, сектор, отрасль и рынок. В контроле у каждой бумаги два одинаковых представления исходной карточки. В опыте заменяем второе текстом Qwen. Обе части кодирует TF-IDF с одинаковым весом. Для клиента усредняем векторы его прошлых покупок с учётом числа покупок и по косинусному сходству выбираем десять активов. Одинаковы каталог, клиенты и разрешение повторных покупок. Текст получаем один раз на карточку. Алексей покажет, насколько изменился результат.",
     "Курс предлагает LLM-Rec-inspired Encoder. Новая проверка команды — временные срезы, контроль шаблоном, перестановка описаний и разложение по типу покупки."),
    ("Алексей", "1:20–2:20", "Двенадцать дат",
     "Каждая строка графика — разница nDCG@10 на одной дате. Слева шесть окон первого теста. На них исходные карточки дали 0,035892, добавление текста Qwen — 0,036471. Разница плюс 0,000578, или около 1,6 процента относительно исходного поиска. Интервал от плюс 0,000441 до плюс 0,000714. Справа шесть других окон для дополнительной проверки. Здесь средний прирост плюс 0,000443. Все двенадцать разниц положительны. У каждого окна одинаковый вес. Один клиент мог встречаться несколько раз, и это учтено при расчёте интервалов.",
     "Первый интервал 97,5% с поправкой на две основные проверки, второй — обычный 95%. Шесть дат второй группы выбрали для проверки механизма после первого опыта."),
    ("Алексей", "2:20–3:20", "Откуда берётся прибавка",
     "В дополнительных шести окнах мы сохранили тот же знаменатель nDCG и посчитали вклад двух типов попаданий. Из общей прибавки 0,000443 около 94 процентов пришлось на бумаги, которые человек уже покупал. Отдельно проверили, достаточно ли просто переписать поля по шаблону. Мы меняли в точности те карточки, которые изменила Qwen. Генерация обошла этот контроль. Но когда мы переставили готовые ответы внутри категории, общий результат оказался сопоставимым. А отдельный идентификатор бумаги дал самый высокий балл в этой таблице — он усиливает совпадение со своей прошлой покупкой. Поэтому трактовать всю прибавку как понимание смысла текста было бы слишком смело.",
     "Вклад новых бумаг +0,000027, 95%-й интервал от −0,000025 до +0,000081. Контроль с идентификатором — дополнительная диагностическая проверка."),
    ("Константин", "3:20–4:10", "Купленная акция выпала из десятки",
     "Вот конкретный промах. В ноябре 2022 года клиент купил акцию TERNA ENERGY. В исходных данных рынок — XATH, сектор — Utilities. Справа дословный ответ Qwen: в конце модель говорит Utilities market. Она перепутала поля. По исходной карточке купленная акция была девятой, после добавления текста стала шестнадцатой. Мы видим обе позиции и саму ошибку. Отдельный вклад именно этой фразы в перестановку не измеряли. Полезный контрпример — облигация TERNA ENERGY FINANCE у другого клиента: она поднялась с четырнадцатого места на десятое, хотя её собственный текст модель скопировала.",
     "У облигации скопирована также карточка единственной бумаги в истории клиента. При преобразовании остального каталога меняются и веса TF-IDF, и конкурирующие кандидаты."),
    ("Константин", "4:10–5:00", "Сравнение с сильным методом",
     "Возвращаемся к первым шести окнам, чтобы сравнить методы на тех же клиентах. Поиск с Qwen дал 0,036471. Правило Latest Buy, которое начинает с недавних покупок, уже даёт 0,044905. После заполнения оставшихся мест через mE5 результат ещё выше. Мы также попробовали менять порядок двадцати кандидатов mE5 с учётом текста Qwen. Разница минус 0,000033, интервал пересекает ноль. Это ограничивает практический вывод. В узком текстовом поиске выигрыш измерим, а перенос того же текста поверх сильного метода преимущества здесь не показал.",
     "mE5 строит векторы карточек. Для текущего пользователя заполнение учитывает сходство с историей и популярность. LR — логистическая регрессия для порядка прошлых активов."),
    ("Марк", "5:00–6:05", "Что оставить в итоговом методе",
     "Для полного списка мы проверили другой сигнал. Моя ветка обучает Qwen3-8B отвечать, купит ли клиент конкретную бумагу повторно. Логит ответа Yes и ранг бумаги становятся двумя признаками регрессии. На шести прежних тестовых датах, при одном и том же заполнении дообученным mE5, качество по всем клиентам выросло с 0,055202 до 0,055422. Это отдельный эксперимент на другом наборе дат. Для проверки на новых датах нужны индивидуальные оценки модели и векторы заполнения. Наш основной ответ сегодня: перефразирование улучшило текстовый поиск на двенадцати датах, а большая часть разобранного прироста пришлась на повторные покупки.",
     "Прирост по всем +0,000220. Среди 7 700 наблюдений с покупкой +0,002300, интервал от +0,000664 до +0,004015. Абсолютные метрики и интервалы относятся к разным совокупностям. На этом основной доклад завершён."),
    ("Команда", "Резерв", "Учебный пакет FKN",
     "Это отдельная проверка на учебном пакете FKN: 500 клиентов, из них 71 с покупкой, горизонт 60 дней. Четыре классических ориентира и два примера курса взяты из пакета. Для нашей пары курсовой оценщик подтвердил 0,048676 и 0,049821. Интервал разницы включает ноль. Точный CSV командной системы с регрессией и замороженным mE5 даёт 0,0678198043. Итоговая когорта нашей команды — GSB. Её оценки среди доступных результатов нет.",
     "У учебного Encoder свой референс. У нашей реализации есть собственный контроль и единое правило разрешения ничьих, поэтому сравниваем строки одной реализации."),
    ("Команда", "Резерв", "Протокол и ограничения",
     "Отбираем клиентов с прошлой покупкой и используем данные строго до даты прогноза. Цель — купить хотя бы одну разрешённую бумагу в следующие тридцать дней. nDCG поощряет высокую позицию купленной бумаги. Окнам без покупок присваиваем ноль. Неопределённость оценивали четырьмя тысячами повторов бутстрэпа по клиентам. Это оценка разброса между клиентами этих дат. Все данные одного банка. Двенадцать целевых периодов не пересекаются, но участники в них могут повторяться.",
     "Для 736 уникальных запросов использовали сохранённые ответы Qwen3-1.7B. В первых шести окнах на четырёх датах все карточки имели ответ, в двух последних пропущены одна и четыре. При пропуске возвращали исходную карточку."),
    ("Команда", "Резерв", "Источники и авторство",
     "Алексей отвечал за энкодеры, кэш карточек, временной протокол и интеграцию. Марк — за регрессию повторных покупок и обученную Qwen3-8B. Константин — за перераспределение мест в списке кандидатов, контроли и анализ ошибок ранжирования. На слайде указаны каталоги результатов и команда проверки командного файла. В метриках новых опытов записаны хеши кода и протоколов. Ветка Марка привязана к конкретному коммиту. Для проверки итоговой комбинации 8B на новых окнах нужны её оценки по парам и векторы дообученного mE5.",
     "Если попросят проверить число, откройте файл со слайда и соответствующую пару сравнений. Метрики новых локальных прогонов лежат в переданной рабочей копии."),
]

DELIVERY_EN = [
    "Our question is whether a language model can improve a very specific prediction. A bank customer has bought a set of financial assets. Can we rank what they will buy in the next month more accurately by rewriting the descriptions of those assets? We held the retrieval algorithm fixed. Adding the Qwen text improved its score on all twelve dates. We then checked which purchases accounted for that gain.",
    "Each asset has six fields available at prediction time, including its name, sector and market. The control uses the original card in both text views. The treatment replaces only the second view with a paraphrase from Qwen3-1.7B. Both versions use TF-IDF, give the two views equal weight and build the customer profile from prior buys. They rank the same eligible assets. Repeat purchases count. We generated the text once per card, so the model never sees the customer's future transactions.",
    "Each line shows the difference between the two runs at one cutoff. On the first six dates, the score went from 0.035892 to 0.036471, about a 1.6 percent relative gain. The paired interval is above zero. We then used six other target periods to investigate the mechanism. The average improvement was smaller, but it was positive on every date again. Customers can appear more than once, so we resampled whole customers when calculating uncertainty.",
    "We split the ranking gain into credit for previously bought assets and credit for assets that were new to the customer. About 94 percent of the gain came from repeat purchases. Qwen also beat a literal template applied to exactly the cards it had changed. But when we shuffled its texts within each asset category, the overall score was similar. A unique asset ID performed even better. It lets the ranker recognize an exact match with a past purchase. This puts a limit on what we can attribute to the meaning of the generated text.",
    "Here is one purchase the model missed. TERNA ENERGY was an eligible stock and the customer actually bought it. Its market code is XATH. Qwen described it as trading in a Utilities market, confusing the sector with the market. The stock moved from rank nine to rank sixteen and fell out of the recommendation list. We can verify the wording and the rank change. Isolating how much that specific phrase caused would require another intervention.",
    "How good is this in practice? On the same first six dates, the text method with Qwen scored about 0.0365. Just putting recent purchases first scored about 0.0449. Filling free slots with the mE5 encoder improved that further. We also used the Qwen text to reorder twenty mE5 candidates. The difference was slightly negative and its interval included zero. The paraphrase therefore helps the fixed text retriever, while the stronger history-based system remains the better choice on these data.",
    "For the complete recommender, we tested a different use of Qwen. A fine-tuned eight-billion-parameter model scores whether a customer will buy a past asset again. Its score and within-customer rank enter the regression. With the same tuned mE5 fill, this raised the all-customer score from 0.055202 to 0.055422 on six earlier dates. This result is from Mark's run. Our main finding today is that card paraphrases consistently improve text retrieval, with repeat purchases accounting for most of the measured gain. Thank you.",
]


def make_deck():
    experiment = read(STUDY / "metrics.json")
    primary, follow = experiment["additional"], read(STUDY / "card_controls.json")
    follow_sum = follow["summary"]
    branch = read(STUDY / "branch_metrics.json")
    mark = git_json("outputs/final_combined_metrics.json")
    examples = read(STUDY / "examples.json")["examples"]
    run = read(ROOT / "final-project/submission/outputs/FAR_Trans_FKN_Final/evaluator_output_predictions_csv.json")
    reference, ranker = read(FKN / "encoder.json"), read(FKN / "ranker.json")
    m1 = primary["contrasts"]["generated_card"]
    m2 = follow_sum["contrasts"]["qwen_vs_raw"]
    rep = follow["credit_decomposition"]["contrasts"]["repeat_qwen_vs_raw"]["delta"]
    fresh = follow["credit_decomposition"]["contrasts"]["new_qwen_vs_raw"]["delta"]
    percent = round(100*rep/m2["delta"])
    first = [(w["cutoff"][:7], v) for w, v in zip(experiment["windows"]["additional"], m1["per_window"])]
    second = [(w["cutoff"][:7], v) for w, v in zip(follow["windows"], m2["per_window"])]
    wins = sum(d > 0 for _, d in first+second)
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(W), Inches(H)
    deck.core_properties.title = "Does a Qwen paraphrase help predict the next purchase?"
    deck.core_properties.author = "Mark Starchenko, Aleksei Kosychev, Konstantin Patrushev"
    deck.core_properties.subject = "Team 4 · FAR-Trans · Final defence"

    s = new_slide(deck, "Final project defence    /    GSB cohort", dark=True)
    label(s, .65, 1.18, 8.28, 2.72, "Does a Qwen paraphrase\nhelp predict the next\npurchase?", 50, WHITE, font=SERIF)
    label(s, .69, 4.22, 7.78, 1.04, "We rewrote financial asset cards and measured what changed in a fixed TF-IDF recommender.", 23, WHITE)
    rect(s, 9.13, 1.36, .022, 3.43, "577771")
    label(s, 9.53, 1.76, 3.04, 1.03, f"{wins}/12", 55, MINT, True)
    label(s, 9.60, 3.16, 2.72, 1.32, "evaluation dates with a higher nDCG@10", 21, WHITE)
    label(s, .69, 6.24, 12, .39, "Mark Starchenko     /     Aleksei Kosychev     /     Konstantin Patrushev", 17, MINT)

    s = new_slide(deck, "Experimental design", "One change to the asset card")
    label(s, .67, 1.65, 12, .55, "Both methods rank every eligible asset for each customer using only information available before the cutoff.", 19, GRAY)
    for x, cap, name, desc, fill in [
        (.67, "CONTROL", "Original + original", "The second view repeats the six original fields.", WHITE),
        (6.82, "QWEN3-1.7B", "Original + paraphrase", "The second view uses Qwen’s cached rendering of the same fields.", PALE)
    ]:
        rect(s, x, 2.5, 5.85, 2.15, fill)
        rect(s, x, 2.5, 5.85, .06, EDGE if cap=="CONTROL" else TEAL)
        label(s, x+.22, 2.73, 5.36, .26, cap, 13, TEAL, True)
        label(s, x+.20, 3.10, 5.39, .48, name, 26, INK, font=SERIF)
        label(s, x+.22, 3.78, 5.34, .66, desc, 17, GRAY)
    label(s, .69, 4.99, 11.92, .29, "IDENTICAL IN BOTH RUNS", 13, TEAL, True)
    label(s, .69, 5.44, 12.0, .51, "Equal-weight TF-IDF views   →   buy-count-weighted customer profile   →   cosine top 10", 20, INK, True)
    label(s, .69, 6.18, 12, .49, "Target: purchases over the next 30 days. Previously bought assets remain eligible.", 17, GRAY)

    s = new_slide(deck, "Temporal evaluation", "The text gain appears on all 12 dates")
    cards_panel(s, .69, "First six windows", "Original "+fmt(primary["ndcg"]["full_raw"])+"   →   Qwen "+fmt(primary["ndcg"]["full_para"]),
                first, m1["delta"], m1["ci97.5"], "97.5%")
    cards_panel(s, 6.84, "Six follow-up windows", "Original "+fmt(follow_sum["ndcg"]["raw"])+"   →   Qwen "+fmt(follow_sum["ndcg"]["qwen"]),
                second, m2["delta"], m2["ci95"], "95%")
    label(s, .69, 6.76, 12, .19, "Bars show absolute changes in nDCG@10 on the same customers. Intervals resample customers across dates.", 10.5, GRAY)

    s = new_slide(deck, "Follow-up controls   /   six windows", "Repeat purchases explain most of the gain")
    label(s, .7, 1.82, 5.0, 1.02, f"{percent}%", 60, TEAL, True)
    label(s, .72, 3.05, 4.8, .97, "of the gain over the original cards came from previously bought assets.", 21)
    rect(s, .72, 4.36, 4.5, .20, EDGE)
    rect(s, .72, 4.36, 4.5*rep/(rep+fresh), .20, TEAL)
    label(s, .72, 4.78, 4.9, .39, "Repeat purchases    "+signed(rep), 17, TEAL, True)
    label(s, .72, 5.28, 4.9, .39, "New to the customer    "+signed(fresh), 17, GRAY)
    label(s, 6.13, 1.96, 6.5, .4, "Second card view", 19, INK, True)
    label(s, 10.44, 1.99, 2.06, .32, "nDCG@10", 14, GRAY, True, align=PP_ALIGN.RIGHT)
    arm = follow_sum["ndcg"]
    table_rows(s, 6.11, 2.5, 6.51, [(name, fmt(arm[k])) for k,name in [
        ("raw","Original card"),("mask_template","Template on Qwen-edited cards"),("qwen","Qwen paraphrase"),
        ("shuffled","Shuffled text within category"),("identity","Unique asset ID")]],.59,16.5,2)
    label(s, 6.2, 5.72, 6.3, .72, "The ID gives an exact match when a customer buys the same asset again.", 16, GRAY)
    label(s, .72, 6.67, 12, .25, "The repeat and new contributions use the same ideal ranking. Asset ID is an exploratory control.", 12, GRAY)

    s = new_slide(deck, "Failure case   /   November 2022", "A purchased stock fell out of the top ten")
    ex = examples["worsens"]["purchased"]
    fields = ex["raw_fields"]
    label(s, .7, 1.75, 5.55, .3, "SOURCE CARD", 13, TEAL, True)
    label(s, .69, 2.19, 5.45, .55, fields["name"], 24, INK, True)
    for j,(a,b) in enumerate([("Category",fields["category"]),("Subcategory",fields["subcategory"]),
                                ("Sector",fields["sector"]),("Industry",fields["industry"]),("Market",fields["market"])]):
        y = 2.98 + .42*j
        label(s,.7,y,1.62,.34,a,15,GRAY)
        label(s,2.25,y,3.8,.34,b,16,INK,True)
    rect(s, 6.34, 1.75, 6.28, 3.56, PALE)
    label(s, 6.65, 2.06, 5.6, .33, "QWEN’S EXACT OUTPUT", 13, TEAL, True)
    label(s, 6.64, 2.6, 5.65, 2.05, "“"+ex["cached_response"]+"”", 24, INK, font=SERIF)
    rule(s, .69, 5.58, 11.94)
    ranks = examples["worsens"]["rankings"]
    label(s, .72, 5.88, 2.74, .72, f'{ranks["raw"]["target_rank"]} → {ranks["para"]["target_rank"]}', 34, RED, True)
    label(s, 3.2, 5.86, 9.2, .87, "Qwen called Utilities a market. The rank change reflects all rewritten cards; the effect of this phrase alone is unknown.", 18, GRAY)

    s = new_slide(deck, "System comparison   /   first six windows", "Purchase history gives a stronger ranking")
    base = primary["ndcg"]
    label(s, .7, 1.82, 7.02, .37, "Method", 18, INK, True)
    label(s, 5.93, 1.82, 1.88, .36, "nDCG@10", 16, GRAY, True, align=PP_ALIGN.RIGHT)
    table_rows(s, .68, 2.32, 7.23, [
        ("Original card TF-IDF",fmt(base["full_raw"])),("TF-IDF with Qwen cards",fmt(base["full_para"])),
        ("Latest Buy",fmt(base["latest_buy"])),("Latest Buy + mE5 fill",fmt(base["e5_prior"])),
        ("Repeat-purchase regression + mE5 fill",fmt(branch["additional"]["ndcg"]["base"]))],.65,17,1)
    rect(s, 8.23, 1.88, 4.39, 3.94, INK)
    label(s, 8.50, 2.16, 3.86, .66, "Adding text to the top 20 mE5 candidates", 18, WHITE, True)
    strong = primary["contrasts"]["strong_shortlist_vs_intact"]
    label(s, 8.48, 3.11, 3.99, .75, signed(strong["delta"]), 32, MINT, True)
    label(s, 8.51, 3.99, 3.93, 1.19, "Change in nDCG@10\n95% CI "+ci(strong["ci95"]), 16, WHITE)
    label(s,.7,6.16,11.9,.59,"Latest Buy ranks past purchases by recency. The mE5 encoder fills free slots with similar assets.",17,GRAY)

    s = new_slide(deck, "Conclusion   /   full-system follow-up", "A separate Qwen signal for repeat purchases", dark=True)
    label(s, .69, 1.82, 12, .89, "The paraphrase improved TF-IDF retrieval. Mark used Qwen3-8B to score each past asset for a repeat purchase.", 22, WHITE)
    mm = mark["methods"]
    before, after = (mm[k]["macro_all_warm"] for k in ("lr_tune_e5ft","lr_tune_llm8_e5ft"))
    for x,num,what in [(.7,before,"Regression + tuned mE5 fill"),(6.86,after,"Add Qwen’s score and its within-user rank")]:
        label(s,x,3.05,5.7,.82,fmt(num),44,MINT,True)
        label(s,x,4.02,5.66,.83,what,20,WHITE)
    rule(s,.72,5.06,11.89,"49616A")
    label(s,.72,5.36,11.92,.56,f"{signed(after-before)} nDCG@10 across all customers on six earlier dates.",23,WHITE,True)
    label(s,.72,6.19,11.84,.54,"Mark’s run (8be3b48). Independent validation on new dates requires pair scores and tuned mE5 vectors.",15,MINT)

    s = new_slide(deck,"Backup   /   package check","FKN example package",appendix=True)
    label(s,.7,1.7,12,.49,"500 customers  ·  71 with purchases  ·  60 days  ·  all-user nDCG@10",19,GRAY)
    label(s,.7,2.48,5.74,.42,"Course references",20,INK,True)
    label(s,6.85,2.48,5.6,.42,"Team runs on the same package",20,INK,True)
    official = [(name,fmt(reference[k]["ndcg_at_10"])) for k,name in [
        ("popularity","Popularity"),("cbf","Content-based filtering"),("latest_buy","Latest Buy"),
        ("latest_buy_or_sell","Latest Buy or Sell"),("llmrec_encoder","Supplied LLM Encoder")]]
    official.append(("Supplied LLM Ranker",fmt(ranker["llmrank"]["ndcg_at_10"])))
    table_rows(s,.69,3.03,5.78,official,.46,15)
    pkg = experiment["package"]["ndcg"]
    table_rows(s,6.83,3.03,5.77,[("Original card TF-IDF",fmt(pkg["full_raw"])),("TF-IDF with Qwen cards",fmt(pkg["full_para"])),
               ("Team regression + mE5 fill",fmt(run["metrics"]["ndcg_at_10"]))],.61,16,2)
    label(s,6.94,5.20,5.48,.8,"Text gain  "+signed(pkg["full_para"]-pkg["full_raw"])+"\n97.5% CI  "+ci(experiment["package"]["contrasts"]["generated_card"]["ci97.5"]),15,GRAY)
    label(s,.7,6.39,11.93,.41,"The FKN evaluator verified the team CSV. These runs cover the FKN example only.",17,TEAL,True)

    s = new_slide(deck,"Backup   /   method and uncertainty","How the comparison can be checked",appendix=True)
    info = [
        ("Customer and target", "Warm customers have at least one prior purchase. Each test target is an eligible asset bought in the next 30 days."),
        ("Aggregation", "Score the first ten ranks with binary nDCG. Empty targets score zero. Average customers within each date, then give each date equal weight."),
        ("Two sets of dates", f"First six: {primary['user_windows']:,} customer-windows, {primary['buyer_windows']:,} with purchases. Follow-up: {follow_sum['user_windows']:,} customer-windows, {follow_sum['buyer_windows']:,} with purchases."),
        ("Uncertainty", "4,000 customer-cluster bootstrap draws. The first study covered two primary contrasts (97.5% intervals). The follow-up uses 95% intervals."),
        ("Qwen inference", "736 cached prompts, up to 40 output words. Use the source card for missing or invalid answers. First six windows: 0 invalid; 1 then 4 missing on the last two dates."),
    ]
    for j,(head,desc) in enumerate(info):
        y=1.82+.93*j
        rule(s,.69,y,11.93)
        label(s,.72,y+.16,2.69,.57,head,17,TEAL,True)
        label(s,3.53,y+.12,8.89,.73,desc,17,INK)
    label(s,.71,6.64,11.89,.25,"Closest method: the course Encoder, inspired by LLM-Rec (Lyu et al., 2024). All windows come from one bank.",12.5,GRAY)

    s = new_slide(deck,"Backup   /   evidence","Contributions and reproducibility",appendix=True)
    for x,n,desc in [(.7,"Aleksei Kosychev","Encoder experiments, Kaggle inference, temporal evaluation and pipeline integration."),
                     (4.82,"Mark Starchenko","Repeat-purchase regression, LoRA ranker and the full-list comparison."),
                     (8.81,"Konstantin Patrushev","Shortlist reranking, matched controls and ranking-error analysis.")]:
        label(s,x,1.91,3.68,.41,n,19,TEAL,True)
        label(s,x,2.48,3.68,1.05,desc,16,INK)
    rule(s,.7,3.74,11.92)
    label(s,.7,3.98,3.5,.42,"Local experiment files",18,INK,True)
    label(s,.7,4.54,11.9,.58,"final-project/llm-fill-study/outputs/  ·  metrics.json, card_controls.json, branch_metrics.json, examples.json",16,GRAY)
    label(s,.7,5.22,11.9,.57,"Run from the repository root: python -B final-project/llm-fill-study/run.py",17,INK)
    link = label(s,.7,5.97,11.90,.49,"Mark’s published experiment   ·   starchenko/final-llm-fill   ·   8be3b48",17,TEAL,True)
    link.text_frame.paragraphs[0].runs[0].hyperlink.address = (
        "https://github.com/ak1232320/rec-sys-hw1/tree/"+REV+"/final-project/starchenko")
    label(s,.7,6.57,11.92,.31,"FKN predictions.csv SHA-256 starts with "+run["predictions_sha256"][:16]+". Full digest in evaluator_output_predictions_csv.json.",12,GRAY)

    assert len(deck.slides) == len(NOTES)
    for i,(slide,(speaker,time,title,speech,cue)) in enumerate(zip(deck.slides,NOTES)):
        delivery = f"English speaking notes\n{DELIVERY_EN[i]}\n\n" if i < len(DELIVERY_EN) else ""
        slide.notes_slide.notes_text_frame.text = f"{speaker}  ·  {time}\n\n{delivery}{title}\n{speech}\n\nК вопросам. {cue}"
    deck.save(HERE/"team4_defence.pptx")


def make_notes():
    font_dir = Path("C:/Windows/Fonts")
    for name,file in [("Body","segoeui.ttf"),("Strong","segoeuib.ttf"),("Title","georgia.ttf")]:
        pdfmetrics.registerFont(TTFont(name,str(font_dir/file)))
    dest = HERE/"team4_speech_ru.pdf"
    doc = SimpleDocTemplate(str(dest),pagesize=A4,leftMargin=21*mm,rightMargin=20*mm,
                            topMargin=18*mm,bottomMargin=18*mm,title="Команда 4 · Текст защиты",author="Команда 4")
    def style(name,font,size,leading,colour,after):
        return ParagraphStyle(name,fontName=font,fontSize=size,leading=leading,textColor=colors.HexColor("#"+colour),spaceAfter=after)
    text_style = style("body","Body",11,15.3,INK,7)
    cue_style = style("cue","Body",9.5,13,GRAY,12)
    tag_style = style("tag","Strong",9.5,13,TEAL,2)
    head_style = style("head","Title",18,23,INK,4)
    page_style = style("title","Title",24,30,INK,11)
    story = []
    for start,end,page in [(0,3,"Текст выступления"),(3,5,"От результата к примеру"),(5,7,"Вывод команды"),(7,10,"Ответы на вопросы")]:
        if start:
            story.append(PageBreak())
        story.extend([Paragraph("КОМАНДА 4  /  FAR-TRANS",tag_style),Paragraph(page,page_style)])
        if not start:
            story.append(Paragraph("Основная часть — около 6 минут. Распределение реплик предложено для репетиции втроём. Время в заголовках отсчитывается от начала выступления.",cue_style))
        for idx in range(start,end):
            speaker,time,title,speech,cue = NOTES[idx]
            story.extend([Spacer(1,5),Paragraph(f"СЛАЙД {idx+1:02}   /   {speaker.upper()}   /   {time}",tag_style),
                          Paragraph(escape(title),head_style),Paragraph(escape(speech),text_style),
                          Paragraph("К вопросам. "+escape(cue),cue_style)])
    def footer(canvas,document):
        canvas.setFillColor(colors.HexColor("#"+GRAY))
        canvas.setFont("Body",9)
        canvas.drawString(21*mm,10*mm,"FAR-Trans   /   Заметки докладчиков")
        canvas.drawRightString(A4[0]-20*mm,10*mm,str(document.page))
    doc.build(story,onFirstPage=footer,onLaterPages=footer)


if __name__ == "__main__":
    make_deck()
    make_notes()
    office = shutil.which("soffice") or "C:/Program Files/LibreOffice/program/soffice.com"
    with tempfile.TemporaryDirectory() as tmp:
        profile = Path(tmp).as_uri()
        pdf_options = 'pdf:impress_pdf_Export:{"UseTaggedPDF":{"type":"boolean","value":"false"}}'
        subprocess.run([office,f"-env:UserInstallation={profile}","--headless","--convert-to",
                        pdf_options,"--outdir",str(HERE),str(HERE/"team4_defence.pptx")],check=True)
