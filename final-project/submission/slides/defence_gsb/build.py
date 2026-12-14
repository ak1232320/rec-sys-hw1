"""Team 4 defence on the official GSB results: editable deck (PPTX -> PDF) and speaking notes (Russian and English).

  python -B final-project/submission/slides/defence_gsb/build.py
Every number comes from the run outputs cited in the paper (final-project/gsb/outputs, final-project/llm-fill-study,
final-project/patrushev, Starchenko's pinned branch). Visual system and helpers follow defence_v2/build.py; fonts are
Georgia and Arial so the deck renders the same on Windows and macOS. PDF export uses LibreOffice (soffice).
"""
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
GSB = ROOT / "final-project/gsb/outputs"
STUDY = ROOT / "final-project/llm-fill-study/outputs"
REV = "8be3b4800d94459e22264b018744dcd17dffdae0"
CREAM, WHITE, INK, GRAY = "F8F7F1", "FFFFFF", "152E37", "465D61"
TEAL, MINT, PALE, EDGE, RED, LIGHT = "00655E", "A4E3C9", "E3F1E9", "CCD6CF", "AC4735", "7FA9A3"
SANS, SERIF = "Arial", "Georgia"
W, H = 13.333333, 7.5


def read(p):
    return json.loads(Path(p).read_bytes())


def git_json(path):
    return json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REV}:{path}"]))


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
    shape = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - r), Inches(y - r), Inches(2 * r), Inches(2 * r))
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
    label(s, .66, .36, 11, .29, section.upper(), 13, MINT if dark else TEAL, True)
    if title:
        if len(title) > 62:                                            # keep every title on one line
            raise ValueError(f"title too long ({len(title)}): {title}")
        label(s, .63, .80, 12.1, .9, title, 32, WHITE if dark else INK, font=SERIF)
    rule(s, .66, 7.02, 12.0, "49616A" if dark else EDGE)
    label(s, .66, 7.09, 10, .23, "TEAM 4   /   FAR-TRANS   /   GSB" + ("   /   BACKUP" if appendix else ""),
          10, MINT if dark else GRAY, True)
    label(s, 11.77, 7.075, .87, .25, f"{len(deck.slides):02}", 11, MINT if dark else GRAY, align=PP_ALIGN.RIGHT)
    return s


def table(s, x, y, widths, header, rows, height=.52, font=16, highlight=(), head_font=13):
    """Rows of text; the first column is left-aligned, the others right-aligned."""
    total = sum(widths)
    xs = [x + sum(widths[:k]) for k in range(len(widths))]
    for k, (cx, w, text) in enumerate(zip(xs, widths, header)):
        label(s, cx + (.1 if k == 0 else 0), y, w - .12, .4, text, head_font, GRAY, True,
              align=None if k == 0 else PP_ALIGN.RIGHT)
    rule(s, x, y + .44, total, INK)
    for i, row in enumerate(rows):
        top = y + .5 + i * height
        if i in highlight:
            rect(s, x, top, total, height, PALE)
        for k, (cx, w, text) in enumerate(zip(xs, widths, row)):
            label(s, cx + (.1 if k == 0 else 0), top + .03, w - .14, height - .06, text, font,
                  TEAL if (i in highlight and k > 0) else INK, bold=i in highlight,
                  align=None if k == 0 else PP_ALIGN.RIGHT, center=True)
        rule(s, x, top + height, total)
    return y + .5 + len(rows) * height


def f4(v):
    return f"{v:.4f}"


def f6(v):
    return f"{v:.6f}"


def sg(v, d=4):
    return f"{v:+.{d}f}".replace("-", "−")


def ci(values, d=4):
    return f"[{sg(values[0], d)}, {sg(values[1], d)}]"


def ru(v, d=4):
    return f"{abs(v):.{d}f}".replace(".", ",")


def ru_sg(v, d=4):
    return ("плюс " if v >= 0 else "минус ") + ru(v, d)


def ru_ci(values, d=4):
    return "от " + ru_sg(values[0], d) + " до " + ru_sg(values[1], d)


def en_sg(v, d=4):
    return ("plus " if v >= 0 else "minus ") + f"{abs(v):.{d}f}"


def load():
    d = dict(card=read(GSB / "card_pair.json"), runs=read(GSB / "generation_runs.json"), sel=read(GSB / "selection.json"),
             off=read(GSB / "official.json"), lsel=read(GSB / "llm_selection.json"), loff=read(GSB / "llm_official.json"),
             lev=read(GSB / "llm_evaluator_output.json"), lt=read(GSB / "llm_timing.json"), lrun=read(GSB / "llm_run.json"),
             metrics=read(STUDY / "metrics.json"), follow=read(STUDY / "card_controls.json"),
             examples=read(STUDY / "examples.json")["examples"],
             kp=read(ROOT / "final-project/patrushev/outputs/FAR_Trans_GSB_Final_433_v2/official_metrics.json"),
             dev=read(ROOT / "final-project/submission/outputs/dev_summary.json"),
             mark=git_json("final-project/starchenko/outputs/final_combined_metrics.json"))
    sub = d["lrun"]["files"][d["lrun"]["method"]]
    if len({sub["predictions_sha256"], d["lev"]["predictions_sha256"], d["loff"]["predictions_sha256"]}) != 1:
        raise ValueError("Submitted file, evaluator output and comparison disagree.")
    return d


def numbers(d):
    c, r, lo, ls = d["card"]["contrasts"], d["runs"], d["loff"], d["lsel"]
    m = lo["methods"]
    n = dict(
        orig=d["card"]["our_card_arms"]["card_original"]["ndcg_at_10"], qwen=d["card"]["our_card_arms"]["card_qwen"]["ndcg_at_10"],
        course=d["card"]["course_references"]["llmrec_encoder"]["ndcg_at_10"], lb=d["card"]["course_references"]["latest_buy"]["ndcg_at_10"],
        b=c["our_qwen_vs_original"]["total"], a=c["course_qwen_vs_original"]["total"], tmpl=c["our_qwen_vs_template"]["total"],
        perm=-c["our_qwen_vs_permuted"]["total"]["mean_diff"], rep=c["our_qwen_vs_original"]["repeat_part"]["mean_diff"],
        new=c["our_qwen_vs_original"]["new_part"],
        med=r["summary"]["official"]["median"], pos=r["summary"]["official"]["positive"],
        clear=sum(x["official"]["ci95"][0] > 0 for x in r["runs"].values()), vmed=r["summary"]["validation"]["median"],
        f32=r["runs"]["greedy_float32"]["official"]["mean_diff"],
        isin=d["card"]["our_card_arms"]["card_isin_identity"]["ndcg_at_10"],
        permuted=d["card"]["our_card_arms"]["card_qwen_permuted"]["ndcg_at_10"],
        sub=m["team4_ranker_qwen"]["ndcg_at_10"], base=m["team4_ranker"]["ndcg_at_10"], ctrl=m["team4_ranker_original_card"]["ndcg_at_10"],
        d=lo["contrasts"]["team4_ranker_qwen-team4_ranker"]["total"],
        dc=lo["contrasts"]["team4_ranker_qwen-team4_ranker_original_card"]["total"],
        dlb=lo["contrasts"]["team4_ranker_qwen-latest_buy"]["total"],
        vd=ls["contrasts"]["binary_qwen-team4_ranker"], gen=d["lt"]["seconds"]["recommendation_generation"],
        train=d["lt"]["seconds"]["training_once"],
        m4=d["mark"]["paired_labelled"]["lr_tune_llm_e5ft-lr_tune_e5ft"],
        r0=d["examples"]["worsens"]["rankings"]["raw"]["target_rank"], r1=d["examples"]["worsens"]["rankings"]["para"]["target_rank"],
        h=d["kp"]["paired_vs"]["R_llm-R_llm_blind"], e5=d["kp"]["paired_vs"]["R_e5-e5_blend"], free=d["kp"]["users_with_free_slot"])
    return n


def make_deck(d, n):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(W), Inches(H)
    deck.core_properties.title = "Does a Qwen paraphrase of an asset card help recommend the next purchase?"
    deck.core_properties.author = "Mark Starchenko, Aleksei Kosychev, Konstantin Patrushev"
    deck.core_properties.subject = "Team 4 · FAR-Trans · GSB final defence"

    # 1 Title
    s = new_slide(deck, "Final project defence    /    GSB cohort", dark=True)
    label(s, .65, 1.15, 8.3, 2.9, "Does a Qwen paraphrase of an\nasset card help recommend\nthe next purchase?", 44, WHITE, font=SERIF)
    label(s, .69, 4.30, 7.9, 1.0, "One change to the card text, tested on the official list of 433 customers and inside a learned ranker.", 21, WHITE)
    rect(s, 9.13, 1.36, .022, 3.43, "577771")
    label(s, 9.53, 1.70, 3.3, 1.0, sg(n["med"]), 50, MINT, True)
    label(s, 9.60, 2.95, 3.0, 1.6, f"median nDCG@10 gain of eight paraphrase runs; {n['clear']} of 8 intervals above zero", 18, WHITE)
    label(s, .69, 6.24, 12, .39, "Mark Starchenko     /     Aleksei Kosychev     /     Konstantin Patrushev", 17, MINT)

    # 2 Short answer
    s = new_slide(deck, "Answer first", "A small, unstable gain that comes from repeat purchases")
    rows = [("Text-only recommender",
             f"Our first paraphrase run gains {sg(n['b']['mean_diff'])} nDCG@10 on the official list. Over eight generation runs the median gain is "
             f"{sg(n['med'])}, and only {n['clear']} of 8 intervals lie above zero."),
            ("Mechanism",
             f"Assets the customer already bought carry the gain ({sg(n['rep'])}; new assets {sg(n['new']['mean_diff'])}). "
             f"Paraphrases shuffled within a category score even higher ({sg(n['perm'])})."),
            ("Learned ranker",
             f"The LLM-based file we submit scores {f4(n['sub'])} against {f4(n['base'])} for the same ranker without generated text "
             f"({sg(n['d']['mean_diff'])}, interval includes zero), and {sg(n['dlb']['mean_diff'])} over Latest Buy.")]
    for j, (head, text) in enumerate(rows):
        y = 1.95 + 1.5 * j
        rule(s, .69, y, 11.93)
        label(s, .72, y + .2, 3.0, .9, head, 20, TEAL, True)
        label(s, 3.85, y + .18, 8.75, 1.2, text, 19, INK)
    rule(s, .69, 6.45, 11.93)
    label(s, .72, 6.56, 11.9, .3, "Official GSB list: 433 customers, cutoff 1 September 2021, 60-day window. 95% intervals, paired by customer.", 12, GRAY)

    # 3 Design
    s = new_slide(deck, "Experimental design", "One change: Qwen rewrites the second view of each card")
    label(s, .67, 1.78, 12, .5, "Both arms rank all 785 eligible assets for each customer, using only information available before the cutoff.", 18, GRAY)
    for x, cap, name, desc, fill in [
            (.67, "CONTROL", "Original + original", "The second view repeats the six original fields.", WHITE),
            (6.82, "TREATMENT  ·  QWEN3-1.7B", "Original + paraphrase", "The second view is Qwen's rendering of the same six fields, generated once per card.", PALE)]:
        rect(s, x, 2.5, 5.85, 2.15, fill)
        rect(s, x, 2.5, 5.85, .06, EDGE if cap == "CONTROL" else TEAL)
        label(s, x + .22, 2.73, 5.36, .26, cap, 13, TEAL, True)
        label(s, x + .20, 3.10, 5.39, .48, name, 26, INK, font=SERIF)
        label(s, x + .22, 3.78, 5.34, .7, desc, 16, GRAY)
    label(s, .69, 4.99, 11.92, .29, "IDENTICAL IN BOTH ARMS", 13, TEAL, True)
    label(s, .69, 5.42, 12.0, .51, "Equal-weight TF-IDF views   →   buy-count-weighted customer profile   →   cosine top 10", 20, INK, True)
    label(s, .69, 6.16, 12, .49, "Fields: name, category, subcategory, sector, industry, market. Previously bought assets remain eligible.", 16, GRAY)

    # 4 Official result
    s = new_slide(deck, "Official GSB list   /   433 customers", f"On the official list our first run gains {sg(n['b']['mean_diff'])} nDCG@10")
    t = n["card"] = d["card"]
    table(s, .69, 1.85, [6.6, 1.9, 3.43], ["Card text seen by the same recommender", "nDCG@10", "Minus its control"], [
        ("A · original card (course control)", f6(t["course_references"]["original_text_cbf"]["ndcg_at_10"]), ""),
        ("A · original + Qwen (course Encoder run)", f6(n["course"]), f"{sg(n['a']['mean_diff'])} {ci(n['a']['ci95'])}"),
        ("B · original card (our control)", f6(n["orig"]), ""),
        ("B · original + Qwen (our first run)", f6(n["qwen"]), f"{sg(n['b']['mean_diff'])} {ci(n['b']['ci95'])}"),
        ("Literal template on the cards Qwen changed", f6(t["our_card_arms"]["card_template_on_qwen_edits"]["ndcg_at_10"]),
         f"Qwen − template {sg(n['tmpl']['mean_diff'])}")], .56, 16, highlight=(3,))
    label(s, .72, 5.55, 11.9, .9, f"Same model revision and prompt in A and B, equal controls: the difference lies in the generated text. "
                                  f"Better for {n['b']['better']} customers, worse for {n['b']['worse']}.", 16, GRAY)
    label(s, .72, 6.45, 11.9, .3, f"For scale: Latest Buy scores {f6(n['lb'])} on the same list. Package evaluator; 95% intervals, 10,000 paired draws.", 12, GRAY)

    # 5 Generation runs
    s = new_slide(deck, "Stability across generations", f"Eight generations: median gain {sg(n['med'])}, only {n['clear']} of 8 above zero")
    labels = {"greedy_bfloat16": "Greedy, bfloat16 (our first run, B)", "greedy_float32": "Greedy, float32", "greedy_float16": "Greedy, float16",
              **{f"sample{k}_float32": f"Sampled, seed {k}" for k in range(1, 6)}}
    lo_, hi_ = -.008, .020
    x0, width = 4.55, 5.3
    xs = lambda v: x0 + (v - lo_) / (hi_ - lo_) * width
    top = 1.95
    for k, (key, name) in enumerate(labels.items()):
        e = d["runs"]["runs"][key]["official"]
        y = top + .5 * k
        first = key == "greedy_bfloat16"
        label(s, .72, y - .14, 3.7, .3, name, 15, INK, first)
        rect(s, xs(e["ci95"][0]), y - .012, xs(e["ci95"][1]) - xs(e["ci95"][0]), .024, TEAL if first else LIGHT)
        dot(s, xs(e["mean_diff"]), y, .075, TEAL if first else LIGHT)
        label(s, 10.15, y - .14, 2.5, .3, f"{sg(e['mean_diff'])} {ci(e['ci95'])}", 13, TEAL if first else GRAY, first, align=PP_ALIGN.RIGHT)
    rect(s, xs(0), top - .3, .014, .5 * 8 + .15, GRAY)
    label(s, xs(0) - .3, top + 4.0, .6, .25, "0", 11, GRAY, align=PP_ALIGN.CENTER)
    label(s, .72, 6.15, 11.9, .7, f"Rule fixed before the runs: claim a benefit only if all eight gains are positive on both customer sets. Not met: "
                                  f"{n['pos']} of 8 positive on the official list. On the seven validation months all 8 are positive (median {sg(n['vmed'])}).", 14, GRAY)

    # 6 Mechanism
    s = new_slide(deck, "Mechanism   /   official list", "The gain comes from assets customers already owned")
    rep, new = n["rep"], n["new"]["mean_diff"]
    label(s, .7, 1.95, 5.0, 1.0, sg(rep), 54, TEAL, True)
    label(s, .72, 3.0, 4.9, .9, "nDCG@10 gain earned by assets the customer had bought before", 19)
    label(s, .72, 4.1, 4.9, .5, f"Assets new to the customer   {sg(new)}", 18, GRAY, True)
    label(s, .72, 4.6, 4.9, .4, f"95% interval {ci(n['new']['ci95'])}", 14, GRAY)
    table(s, 6.1, 1.95, [4.6, 1.9], ["Second view of the card", "nDCG@10"], [
        ("Original card", f6(n["orig"])), ("Qwen paraphrase", f6(n["qwen"])),
        ("Paraphrases shuffled within category", f6(n["permuted"])), ("The asset's own ISIN", f6(n["isin"]))], .56, 16, highlight=(1,))
    label(s, 6.15, 5.0, 6.4, 1.2, "Both controls make a card less similar to its neighbours, so the customer's own past assets move up.", 16, GRAY)
    label(s, .72, 6.5, 11.9, .3, "Repeat and new parts share the same ideal DCG, so they add up to the total gain.", 12, GRAY)

    # 7 Failure case
    s = new_slide(deck, "Failure case   /   November 2022", f"Qwen mixed up the fields; the bought stock fell from {n['r0']} to {n['r1']}")
    ex = d["examples"]["worsens"]["purchased"]
    fields = ex["raw_fields"]
    label(s, .7, 1.85, 5.55, .3, "SOURCE CARD", 13, TEAL, True)
    label(s, .69, 2.25, 5.45, .55, fields["name"], 24, INK, True)
    for j, (a, b) in enumerate([("Category", fields["category"]), ("Subcategory", fields["subcategory"]),
                                ("Sector", fields["sector"]), ("Industry", fields["industry"]), ("Market", fields["market"])]):
        y = 3.02 + .42 * j
        label(s, .7, y, 1.62, .34, a, 15, GRAY)
        label(s, 2.25, y, 3.8, .34, b, 16, INK, True)
    rect(s, 6.34, 1.85, 6.28, 3.45, PALE)
    label(s, 6.65, 2.14, 5.6, .33, "QWEN'S EXACT OUTPUT", 13, TEAL, True)
    label(s, 6.64, 2.66, 5.65, 2.05, "“" + ex["cached_response"] + "”", 23, INK, font=SERIF)
    rule(s, .69, 5.6, 11.94)
    label(s, .72, 5.85, 2.74, .72, f"{n['r0']} → {n['r1']}", 34, RED, True)
    label(s, 3.2, 5.83, 9.4, .9, "It dropped the exchange code, called the industry a sector and the sector a market. Other cards and term weights "
                                 "changed too, so this sentence is not the only cause.", 16, GRAY)
    label(s, .72, 6.68, 11.9, .25, "Twelve-date study before the package (cutoff 1 November 2022, 30 days); exported rankings in llm-fill-study/outputs/examples.json.", 11, GRAY)

    # 8 Learned ranker
    s = new_slide(deck, "Strong ranker   /   LLM-based benchmark file", "Inside a learned ranker the paraphrase adds nothing measurable")
    m, c = d["lsel"]["ndcg_at_10"], d["lsel"]["contrasts"]
    rows = []
    for cand, loss in (("rank_qwen", "LambdaRank"), ("binary_qwen", "Cross-entropy (submitted)"), ("blend_qwen", "Both losses")):
        ctrl = cand.replace("_qwen", "_original")
        rows.append((loss, f4(m[ctrl]), f4(m[cand]), sg(c[f"{cand}-{ctrl}"]["mean_diff"])))
    label(s, .7, 1.8, 7.0, .35, "Seven validation months (Jan–Jul 2021), chosen before the official run", 15, INK, True)
    table(s, .69, 2.2, [3.1, 1.45, 1.45, 1.35], ["Loss", "Original card", "+ Qwen", "Difference"], rows, .55, 15, highlight=(1,))
    label(s, .72, 4.55, 7.2, 1.3, f"Non-LLM ranker (team4_ranker) on validation: {f4(m['team4_ranker'])}. Features: own trades, other customers, "
                                  "co-purchases, prices, mE5 card similarity; LightGBM.", 14, GRAY)
    rect(s, 8.25, 1.85, 4.37, 4.2, INK)
    label(s, 8.5, 2.05, 3.9, .3, "OFFICIAL LIST, 433 CUSTOMERS", 12, MINT, True)
    for j, (name, val) in enumerate([("Submitted: ranker + Qwen", f6(n["sub"])), ("No generated text", f6(n["base"])),
                                     ("Original card only", f6(n["ctrl"]))]):
        y = 2.5 + .52 * j
        label(s, 8.5, y, 2.6, .45, name, 14, WHITE, j == 0)
        label(s, 11.05, y, 1.4, .45, val, 15, MINT if j == 0 else WHITE, True, align=PP_ALIGN.RIGHT)
    label(s, 8.5, 4.2, 3.95, .5, sg(n["d"]["mean_diff"]), 32, MINT, True)
    label(s, 8.5, 4.9, 3.95, 1.0, f"vs no generated text, 95% {ci(n['d']['ci95'])}\nvs original card only {sg(n['dc']['mean_diff'])} {ci(n['dc']['ci95'])}", 13, WHITE)
    label(s, .72, 6.3, 11.9, .55, f"Rule committed before any LLM-based ranker was scored (b765008). The gain over Latest Buy ({sg(n['dlb']['mean_diff'])}) "
                                  f"comes from the ranker, not from the LLM. Lists for 433 customers in {n['gen']:.1f} s; no LLM runs at prediction time.", 13, GRAY)

    # 9 Conclusion
    s = new_slide(deck, "Conclusion", "We submit the LLM-based ranker and keep the claim narrow", dark=True)
    items = [("Submitted", f"team4_ranker_qwen, {f6(n['sub'])} on the official list: {sg(n['dlb']['mean_diff'])} over Latest Buy, "
                           f"within noise of the same ranker without generated text."),
             ("Shown", "A Qwen paraphrase gives a small gain to a text-only recommender that depends on the generation run and comes "
                       "from repeat purchases. In a ranker that sees purchase history it is not measurable."),
             ("Not shown", "That LLMs cannot help with this task. We tested one model, one prompt and one pipeline."),
             ("Next", f"A fine-tuned Qwen3-4B repeat-purchase score (Starchenko): {sg(n['m4']['mean_diff'])} {ci(n['m4']['ci95'])} "
                      "on homework dates; to be tested inside this ranker on the same seven months.")]
    for j, (head, text) in enumerate(items):
        y = 1.95 + 1.18 * j
        rule(s, .69, y, 11.93, "49616A")
        label(s, .72, y + .15, 2.4, .5, head, 19, MINT, True)
        label(s, 3.2, y + .13, 9.4, 1.0, text, 17, WHITE)

    # 10 Backup: official table
    s = new_slide(deck, "Backup   /   official list", "All methods on the official GSB list", appendix=True)
    lm = d["loff"]["methods"]
    rows = [(nm, f6(lm[k]["ndcg_at_10"]), f"{lm[k]['hits_per_customer']:.2f}") for nm, k in [
        ("Popularity", "popularity"), ("Content-based filtering", "cbf"), ("Original-text TF-IDF (course)", "original_text_cbf"),
        ("Course Encoder, Qwen3-1.7B", "llmrec_encoder"), ("Latest Buy or Sell", "latest_buy_or_sell"), ("Latest Buy", "latest_buy"),
        ("Our method of 9 December (regression + mE5 fill)", "lr_prefix_e5_fill"), ("team4_ranker, no generated text (non-LLM baseline)", "team4_ranker"),
        ("Ranker + original-card similarity (matched control)", "team4_ranker_original_card"),
        ("Submitted: ranker + Qwen paraphrase (team4_ranker_qwen)", "team4_ranker_qwen")]]
    table(s, .69, 1.75, [8.4, 1.9, 1.63], ["Method", "nDCG@10", "Hits in top 10"], rows, .42, 14, highlight=(9,), head_font=12)
    label(s, .72, 6.62, 11.9, .25, f"Package evaluator, 433 customers. Submitted CSV SHA-256 {d['lev']['predictions_sha256'][:16]}…", 11, GRAY)

    # 11 Backup: twelve dates
    s = new_slide(deck, "Backup   /   before the package", "The same text also won on all twelve earlier dates", appendix=True)
    a = d["metrics"]["additional"]
    fs = d["follow"]["summary"]
    m1, m2 = a["contrasts"]["generated_card"], fs["contrasts"]["qwen_vs_raw"]
    dates1 = [(w["cutoff"][:7], v) for w, v in zip(d["metrics"]["windows"]["additional"], m1["per_window"])]
    dates2 = [(w["cutoff"][:7], v) for w, v in zip(d["follow"]["windows"], m2["per_window"])]
    for x, title, sub, dates, delta, interval, tag in [
            (.69, "Six dates, Nov 2021 – Nov 2022", f"Original {f6(a['ndcg']['full_raw'])}  →  Qwen {f6(a['ndcg']['full_para'])}", dates1, m1["delta"], m1["ci97.5"], "97.5%"),
            (6.84, "Six follow-up dates, May 2021 – Jul 2022", f"Original {f6(fs['ndcg']['raw'])}  →  Qwen {f6(fs['ndcg']['qwen'])}", dates2, m2["delta"], m2["ci95"], "95%")]:
        label(s, x, 1.77, 5.83, .33, title, 18, INK, True)
        label(s, x, 2.17, 5.83, .33, sub, 14, GRAY)
        rule(s, x, 2.66, 5.83)
        for j, (date, diff) in enumerate(dates):
            y = 3.0 + j * .36
            label(s, x, y - .12, 1.25, .27, date, 12.5, GRAY)
            start, span = x + 1.36, 2.95
            rect(s, start, y + .026, span, .010, EDGE)
            rect(s, start, y + .006, span * diff / .0009, .049, TEAL)
            label(s, x + 4.34, y - .13, 1.48, .29, sg(diff, 6), 13.5, INK, align=PP_ALIGN.RIGHT)
        rule(s, x, 5.25, 5.83)
        label(s, x, 5.38, 3.4, .6, sg(delta, 6), 28, TEAL, True)
        label(s, x, 6.05, 5.83, .33, f"{tag} interval {ci(interval, 6)}", 14, GRAY)
    label(s, .69, 6.62, 12, .25, "30-day windows, all customers with past purchases (zero for an empty target); same bfloat16 text as pair B.", 11, GRAY)

    # 12 Backup: protocol
    s = new_slide(deck, "Backup   /   protocol", "How the comparisons can be checked", appendix=True)
    info = [("Official list", "433 customers of the package, cutoff 1 September 2021, 60 days, 785 eligible assets. Package evaluator on every file."),
            ("Development", "The package's customer rule at monthly cutoffs Feb 2020 – Jul 2021; validation on Jan–Jul 2021, models trained only on closed label windows."),
            ("Uncertainty", "Official: 10,000 paired draws over customers. Validation: 4,000 draws keeping all months of a customer together."),
            ("Models, all < 8B", "Qwen3-1.7B rev. 70d244cc, 2,031,739,904 parameters; Qwen3-Embedding-0.6B, 595,776,512; "
                                 "multilingual-e5-base, 278,044,162; Qwen3-4B + LoRA rev. 1cfa9a72, 4,022,468,096."),
            ("Qwen inference", f"736 cached card prompts, up to 40 words; invalid answer → original card "
                               f"({d['lrun']['missing_paraphrases_official']} on the official list)."),
            ("Timing", f"{d['lt']['machine']} laptop CPU: training {n['train']:.0f} s once; lists for 433 customers {n['gen']:.1f} s, no LLM at prediction time.")]
    for j, (head, desc) in enumerate(info):
        y = 1.8 + .82 * j
        rule(s, .69, y, 11.93)
        label(s, .72, y + .14, 2.69, .55, head, 16, TEAL, True)
        label(s, 3.53, y + .11, 8.89, .7, desc, 15, INK)

    # 13 Backup: Hybrid
    s = new_slide(deck, "Backup   /   another LLM role", "Qwen reordering 20 fill candidates does not help either", appendix=True)
    kp = d["kp"]["paired_vs"]
    table(s, .69, 1.85, [7.4, 4.53], ["Qwen3-1.7B reorders 20 fill candidates behind the Latest Buy prefix", "Paired difference, 95%"], [
        ("Customer history shown vs hidden (same LLM-fill shortlist)", f"{sg(n['h']['mean_diff'])} {ci(n['h']['ci95'])}"),
        ("LLM ranking vs the LLM-fill shortlist's own order", f"{sg(kp['R_llm-llm_blend']['mean_diff'])} {ci(kp['R_llm-llm_blend']['ci95'])}"),
        ("LLM ranking vs the mE5 shortlist's own order", f"{sg(n['e5']['mean_diff'])} {ci(n['e5']['ci95'])}")], .6, 16)
    st = d["kp"]["answer_status"]["R_llm"]
    label(s, .72, 4.55, 11.9, 1.2, f"Only {n['free']} of 433 customers have a free slot. Main arm answers: {st['valid']} valid, {st['repaired']} repaired, "
                                   f"{st['fallback']} fallback to the shortlist order. Greedy decoding, MLX on an Apple M5.", 16, GRAY)
    label(s, .72, 6.55, 11.9, .3, "final-project/patrushev/outputs/FAR_Trans_GSB_Final_433_v2/official_metrics.json", 11, GRAY)

    # 14 Backup: contributions
    s = new_slide(deck, "Backup   /   evidence", "Contributions and reproducibility", appendix=True)
    for x, name, desc in [(.7, "Aleksei Kosychev", "Card paraphrases and embeddings on Kaggle, tests across dates and on the official list, mE5 fill, the learned ranker."),
                          (4.82, "Mark Starchenko", "Repeat-purchase regression, test of candidate order, fine-tuned Qwen3-4B repeat-purchase score."),
                          (8.81, "Konstantin Patrushev", "Qwen3-1.7B shortlist reranking, test of customer history, error tracing, LLM-based benchmark file.")]:
        label(s, x, 1.85, 3.75, .41, name, 18, TEAL, True)
        label(s, x, 2.35, 3.75, 1.3, desc, 15, INK)
    rule(s, .7, 3.85, 11.92)
    for j, line in enumerate([
            "python -B final-project/gsb/src/card_pair.py --package $PKG          # slides 4, 6",
            "python -B final-project/gsb/src/generation_runs.py --package $PKG    # slide 5",
            "python -B final-project/gsb/src/llm_select.py select|predict|evaluate  # slide 8, benchmark file",
            "python -B final-project/gsb/src/llm_timing.py --package $PKG         # timing   (PKG=FAR_Trans_GSB_Final_433_v2)"]):
        label(s, .7, 4.1 + .42 * j, 11.9, .35, line, 12.5, INK, font="Courier New")
    label(s, .7, 6.0, 11.9, .5, "Benchmark file: final-project/gsb/outputs/predictions_llm.csv · protocol final-project/gsb/llm_protocol.md · "
                                "paper final-project/submission/paper/team_paper.pdf", 13, GRAY)
    return deck


def notes(n):
    """(speaker, time, title, Russian text, Russian cue, English text) for every slide."""
    return [
        ("Марк", "0:00–0:20", "Вопрос",
         "Здравствуйте, мы команда 4: Марк Старченко, Алексей Косычев и Константин Патрушев. Мы проверяли одно конкретное применение "
         "языковой модели: помогает ли пересказ карточки актива от Qwen3-1.7B рекомендовать клиенту банка следующую покупку. "
         "Все основные числа — на официальном списке GSB, 433 клиента.",
         "Данные — сделки одного греческого банка; мы оцениваем покупки, а не доходность.",
         "Hello, we are team four: Mark Starchenko, Aleksei Kosychev and Konstantin Patrushev. We tested one specific use of a language model: "
         "does a Qwen3-1.7B paraphrase of an asset card help recommend a bank customer's next purchase? The main numbers are on the official "
         "GSB list of 433 customers."),
        ("Марк", "0:20–1:00", "Короткий ответ",
         f"Сразу ответ. В рекомендателе, который видит только текст, пересказ даёт небольшой прирост, но он нестабилен: в нашем первом прогоне "
         f"{ru_sg(n['b']['mean_diff'])}, а по восьми генерациям медиана {ru_sg(n['med'])}, и только у {n['clear']} из 8 интервал выше нуля. "
         f"Прирост приходит от активов, которые клиент уже покупал, а не от смысла текста. Внутри обученного ранкера пересказ ничего измеримого "
         f"не добавляет. По требованию курса мы сдаём вариант с LLM: {ru(n['sub'])} против {ru(n['base'])} у того же ранкера без сгенерированного "
         f"текста, разница в пределах шума.",
         "Сильнейший метод без LLM — бейзлайн в тех же условиях; сравниваем именно с ним.",
         f"The short answer first. In a recommender that sees only text, the paraphrase gives a small gain, but it is unstable: {en_sg(n['b']['mean_diff'])} "
         f"in our first run, a median of {en_sg(n['med'])} over eight generation runs, and only {n['clear']} of 8 intervals above zero. The gain comes "
         f"from assets the customer already bought, not from the meaning of the text. Inside a learned ranker the paraphrase adds nothing measurable. "
         f"As the course asks, we submit the LLM-based variant: {n['sub']:.4f} against {n['base']:.4f} for the same ranker without generated text, "
         f"a difference within noise."),
        ("Марк", "1:00–1:40", "Одно изменение",
         "Что именно меняем. У карточки шесть полей, известных на дату прогноза: название, категория, подкатегория, сектор, отрасль и рынок. "
         "В контроле у каждого актива два одинаковых представления исходной карточки. В опыте второе заменяем пересказом Qwen тех же полей. "
         "Всё остальное одинаково: TF-IDF с равным весом, профиль клиента по числу покупок, косинусное сходство, все 785 разрешённых активов. "
         "Пересказ строится один раз на карточку, о клиентах модель ничего не знает.",
         "Идея — Encoder курса в духе LLM-Rec; наш вклад — контроли и проверка устойчивости.",
         "What exactly changes. A card has six fields known at prediction time: name, category, subcategory, sector, industry and market. "
         "The control encodes the original card twice. The treatment replaces the second copy with Qwen's paraphrase of the same fields. "
         "Everything else is identical: equal-weight TF-IDF views, a profile weighted by purchase counts, cosine similarity over all 785 eligible "
         "assets. The paraphrase is generated once per card, so the model never sees any customer."),
        ("Алексей", "1:40–2:25", "Официальный результат",
         f"На официальном списке исходная карточка даёт {ru(n['orig'])}. С нашим пересказом — {ru(n['qwen'])}, это {ru_sg(n['b']['mean_diff'])}, "
         f"интервал {ru_ci(n['b']['ci95'])}; лучше у {n['b']['better']} клиентов, хуже у {n['b']['worse']}. Пересказ обходит и шаблон «поле: значение» "
         f"на тех же карточках. Но курсовой прогон той же модели с тем же промптом даёт втрое меньше, {ru_sg(n['a']['mean_diff'])}, и его интервал "
         f"включает ноль. Контроли одинаковые, значит разница — в самом сгенерированном тексте. Поэтому мы сгенерировали пересказы ещё семь раз.",
         f"Для масштаба: Latest Buy на этом же списке {ru(n['lb'])} — текстовый поиск сам по себе гораздо слабее истории покупок.",
         f"On the official list the original card scores {n['orig']:.4f}. With our paraphrase it scores {n['qwen']:.4f}, {en_sg(n['b']['mean_diff'])}, "
         f"with an interval above zero: better for {n['b']['better']} customers, worse for {n['b']['worse']}. It also beats a literal field template "
         f"on the same cards. But the course's own run, same model and prompt, gains only {en_sg(n['a']['mean_diff'])}, and its interval includes zero. "
         f"The controls are equal, so the difference lies in the generated text. That is why we generated the paraphrases seven more times."),
        ("Алексей", "2:25–3:10", "Восемь генераций",
         f"Правило мы зафиксировали заранее: пользу утверждаем, только если все восемь приростов положительны на обоих наборах клиентов. "
         f"Правило не выполнено. На официальном списке положительны {n['pos']} из 8, интервал выше нуля у {n['clear']}, медиана {ru_sg(n['med'])}. "
         f"Наш первый прогон, greedy в bfloat16, оказался лучшим из восьми; тот же greedy в float32 даёт около {ru_sg(n['f32'])}. "
         f"Одна смена формата чисел срезает прирост больше чем вдвое.",
         f"На семи месяцах валидации все восемь положительны, медиана {ru_sg(n['vmed'])}.",
         f"We fixed the rule first: claim a benefit only if all eight gains are positive on both customer sets. The rule is not met. On the official "
         f"list {n['pos']} of 8 gains are positive, {n['clear']} intervals exclude zero, and the median is {en_sg(n['med'])}. Our first run, greedy "
         f"decoding in bfloat16, is the best of the eight; greedy decoding in float32 gives about {en_sg(n['f32'])}. A change of number format alone "
         f"cuts the gain by more than half."),
        ("Алексей", "3:10–3:55", "Откуда прирост",
         f"Откуда прирост. Мы разложили nDCG на вклад уже купленных и новых активов. Повторные дают {ru_sg(n['rep'])}, новые — "
         f"{ru_sg(n['new']['mean_diff'])}. Два контроля говорят против «смысла»: пересказы, перемешанные внутри категории, набирают ещё больше — "
         f"{ru(n['permuted'])}, а представление из одного ISIN актива — {ru(n['isin'])}. Наше объяснение: такие карточки меньше похожи на соседей, "
         f"и собственные активы клиента поднимаются выше.",
         "Знаменатель nDCG один для обеих частей, поэтому они складываются в общий прирост.",
         f"Where the gain comes from. We split nDCG into credit for previously bought and for new assets. Repeat assets bring {en_sg(n['rep'])}, "
         f"new ones {en_sg(n['new']['mean_diff'])}. Two controls speak against meaning: paraphrases shuffled within a category score even higher, "
         f"{n['permuted']:.4f}, and a view holding only the asset's ISIN reaches {n['isin']:.4f}. Our explanation: such cards look less like their "
         f"neighbours, so the customer's own past assets move up."),
        ("Константин", "3:55–4:30", "Пример ошибки",
         f"Пример ошибки. В ноябре 2022 года клиент купил акцию TERNA ENERGY. В карточке рынок XATH, сектор Utilities. Qwen написал, что это "
         f"«Renewable sector of the Utilities market»: потерял код биржи и перепутал поля. Купленная акция опустилась с {n['r0']}-го на "
         f"{n['r1']}-е место и выпала из десятки. Одновременно поменялись другие карточки и веса слов, так что эта фраза — не единственная причина.",
         "Это пример из исследования на двенадцати датах до выхода пакета, не официальное окно.",
         f"One purchase the paraphrase lost. In November 2022 a customer bought TERNA ENERGY. Its card says market XATH, sector Utilities. Qwen wrote "
         f"that it is in the Renewable sector of the Utilities market: it dropped the exchange code and swapped the fields. The stock moved from rank "
         f"{n['r0']} to {n['r1']}, out of the top ten. Other cards and term weights changed too, so this sentence is not the only cause."),
        ("Константин", "4:30–5:20", "Сильный ранкер",
         f"Теперь сильный метод. Сначала мы построили лучший ранкер без LLM: LightGBM на сделках клиента, поведении других клиентов, ценах и mE5. "
         f"Затем, по требованию курса, добавили к нему сходство с пересказом Qwen и выбрали вариант на тех же семи прошлых месяцах; правило записали "
         f"до прогонов. Ни для одной функции потерь пересказ не выходит за шум. На официальном списке сданный вариант даёт {ru(n['sub'])}, без "
         f"сгенерированного текста — {ru(n['base'])}: {ru_sg(n['d']['mean_diff'])}, интервал {ru_ci(n['d']['ci95'])}. Весь выигрыш над Latest Buy, "
         f"{ru_sg(n['dlb']['mean_diff'])}, даёт ранкер, а не LLM.",
         f"Выбор — только по прошлым месяцам; официальный список оценён один раз. Списки для 433 клиентов строятся за {ru(n['gen'], 1)} с, "
         f"обучение — {n['train']:.0f} с; при выдаче LLM не запускается.",
         f"Now the strong method. We first built the best ranker without an LLM: LightGBM on the customer's trades, other customers' behaviour, prices "
         f"and mE5. Then, as the course asks, we added the paraphrase similarity and chose the variant on the same seven earlier months, with the rule "
         f"committed before the runs. For no loss does the paraphrase move the score beyond noise. On the official list the submitted file scores "
         f"{n['sub']:.4f}, the ranker without generated text {n['base']:.4f}: {en_sg(n['d']['mean_diff'])}, interval includes zero. The whole gain over "
         f"Latest Buy, {en_sg(n['dlb']['mean_diff'])}, comes from the ranker, not from the LLM."),
        ("Марк", "5:20–6:00", "Вывод",
         f"Итог. На бенчмарк мы сдаём вариант с LLM, как просит курс; он заметно выше Latest Buy и бейзлайнов курса. Но сам пересказ надёжной пользы "
         f"не показал: в текстовом поиске прирост мал и зависит от генерации, а внутри ранкера его не видно. Это вывод про эту модель, этот промпт и "
         f"этот конвейер, а не про LLM вообще. Следующий сигнал, который стоит проверить, — дообученная Qwen3-4B, оценивающая повторную покупку: "
         f"на домашних датах она добавила регрессии {ru_sg(n['m4']['mean_diff'])}. Спасибо.",
         "Все модели меньше 8 млрд параметров, список с числом параметров — на резервном слайде 12. Результат 4B — домашний: одно из окон "
         "начинается 1 сентября 2021 года, поэтому это не независимая проверка.",
         f"To conclude. As the course asks, our benchmark file is LLM-based, and it is well above Latest Buy and the course baselines. But the paraphrase "
         f"itself showed no reliable benefit: in text retrieval the gain is small and depends on the generation run, and inside the ranker it is not "
         f"measurable. This is a finding about this model, prompt and pipeline, not about LLMs in general. The next signal worth testing is a fine-tuned "
         f"Qwen3-4B repeat-purchase score, which added {en_sg(n['m4']['mean_diff'])} to the regression on homework dates. Thank you."),
        ("Команда", "Резерв", "Все методы на официальном списке",
         "Полная таблица на официальном списке: бейзлайны курса, наш метод 9 декабря, ранкер без LLM, его контроль и сданный вариант. "
         "Все значения посчитаны оценщиком из пакета.",
         "Хеш сданного CSV — в нижней строке слайда и в llm_evaluator_output.json.", ""),
        ("Команда", "Резерв", "Двенадцать дат",
         "До выхода пакета мы проверили ту же пару на двенадцати месячных датах с окном 30 дней. Пересказ выиграл на всех двенадцати, но это тот же "
         "текст, что в паре B, поэтому это устойчивость во времени, а не между генерациями.",
         "Первый интервал 97,5% из-за двух основных сравнений в том исследовании.", ""),
        ("Команда", "Резерв", "Протокол",
         "Официальный список, разработочные месяцы, бутстрэп, модели с числом параметров (все меньше 8 млрд), правило замены пропущенных пересказов и время работы.",
         "Все веса и выбор метода используют метки, закончившиеся до даты прогноза.", ""),
        ("Константин", "Резерв", "Hybrid на пакете GSB",
         f"Мой опыт из HW3 на пакете GSB: Qwen3-1.7B переставляет 20 кандидатов в свободных местах после префикса Latest Buy. Свободные места есть "
         f"только у {n['free']} клиентов. История клиента против её отсутствия — {ru_sg(n['h']['mean_diff'])}, интервал включает ноль. "
         f"Перестановка списка mE5 хуже его исходного порядка — {ru_sg(n['e5']['mean_diff'])}.",
         "Ответы с исправлением и замены на исходный порядок посчитаны отдельно; строгие варианты дают тот же вывод.", ""),
        ("Команда", "Резерв", "Вклад и воспроизведение",
         "Кто что сделал и команды, которыми получены числа на слайдах. Файл бенчмарка и протокол выбора — в final-project/gsb.",
         "Если попросят проверить число — открыть соответствующий JSON из outputs.", ""),
    ]


def register_fonts():
    for name, mac, win in [("Body", "Arial.ttf", "arial.ttf"), ("Strong", "Arial Bold.ttf", "arialbd.ttf"), ("Title", "Georgia.ttf", "georgia.ttf")]:
        for path in (Path("/System/Library/Fonts/Supplemental") / mac, Path("C:/Windows/Fonts") / win):
            if path.exists():
                pdfmetrics.registerFont(TTFont(name, str(path)))
                break
        else:
            raise FileNotFoundError(name)


def make_notes(rows, lang):
    dest = HERE / f"team4_speech_{lang}.pdf"
    title = "Команда 4 · Текст защиты" if lang == "ru" else "Team 4 · Defence speech"
    doc = SimpleDocTemplate(str(dest), pagesize=A4, leftMargin=21 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                            title=title, author="Team 4")

    def style(name, font, size, leading, colour, after):
        return ParagraphStyle(name, fontName=font, fontSize=size, leading=leading, textColor=colors.HexColor("#" + colour), spaceAfter=after)

    text_style, cue_style = style("body", "Body", 11, 15.3, INK, 7), style("cue", "Body", 9.5, 13, GRAY, 12)
    tag_style, head_style, page_style = style("tag", "Strong", 9.5, 13, TEAL, 2), style("head", "Title", 17, 22, INK, 4), style("t", "Title", 24, 30, INK, 11)
    pages = ([(0, 3, "Текст выступления"), (3, 6, "Результат на официальном списке"), (6, 9, "Сильный метод и вывод"), (9, 14, "Резерв для вопросов")]
             if lang == "ru" else
             [(0, 3, "Defence speech"), (3, 6, "Result on the official list"), (6, 9, "Strong method and conclusion")])
    names = {"Марк": "Mark", "Алексей": "Aleksei", "Константин": "Konstantin", "Команда": "Team"}
    story = []
    for start, end, page in pages:
        if start:
            story.append(PageBreak())
        story.extend([Paragraph("TEAM 4  /  FAR-TRANS  /  GSB", tag_style), Paragraph(page, page_style)])
        if not start:
            story.append(Paragraph("Основная часть — около 6 минут, потом вопросы; всего 10 минут. Реплики распределены для репетиции втроём; "
                                   "время отсчитывается от начала. Все числа взяты из файлов прогонов." if lang == "ru" else
                                   "About 6 minutes, then questions; 10 minutes in total. Speakers are suggested for a three-person rehearsal; "
                                   "times run from the start. Every number comes from the run outputs.", cue_style))
        for idx in range(start, end):
            speaker, time, title_ru, speech_ru, cue_ru, speech_en = rows[idx]
            if lang == "ru":
                story.extend([Spacer(1, 5), Paragraph(f"СЛАЙД {idx + 1:02}   /   {speaker.upper()}   /   {time}", tag_style),
                              Paragraph(escape(title_ru), head_style), Paragraph(escape(speech_ru), text_style),
                              Paragraph("К вопросам. " + escape(cue_ru), cue_style)])
            else:
                story.extend([Spacer(1, 5), Paragraph(f"SLIDE {idx + 1:02}   /   {names[speaker].upper()}   /   {time}", tag_style),
                              Paragraph(escape(speech_en), text_style)])

    def footer(canvas, document):
        canvas.setFillColor(colors.HexColor("#" + GRAY))
        canvas.setFont("Body", 9)
        canvas.drawString(21 * mm, 10 * mm, "FAR-Trans   /   " + ("Заметки докладчиков" if lang == "ru" else "Speaker notes"))
        canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, str(document.page))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    data = load()
    nums = numbers(data)
    deck = make_deck(data, nums)
    rows = notes(nums)
    assert len(deck.slides) == len(rows)
    for slide, (speaker, time, title, speech, cue, speech_en) in zip(deck.slides, rows):
        slide.notes_slide.notes_text_frame.text = (f"{speaker}  ·  {time}\n\n" + (f"English: {speech_en}\n\n" if speech_en else "")
                                                   + f"{title}\n{speech}\n\nК вопросам. {cue}")
    deck.save(HERE / "team4_defence_gsb.pptx")
    register_fonts()
    make_notes(rows, "ru")
    make_notes(rows, "en")
    office = shutil.which("soffice") or "C:/Program Files/LibreOffice/program/soffice.com"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([office, f"-env:UserInstallation={Path(tmp).as_uri()}", "--headless", "--convert-to", "pdf", "--outdir", str(HERE),
                        str(HERE / "team4_defence_gsb.pptx")], check=True, capture_output=True)
    print("Saved", *sorted(p.name for p in HERE.iterdir() if p.suffix in (".pptx", ".pdf")))
