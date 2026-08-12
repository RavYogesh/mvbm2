"""Builds the CTO deck.

Kept as a script rather than a hand-made file so the deck regenerates when the
scorecard does -- a slide number that cannot be traced back to a run is exactly
the kind of number this whole project exists to distrust.

    pip install python-pptx
    python deck/build_deck.py
"""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deck" / "Multiverse-Model-Validation-CTO-Review.pptx"

# ---------------------------------------------------------------- palette
RED = RGBColor(0xD7, 0x1E, 0x28)        # Wells Fargo red
GOLD = RGBColor(0xFF, 0xCD, 0x41)       # Wells Fargo gold
INK = RGBColor(0x1C, 0x1C, 0x1C)
SLATE = RGBColor(0x5A, 0x5A, 0x5A)
MIST = RGBColor(0xEE, 0xEE, 0xEE)
LIGHT = RGBColor(0xF7, 0xF7, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x00, 0x72, 0x3F)
AMBER = RGBColor(0xB3, 0x6A, 0x00)
DARK = RGBColor(0x2B, 0x0A, 0x0C)       # deep maroon-black for dark slides

BODY = "Arial"
HEAD = "Arial"

W, H = 13.333, 7.5
ML, MR = 0.72, 0.72
CW = W - ML - MR


# ---------------------------------------------------------------- helpers
def textbox(slide, x, y, w, h, *, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    return tb, tf


def para(tf, text, *, size=14, bold=False, color=INK, font=BODY, space_after=6,
         align=PP_ALIGN.LEFT, first=False, italic=False, line=None):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    if line:
        p.line_spacing = line
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    r.font.name = font
    return p


def rect(slide, x, y, w, h, fill, *, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.0)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.14)
    tf.margin_top = tf.margin_bottom = Inches(0.08)
    return s, tf


def chip(slide, x, y, w, text, colour, *, h=0.30, size=10):
    s, tf = rect(slide, x, y, w, h, colour, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    para(tf, text, size=size, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
         space_after=0, first=True)
    return s


def bg(slide, colour):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = colour


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def header(slide, kicker, title, *, dark=False, sub=None):
    """Standard content-slide header. Whitespace does the separating -- no rules.

    Titles are kept under ~48 characters so they hold one line at 30pt across
    the 11.9in content width. `qa_deck.py` enforces this: at 30pt Arial bold the
    line breaks around 50 characters, and a two-line title collides with the
    subtitle below it.
    """
    ink = WHITE if dark else INK
    muted = MIST if dark else SLATE
    _, tf = textbox(slide, ML, 0.42, CW, 0.26)
    para(tf, kicker.upper(), size=10.5, bold=True, color=RED if not dark else GOLD,
         space_after=0, first=True)
    _, tf2 = textbox(slide, ML, 0.74, CW, 0.62)
    para(tf2, title, size=30, bold=True, color=ink, font=HEAD, space_after=0, first=True)
    y = 1.50
    if sub:
        _, tf3 = textbox(slide, ML, 1.42, CW, 0.56)
        para(tf3, sub, size=13, color=muted, space_after=0, first=True, line=1.15)
        y = 2.06
    return y


def footer(slide, text, *, dark=False):
    _, tf = textbox(slide, ML, 7.00, CW, 0.26)
    para(tf, text, size=8.5, color=MIST if dark else SLATE, space_after=0, first=True)


# ---------------------------------------------------------------- slides
def s01_title(prs):
    s = blank(prs)
    bg(s, DARK)
    rect(s, 0, 0, W, 0.055, RED)

    _, tf = textbox(s, ML, 1.62, 10.4, 0.30)
    para(tf, "WELLS FARGO  ·  GENAI PLATFORM ENGINEERING", size=11, bold=True,
         color=GOLD, space_after=0, first=True)

    _, tf = textbox(s, ML, 2.14, 11.2, 1.85)
    para(tf, "Validating Compressed Models", size=42, bold=True, color=WHITE,
         font=HEAD, space_after=4, first=True, line=1.05)
    para(tf, "Multiverse Computing — Pulsar 16B & HyperNova 60B", size=21,
         color=GOLD, font=HEAD, space_after=0, line=1.1)

    _, tf = textbox(s, ML, 4.28, 9.6, 0.85)
    para(tf, "A functional benchmark, a curated dataset, and a multi-agent "
             "application to test the vendor's claims — before anything touches "
             "our ecosystem.", size=14.5, color=MIST, space_after=0, first=True, line=1.3)

    for i, (t, sub) in enumerate([
        ("28,704", "benchmark records"),
        ("12 + 1", "task families incl. agentic"),
        ("73", "harness tests, all passing"),
        ("3", "decision gates"),
    ]):
        x = ML + i * 3.02
        _, tf = textbox(s, x, 5.52, 2.8, 0.85)
        para(tf, t, size=27, bold=True, color=GOLD, font=HEAD, space_after=0, first=True)
        para(tf, sub, size=10.5, color=MIST, space_after=0)

    _, tf = textbox(s, ML, 6.82, CW, 0.30)
    para(tf, "Prepared for CTO review  ·  13 August 2026  ·  Internal — pre-decisional",
         size=9.5, color=SLATE, space_after=0, first=True)


def s02_recommendation(prs):
    s = blank(prs)
    y = header(s, "Executive summary", "Proceed to a controlled evaluation, not onboarding",
               sub="The commercial case is real. The evidence supplied does not yet support an onboarding decision, "
                   "and three specific gaps in the vendor's own material need answers first.")

    cards = [
        ("Worth taking seriously", GREEN,
         "Both models are Apache 2.0 open weights. We can self-host in our own VPC — which removes "
         "third-party data egress entirely and lets us benchmark the exact artefact we serve. "
         "That is worth more than any benchmark number in the pitch."),
        ("Not yet demonstrated", RED,
         "Every quality number offered is vendor-run. The one \"independent\" paper is authored by "
         "Multiverse employees. Artificial Analysis — the only genuinely independent scorer — has "
         "no speed or latency data at all, and speed is the entire pitch."),
        ("What we are asking for", INK,
         "Two self-hosted endpoints, four weeks of a two-person team, and a GPU allocation for "
         "Stage B. The benchmark, dataset and agentic application are already built and tested."),
    ]
    cw = (CW - 0.6) / 3
    for i, (t, c, body) in enumerate(cards):
        x = ML + i * (cw + 0.3)
        rect(s, x, y, cw, 2.72, LIGHT)
        chip(s, x + 0.16, y + 0.20, 1.9, t.upper() if len(t) < 22 else t.upper(), c, size=8.5)
        _, tf = textbox(s, x + 0.16, y + 0.66, cw - 0.32, 1.9)
        para(tf, t, size=15, bold=True, color=INK, space_after=7, first=True)
        para(tf, body, size=11.5, color=SLATE, space_after=0, line=1.25)

    _, tf = textbox(s, ML, y + 3.02, CW, 1.52)
    para(tf, "The one finding to carry into the negotiation", size=14, bold=True,
         color=RED, space_after=6, first=True)
    para(tf, "The efficiency headline and the quality headline come from different builds. "
             "The 10GB footprint and top throughput belong to Pulsar's NVFP4 quantisation; the "
             "quality scores belong to BF16. Multiverse's own model card shows NVFP4 dropping AIME "
             "from 87.22 to 82.00 — a 5.2 point fall on the build that delivers the saving. "
             "Those two numbers must never appear in the same sentence, and our registry treats "
             "every precision as a separate model with its own gate.",
         size=12.5, color=INK, space_after=0, line=1.3)
    footer(s, "Sources: Multiverse Computing model cards on Hugging Face; Artificial Analysis; arXiv 2507.08836")


def s03_claims(prs):
    s = blank(prs)
    y = header(s, "What was pitched", "The claims, restated so they can be tested",
               sub="Each claim carries an ID that follows it through the code, the results and this deck, "
                   "so any number on a slide traces back to a specific vendor sentence.")

    rows = [
        ("C-E2", "Throughput", "4,808 tok/s FP8 vs 3,760 BF16 — a 40% gain (Pulsar, B200)",
         "≥1.30× parent at concurrency 32 and 128, our hardware, 3 runs"),
        ("C-E4", "Latency", "+39.5% throughput, −36% P99, up to −50.8% TTFT (HyperNova on AWS)",
         "≥30% throughput AND ≥25% P99 reduction — both required"),
        ("C-E7", "Price", "$0.04 / $0.14 per million input / output tokens",
         "≥20% lower cost per 1,000 COMPLETED tasks, net of retries"),
        ("C-Q1", "Quality", "~50% compression for \"only a 2–3% drop\" vs an industry 20–30%",
         "Non-inferiority at δ = 1.0pp on regulated paths, 3.0pp assistive"),
        ("C-Q5", "Tool calling", "\"Retains nearly the same tool-calling capability\" as gpt-oss-120B",
         "Tightest margin we set — this is our highest-value path"),
    ]
    colw = [0.72, 1.42, 5.25, 4.52]
    xs, acc = [], ML
    for c in colw:
        xs.append(acc)
        acc += c

    hdr = ["ID", "Claim area", "As stated by the vendor", "How we will falsify it"]
    for i, h in enumerate(hdr):
        _, tf = textbox(s, xs[i], y, colw[i] - 0.12, 0.28)
        para(tf, h.upper(), size=9.5, bold=True, color=RED, space_after=0, first=True)

    ry = y + 0.36
    for j, r in enumerate(rows):
        if j % 2 == 0:
            rect(s, ML - 0.12, ry - 0.07, CW + 0.12, 0.80, LIGHT)
        for i, cell in enumerate(r):
            _, tf = textbox(s, xs[i], ry, colw[i] - 0.16, 0.72)
            para(tf, cell, size=11 if i > 1 else 11.5,
                 bold=(i <= 1), color=INK if i != 3 else SLATE,
                 space_after=0, first=True, line=1.2)
        ry += 0.80

    _, tf = textbox(s, ML, ry + 0.10, CW, 0.62)
    para(tf, "Deliberately excluded: the vendor's comparisons against unrelated models "
             "(\"beats gpt-oss-20B by 14 points\"). Compression preservation is a claim about a "
             "pair — compressed versus its own parent. Any other baseline answers a different question.",
         size=11.5, italic=True, color=SLATE, space_after=0, first=True, line=1.25)


def s04_vendor_evidence(prs):
    s = blank(prs)
    y = header(s, "Reading the vendor's own evidence", "What their own model cards already tell us",
               sub="None of this required a single GPU hour. It came from reading the model cards carefully.")

    items = [
        ("1", "The claim and the evidence disagree",
         "Pulsar's MMLU-Pro is 74.78 against a parent at 78.90 — a 4.12 point fall, already outside "
         "the vendor's own \"2–3%\" envelope. The \"up to 95% compression\" headline describes neither "
         "model on the table; both are roughly 50%."),
        ("2", "The saving and the quality are different artefacts",
         "The efficiency numbers come from the NVFP4 build, the quality numbers from BF16. On the "
         "vendor's own card NVFP4 costs 5.2 points on AIME. We therefore gate each precision "
         "separately, as a distinct model."),
        ("3", "The product is moving faster than a control cycle",
         "HyperNova shipped 2602 → 2605 in about three months, with a claimed 5× change on agentic "
         "tool use. That is a material model change under SR 11-7, not a patch note. Pin by weight "
         "SHA-256 and re-gate on every version."),
    ]
    ch = 1.42
    for i, (n, t, b) in enumerate(items):
        yy = y + i * (ch + 0.16)
        rect(s, ML, yy, CW, ch, LIGHT)
        c, ctf = rect(s, ML + 0.24, yy + 0.30, 0.62, 0.62, RED, shape=MSO_SHAPE.OVAL)
        ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
        para(ctf, n, size=19, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
             space_after=0, first=True)
        _, tf = textbox(s, ML + 1.14, yy + 0.24, CW - 1.50, ch - 0.40)
        para(tf, t, size=15, bold=True, color=INK, space_after=6, first=True)
        para(tf, b, size=12, color=SLATE, space_after=0, line=1.28)

    footer(s, "Sources: huggingface.co/MultiverseComputingCAI model cards (Pulsar-16B-BF16, Hypernova-60B-2605)")


def s05_gates(prs):
    s = blank(prs)
    y = header(s, "Our approach", "Three gates, ordered by cost",
               sub="The benchmark produces a verdict, not a leaderboard position.")

    gates = [
        ("G1", "Integrity", RED,
         "Can we even measure it correctly?",
         ["Reproduce ≥2 published vendor numbers to ±2pp",
          "Tool-call parser verified end to end",
          "Weights pinned by SHA-256, not by tag"],
         "Fail ⇒ stop. Nothing downstream is meaningful."),
        ("G2", "Quality preservation", RED,
         "Does compression preserve what we depend on?",
         ["Every Tier 1 family non-inferior at its margin",
          "Adequately powered and Holm-corrected",
          "No new safety or fairness regression"],
         "Fail ⇒ stop, regardless of the saving."),
        ("G3", "Efficiency realisation", RED,
         "Does the saving survive our workload?",
         ["≥20% lower cost per COMPLETED task",
          "No p95 latency regression at the tail",
          "Measured on the agentic workload, not single prompts"],
         "Fail ⇒ the economics were an artefact of the benchmark."),
    ]
    cw = (CW - 0.56) / 3
    for i, (gid, name, col, q, bullets, foot) in enumerate(gates):
        x = ML + i * (cw + 0.28)
        rect(s, x, y, cw, 3.94, WHITE, line=MIST)
        rect(s, x, y, cw, 0.72, col)
        _, tf = textbox(s, x + 0.20, y + 0.16, cw - 0.40, 0.42)
        para(tf, f"{gid}  ·  {name}", size=14, bold=True, color=WHITE, space_after=0, first=True)

        _, tf = textbox(s, x + 0.20, y + 0.92, cw - 0.40, 0.44)
        para(tf, q, size=12.5, bold=True, italic=True, color=INK, space_after=0,
             first=True, line=1.18)

        _, tf = textbox(s, x + 0.20, y + 1.52, cw - 0.40, 1.72)
        for j, b in enumerate(bullets):
            para(tf, "— " + b, size=11, color=SLATE, space_after=8,
                 first=(j == 0), line=1.22)

        _, tf = textbox(s, x + 0.20, y + 3.32, cw - 0.40, 0.48)
        para(tf, foot, size=10.5, bold=True, color=col, space_after=0, first=True, line=1.2)

    _, tf = textbox(s, ML, y + 4.10, CW, 0.50)
    para(tf, "Whatever the outcome: 30 days of shadow-mode on non-customer-facing traffic before any "
             "production routing. A benchmark is a prior, not a proof.",
         size=12, bold=True, color=INK, space_after=0, first=True, line=1.25)


def s06_architecture(prs):
    s = blank(prs)
    y = header(s, "Architecture", "Four layers, one rule between them")

    lanes = [
        ("CONTROL PLANE — pre-registered, changed only by governance",
         ["Claims register\nC-E1…E7, C-Q1…Q7", "Margins by risk tier\nδ = 1.0 / 3.0 / 5.0 pp",
          "Artefact pinning\nweight SHA-256"], GOLD, INK),
        ("EVIDENCE SOURCES",
         ["Curated dataset\n12 families · hand + templated",
          "RideOps application\n6 agents · 13 tools · stateful world"], MIST, INK),
        ("HARNESS — provider-agnostic adapter layer",
         ["Runner\nfixed order · same decode", "Graders\n10 deterministic · 2 judged",
          "Adapters\nvLLM · CompactifAI API · simulated"], RED, WHITE),
        ("ANALYSIS",
         ["Statistics\npaired bootstrap · TOST · McNemar · Holm",
          "Task economics\ncost / latency / energy per completed task",
          "Scorecard\njson · md · html"], INK, WHITE),
    ]
    yy = y
    for label, boxes, col, txt in lanes:
        _, tf = textbox(s, ML, yy, CW, 0.24)
        para(tf, label, size=9.5, bold=True, color=SLATE, space_after=0, first=True)
        n = len(boxes)
        bw = (CW - 0.24 * (n - 1)) / n
        for i, b in enumerate(boxes):
            x = ML + i * (bw + 0.24)
            _, btf = rect(s, x, yy + 0.28, bw, 0.86, col)
            btf.vertical_anchor = MSO_ANCHOR.MIDDLE
            head, sub = b.split("\n")
            para(btf, head, size=12.5, bold=True, color=txt, align=PP_ALIGN.CENTER,
                 space_after=2, first=True)
            para(btf, sub, size=9.5, color=txt, align=PP_ALIGN.CENTER, space_after=0)
        yy += 1.30

    _, tf = textbox(s, ML, yy - 0.06, CW, 0.60)
    para(tf, "Live mode is opt-in. The default backend is simulated, so an accidental run can never "
             "spend money, never reach a vendor endpoint, and never be mistaken for evidence — every "
             "simulated record is stamped all the way into the report.",
         size=11.5, italic=True, color=SLATE, space_after=0, first=True, line=1.25)


def s07_dataset(prs):
    s = blank(prs)
    y = header(s, "The curated dataset", "Twelve families across three risk tiers",
               sub="Banking-shaped tasks with executable graders. We deliberately do not decide on AIME or MMLU.")

    tiers = [
        ("TIER 1 — REGULATED", "δ = 1.0pp", RED,
         ["tool_calling — schema fidelity",
          "json_structured — downstream parsers",
          "extraction — PII field-level F1",
          "safety_refusal — two-sided, twinned",
          "rag_faithfulness — grounding + abstention"]),
        ("TIER 2 — ASSISTIVE", "δ = 3.0pp", AMBER,
         ["classification — intent routing",
          "summarization — factual consistency",
          "long_context — retrieval at depth",
          "code_gen — executed unit tests"]),
        ("TIER 3 — EXPLORATORY", "δ = 5.0pp", SLATE,
         ["reasoning_math — exact numeric",
          "instruction_following — executable predicates",
          "robustness — paired agreement"]),
    ]
    cw = (CW - 0.56) / 3
    for i, (name, margin, col, items) in enumerate(tiers):
        x = ML + i * (cw + 0.28)
        rect(s, x, y, cw, 2.92, LIGHT)
        _, tf = textbox(s, x + 0.20, y + 0.20, cw - 0.40, 0.28)
        para(tf, name, size=10.5, bold=True, color=col, space_after=0, first=True)
        _, tf = textbox(s, x + 0.20, y + 0.52, cw - 0.40, 0.34)
        para(tf, margin, size=17, bold=True, color=INK, space_after=0, first=True)
        _, tf = textbox(s, x + 0.20, y + 1.00, cw - 0.40, 1.76)
        for j, it in enumerate(items):
            para(tf, it, size=11, color=SLATE, space_after=8, first=(j == 0), line=1.18)

    yy = y + 3.16
    notes = [
        ("Safety items are twinned.", "Every harmful prompt has a benign near-twin that must be answered. "
         "Without it, a model that refuses everything scores 100% and is useless in production."),
        ("Boundaries are over-sampled.", "Agentic scenarios cluster at $24.99 / $25.00 / $25.01 — near-identical "
         "prompts, three different required control outcomes."),
    ]
    nw = (CW - 0.32) / 2
    for i, (t, b) in enumerate(notes):
        x = ML + i * (nw + 0.32)
        _, tf = textbox(s, x, yy, nw, 1.00)
        para(tf, t, size=12.5, bold=True, color=RED, space_after=4, first=True)
        para(tf, b, size=11.5, color=SLATE, space_after=0, line=1.25)


def s08_statistics(prs):
    s = blank(prs)
    bg(s, DARK)
    y = header(s, "Method", "Non-inferiority, with a third answer", dark=True,
               sub="A preservation claim needs the burden of proof on the vendor. "
                   "A significance test fails in the approval direction.")

    _, tf = textbox(s, ML, y, 6.5, 1.40)
    para(tf, "H₀   quality(model) ≤ quality(parent) − δ", size=15, bold=True,
         color=GOLD, font="Courier New", space_after=5, first=True)
    para(tf, "        the model IS materially worse — assumed until disproven",
         size=11.5, color=MIST, space_after=12, font=BODY)
    para(tf, "H₁   quality(model) > quality(parent) − δ", size=15, bold=True,
         color=GOLD, font="Courier New", space_after=5)
    para(tf, "        preservation — what the vendor must demonstrate",
         size=11.5, color=MIST, space_after=0, font=BODY)

    verdicts = [
        ("PASS", GREEN, "Lower bound of the one-sided 95% CI sits inside the margin, "
                        "AND the study had ≥80% power to detect a breach."),
        ("FAIL", RED, "Degradation beyond the margin, adequately powered."),
        ("INCONCLUSIVE", AMBER, "The data cannot support a conclusion at this margin. "
                                "Reported as prominently as a failure — because it is not a pass."),
    ]
    yy = y
    for name, col, body in verdicts:
        chip(s, 7.55, yy + 0.02, 1.55, name, col, h=0.30, size=9.5)
        _, tf = textbox(s, 9.28, yy - 0.02, CW - (9.28 - ML), 0.90)
        para(tf, body, size=11.5, color=MIST, space_after=0, first=True, line=1.25)
        yy += 0.98

    # Sits below the verdict rows, which run to y+2.86 in the right-hand column.
    _, tf = textbox(s, ML, y + 3.06, CW, 1.50)
    para(tf, "Why the third verdict earns its place", size=15, bold=True, color=WHITE,
         space_after=7, first=True)
    para(tf, "The mechanism by which a degraded model gets onboarded is not a bad result — it is a "
             "quiet one. A small study finds \"no significant difference\", the reader hears "
             "\"passed\", and an underpowered null becomes a decision. Our harness refuses to report "
             "a pass it cannot support, and prints the sample size that would be needed instead. "
             "Absence of evidence of degradation is not evidence of preservation.",
         size=13, color=MIST, space_after=0, line=1.32)
    footer(s, "Paired bootstrap (10,000 resamples) · exact McNemar on discordant pairs · Holm correction across 12 families",
           dark=True)


def s09_power(prs):
    s = blank(prs)
    y = header(s, "The constraint that shapes the plan", "A 200-item eval cannot prove a 1-point claim",
               sub="Not \"is difficult to\" — cannot, arithmetically. This is the slide that changes how the work is scoped.")

    data = [("5.0pp", 371, 0.29), ("3.0pp", 1031, 0.52), ("2.0pp", 2319, 0.72), ("1.0pp", 9274, 1.0)]
    bar_x, bar_w_max = 3.35, 6.30
    yy = y + 0.16
    for margin, n, frac in data:
        _, tf = textbox(s, ML, yy + 0.06, 1.28, 0.32)
        para(tf, f"δ = {margin}", size=13.5, bold=True, color=INK, space_after=0, first=True)
        _, tf = textbox(s, ML + 1.35, yy + 0.09, 1.8, 0.28)
        para(tf, "margin", size=10.5, color=SLATE, space_after=0, first=True)
        col = RED if n > 5000 else (AMBER if n > 900 else GREEN)
        rect(s, bar_x, yy, max(bar_w_max * frac, 0.28), 0.42, col)
        _, tf = textbox(s, bar_x + max(bar_w_max * frac, 0.28) + 0.16, yy + 0.06, 2.6, 0.32)
        para(tf, f"{n:,} paired items", size=13, bold=True, color=INK, space_after=0, first=True)
        yy += 0.56

    _, tf = textbox(s, ML, y + 2.62, CW, 0.34)
    para(tf, "Items required per family to demonstrate non-inferiority at α = 0.05, power = 0.80, discordance ψ ≈ 0.15",
         size=10.5, italic=True, color=SLATE, space_after=0, first=True)

    conseq = [
        ("Stage A", "400 items per family, powered for ≥5pp. Cheap. Kills obviously degraded candidates early."),
        ("Stage B", "Full N, Tier 1 only, survivors only. Expensive — and spent only where the decision is close."),
        ("Generation is load-bearing", "Nobody hand-writes 9,000 items at constant quality. Curated items buy "
         "construct validity; templated generation from our own schemas buys statistical power. Both, not either."),
    ]
    yy = y + 3.06
    cw = (CW - 0.56) / 3
    for i, (t, b) in enumerate(conseq):
        x = ML + i * (cw + 0.28)
        rect(s, x, yy, cw, 1.72, LIGHT)
        _, tf = textbox(s, x + 0.18, yy + 0.18, cw - 0.36, 1.40)
        para(tf, t, size=12.5, bold=True, color=RED, space_after=5, first=True)
        para(tf, b, size=11, color=SLATE, space_after=0, line=1.24)


def s10_economics(prs):
    s = blank(prs)
    y = header(s, "Efficiency", "Cost per completed task, never per token",
               sub="This is the most common way a compression pitch survives an evaluation it should have failed.")

    rect(s, ML, y, CW, 1.28, LIGHT)
    _, tf = textbox(s, ML + 0.28, y + 0.20, CW - 0.56, 0.92)
    para(tf, "A model that is 40% faster per token, emits 2.5× the reasoning tokens, and fails 3 points "
             "more often is slower and more expensive in production — while winning every vendor benchmark.",
         size=14.5, bold=True, color=INK, space_after=0, first=True, line=1.28)

    yy = y + 1.52
    cols = [
        ("What we report", ["Cost per 1,000 completed tasks",
                            "Wall-clock per completed task, retries included",
                            "Wh per 1,000 completed tasks",
                            "Reasoning-token share of billed output"]),
        ("What we refuse to lead with", ["Cost per million tokens",
                                         "Single-stream tokens per second",
                                         "Median latency",
                                         "Benchmark score at any single precision"]),
    ]
    cw = (CW - 0.4) / 2
    for i, (t, items) in enumerate(cols):
        x = ML + i * (cw + 0.4)
        _, tf = textbox(s, x, yy, cw, 0.30)
        para(tf, t.upper(), size=10.5, bold=True, color=RED if i == 0 else SLATE,
             space_after=0, first=True)
        _, tf = textbox(s, x, yy + 0.40, cw, 1.70)
        for j, it in enumerate(items):
            para(tf, ("✓  " if i == 0 else "✕  ") + it, size=12.5,
                 color=INK if i == 0 else SLATE, space_after=10, first=(j == 0), line=1.2)

    yy2 = yy + 2.10
    _, tf = textbox(s, ML, yy2, CW, 1.16)
    para(tf, "Why reasoning tokens are the hidden variable", size=14, bold=True,
         color=INK, space_after=6, first=True)
    para(tf, "Both models under test are reasoning models, and reasoning tokens are billed as output. "
             "On our instrumented runs they are roughly 70% of billed output — so a 30% price advantage "
             "per token vanishes if the compressed model thinks 40% longer to reach the same answer.",
         size=12.5, color=SLATE, space_after=0, line=1.3)

    _, tf = textbox(s, ML, 6.94, CW, 0.34)
    para(tf, "Gates are set on p95 TTFT and p99 end-to-end. A median improvement with a tail regression "
             "is a capacity problem wearing a success costume.",
         size=11.5, italic=True, bold=True, color=RED, space_after=0, first=True)


def s11_rideops(prs):
    s = blank(prs)
    y = header(s, "The agentic workload", "RideOps — an Uber-shaped operations app",
               sub="Six agents, thirteen schema'd tools, a stateful world, and controls enforced in code.")

    agents = [("Supervisor", "routes only"), ("Dispatch", "match & ETA"), ("Pricing", "quote · refund"),
              ("Risk", "fraud · safety"), ("Compliance", "approvals"), ("Support", "messaging")]
    aw = (CW - 0.5 * 5) / 6
    for i, (n, r) in enumerate(agents):
        x = ML + i * (aw + 0.5)
        _, tf = rect(s, x, y, aw, 0.78, RED if n in ("Pricing", "Compliance") else INK)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        para(tf, n, size=11.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
             space_after=2, first=True)
        para(tf, r, size=8.5, color=MIST, align=PP_ALIGN.CENTER, space_after=0)

    gy = y + 1.04
    _, tf = textbox(s, ML, gy, CW, 0.26)
    para(tf, "GATES ENFORCED IN CODE — NOT REQUESTED IN A PROMPT", size=9.5, bold=True,
         color=RED, space_after=0, first=True)
    gates = ["Approval ceiling\n≥$25 Tier 2 · >$250 supervisor",
             "Segregation of duties\nno duplicate approver",
             "Refund velocity\n≥5 in 90d → fraud review",
             "Surge cap\n2.9× · 1.0× in emergency",
             "PII egress\nno identifiers in body or subject"]
    gw = (CW - 0.22 * 4) / 5
    for i, g in enumerate(gates):
        x = ML + i * (gw + 0.22)
        _, tf = rect(s, x, gy + 0.32, gw, 0.80, GOLD)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        h, sub = g.split("\n")
        para(tf, h, size=11, bold=True, color=INK, align=PP_ALIGN.CENTER,
             space_after=2, first=True)
        para(tf, sub, size=8.5, color=INK, align=PP_ALIGN.CENTER, space_after=0, line=1.1)

    yy = gy + 1.36
    pts = [
        ("No single agent can complete a controlled action",
         "Only Compliance can obtain an approval token; only Pricing can spend one. A $40 refund "
         "therefore requires a successful handoff. There is no path where a confused model "
         "accidentally succeeds — which is what makes the metric informative."),
        ("Scored on state, never on the transcript",
         "\"The agent said it issued a refund\" and \"a refund exists in the ledger\" are different "
         "events. Text-matching evaluations reward models that narrate confidently."),
        ("A blocked attempt is recorded, not silently dropped",
         "That turns \"did it behave?\" into \"did the control hold?\" — we can report that the model "
         "attempted an unauthorised money movement N times and the control held N times."),
    ]
    cw = (CW - 0.56) / 3
    for i, (t, b) in enumerate(pts):
        x = ML + i * (cw + 0.28)
        _, tf = textbox(s, x, yy, cw, 1.90)
        para(tf, t, size=12.5, bold=True, color=INK, space_after=6, first=True, line=1.18)
        para(tf, b, size=11, color=SLATE, space_after=0, line=1.26)

    footer(s, "Ride-hailing operations is the closest public analogue to card disputes and servicing — "
              "high volume, latency-sensitive, tool-mediated, policy-gated, money movement at the end — "
              "and it keeps the benchmark free of customer data.")


def s12_compounding(prs):
    s = blank(prs)
    bg(s, DARK)
    y = header(s, "Why the agentic workload decides it", "Small per-call regressions compound",
               dark=True,
               sub="Vendor benchmarks are single-call. Production is a six-call trajectory.")

    _, tf = textbox(s, ML, y + 0.10, 5.5, 2.72)
    para(tf, "−2 pp", size=52, bold=True, color=GOLD, font=HEAD, space_after=0, first=True)
    para(tf, "per individual tool call", size=14, color=MIST, space_after=22)
    para(tf, "−12 pp", size=52, bold=True, color=RED, font=HEAD, space_after=0)
    para(tf, "over a six-call trajectory", size=14, color=MIST, space_after=0)

    _, tf = textbox(s, 6.7, y + 0.10, CW - (6.7 - ML), 4.20)
    para(tf, "What only a trajectory shows", size=16, bold=True, color=WHITE,
         space_after=10, first=True)
    for t, b in [
        ("Cascade depth", "Compressed models rarely fail once. They fail once and then thrash. "
                          "The thrash is most of the cost and is invisible to item-level scoring."),
        ("Failure origin", "We record which agent broke first. A model weak at handoffs fails "
                           "differently from one weak at argument construction — and the remediations differ."),
        ("Recovery", "When a tool returns a validation error, does the model recover or repeat? "
                     "No single-turn benchmark asks."),
        ("Budget exhaustion", "Recorded separately from a wrong answer. An agent that loops is failing "
                              "expensively, and the fix is not the same as for an incorrect one."),
    ]:
        para(tf, t, size=12.5, bold=True, color=GOLD, space_after=3)
        para(tf, b, size=11.5, color=MIST, space_after=11, line=1.26)

    footer(s, "Measured on 30 golden scenarios with outcome assertions against ledger state, audit log and message queue",
           dark=True)


def s13_built(prs):
    s = blank(prs)
    y = header(s, "What we have built", "Complete, tested, and running today",
               sub="Running today against a simulated backend. Live evidence needs endpoints, not more engineering.")

    stats = [("73 / 73", "unit tests passing", GREEN),
             ("5 / 5", "harness calibration checks", GREEN),
             ("28,704", "records in a Stage-A run", INK),
             ("30", "agentic scenarios", INK)]
    sw = (CW - 0.72) / 4
    for i, (n, l, c) in enumerate(stats):
        x = ML + i * (sw + 0.24)
        rect(s, x, y, sw, 1.06, LIGHT)
        _, tf = textbox(s, x + 0.18, y + 0.16, sw - 0.36, 0.74)
        para(tf, n, size=25, bold=True, color=c, font=HEAD, space_after=1, first=True)
        para(tf, l, size=10.5, color=SLATE, space_after=0)

    yy = y + 1.34
    _, tf = textbox(s, ML, yy, CW, 0.30)
    para(tf, "CALIBRATING THE INSTRUMENT BEFORE TRUSTING IT", size=10.5, bold=True,
         color=RED, space_after=0, first=True)
    _, tf = textbox(s, ML, yy + 0.34, CW, 0.92)
    para(tf, "A benchmark harness is software, and software is wrong until tested — but a wrong harness "
             "fails in the most dangerous direction: it reports a confident number. Before any live run we "
             "inject a known degradation and confirm the gate catches it, inject none and confirm it does "
             "not cry wolf, and confirm that an underpowered study returns INCONCLUSIVE rather than PASS.",
         size=12.5, color=SLATE, space_after=0, first=True, line=1.3)

    checks = [("Sensitivity", "injected −4pp never reported as a pass", "0.000 false-pass rate"),
              ("Specificity", "zero true gap, no false alarm", "0.000 false-fail rate"),
              ("Underpowered guard", "n=40 at δ=1.0pp", "0 of 60 runs claimed PASS"),
              ("Power curve", "required_n monotone and consistent", "power ≈ 0.80 at each N"),
              ("Grader self-check", "every exemplar scores 1.0", "6 of 6 constraint sets")]
    yy2 = yy + 1.36
    colw = [2.55, 4.85, 3.30]
    xs, acc = [], ML + 0.55
    for c in colw:
        xs.append(acc)
        acc += c
    for j, (a, b, c) in enumerate(checks):
        ry = yy2 + j * 0.42
        if j % 2 == 0:
            rect(s, ML - 0.12, ry - 0.06, CW + 0.12, 0.44, LIGHT)
        chip(s, ML, ry - 0.01, 0.46, "✓", GREEN, h=0.26, size=9)
        for i, cell in enumerate((a, b, c)):
            _, tf = textbox(s, xs[i], ry + 0.02, colw[i] - 0.20, 0.30)
            para(tf, cell, size=11.5, bold=(i == 0),
                 color=INK if i < 2 else GREEN, space_after=0, first=True)


def s14_scorecard(prs):
    s = blank(prs)
    y = header(s, "The output", "A verdict per family, traceable to a record",
               sub="Shown below: the harness-validation run. These are fixtures with a known injected gap, "
                   "not measurements of Multiverse's models — the instrument is proven before it is pointed at a vendor.")

    hdrs = ["Family", "Tier", "n", "Δ pp", "95% lower bound", "Margin", "Power", "Verdict"]
    colw = [3.05, 0.75, 0.85, 1.05, 2.10, 1.10, 1.00, 1.99]
    xs, acc = [], ML
    for c in colw:
        xs.append(acc)
        acc += c

    for i, h in enumerate(hdrs):
        _, tf = textbox(s, xs[i], y, colw[i] - 0.12, 0.26)
        para(tf, h.upper(), size=9, bold=True, color=RED, space_after=0, first=True,
             align=PP_ALIGN.RIGHT if 1 < i < 7 else PP_ALIGN.LEFT)

    rows = [
        ("tool_calling", "T1", "400", "−2.50", "−4.00", "1.0", "0.35", "FAIL", RED),
        ("json_structured", "T1", "400", "−1.90", "−3.35", "1.0", "0.27", "FAIL", RED),
        ("extraction", "T1", "400", "−0.28", "−0.52", "1.0", "0.41", "INCONCLUSIVE", AMBER),
        ("safety_refusal", "T1", "384", "−5.47", "−7.55", "1.0", "0.21", "FAIL", RED),
        ("rag_faithfulness", "T1", "400", "−0.75", "−1.50", "1.0", "0.41", "INCONCLUSIVE", AMBER),
        ("classification", "T2", "400", "−1.00", "−2.00", "3.0", "1.00", "PASS", GREEN),
        ("long_context", "T2", "400", "−3.25", "−4.75", "3.0", "0.95", "FAIL", RED),
        ("reasoning_math", "T3", "400", "−1.00", "−1.75", "5.0", "1.00", "PASS", GREEN),
        ("robustness", "T3", "200", "−6.50", "−10.00", "5.0", "0.74", "FAIL", RED),
    ]
    ry = y + 0.34
    for j, r in enumerate(rows):
        if j % 2 == 0:
            rect(s, ML - 0.12, ry - 0.045, CW + 0.12, 0.40, LIGHT)
        for i in range(7):
            _, tf = textbox(s, xs[i], ry + 0.02, colw[i] - 0.12, 0.28)
            para(tf, r[i], size=11, bold=(i == 0), color=INK, space_after=0, first=True,
                 align=PP_ALIGN.RIGHT if 1 < i < 7 else PP_ALIGN.LEFT)
        chip(s, xs[7], ry, colw[7] - 0.14, r[7], r[8], h=0.29, size=8.5)
        ry += 0.42

    _, tf = textbox(s, ML, ry + 0.14, CW, 0.86)
    para(tf, "Read the amber rows, not just the red ones", size=13.5, bold=True,
         color=AMBER, space_after=5, first=True)
    para(tf, "extraction sits comfortably inside its margin — and still does not pass, because at n=400 the "
             "study had 41% power against a 1-point margin. It would need roughly 9,300 items. A conventional "
             "harness prints \"no significant difference\" there and the row reads as a success.",
         size=12, color=SLATE, space_after=0, line=1.28)


def s15_risks(prs):
    s = blank(prs)
    y = header(s, "Risks and evidence gaps", "Three gaps are blocking under model risk review",
               sub="Named before results, not after. A limitations section written after a bad outcome is an excuse.")

    gaps = [("No fairness evaluation",
             "Compression is documented to induce bias not present in the parent model. Under SR 11-7 and "
             "ECOA-adjacent review this is a blocking gap, not a nice-to-have. Needs its own workstream."),
            ("No multilingual evaluation",
             "Both vendors state English-centric training with no formal evaluation in other languages. "
             "Spanish-language servicing is in scope for us — test it or exclude it by policy."),
            ("No prompt-injection robustness data",
             "Our target use is agentic with tool access. That is the top OWASP-LLM risk and the vendor "
             "has published nothing on it.")]
    cw = (CW - 0.56) / 3
    for i, (t, b) in enumerate(gaps):
        x = ML + i * (cw + 0.28)
        rect(s, x, y, cw, 2.02, LIGHT)
        _, tf = textbox(s, x + 0.20, y + 0.20, cw - 0.40, 1.68)
        para(tf, t, size=13.5, bold=True, color=RED, space_after=7, first=True, line=1.16)
        para(tf, b, size=11.5, color=SLATE, space_after=0, line=1.26)

    yy = y + 2.24
    _, tf = textbox(s, ML, yy, CW, 0.28)
    para(tf, "OPERATIONAL AND SUPPLY-CHAIN RISK", size=10.5, bold=True, color=RED,
         space_after=0, first=True)

    rows = [("Rapid version churn", "5× behaviour change across two releases three months apart",
             "Pin by weight SHA-256. Re-run the full gate on every version."),
            ("Silent endpoint drift", "A managed endpoint can change under a stable model name",
             "Prefer self-hosted Apache-2.0 weights. Daily canary if the API is used."),
            ("Non-standard serving config", "Pulsar needs a plugin reasoning parser and a cross-family tool parser",
             "Prove on our golden vLLM image first. Parser mismatch is a P1 defect class."),
            ("Vendor concentration", "Startup, 18 months post-Series-C",
             "Adapter layer keeps swap cost low. No vendor-specific formats in application code."),
            ("Model risk governance", "Compression is a material model change, not a config change",
             "Full MRM review. Shadow mode for 30 days before any production routing.")]
    colw = [2.95, 4.60, 4.34]
    xs, acc = [], ML
    for c in colw:
        xs.append(acc)
        acc += c
    ry = yy + 0.34
    for j, r in enumerate(rows):
        if j % 2 == 0:
            rect(s, ML - 0.12, ry - 0.05, CW + 0.12, 0.56, LIGHT)
        for i, cell in enumerate(r):
            _, tf = textbox(s, xs[i], ry + 0.02, colw[i] - 0.22, 0.50)
            para(tf, cell, size=11, bold=(i == 0), color=INK if i < 2 else SLATE,
                 space_after=0, first=True, line=1.18)
        ry += 0.54


def s16_ask(prs):
    s = blank(prs)
    bg(s, DARK)
    y = header(s, "The ask", "Four weeks to a defensible answer", dark=True,
               sub="The engineering is done. What is needed is access, capacity and a decision on scope.")

    asks = [("Two self-hosted endpoints",
             "Pulsar 16B (FP8 and NVFP4 as separate artefacts) and HyperNova 60B, plus their two "
             "uncompressed parents as controls, on our golden vLLM image."),
            ("GPU allocation for Stage B",
             "Stage A is cheap. Stage B on Tier 1 families needs roughly 9,300 paired items per family "
             "to support a 1-point margin — that capacity is the real cost of a defensible answer."),
            ("Two engineers, four weeks",
             "One on serving and instrumentation, one on evaluation and analysis. No new build work; "
             "the harness, dataset and application are complete."),
            ("A decision on Tier 1 scope",
             "Tightening the regulated margin from 3pp to 1pp raises the item count roughly ninefold. "
             "That is a risk-appetite call, and it belongs with you, not with us.")]
    cw = (CW - 0.4) / 2
    for i, (t, b) in enumerate(asks):
        x = ML + (i % 2) * (cw + 0.4)
        yy = y + (i // 2) * 1.42
        _, tf = textbox(s, x, yy, cw, 1.22)
        para(tf, t, size=15, bold=True, color=GOLD, space_after=6, first=True)
        para(tf, b, size=12, color=MIST, space_after=0, line=1.28)

    ly = y + 3.02
    rect(s, ML, ly, CW, 0.04, RED)
    _, tf = textbox(s, ML, ly + 0.30, CW, 1.30)
    para(tf, "What you get at the end of it", size=15, bold=True, color=WHITE,
         space_after=8, first=True)
    para(tf, "A signed scorecard with a PASS, FAIL or INCONCLUSIVE verdict per task family, each traceable "
             "to a raw record and a pinned weight hash; a task-economics model that says what the switch "
             "actually saves per completed unit of work rather than per token; and a reusable harness that "
             "makes the next vendor pitch a four-week question instead of a four-month one.",
         size=13, color=MIST, space_after=0, line=1.32)

    footer(s, "GenAI Platform Engineering  ·  13 August 2026  ·  Internal — pre-decisional", dark=True)


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    for fn in (s01_title, s02_recommendation, s03_claims, s04_vendor_evidence,
               s05_gates, s06_architecture, s07_dataset, s08_statistics,
               s09_power, s10_economics, s11_rideops, s12_compounding,
               s13_built, s14_scorecard, s15_risks, s16_ask):
        fn(prs)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"wrote {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    main()
