"""One-page project summary -> reports/project_summary.pdf

Uses the figures from reports/make_figures.py; the numbers are the results recorded in DECISIONS.md (M1-M11).
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "project_summary.pdf"

FONT_DIR = Path("C:/Windows/Fonts")
for name, file in [("Body", "arial.ttf"), ("Body-Bold", "arialbd.ttf"), ("Body-Italic", "ariali.ttf"),
                   ("Body-BoldItalic", "arialbi.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic")

INK, INK2, MUTED, RULE, TINT = (colors.HexColor(c) for c in ("#151515", "#4a4945", "#7d7b75", "#dcdad3", "#f4f3ef"))
ACCENT = colors.HexColor("#257de0")

S = {
    "title": ParagraphStyle("title", fontName="Body-Bold", fontSize=19, leading=23, textColor=INK),
    "sub": ParagraphStyle("sub", fontName="Body", fontSize=9.5, leading=13, textColor=INK2),
    "h": ParagraphStyle("h", fontName="Body-Bold", fontSize=10.5, leading=13, textColor=ACCENT, spaceBefore=5, spaceAfter=2),
    "p": ParagraphStyle("p", fontName="Body", fontSize=8.6, leading=11.6, textColor=INK),
    "li": ParagraphStyle("li", fontName="Body", fontSize=8.6, leading=11.4, textColor=INK, leftIndent=9, bulletIndent=0),
    "kpi": ParagraphStyle("kpi", fontName="Body-Bold", fontSize=17, leading=20, textColor=ACCENT, alignment=TA_CENTER),
    "kpil": ParagraphStyle("kpil", fontName="Body", fontSize=7.4, leading=9.2, textColor=INK2, alignment=TA_CENTER),
    "foot": ParagraphStyle("foot", fontName="Body", fontSize=7, leading=9, textColor=MUTED),
}
W = A4[0] - 32 * mm


def p(text, style="p"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["li"], bulletText="•") for t in items]


def figure(name, width):
    img = Image(str(FIG / name))
    img.drawHeight = width * img.imageHeight / img.imageWidth
    img.drawWidth = width
    return img


kpis = [("92.5%", "of test-year fraud caught<br/>at 0.5% alerts"),
        ("87%", "of flagged transactions are fraud<br/>at 0.1% alerts"),
        ("92%", "median over 12 walk-forward<br/>test years (lowest 72%)"),
        ("63", "decisions logged with<br/>evidence and alternatives")]
kpi_table = Table([[p(v, "kpi") for v, _ in kpis], [p(l, "kpil") for _, l in kpis]], colWidths=[W / 4] * 4)
kpi_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT), ("LINEAFTER", (0, 0), (-2, -1), 0.6, colors.white),
                               ("TOPPADDING", (0, 0), (-1, 0), 7), ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))

half = (W - 6 * mm) / 2
fig_w = half * 0.8
figs = Table([[figure("2_test_curve.png", fig_w), figure("3_fraud_type_shift.png", fig_w)]], colWidths=[half + 3 * mm] * 2)
figs2 = Table([[figure("5_walk_forward.png", fig_w), figure("4_feature_importance.png", fig_w)]], colWidths=[half + 3 * mm] * 2)
for f in (figs, figs2):
    f.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))

story = [
    p("Credit-card fraud detection", "title"),
    p("End-to-end project on 24.4 million synthetic card transactions (IBM, 1991–2020): analysis, cleaning, "
      "behavioural features and a GPU-trained model, evaluated once on a year it had never seen.", "sub"),
    Spacer(1, 8), kpi_table,
    p("Problem", "h"),
    p("Only 0.12% of transactions are fraud, so accuracy is meaningless (\"never fraud\" is 99.88% accurate). The "
      "measure used is what a fraud team needs: <b>the share of fraud among the 0.5% most suspicious transactions</b>, "
      "with precision and PR-AUC. Data is split by time (train to Oct 2017, validation to Oct 2018, test to Oct 2019) "
      "because fraud comes in bursts."),
    p("Approach", "h"),
    *bullets([
        "<b>Exploration:</b> objective checks per table, ERD, interactive world map of fraud hotspots, data-quality reports.",
        "<b>Cleaning (25 decisions):</b> types, channel (online / US / abroad), ISO country codes, error flags; sensitive "
        "fields dropped; no rows removed.",
        "<b>Features (13 decisions):</b> built only from each card's earlier transactions, e.g. first visit to a "
        "merchant, 24-hour spend vs the card's usual, distance from home, unusual hour for the card.",
        "<b>Modelling (24 decisions):</b> rule baseline → gradient-boosted trees → stability fixes (spread between "
        "random training samples cut from 91 to about 6 fraud cases) → XGBoost on the GPU (5× faster) → one final test. "
        "Customer/card data and all 20M rows added nothing (swipe-vs-chip even hurt: its link to fraud reversed "
        "after 2017). Over 12 walk-forward years XGBoost beats LightGBM, a neural network, random forest, logistic "
        "regression and an unsupervised Isolation Forest every year. Blocking cards stops 98.5% of fraud dollars; a cost-based alert level halves the yearly bill.",
    ]),
    p("Results and the caveat", "h"),
    figs,
    Spacer(1, 3),
    p("On the test year the final model caught <b>2,419 of 2,616</b> fraud cases at 0.5% alerts (PR-AUC 0.78), 90–95% "
      "in every quarter. Validation was 75%: in late 2017 fraud switched from online to in person abroad, and the final "
      "model learned the new type from the 2018 data. Trained without that year, the same model catches 76% of the "
      "test-year fraud. Scored the same way on each year 2008–2019 (walk-forward), the model catches a median 92%, "
      "and 72–76% in years when fraud changes; a model trained on only the last 3 years drops to 6% in 2017–18, so "
      "retraining should keep all history."),
    Spacer(1, 5),
    figs2,
    p("Stack", "h"),
    p("Python · pandas · PyArrow · scikit-learn · XGBoost (CUDA) · Plotly · matplotlib · ReportLab · Jupyter · git"),
    Spacer(1, 6),
    p("Data: IBM synthetic credit-card transactions (E. Altman, <i>Synthesizing Credit Card Transactions</i>, "
      "arXiv:1910.03033), via Kaggle. Synthetic data: patterns show the method, not real-world fraud rates. "
      "Full decision log, notebooks and code in the repository.", "foot"),
]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=13 * mm,
                        bottomMargin=11 * mm, title="Credit-card fraud detection: project summary")
doc.build(story)
print("->", OUT.relative_to(ROOT))
