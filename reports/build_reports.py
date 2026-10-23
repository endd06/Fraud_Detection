"""Build one short data-quality PDF per dataset.

All counts are read from the EDA notebooks' saved checklists (1_eda/outputs/checks_*.csv); run the notebooks
first. A few figures that are not registered checks are computed here from the small users / cards files.
Priorities and suggested handling are analyst judgement and are labelled as such in each report.

    python reports/build_reports.py
"""
from __future__ import annotations

import glob
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
CHECKS = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "1_eda" / "outputs" / "checks_*.csv")))],
                   ignore_index=True)

# ---- fonts & styles ---------------------------------------------------------------------------
FONT_DIR = Path("C:/Windows/Fonts")
try:
    pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Bold", str(FONT_DIR / "arialbd.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Italic", str(FONT_DIR / "ariali.ttf")))
    pdfmetrics.registerFont(TTFont("Body-BoldItalic", str(FONT_DIR / "arialbi.ttf")))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                                  boldItalic="Body-BoldItalic")
    pdfmetrics.registerFontFamily("Body-Bold", normal="Body-Bold", bold="Body-Bold", italic="Body-BoldItalic",
                                  boldItalic="Body-BoldItalic")
    BODY, BOLD = "Body", "Body-Bold"
except Exception:  # non-Windows fallback
    BODY, BOLD = "Helvetica", "Helvetica-Bold"

INK, INK2, MUTED, RULE, TINT = (colors.HexColor(c) for c in ("#151515", "#4a4945", "#7d7b75", "#dcdad3", "#f4f3ef"))
ACCENT = colors.HexColor("#2a78d6")
PRIORITY = {  # label always printed next to the colour – colour never carries meaning alone
    "High": (colors.HexColor("#d03b3b"), colors.HexColor("#fbe9e9")),
    "Medium": (colors.HexColor("#a86a00"), colors.HexColor("#fdf3dc")),
    "Low": (colors.HexColor("#6b6a65"), colors.HexColor("#efeeea")),
}


def style(name, **kw):
    base = dict(fontName=BODY, fontSize=9, leading=12, textColor=INK, alignment=TA_LEFT)
    base.update(kw)
    return ParagraphStyle(name, **base)


S_TITLE = style("title", fontName=BOLD, fontSize=19, leading=23)
S_SUB = style("sub", fontSize=10, leading=13, textColor=INK2)
S_H2 = style("h2", fontName=BOLD, fontSize=11.5, leading=15, spaceBefore=10, spaceAfter=5)
S_BODY = style("body", fontSize=9.5, leading=13.5, textColor=INK)
S_CELL = style("cell", fontSize=8.4, leading=11)
S_CELL_B = style("cellb", fontName=BOLD, fontSize=8.6, leading=11)
S_CELL_M = style("cellm", fontSize=8.0, leading=10.5, textColor=INK2)
S_HEAD = style("head", fontName=BOLD, fontSize=8, leading=10, textColor=INK2)
S_FACT_K = style("fk", fontSize=7.5, leading=9, textColor=MUTED)
S_FACT_V = style("fv", fontName=BOLD, fontSize=11, leading=13)
S_NOTE = style("note", fontSize=7.6, leading=10, textColor=MUTED)


# ---- data helpers ----------------------------------------------------------------------------
def chk(table, check):
    row = CHECKS[(CHECKS["Table"] == table) & (CHECKS["Check"] == check)]
    if row.empty:
        raise KeyError(f"check not found: {table} / {check} – run the notebooks first")
    r = row.iloc[0]
    return int(r["Count"]), int(r["Base"]), float(r["Percent"])


def n(x):
    return f"{x:,}"


def p(x):
    return f"{x:.2f}%" if x >= 0.01 else f"{x:.4f}%"


def affected(table, check, unit="rows"):
    c, b, pc = chk(table, check)
    return f"<b>{n(c)}</b> {unit}<br/><font color='#7d7b75'>{p(pc)} of {n(b)}</font>"


# ---- page template ---------------------------------------------------------------------------
def on_page(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(ACCENT)
    canvas.rect(0, h - 5 * mm, w, 5 * mm, stroke=0, fill=1)
    canvas.setFont(BODY, 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, f"Credit-card fraud dataset · data quality summary · {doc.dataset_name}")
    canvas.drawRightString(w - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def priority_cell(level):
    fg, bg = PRIORITY[level]
    t = Table([[Paragraph(f"<font color='{fg.hexval().replace('0x', '#')}'><b>{level.upper()}</b></font>",
                          style("pc", fontName=BOLD, fontSize=7.4, leading=9))]], colWidths=[17 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("ROUNDEDCORNERS", [3, 3, 3, 3]),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def build(filename, dataset_name, source_file, notebook, facts, summary, issues, clean, awareness=None):
    doc = SimpleDocTemplate(str(OUT / filename), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm, title=f"{dataset_name} – data quality summary",
                            author="EDA", subject="Data quality summary")
    doc.dataset_name = dataset_name
    width = A4[0] - 36 * mm
    story = [Paragraph(f"{dataset_name} — data quality summary", S_TITLE), Spacer(1, 3),
             Paragraph(f"Source file <b>{source_file}</b> · full detail in <b>1_eda/{notebook}</b> · "
                       f"generated {date.today():%d %b %Y}", S_SUB), Spacer(1, 9)]

    # facts strip
    cells = [[Paragraph(k, S_FACT_K) for k, _ in facts], [Paragraph(v, S_FACT_V) for _, v in facts]]
    ft = Table(cells, colWidths=[width / len(facts)] * len(facts))
    ft.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT), ("LEFTPADDING", (0, 0), (-1, -1), 8),
                            ("TOPPADDING", (0, 0), (-1, 0), 6), ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
                            ("ROUNDEDCORNERS", [4, 4, 4, 4])]))
    story += [ft, Spacer(1, 4)]

    counts = {lvl: sum(1 for i in issues if i[0] == lvl) for lvl in PRIORITY}
    story += [Paragraph("In short", S_H2), Paragraph(summary, S_BODY), Spacer(1, 3),
              Paragraph(" · ".join(f"<b>{counts[k]}</b> {k.lower()}-priority" for k in PRIORITY) + " issues", S_NOTE)]

    # issues table
    story.append(Paragraph("Issues found", S_H2))
    rows = [[Paragraph(h, S_HEAD) for h in ("Priority", "Issue", "Affected", "Suggested handling")]]
    for level, title, detail, aff, handling in issues:
        rows.append([priority_cell(level),
                     [Paragraph(title, S_CELL_B), Spacer(1, 1.5), Paragraph(detail, S_CELL_M)],
                     Paragraph(aff, S_CELL), Paragraph(handling, S_CELL)])
    it = Table(rows, colWidths=[20 * mm, width - 20 * mm - 30 * mm - 52 * mm, 30 * mm, 52 * mm], repeatRows=1)
    it.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE), ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5)]))
    story.append(it)

    if awareness:
        story += [Paragraph("For awareness (not treated as issues)", S_H2), Paragraph(awareness, S_BODY)]
    story += [KeepTogether([Paragraph("Checked and found nothing", S_H2),
                            Paragraph(" · ".join(clean), S_BODY)]),
              Spacer(1, 10),
              Paragraph("<b>How to read this report.</b> Counts come from the explicit checks in the EDA notebooks "
                        "(saved checklists in 1_eda/outputs). <b>Priority</b> and <b>suggested handling</b> are an "
                        "analyst's assessment of the impact on a fraud model; they are not part of the notebooks, which "
                        "stay neutral. High = likely to bias a model if ignored; Medium = needs a decision before feature "
                        "engineering; Low = tidy-up or awareness.", S_NOTE)]
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", filename)


# ================================================================================================ transactions
T = "transactions"
rows_tx = chk(T, "Null Zip")[1]
after_cut = chk(T, "Rows after last Is Fraud? = Yes date")
build(
    "01_transactions_data_quality.pdf", "Transactions", "credit_card_transactions-ibm_v2.csv", "01_transactions.ipynb",
    facts=[("Rows", n(rows_tx)), ("Columns", "15"), ("Period", "Jan 1991 – Feb 2020"),
           ("Fraud-labelled rows", "29,757 (0.12%)")],
    summary="The transactions file is complete and consistently formatted: every date, time and amount parses, and "
            "every transaction links to a known card and customer. The one serious issue is that <b>fraud labels stop "
            "in late October 2019</b>. The rest are gaps that follow a clear pattern, plus a few unusual records you "
            "need to decide how to treat.",
    issues=[
        ("High", "Fraud labels stop on 27 Oct 2019",
         "No later transaction is marked as fraud, although every month from July to October 2019 has 140+ "
         "fraud labels. The later rows are most likely unlabelled rather than all legitimate.",
         affected(T, "Rows after last Is Fraud? = Yes date"),
         "Exclude these rows from model training and evaluation (or keep them only as an unlabelled set to score)."),
        ("Medium", "No state / ZIP for online and foreign merchants",
         "The gaps follow a rule: every online transaction has no state or ZIP; foreign ones have no ZIP. Dropping "
         "rows with missing values would remove most online fraud.",
         affected(T, "Null Merchant State") + "<br/><font color='#7d7b75'>state empty</font>",
         "Keep the rows; encode the gap as a category ('Online' / 'Foreign') instead of imputing."),
        ("Medium", "Merchant State mixes US states and countries",
         "Foreign merchants have a country name in the state column (plus 12 rows of the US military code 'AA').",
         affected(T, "Merchant State not a US code"),
         "Split into a country column and a US-state column before building location features."),
        ("Medium", "Negative and zero amounts",
         f"Negative amounts look like refunds or reversals; {n(chk(T, 'Amount = 0')[0])} rows have an amount of exactly "
         "$0.",
         affected(T, "Amount < 0") + "<br/><font color='#7d7b75'>negative</font>",
         "Flag refunds; leave them out of spend totals and averages; decide whether a refund can itself be fraud."),
        ("Medium", "Refunds that can't be linked to an earlier purchase",
         "About 13% of refunds have no purchase with the same card, merchant and exact amount <i>before</i> them "
         "(most have one only after).",
         affected(T, "Refund without earlier matching purchase", "refunds"),
         "Don't rely on refund-to-purchase links; treat refund-based features with caution."),
        ("Medium", "Same card in two places in the same minute",
         f"A card used in two different cities within one minute ({n(chk(T, 'Same card & minute, different states')[0])} "
         "rows involve two different states). This is physically implausible for in-person use.",
         affected(T, "Same card & minute, different cities"),
         "Keep; check against the fraud label: this may be a data artefact or a useful fraud signal."),
        ("Low", "Possible double charges",
         f"Same card, merchant and amount repeated within 1–5 minutes; plus {chk(T, 'Exact duplicate rows (excess)')[0]} "
         "fully identical rows.",
         affected(T, "Same card/merchant/amount within 1–5 min"),
         "Confirm with the data owner whether repeats are real purchases or ingestion duplicates."),
        ("Low", "Card dates don't cover all transactions",
         f"{n(chk(T, 'Transaction before account open month')[0])} transactions predate the card's account-open month; "
         f"{n(chk(T, 'Transaction after card expiry month')[0])} come after its expiry. The cards file probably shows "
         "the current card only.",
         affected(T, "Transaction before account open month") + "<br/><font color='#7d7b75'>before opening</font>",
         "Avoid 'card age' features, or compute them with this caveat."),
        ("Low", "'Chip' transactions at online merchants",
         "The entry mode says chip, but the merchant city is ONLINE.",
         affected(T, "Chip Transaction at Merchant City ONLINE"),
         "Derive the channel from the merchant (online vs in-person), not from the entry mode."),
        ("Low", "Merchant ID covers many locations",
         "Almost a quarter of merchant IDs appear in 2+ cities, so the ID looks like a brand or chain, not a single "
         "store.",
         affected(T, "Merchant with ≥ 2 Merchant City values", "merchants"),
         "Treat Merchant Name as a merchant brand; combine it with city when a store-level identity is needed."),
        ("Low", "'Errors?' is almost always empty",
         "An empty value means the transaction had no error; it is not missing data.",
         affected(T, "Null Errors?"),
         "Fill with 'No error' rather than treating it as missing."),
        ("Low", "Very large amounts",
         "Amounts span from cents to $12,390; a small share lies far above the typical range.",
         affected(T, "Amount outside Tukey fences k=3.0"),
         "Keep them (they are informative); use log-amount and amount relative to the card's usual spend."),
    ],
    clean=["Records are in time order per card", "All dates and times are valid", "Amounts use one consistent format",
           "The fraud label is only ever Yes or No", "No rows are identical except for the fraud label",
           "Every transaction matches a card and a customer", "No chip transactions on cards without a chip",
           "No 'online' transactions at physical merchants"],
)

# ================================================================================================ users
U = "users"
users = pd.read_csv(ROOT / "data" / "sd254_users.csv")
ref_years = (users["Birth Year"] + users["Current Age"]).value_counts().sort_index()
income = pd.to_numeric(users["Yearly Income - Person"].str.replace("$", "", regex=False))
low_income = int((income < 3000).sum())
build(
    "02_users_data_quality.pdf", "Users", "sd254_users.csv", "02_users.ipynb",
    facts=[("Rows (customers)", n(len(users))), ("Columns", str(users.shape[1])), ("Exact duplicate rows", "0"),
           ("Columns with empty values", "1 (Apartment)")],
    summary="The customer file is small and complete. The main thing to know is that it has <b>no ID column</b>, so "
            "links to cards and transactions depend on the row order. Ages were also calculated at two different "
            "dates, and a handful of income values are implausible.",
    issues=[
        ("High", "No customer ID column",
         "Cards and transactions refer to a customer by row number (0–1,999). The evidence supports this: every "
         "customer's number of cards matches the cards file. But any sort or filter of this file would silently "
         "break every link.",
         f"<b>{n(len(users))}</b> rows<br/><font color='#7d7b75'>all customers</font>",
         "Add an explicit user_id = row number immediately after loading, before anything else."),
        ("Medium", "Ages calculated at two different dates",
         "Birth Year + Current Age gives " + " for some and ".join(f"{y}" for y in ref_years.index) +
         f" for others ({n(int(ref_years.iloc[0]))} vs {n(int(ref_years.iloc[-1]))} customers), so ages are off by up "
         "to a year.",
         "<br/>".join(f"<b>{n(int(v))}</b> rows → {y}" for y, v in ref_years.items()) +
         f"<br/><font color='#7d7b75'>all {n(len(users))} customers</font>",
         "Recompute age from Birth Year (and Month) using one fixed reference date."),
        ("Medium", "Implausible income values",
         f"{chk(U, 'Per Capita Income = 0')[0]} customers have a ZIP-level income of $0, and {low_income} report a yearly "
         f"income under $3,000 (as low as ${int(income.min())}).",
         affected(U, "Per Capita Income = 0") + "<br/><font color='#7d7b75'>per-capita = $0</font>",
         "Treat as missing (with a flag) rather than as real values."),
        ("Low", "Money stored as text",
         "Income and debt columns are text with a '$' prefix (e.g. \"$59696\").",
         "<b>3</b> columns", "Convert to numbers in one parsing step."),
        ("Low", "Apartment mostly empty",
         "Only customers who live in an apartment have a unit number.",
         affected(U, "Null Apartment"), "Leave as is; it isn't needed as a feature."),
        ("Low", "Repeated customer names",
         "A few names appear twice, but always with different addresses, so they are different people.",
         affected(U, "Duplicate Person name"), "Never use the name as an identifier."),
    ],
    awareness=f"{chk(U, 'Total Debt = 0')[0]} customers have zero total debt, and {chk(U, 'Retirement Age < Current Age')[0]} "
              "are older than their retirement age (retirees). Both are plausible values. About 6% of yearly incomes "
              "lie outside the usual outlier fences; these are mostly high earners.",
    clean=["No duplicate rows", "All FICO scores between 300 and 850", "All birth months valid",
           "Gender has only two consistent values", "Card count per customer matches the cards file",
           "No stray spaces in text fields"],
)

# ================================================================================================ cards
C = "cards"
cards = pd.read_csv(ROOT / "data" / "sd254_cards.csv")
dark_values = cards["Card on Dark Web"].value_counts()
build(
    "03_cards_data_quality.pdf", "Cards", "sd254_cards.csv", "03_cards.ipynb",
    facts=[("Rows (cards)", n(len(cards))), ("Columns", str(cards.shape[1])), ("Card identifier", "(User, CARD INDEX)"),
           ("Empty values", "none")],
    summary="The cards file has no gaps or duplicates, and every card is uniquely identified by (User, CARD INDEX). "
            "The issues are about columns you shouldn't rely on: one column has a single value, the card numbers are "
            "synthetic, and the card dates probably describe the current card only.",
    issues=[
        ("Medium", "'Card on Dark Web' has only one value",
         f"Every card is '{dark_values.index[0]}', so the column carries no information.",
         f"<b>{n(int(dark_values.iloc[0]))}</b> rows<br/><font color='#7d7b75'>100.00% of {n(len(cards))}</font>",
         "Drop the column."),
        ("Medium", "Card dates may describe the current card only",
         f"{n(chk('transactions', 'Transaction before account open month')[0])} transactions predate their card's "
         f"open month and {n(chk('transactions', 'Transaction after card expiry month')[0])} follow its expiry, "
         "suggesting re-issued cards overwrite the history.",
         affected("transactions", "Transaction before account open month", "transactions"),
         "Be cautious with card-age or expiry features; document the assumption."),
        ("Low", "Card numbers aren't real",
         "9 in 10 fail the standard card-number checksum (Luhn); the numbers are synthetic.",
         affected(C, "Card Number fails Luhn checksum"),
         "Use (User, CARD INDEX) as the card ID; don't validate or feature-engineer the number."),
        ("Low", "CVV lost leading zeros",
         "The CVV is stored as a whole number, so values like 042 became 42.",
         affected(C, "CVV with fewer than 3 digits"),
         "Drop CVV; it's sensitive and has no place in a model."),
        ("Low", "Cards with a $0 credit limit",
         "Likely debit or prepaid products without a credit line.",
         affected(C, "Credit Limit = 0"), "Keep; add a 'no credit line' flag if credit limit is used."),
        ("Low", "Cards never used",
         "These cards have no transactions at all.",
         affected(C, "Card with no transactions"), "No action needed; expect them to drop out of joins."),
        ("Low", "Inconsistent formats",
         "Credit limit is text with '$'; dates are text 'MM/YYYY'; Has Chip uses 'YES/NO' while other files use "
         "'Yes/No'.", "<b>3</b> columns", "Standardise types and spellings in one parsing step."),
    ],
    clean=["No duplicate rows", "Card key (User, CARD INDEX) is unique", "Card numbers are unique",
           "All date fields valid", "No account opened after its expiry", "PIN changes are never before account opening",
           "No empty values", "No stray spaces in text fields"],
)

# ================================================================================================ user0 file
Z = "user0 file"
c0, b0, _ = chk(Z, "Rows also present in main file")
build(
    "04_user0_file_data_quality.pdf", "User0 file", "User0_credit_card_transactions.csv", "04_user0_file.ipynb",
    facts=[("Rows", n(b0)), ("Columns (as transactions)", "15"), ("Customers covered", "1 (User 0)"),
           ("Rows identical to main file", f"{100 * c0 / b0:.0f}%")],
    summary="This file is an <b>exact copy</b> of customer 0's transactions from the main file. It adds no new "
            "information, and combining it with the main file would count those transactions twice.",
    issues=[
        ("High", "Exact duplicate of data in the main file",
         "Every row matches the main file's rows for User 0, in the same order. Loading both would double-count "
         "this customer and could leak the same rows into both training and test data.",
         affected(Z, "Rows also present in main file"),
         "Don't combine it with the main file; leave it out of modelling entirely."),
        ("Low", "Only one customer",
         "Distributions and fraud rates in this file describe a single customer, not the population.",
         f"<b>{n(b0)}</b> rows", "Use it only for quick code tests; draw no conclusions from it."),
        ("Low", "Same structural gaps as the main file",
         f"Empty state ({n(chk(Z, 'Null Merchant State')[0])} rows) and ZIP ({n(chk(Z, 'Null Zip')[0])} rows) for "
         "online / foreign merchants; 'Errors?' empty when there was no error.",
         affected(Z, "Null Errors?") + "<br/><font color='#7d7b75'>Errors? empty</font>",
         "Same handling as the transactions file, if used at all."),
    ],
    clean=["No duplicate rows within the file", "Same columns in the same order as the main file",
           "No stray spaces in text fields"],
)
