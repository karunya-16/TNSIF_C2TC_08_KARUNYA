"""Downloadable PDF assessment report (ReportLab).

The report contains only the data of the single assessment record that was
requested: inputs, estimate, model/population, SHAP contributions,
recommendations or pregnancy guidance, and disclaimers. It is generated on
demand in memory and never stored on disk.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PRIMARY = colors.HexColor("#0e7490")
DARK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#475569")
AMBER_BG = colors.HexColor("#fef3c7")
AMBER_TX = colors.HexColor("#78350f")
RED_BG = colors.HexColor("#fee2e2")
RED_TX = colors.HexColor("#7f1d1d")
SLATE_BG = colors.HexColor("#f1f5f9")
BORDER = colors.HexColor("#cbd5e1")
RISK_COLORS = {"Low": "#166534", "Moderate": "#92400e", "High": "#991b1b"}

_REPLACEMENTS = {
    "\u00b5": "u", "\u03bc": "u", "\u00b2": "2", "\u00b3": "3", "\u2013": "-", "\u2014": "-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u2265": ">=",
    "\u2264": "<=", "\u2192": "->", "\u00d7": "x", "\u00a0": " ", "\u2022": "-", "\u20b9": "Rs ",
}


def pdf_text(value) -> str:
    """Make text safe for ReportLab's built-in Type-1 fonts (Latin-1)."""
    text = str(value if value is not None else "")
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.encode("latin-1", "replace").decode("latin-1")


class _Report:
    def __init__(self):
        self.styles = getSampleStyleSheet()
        base = self.styles["Normal"]
        self.title = ParagraphStyle("RTitle", parent=base, fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=DARK, spaceAfter=2)
        self.subtitle = ParagraphStyle("RSub", parent=base, fontSize=9.5, leading=13, textColor=MUTED, spaceAfter=10)
        self.h2 = ParagraphStyle("RH2", parent=base, fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=PRIMARY, spaceBefore=12, spaceAfter=5)
        self.h3 = ParagraphStyle("RH3", parent=base, fontName="Helvetica-Bold", fontSize=10, leading=13.5, textColor=DARK, spaceBefore=6, spaceAfter=2)
        self.body = ParagraphStyle("RBody", parent=base, fontSize=9.2, leading=13, textColor=DARK, alignment=TA_LEFT, spaceAfter=3)
        self.small = ParagraphStyle("RSmall", parent=base, fontSize=8, leading=11, textColor=MUTED, spaceAfter=2)
        self.bullet = ParagraphStyle("RBullet", parent=self.body, leftIndent=10, bulletIndent=2, spaceAfter=2.5)
        self.callout_style = ParagraphStyle("RCall", parent=base, fontSize=8.8, leading=12.5, textColor=AMBER_TX)
        self.danger = ParagraphStyle("RDanger", parent=base, fontSize=9, leading=12.5, textColor=RED_TX)
        self.cell = ParagraphStyle("RCell", parent=base, fontSize=8.6, leading=11.5, textColor=DARK)
        self.cell_b = ParagraphStyle("RCellB", parent=self.cell, fontName="Helvetica-Bold")
        self.cell_r = ParagraphStyle("RCellR", parent=self.cell, alignment=2)

    # -- building blocks -----------------------------------------------------
    def p(self, text, style=None):
        return Paragraph(pdf_text(text), style or self.body)

    def bullets(self, items, style=None):
        style = style or self.bullet
        return ListFlowable(
            [ListItem(Paragraph(pdf_text(item), style), leftIndent=12, value="bullet") for item in items],
            bulletType="bullet", start="\u2022", leftIndent=10, bulletFontSize=8,
        )

    def table(self, rows, col_widths, header=True, zebra=True, bold_last_row=False):
        data = []
        for r_i, row in enumerate(rows):
            out = []
            for c_i, cell in enumerate(row):
                if isinstance(cell, Paragraph):
                    out.append(cell)
                else:
                    st = self.cell_b if (header and r_i == 0) or (bold_last_row and r_i == len(rows) - 1) else self.cell
                    out.append(Paragraph(pdf_text(cell), st))
            data.append(out)
        tbl = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
        cmds = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]
        if header:
            cmds += [("BACKGROUND", (0, 0), (-1, 0), SLATE_BG)]
        if zebra:
            for i in range(1 if header else 0, len(rows)):
                if (i % 2) == 0:
                    cmds.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f8fafc")))
        tbl.setStyle(TableStyle(cmds))
        return tbl

    def callout(self, title, text, kind="amber"):
        bg, tx, st = (AMBER_BG, AMBER_TX, self.callout_style) if kind == "amber" else (RED_BG, RED_TX, self.danger)
        inner = [
            Paragraph(pdf_text(title), ParagraphStyle("CT", parent=st, fontName="Helvetica-Bold", spaceAfter=2)),
            Paragraph(pdf_text(text), st),
        ]
        t = Table([[inner]], colWidths=[170 * mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        return t


def _fmt_ts(iso_text: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        return str(iso_text)


def _on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 12 * mm, "Diabetes Risk Assessment - educational report - not a medical diagnosis")
    canvas.drawRightString(190 * mm, 12 * mm, f"Page {doc.page}")
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.4)
    canvas.line(20 * mm, 15 * mm, 190 * mm, 15 * mm)
    canvas.restoreState()


def build_pdf_report(record: dict) -> bytes:
    """Render one assessment record as a PDF and return the bytes."""
    r = _Report()
    story: list = []
    W = 170 * mm

    is_pregnancy = record.get("pathway") == "pregnancy"
    risk = record.get("risk_category") or "Screening guidance"
    risk_label = record.get("risk_label") or risk

    # ----- Header -----------------------------------------------------------
    story.append(r.p("Diabetes Risk Assessment Report", r.title))
    story.append(r.p(
        f"Report ID #{record.get('id', '-')}  |  Generated {_fmt_ts(record.get('created_at', ''))}  |  "
        f"{record.get('pathway_display', record.get('pathway', ''))}", r.subtitle))

    if is_pregnancy:
        story.append(r.callout(
            "Pregnancy pathway - screening guidance only",
            "No machine-learning model was run for this assessment and no diagnosis of gestational diabetes has been "
            "made. This report provides risk-factor awareness and general screening education. Please discuss "
            "gestational diabetes screening with your obstetrician or healthcare provider.",
            "amber"))
    else:
        story.append(r.callout(
            "Educational risk estimate - not a diagnosis",
            record.get("disclaimer", ""),
            "amber"))
    story.append(Spacer(1, 8))

    # ----- Summary ----------------------------------------------------------
    story.append(r.p("1. Summary", r.h2))
    if is_pregnancy:
        summary_rows = [
            ["Item", "Details"],
            ["Pathway", record.get("pathway_display", "Pregnancy - screening guidance")],
            ["Result", "Screening guidance (no ML prediction)"],
            ["Risk factors reported", f"{record.get('pregnancy_risk_count', 0)} of 4 assessed"],
        ]
        story.append(r.table(summary_rows, [42 * mm, W - 42 * mm]))
    else:
        prob_pct = float(record.get("probability", 0.0)) * 100
        summary_rows = [
            ["Item", "Details"],
            ["Estimated probability (diabetes label)", f"{prob_pct:.1f}%"],
            ["Model-derived risk category", f"{risk} (model-derived operational band, not a clinical threshold)"],
            ["Model", f"{record.get('model_name', '')} ({record.get('calibration_method', '')} calibration)"],
            ["Decision threshold", f"{float(record.get('threshold', 0.5)):.3f} (Youden's J on out-of-fold training predictions)"],
            ["Band cut-offs", f"Low: below {record.get('band_cutoffs', {}).get('low_below', '')} | "
                              f"Moderate: {record.get('band_cutoffs', {}).get('low_below', '')} to {record.get('threshold', '')} | "
                              f"High: at or above {record.get('threshold', '')}"],
            ["Population the model supports", record.get("population", "")],
            ["What the label means", record.get("label_description", "")],
        ]
        story.append(r.table(summary_rows, [42 * mm, W - 42 * mm]))
        story.append(Spacer(1, 4))
        story.append(r.p(
            "Risk categories are derived from this model's probability bands (Low below half the decision threshold, "
            "Moderate up to the threshold, High at or above it). They are not validated clinical risk categories. "
            "Validated laboratory thresholds appear only in the screening notes below.", r.small))

    # ----- Inputs -----------------------------------------------------------
    story.append(r.p("2. Your inputs", r.h2))
    input_rows = [["Measurement", "Value"]]
    for row in record.get("display_inputs", []):
        input_rows.append([row["label"], row["value"]])
    story.append(r.table(input_rows, [80 * mm, W - 80 * mm]))

    # ----- Pregnancy guidance ------------------------------------------------
    if is_pregnancy:
        guide = record.get("pregnancy_guidance") or {}
        story.append(r.p("3. Risk-factor awareness (not a diagnosis)", r.h2))
        story.append(r.p(guide.get("summary", "")))
        rf_rows = [["Factor", "Your report", "Why it is asked about"]]
        for f in guide.get("risk_factors", []):
            if f.get("present"):
                state = "Reported"
            elif f.get("unsure"):
                state = "Not sure - discuss with clinician"
            else:
                state = "Not reported"
            rf_rows.append([f["label"], state, f.get("note", "")])
        story.append(r.table(rf_rows, [52 * mm, 34 * mm, W - 86 * mm]))
        story.append(Spacer(1, 4))
        story.append(r.callout(
            "Risk factors are not a diagnosis",
            "Having a risk factor does not mean you have gestational diabetes, and having none does not rule it out. "
            "Screening during pregnancy is the reliable way to find out, and that is decided with your maternity team.",
            "amber"))

        story.append(r.p("4. Gestational diabetes screening information", r.h2))
        story.append(r.bullets(guide.get("screening", [])))
        story.append(r.p("5. What you should know", r.h2))
        story.append(r.bullets(guide.get("education", [])))
        story.append(r.p("6. Recommendations during pregnancy", r.h2))
        for sec in guide.get("sections", []):
            story.append(KeepTogether([r.p(sec["title"], r.h3), r.bullets(sec["items"])]))
        story.append(r.p("Do not", r.h3))
        story.append(r.bullets(guide.get("avoid", [])))
        story.append(r.p("Next steps", r.h3))
        story.append(r.bullets(guide.get("next_steps", [])))
        story.append(Spacer(1, 5))
        story.append(r.callout(
            "Urgent warning signs - seek medical care promptly",
            "Contact your maternity unit or emergency services if you experience: " + "; ".join(guide.get("urgent_warnings", [])) + ".",
            "red"))
        story.append(Spacer(1, 5))
        story.append(r.p("Sources: " + " ".join(guide.get("sources", [])), r.small))

    # ----- Non-pregnancy: explanation, notes, recommendations ----------------
    else:
        explanation = record.get("explanation") or {}
        story.append(r.p("3. What influenced this estimate (SHAP)", r.h2))
        story.append(r.p(
            f"Contributions are SHAP values in probability units for this prediction, relative to a typical reference "
            f"profile (training medians; baseline probability {float(explanation.get('baseline_probability', 0.0)) * 100:.1f}%). "
            f"Method: {explanation.get('method', 'SHAP')}. Positive values raise the estimate; negative values lower it. "
            "The contributions add up to (estimated probability - baseline probability).", r.small))
        exp_rows = [["Feature", "Your value", "Contribution (percentage points)", "Effect"]]
        for c in explanation.get("contributions", []):
            exp_rows.append([
                record.get("feature_labels", {}).get(c["feature"], c["feature"]),
                str(c["value"]),
                f"{c['shap'] * 100:+.2f}",
                "Raises estimate" if c["shap"] > 0 else ("Lowers estimate" if c["shap"] < 0 else "Neutral"),
            ])
        story.append(r.table(exp_rows, [54 * mm, 36 * mm, 42 * mm, W - 132 * mm]))
        story.append(Spacer(1, 3))
        story.append(r.p(
            "SHAP explains how the model used your inputs. It does not prove causation: a large contribution does not "
            "mean that changing that factor will change your real risk.", r.small))

        notes = record.get("screening_notes") or []
        story.append(r.p("4. Screening notes based on validated thresholds", r.h2))
        if notes:
            story.append(r.p(
                "These notes compare your entered values with published guideline thresholds (ADA / ACC-AHA). They are "
                "educational, are separate from the model-derived risk category, and are not a diagnosis.", r.small))
            for n in notes:
                story.append(KeepTogether([
                    r.p(n["title"], r.h3),
                    r.p(n["text"]),
                ]))
        else:
            story.append(r.p("No value-specific screening notes apply to the measurements you entered.", r.body))

        recs = record.get("recommendations") or {}
        story.append(r.p("5. Personalised recommendations", r.h2))
        story.append(r.p(
            "These suggestions are general education based on your risk band, age and inputs. They are not a "
            "prescription. Do not start, stop or change any medicine based on this report.", r.small))
        for sec in recs.get("sections", []):
            story.append(KeepTogether([r.p(sec["title"], r.h3), r.bullets(sec["items"])]))
        story.append(r.p("Things to avoid", r.h3))
        story.append(r.bullets(recs.get("avoid", [])))
        story.append(Spacer(1, 4))
        story.append(r.callout(
            "When to seek urgent care",
            "Seek urgent medical attention for: " + "; ".join(recs.get("urgent_signs", [])) + ".",
            "red"))
        story.append(Spacer(1, 5))
        story.append(r.p("Sources: " + " ".join(recs.get("sources", [])), r.small))

    # ----- Disclaimer ---------------------------------------------------------
    story.append(Spacer(1, 8))
    story.append(r.p("Important information", r.h2))
    disclaimer = (
        "This report is an educational machine-learning demonstration. It is not a medical device, does not provide "
        "a diagnosis, and must not be used to decide on treatment. Model performance was measured on historical "
        "research data and may not apply to you. Always consult a qualified healthcare professional about screening, "
        "diagnosis and treatment, and never stop or change prescribed medicine based on this report."
    )
    if is_pregnancy:
        disclaimer += (
            " During pregnancy, do not attempt weight loss, calorie restriction or fasting, and do not start or stop "
            "any medicine or supplement without advice from your maternity or diabetes team."
        )
    story.append(r.callout("Medical disclaimer", disclaimer, "amber"))
    story.append(Spacer(1, 4))
    story.append(r.p(
        "Data handling: this report was generated on demand from one saved assessment record in the local history "
        "store. It is not uploaded anywhere by this application.", r.small))

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm, bottomMargin=20 * mm,
        title=f"Diabetes Risk Assessment Report #{record.get('id', '')}",
        author="Diabetes Risk Assessment (educational project)",
        subject="Educational diabetes risk assessment report",
    )
    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return buffer.getvalue()
