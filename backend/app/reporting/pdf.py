"""Minimal ReportLab PDF builder for NIDS Sentinel reports."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _safe(text: Any) -> str:
    raw = "" if text is None else str(text)
    cleaned = raw.encode("latin-1", "replace").decode("latin-1")
    return escape(cleaned)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return str(value)


def build_pdf(*, title: str, subtitle: str, metadata: list[tuple[str, str]], sections: list[dict[str, Any]], output_path: str) -> None:
    """Render a structured report to a PDF file.

    Section types:
      heading  {text}
      paragraph {text}
      bullets  {items}
      table    {columns, rows, col_widths? (relative weights)}
      keyvalues {rows: [[key, value], ...]}
      spacer   {height}
    """
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="NidsTitle", parent=styles["Title"], fontSize=18, leading=22, spaceAfter=4, textColor=colors.HexColor("#0f172a")))
    styles.add(ParagraphStyle(name="NidsSubtitle", parent=styles["Normal"], fontSize=9.5, leading=13, textColor=colors.HexColor("#475569"), spaceAfter=8))
    styles.add(ParagraphStyle(name="NidsH2", parent=styles["Heading2"], fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#0f172a")))
    styles.add(ParagraphStyle(name="NidsBody", parent=styles["BodyText"], fontSize=9, leading=12.5, spaceAfter=4))
    styles.add(ParagraphStyle(name="NidsCell", parent=styles["BodyText"], fontSize=7.6, leading=10))
    styles.add(ParagraphStyle(name="NidsCellHead", parent=styles["BodyText"], fontSize=7.8, leading=10, textColor=colors.white))

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=16 * mm,
        title=title,
        author="NIDS Sentinel",
        subject=subtitle[:200],
    )
    story: list[Any] = []
    story.append(Paragraph(_safe(title), styles["NidsTitle"]))
    story.append(Paragraph(_safe(subtitle), styles["NidsSubtitle"]))
    if metadata:
        kv_rows = [[Paragraph(f"<b>{_safe(k)}</b>", styles["NidsCell"]), Paragraph(_safe(v), styles["NidsCell"])] for k, v in metadata]
        kv = Table(kv_rows, colWidths=[42 * mm, doc.width - 42 * mm])
        kv.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                    ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        story.append(kv)
        story.append(Spacer(1, 6))

    for section in sections:
        stype = section.get("type")
        if stype == "heading":
            story.append(Paragraph(_safe(section.get("text")), styles["NidsH2"]))
        elif stype == "paragraph":
            for part in str(section.get("text") or "").split("\n"):
                if part.strip():
                    story.append(Paragraph(_safe(part), styles["NidsBody"]))
        elif stype == "bullets":
            items = [ListItem(Paragraph(_safe(item), styles["NidsBody"]), leftIndent=10) for item in section.get("items") or []]
            if items:
                story.append(ListFlowable(items, bulletType="bullet", start="circle", leftIndent=12, bulletFontSize=6))
                story.append(Spacer(1, 3))
        elif stype == "keyvalues":
            rows = section.get("rows") or []
            if rows:
                data = [[Paragraph(_safe(k), styles["NidsCell"]), Paragraph(_safe(v), styles["NidsCell"])] for k, v in rows]
                table = Table(data, colWidths=[55 * mm, doc.width - 55 * mm], repeatRows=0)
                table.setStyle(
                    TableStyle(
                        [
                            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                            ("TOPPADDING", (0, 0), (-1, -1), 2),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                        ]
                    )
                )
                story.append(table)
                story.append(Spacer(1, 5))
        elif stype == "table":
            columns = section.get("columns") or []
            rows = section.get("rows") or []
            if not columns:
                continue
            weights = section.get("col_widths") or [1] * len(columns)
            total_w = float(sum(weights)) or 1.0
            widths = [doc.width * float(w) / total_w for w in weights]
            data = [[Paragraph(f"<b>{_safe(c)}</b>", styles["NidsCellHead"]) for c in columns]]
            for row in rows:
                data.append([Paragraph(_safe(_fmt(v)), styles["NidsCell"]) for v in row])
            table = Table(data, colWidths=widths, repeatRows=1)
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                        ("TOPPADDING", (0, 0), (-1, -1), 2),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 5))
        elif stype == "spacer":
            story.append(Spacer(1, float(section.get("height", 6))))

    def _footer(canvas, doc_obj):  # type: ignore[no-untyped-def]
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(16 * mm, 9 * mm, "NIDS Sentinel - generated locally. Heuristic scores are prioritisation aids, not proof of compromise.")
        canvas.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
