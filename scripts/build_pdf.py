"""Rebuild data/docs/warranty-and-repairs.pdf from its Markdown source (shows PDF ingestion)."""

import glob
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
styles = getSampleStyleSheet()
fonts = glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True)  # has the ₹ glyph
if fonts:
    pdfmetrics.registerFont(TTFont("DejaVu", fonts[0]))
    pdfmetrics.registerFont(TTFont("DejaVuB", fonts[0].replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")))
    styles["Normal"].fontName = "DejaVu"
    styles["Heading1"].fontName = styles["Heading2"].fontName = "DejaVuB"

story = []
for line in (ROOT / "scripts" / "warranty-and-repairs.source.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("# "):
        story.append(Paragraph(line[2:], styles["Heading1"]))
    elif line.startswith("## "):
        story.append(Paragraph(line[3:], styles["Heading2"]))
    elif line.strip():
        story += [Paragraph(line, styles["Normal"]), Spacer(1, 6)]
SimpleDocTemplate(str(ROOT / "data" / "docs" / "warranty-and-repairs.pdf"), pagesize=A4,
                  title="Warranty and Repairs").build(story)
print("Wrote data/docs/warranty-and-repairs.pdf")
