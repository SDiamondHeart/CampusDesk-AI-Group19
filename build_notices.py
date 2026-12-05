"""Recreate missing fictional source files and their manifest."""
import csv
import json
import re
from importlib.resources import files
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
NOTICE_DIR = DATA / "notices"
MODELS = ROOT / "models"
EVALUATION = ROOT / "evaluation"
for directory in (NOTICE_DIR, MODELS, EVALUATION):
    directory.mkdir(parents=True, exist_ok=True)

TOPICS = ["deadline", "eligibility", "documents", "fees"]
LANGUAGES = ["en", "pcm"]

# Each section has a passage ID, topic, rule, replacement target and source text.
NOTICES = [
    ("A", "2026-06-01", "1.0", "Application notice", [
        ("A-01", "deadline", "closing_date", "", "Applications close on 14 June 2026."),
        ("A-02", "documents", "required_attachments", "", "Attach a student ID and a semester fee receipt to your application."),
    ]),
    ("B", "2026-06-08", "1.1", "Deadline amendment", [
        ("B-01", "deadline", "closing_date", "A-01", "This amendment replaces the closing date in Notice A with 10 June 2026. All other requirements in Notice A stand."),
    ]),
    ("C", "2026-06-01", "1.0", "Enrolment eligibility", [
        ("C-01", "eligibility", "enrolment", "", "The bursary is open to full-time undergraduate students currently enrolled at the institution served by Gen AI Group 19 Bursary."),
    ]),
    ("D", "2026-06-01", "1.0", "Eligible study levels", [
        ("D-01", "eligibility", "study_levels", "", "Students in 100, 200, 300 or 400 level meet the study-level requirement."),
    ]),
    ("E", "2026-06-02", "1.0", "Accepted fee receipts", [
        ("E-01", "documents", "receipt_format", "", "Use the semester fee receipt issued by the student portal. Bank transfer screenshots are not accepted as fee receipts."),
    ]),
    ("F", "2026-06-02", "1.0", "Fee schedule", [
        ("F-01", "fees", "application_fee", "", "The bursary application fee is NGN 0."),
        ("F-02", "fees", "replacement_id_fee", "", "Replacing a lost student ID costs NGN 1500."),
    ]),
    ("G", "2026-06-03", "1.0", "How to submit", [
        ("G-01", "documents", "submission_channel", "", "Submit your application and attachments through the Bursary tab in the student portal. Printed applications are not accepted."),
    ]),
    ("H", "2026-06-03", "1.0", "Recovering a lost fee receipt", [
        ("H-01", "documents", "lost_receipt", "", "For a copy of a lost semester fee receipt, contact the Accounts Desk using the email address listed on the student portal."),
    ]),
]


def write_csv_once(path, rows):
    if path.exists():
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_notice_pdf(path, doc_id, date, version, title, sections):
    font_dir = files("reportlab").joinpath("fonts")
    pdfmetrics.registerFont(TTFont("CampusDeskRegular", str(font_dir.joinpath("Vera.ttf"))))
    pdfmetrics.registerFont(TTFont("CampusDeskBold", str(font_dir.joinpath("VeraBd.ttf"))))
    styles = getSampleStyleSheet()
    for style_name in ("Normal", "BodyText"):
        styles[style_name].fontName = "CampusDeskRegular"
        styles[style_name].fontSize = 11
        styles[style_name].leading = 17
    styles["Heading2"].fontName = "CampusDeskBold"
    styles["Heading2"].fontSize = 11
    styles["Heading2"].textColor = HexColor("#11665b")
    styles["Title"].fontName = "CampusDeskBold"
    styles["Title"].alignment = 0
    styles["Title"].fontSize = 25
    styles["Title"].leading = 32
    story = [
        Paragraph("Gen AI Group 19 Bursary | Fictional notice", styles["Heading2"]),
        Paragraph(escape(title), styles["Title"]),
        Paragraph(f"Notice {doc_id} | {date} | Version {version}", styles["Normal"]),
        Spacer(1, 20),
    ]
    for passage_id, _, _, _, passage in sections:
        story.append(Paragraph(escape(f"[{passage_id}] {passage}"), styles["BodyText"]))
    SimpleDocTemplate(str(path)).build(story)


manifest_rows = []
for doc_id, date, version, title, sections in NOTICES:
    file_name = f"Notice_{doc_id}.{'csv' if doc_id == 'F' else 'pdf'}"
    path = NOTICE_DIR / file_name
    if path.suffix == ".csv":
        write_csv_once(path, [
            {"passage_id": pid, "policy": passage}
            for pid, _, _, _, passage in sections
        ])
    elif not path.exists():
        write_notice_pdf(path, doc_id, date, version, title, sections)
    for row_number, (pid, topic, rule, replaces, _) in enumerate(sections, 1):
        manifest_rows.append({
            "document_id": doc_id, "file_name": file_name, "title": title,
            "published_on": date, "version": version, "passage_id": pid,
            "locator": f"data row {row_number}" if path.suffix == ".csv" else f"page 1 section {pid}",
            "topic": topic, "rule_id": rule, "replaces_passage_id": replaces,
            "use_permission": "Original fictional notice. Gen AI Group 19 permits public distribution and reuse with attribution for this capstone.",
        })

write_csv_once(DATA / "source_manifest.csv", manifest_rows)
print(f"Working folder: {ROOT}")
print(f"Source notices: {len(NOTICES)} across PDF and CSV")

