from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "assignment3_note.pdf"

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#293056")))
styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8.5, leading=11))
styles.add(ParagraphStyle(name="Caption", parent=styles["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#58627d")))

doc = SimpleDocTemplate(
    str(OUT), pagesize=letter, rightMargin=0.55 * inch, leftMargin=0.55 * inch,
    topMargin=0.5 * inch, bottomMargin=0.5 * inch,
)
story = [
    Paragraph("Research Paper RAG - Assignment #3", styles["TitleCenter"]),
    Paragraph("Implementation note", styles["Heading2"]),
    Paragraph(
        "This project answers questions about three research papers using retrieval-augmented generation. "
        "The system preserves page metadata, retrieves local vector embeddings, and asks a Groq-hosted model "
        "to answer only from the retrieved context.", styles["BodyText"]),
    Spacer(1, 8),
    Paragraph("Configuration", styles["Heading2"]),
]

settings = [
    ["Item", "Selected configuration"],
    ["Corpus", "3 research PDFs in data/papers/"],
    ["Extraction", "Page-by-page text extraction with pypdf"],
    ["Chunk size", "600 words"],
    ["Chunk overlap", "120 words"],
    ["Embeddings", "all-MiniLM-L6-v2, generated locally"],
    ["Vector store", "Persistent local ChromaDB"],
    ["Generation", "Groq openai/gpt-oss-20b"],
    ["Retrieval", "k = 4, cosine-style similarity score"],
    ["Threshold", "0.35 default; weak matches are refused"],
]
table = Table(settings, colWidths=[1.45 * inch, 5.85 * inch])
table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef0ff")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#293056")),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d9deeb")),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
    ("LEADING", (0, 0), (-1, -1), 11),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#fafbfe")]),
    ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
]))
story += [table, Spacer(1, 10), Paragraph("Example grounded Q&amp;A", styles["Heading2"])]
story += [Paragraph(
    "Q1. What are the main security risks of LLM agents?<br/>"
    "The retrieved literature identifies inherited LLM weaknesses such as hallucination, jailbreaking, "
    "prompt injection, data extraction, and inference attacks. It also identifies agent-specific risks such "
    "as knowledge poisoning, output manipulation, and unsafe tool use. [LLM Agent Security.pdf, p. 2] "
    "[LLM Agent Security.pdf, p. 3] [LLM Agent Security.pdf, p. 9]", styles["Small"]),
    Spacer(1, 6), Paragraph(
    "Q2. How does Physical AI connect perception and action?<br/>"
    "Physical AI connects physics-aware perception, causal reasoning, and physically consistent generation "
    "so an agent can interpret sensory data and produce motor commands under real-world constraints. "
    "[Physical AI.pdf, p. 3] [Physical AI.pdf, p. 4] [Physical AI.pdf, p. 5]", styles["Small"]),
    Spacer(1, 8), Paragraph("Grounding behavior", styles["Heading2"]),
    Paragraph(
        "The app refuses weakly supported questions with the response \"I don't have that information.\" "
        "A meta question such as \"What are you aware of?\" returns only the names of the indexed papers. "
        "The prompt log in prompts.txt instructs the model to use no outside knowledge and to cite every factual claim.", styles["Small"]),
    PageBreak(),
    Paragraph("Interface walkthrough", styles["Heading2"]),
]

for filename, caption in [
    ("01-home.png", "Home screen with retrieval controls, corpus count, and sample prompts."),
    ("03-answer-sources.png", "Grounded answer with page citations and the retrieved-source panel."),
]:
    image = Image(str(ROOT / "docs" / "screenshots" / filename))
    image._restrictSize(7.25 * inch, 3.15 * inch)
    story += [image, Paragraph(caption, styles["Caption"]), Spacer(1, 10)]

doc.build(story)
print(OUT)
