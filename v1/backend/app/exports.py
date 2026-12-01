import csv
import io
import json
from datetime import datetime
from html import escape

from sqlalchemy import select

from .db import Analysis, Insight, Translation
from .pipeline import ordered_segments


def timestamp(seconds, separator=","):
    milliseconds = max(0, round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"


def export_recording(db, rec, format, target=None):
    segments = ordered_segments(db, rec.id)
    if not segments:
        raise ValueError("A transcript is required before exporting.")
    analysis = db.get(Analysis, rec.id)
    insights = list(db.scalars(select(Insight).where(Insight.recording_id == rec.id)))
    translations = list(db.scalars(select(Translation).where(
        Translation.recording_id == rec.id, Translation.revision == rec.revision,
        Translation.target == target))) if target else []
    if target and len(translations) != len(segments):
        raise ValueError("Generate a complete translation in this language before exporting it.")
    mapped = {t.segment_id: t.text for t in translations}
    def text(s):
        return mapped.get(s.id, s.text)
    data = {"recording": {"id": rec.id, "title": rec.title, "duration": rec.duration, "language": rec.language,
                          "revision": rec.revision, "created_at": rec.created_at.isoformat() + "Z"},
            "segments": [{"id": s.id, "start": s.start, "end": s.end, "speaker": s.speaker,
                          "text": s.text, "raw_text": s.raw_text, "translation": mapped.get(s.id)} for s in segments],
            "analysis": {"data": analysis.data, "model": analysis.model, "mode": analysis.mode} if analysis else None,
            "insights": [{"kind": i.kind, "text": i.text, "owner": i.owner, "deadline": i.deadline,
                          "status": i.status, "evidence": i.evidence} for i in insights],
            "translation_target": target, "translation_models": sorted({t.model for t in translations})}
    if format == "json":
        return json.dumps(data, ensure_ascii=False, indent=2).encode(), "application/json"
    if format == "txt":
        body = rec.title + "\n\n" + "\n\n".join(
            f"[{timestamp(s.start, '.')}] {s.speaker or 'Speaker unassigned'}\n{text(s)}" for s in segments)
        return body.encode("utf-8-sig"), "text/plain; charset=utf-8"
    if format in ("srt", "vtt"):
        sep = "." if format == "vtt" else ","
        rows = [f"{i + 1}\n{timestamp(s.start, sep)} --> {timestamp(s.end, sep)}\n{text(s)}" for i, s in enumerate(segments)]
        return (("WEBVTT\n\n" if format == "vtt" else "") + "\n\n".join(rows) + "\n").encode(), "text/plain"
    if format == "csv":
        out = io.StringIO(newline="")
        writer = csv.writer(out)
        writer.writerow(["Task", "Owner", "Deadline", "Status", "Evidence segment IDs"])
        def safe(value):
            value = str(value or "")
            return "'" + value if value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else value
        for item in insights:
            if item.kind == "action_items":
                writer.writerow([safe(item.text), safe(item.owner), safe(item.deadline), item.status,
                                 ";".join(e["segment_id"] for e in item.evidence)])
        return out.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8"
    sections = [("Recording", f"{rec.duration:.1f} seconds · {rec.language or 'undetected'} · revision {rec.revision}")]
    if analysis:
        sections.extend([("Executive summary", analysis.data.get("overview", "")),
                         ("Detailed summary", analysis.data.get("detailed_summary", "")),
                         ("Analysis model", analysis.model)])
    for key, label in [("key_points", "Key points"), ("decisions", "Decisions"), ("action_items", "Action items"),
                       ("risks", "Risks and concerns"), ("study_notes", "Study notes")]:
        sections.append((label, "\n".join(
            f"{i.text}" + (f" | Owner: {i.owner}" if i.owner else "") + (f" | Deadline: {i.deadline}" if i.deadline else "")
            + f" [{i.status}]" for i in insights if i.kind == key) or "None identified."))
    sections.append(("Transcript" + (f" — {target}" if target else ""), "\n\n".join(
        f"{timestamp(s.start, '.')} {s.speaker or ''}\n{text(s)}" for s in segments)))
    if format == "docx":
        from docx import Document
        from docx.shared import Inches, Pt
        doc = Document()
        doc.sections[0].top_margin = doc.sections[0].bottom_margin = Inches(0.8)
        doc.styles["Normal"].font.name = "Calibri"
        doc.styles["Normal"].font.size = Pt(11)
        doc.add_heading(rec.title, 0)
        for label, content in sections:
            doc.add_heading(label, 1)
            for paragraph in content.split("\n"):
                doc.add_paragraph(paragraph)
        out = io.BytesIO()
        doc.save(out)
        return out.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if format == "pdf":
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        # Avoid silently turning non-Latin text into missing glyphs in the default PDF fonts.
        if any(ord(c) > 591 for _, content in sections for c in content):
            raise ValueError("This PDF font supports Latin text only. Export DOCX/JSON for Kannada or Hindi content.")
        out = io.BytesIO()
        doc = SimpleDocTemplate(out, rightMargin=48, leftMargin=48, topMargin=48, bottomMargin=48)
        styles = getSampleStyleSheet()
        styles["Title"].textColor = colors.HexColor("#4936a8")
        story = [Paragraph(escape(rec.title), styles["Title"]), Spacer(1, 0.15 * inch)]
        for label, content in sections:
            story.append(Paragraph(escape(label), styles["Heading2"]))
            for paragraph in content.split("\n"):
                story.append(Paragraph(escape(paragraph), styles["BodyText"]))
                story.append(Spacer(1, 5))
        doc.build(story)
        return out.getvalue(), "application/pdf"
    raise ValueError("Unsupported export format")

