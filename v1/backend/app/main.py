import asyncio
import json
import logging
import math
import shutil
import wave
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from . import schemas as S
from .config import ROOT, get_settings
from .db import (Analysis, Chunk, Evaluation, Insight, Job, Message, ModelVersion, Preference, Recording,
                 Segment, SessionLocal, Slide, Speaker, TrainingRun, Translation, engine, session, uid, utcnow)
from .exports import export_recording
from .jobs import ACTIVE, TERMINAL, JobConflict, enqueue
from .media import EXTENSIONS, MediaError, executable, probe
from .pipeline import invalidate, ordered_segments

log = logging.getLogger("resonance.api")
settings = get_settings()


def row(obj, exclude=()):
    if obj is None:
        return None
    result = {c.name: getattr(obj, c.name) for c in obj.__table__.columns if c.name not in exclude}
    for key, value in result.items():
        if hasattr(value, "isoformat"):
            result[key] = value.isoformat() + "Z"
    return result


def recording_or_404(db, recording_id):
    rec = db.get(Recording, recording_id)
    if not rec:
        raise HTTPException(404, "Recording not found")
    return rec


def require_idle(db, recording_id):
    active = db.scalar(select(Job.id).where(Job.recording_id == recording_id, Job.status.in_(ACTIVE)))
    if active:
        raise HTTPException(409, "Wait for the active job to finish or cancel it first.")


@asynccontextmanager
async def lifespan(app):
    # Migrations are explicit, preventing accidental schema drift in deployed databases.
    from sqlalchemy import inspect
    if not inspect(engine).has_table("recordings"):
        raise RuntimeError("Database is uninitialized. Run: python -m alembic -c v1/backend/alembic.ini upgrade head")
    yield


app = FastAPI(title="Resonance • Local Meeting & Lecture Analytics", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE"],
                   allow_headers=["Content-Type"], expose_headers=["Content-Disposition"])


@app.middleware("http")
async def local_request_guard(request: Request, call_next):
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and origin not in settings.allowed_origins and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "This origin is not authorized for local workspace changes."}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(ValueError)
async def value_error(_, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(JobConflict)
async def conflict(_, exc):
    return JSONResponse({"detail": str(exc)}, status_code=409)


@app.get("/api/health")
def health(db: Session = Depends(session)):
    import psutil
    tools = {}
    for tool in ["ffmpeg", "ffprobe"]:
        try:
            tools[tool] = bool(executable(tool))
        except MediaError:
            tools[tool] = False
    import importlib.util
    tools["ocr"] = (Path(settings.tesseract).is_file() or bool(shutil.which("tesseract")) or
                    importlib.util.find_spec("rapidocr") is not None)
    worker = db.get(Preference, "worker")
    worker_data = worker.value if worker else None
    if worker_data:
        from datetime import datetime
        worker_data = {**worker_data, "online": (utcnow() - datetime.fromisoformat(worker_data["heartbeat"])).total_seconds() < 15}
    return {"status": "ok", "version": "0.1.0", "database": "sqlite" if settings.database_url.startswith("sqlite") else "postgresql",
            "mode": "local", "tools": tools, "worker": worker_data,
            "resources": {"ram_total_gb": round(psutil.virtual_memory().total / 2**30, 2),
                          "ram_available_gb": round(psutil.virtual_memory().available / 2**30, 2),
                          "disk_free_gb": round(shutil.disk_usage(settings.data_dir).free / 2**30, 2),
                          "cpu_threads": settings.cpu_threads},
            "limits": {"upload_mb": settings.max_upload_mb, "duration_seconds": settings.max_duration_seconds}}


@app.get("/api/models")
def models(db: Session = Depends(session)):
    from ml.runtime import model_manifest
    from ml.languages import translation_inventory
    manifest = model_manifest()
    tasks = [("asr", "Speech recognition", "Systran/faster-whisper-" + settings.asr_model),
             ("nlp", "Meeting understanding", settings.nlp_model), ("embeddings", "Semantic retrieval", settings.embedding_model),
             *translation_inventory(),
             ("training", "Training experiment", "google/flan-t5-small"),
             ("diarization", "Local speaker separation", "sherpa-onnx Pyannote segmentation + TitaNet"),
             ("indictrans-en-indic", "Optional IndicTrans2", "ai4bharat/indictrans2-en-indic-dist-200M")]
    results = []
    for task, label, name in tasks:
        entry = manifest.get(task)
        ready = bool(entry and Path(entry["path"]).is_dir() and all(
            (Path(entry["path"]) / f).is_file() for f in entry.get("files", [])))
        results.append({"task": task, "label": label, "model": entry["repo"] if entry else name,
                        "status": "ready" if ready else "not_acquired", "source": "pretrained",
                        "mode": "local", "revision": entry.get("revision") if entry else None,
                        "bytes": entry.get("bytes") if entry else None})
    return {"models": results, "registered": [row(m) for m in db.scalars(select(ModelVersion))],
            "active_adapter": Path(settings.nlp_adapter).name if settings.nlp_adapter else None}


@app.post("/api/recordings", status_code=201)
async def upload(file: UploadFile = File(...), title: str = Form(""), kind: str = Form("meeting"),
                 language: str = Form("auto"), db: Session = Depends(session)):
    from ml.languages import LANGUAGE_NAMES
    if kind not in ("meeting", "lecture", "interview", "seminar") or language not in ("auto", *LANGUAGE_NAMES):
        raise HTTPException(422, "Invalid session type or language.")
    filename = Path((file.filename or "upload").replace("\\", "/")).name
    suffix = Path(filename).suffix.lower()
    if suffix not in EXTENSIONS:
        raise HTTPException(415, "Supported formats: MP3, WAV, M4A, FLAC, OGG, MP4, MOV, MKV, WEBM.")
    if len(title.strip()) > 200:
        raise HTTPException(422, "Title must not exceed 200 characters.")
    recording_id = uid()
    directory = settings.data_dir / "media" / recording_id
    directory.mkdir(parents=True)
    path = directory / ("original" + suffix)
    size = 0
    try:
        with path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_mb * 2**20:
                    raise HTTPException(413, f"Upload limit is {settings.max_upload_mb} MB.")
                output.write(chunk)
        info = await run_in_threadpool(probe, path)
        rec = Recording(id=recording_id, title=title.strip() or Path(filename).stem[:200],
                        filename=filename[:300], file_path=str(path.resolve()), size=size, kind=kind,
                        duration=info["duration"], media_type=info["media_type"],
                        options={"language": language, "media": info, "external_consent": False})
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return row(rec, ("file_path",))
    except BaseException:
        db.rollback()
        # The UUID-derived directory is proven inside the configured media root.
        if directory.resolve().parent == (settings.data_dir / "media").resolve():
            shutil.rmtree(directory)
        raise
    finally:
        await file.close()


@app.get("/api/recordings")
def recordings(search: str = Query("", max_length=300), kind: str | None = None,
               status: str | None = None, limit: int = Query(50, ge=1, le=200), db: Session = Depends(session)):
    statement = select(Recording)
    if search.strip():
        pattern = "%" + search.strip().replace("%", "\\%").replace("_", "\\_") + "%"
        segment_matches = select(Segment.recording_id).where(or_(
            Segment.raw_text.ilike(pattern, escape="\\"), Segment.corrected_text.ilike(pattern, escape="\\")))
        statement = statement.where(or_(Recording.title.ilike(pattern, escape="\\"), Recording.id.in_(segment_matches)))
    if kind:
        statement = statement.where(Recording.kind == kind)
    if status:
        statement = statement.where(Recording.status == status)
    rows = [row(r, ("file_path",)) for r in db.scalars(statement.order_by(Recording.created_at.desc()).limit(limit))]
    stats = {"recordings": db.scalar(select(func.count(Recording.id))),
             "duration": db.scalar(select(func.sum(Recording.duration))) or 0,
             "completed": db.scalar(select(func.count(Recording.id)).where(Recording.status == "completed")),
             "action_items": db.scalar(select(func.count(Insight.id)).where(Insight.kind == "action_items", Insight.status != "done"))}
    return {"recordings": rows, "stats": stats}


@app.get("/api/recordings/{recording_id}")
def recording(recording_id: str, db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    return {**row(rec, ("file_path",)), "jobs": [row(j) for j in db.scalars(
        select(Job).where(Job.recording_id == rec.id).order_by(Job.created_at.desc()).limit(20))],
        "segment_count": db.scalar(select(func.count(Segment.id)).where(Segment.recording_id == rec.id)),
        "indexed": bool(db.scalar(select(Chunk.id).where(Chunk.recording_id == rec.id, Chunk.revision == rec.revision).limit(1))),
        "speakers": [row(s) for s in db.scalars(select(Speaker).where(Speaker.recording_id == rec.id))]}


@app.patch("/api/recordings/{recording_id}")
def rename(recording_id: str, body: S.RecordingEdit, db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    rec.title = body.title
    db.commit()
    return row(rec, ("file_path",))


@app.delete("/api/recordings/{recording_id}", status_code=204)
def remove(recording_id: str, db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    require_idle(db, rec.id)
    directory = Path(rec.file_path).resolve().parent
    if directory.parent != (settings.data_dir / "media").resolve():
        raise HTTPException(409, "Recording storage location is outside this workspace's media directory.")
    db.delete(rec)
    db.commit()
    shutil.rmtree(directory, ignore_errors=True)
    return Response(status_code=204)


@app.get("/api/recordings/{recording_id}/media")
def media(recording_id: str, db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    path = Path(rec.file_path)
    if not path.is_file():
        raise HTTPException(410, "The source media file is missing.")
    # Starlette FileResponse supports Range requests for timestamp seeking.
    return FileResponse(path, content_disposition_type="inline")


@app.get("/api/recordings/{recording_id}/waveform")
def waveform(recording_id: str, db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    audio = Path(rec.file_path).parent / "audio.wav"
    if not audio.exists():
        return {"peaks": [], "available": False}
    import array
    peaks = []
    with wave.open(str(audio), "rb") as source:
        width = max(1, math.ceil(source.getnframes() / 180))
        for _ in range(180):
            frames = source.readframes(width)
            if not frames:
                break
            samples = array.array("h", frames)
            peaks.append(round(max(abs(x) for x in samples) / 32768, 4))
    return {"peaks": peaks, "available": True}


@app.post("/api/recordings/{recording_id}/process", status_code=202)
def process(recording_id: str, body: S.ProcessRequest, db: Session = Depends(session)):
    recording_or_404(db, recording_id)
    if not body.stages:
        raise HTTPException(422, "Select at least one stage.")
    return row(enqueue(db, recording_id, "process", body.model_dump()))


@app.get("/api/jobs/{job_id}")
def job(job_id: str, db: Session = Depends(session)):
    result = db.get(Job, job_id)
    if not result:
        raise HTTPException(404, "Job not found")
    return row(result)


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str, db: Session = Depends(session)):
    result = db.get(Job, job_id)
    if not result:
        raise HTTPException(404, "Job not found")
    if result.status in TERMINAL:
        raise HTTPException(409, "Job already finished")
    result.cancel_requested = True
    if result.status == "queued":
        result.status = result.stage = "cancelled"
        if result.kind == "process":
            db.get(Recording, result.recording_id).status = "cancelled"
    db.commit()
    return row(result)


@app.post("/api/jobs/{job_id}/retry", status_code=202)
def retry(job_id: str, db: Session = Depends(session)):
    original = db.get(Job, job_id)
    if not original:
        raise HTTPException(404, "Job not found")
    if original.status not in ("failed", "cancelled"):
        raise HTTPException(409, "Only failed or cancelled jobs may be retried")
    return row(enqueue(db, original.recording_id, original.kind, original.payload))


@app.get("/api/jobs/{job_id}/events")
async def events(job_id: str, request: Request):
    with SessionLocal() as db:
        if not db.get(Job, job_id):
            raise HTTPException(404, "Job not found")
    async def stream():
        previous = ""
        for _ in range(7200):
            if await request.is_disconnected():
                break
            with SessionLocal() as db:
                current = db.get(Job, job_id)
                if not current:
                    break
                serialized = json.dumps(row(current))
                terminal = current.status in TERMINAL
            if serialized != previous:
                yield f"event: progress\ndata: {serialized}\n\n"
                previous = serialized
            else:
                yield ": heartbeat\n\n"
            if terminal:
                break
            await asyncio.sleep(1)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/recordings/{recording_id}/transcript")
def transcript(recording_id: str, db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    return {"revision": rec.revision, "language": rec.language,
            "segments": [{**row(s), "text": s.text} for s in ordered_segments(db, rec.id)]}


@app.patch("/api/recordings/{recording_id}/transcript")
def edit_transcript(recording_id: str, body: S.TranscriptEdit, db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    require_idle(db, rec.id)
    if body.revision != rec.revision:
        raise HTTPException(409, "Transcript changed. Reload before saving your edits.")
    known = {s.id: s for s in ordered_segments(db, rec.id)}
    if any(edit.id not in known for edit in body.segments):
        raise HTTPException(422, "An edited segment does not belong to this recording.")
    for edit in body.segments:
        known[edit.id].corrected_text = edit.text
        known[edit.id].speaker = edit.speaker
    rec.revision += 1
    rec.status = "transcribed"
    invalidate(db, rec.id)
    db.commit()
    return {"revision": rec.revision, "invalidated": ["analysis", "translations", "retrieval_index"]}


@app.patch("/api/recordings/{recording_id}/speakers")
def speaker(recording_id: str, body: S.SpeakerEdit, db: Session = Depends(session)):
    recording_or_404(db, recording_id)
    require_idle(db, recording_id)
    item = db.scalar(select(Speaker).where(Speaker.recording_id == recording_id, Speaker.label == body.label))
    if not item:
        item = Speaker(recording_id=recording_id, label=body.label, name=body.name)
        db.add(item)
    else:
        item.name = body.name
    db.commit()
    return row(item)


@app.get("/api/recordings/{recording_id}/analysis")
def analysis(recording_id: str, db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    result = db.get(Analysis, rec.id)
    return {"analysis": row(result), "insights": [row(i) for i in db.scalars(select(Insight).where(Insight.recording_id == rec.id))]}


@app.patch("/api/insights/{insight_id}")
def edit_insight(insight_id: str, body: S.InsightEdit, db: Session = Depends(session)):
    item = db.get(Insight, insight_id)
    if not item:
        raise HTTPException(404, "Insight not found")
    if item.kind != "action_items":
        raise HTTPException(422, "Only action items have task completion status")
    item.status = body.status
    db.commit()
    return row(item)


@app.post("/api/recordings/{recording_id}/translate", status_code=202)
def translate(recording_id: str, body: S.TranslationRequest, db: Session = Depends(session)):
    recording_or_404(db, recording_id)
    return row(enqueue(db, recording_id, "translate", body.model_dump()))


@app.get("/api/recordings/{recording_id}/translations")
def translations(recording_id: str, target: str = "kn", db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    return [row(t) for t in db.scalars(select(Translation).where(
        Translation.recording_id == rec.id, Translation.target == target, Translation.revision == rec.revision))]


@app.post("/api/recordings/{recording_id}/ask", status_code=202)
def ask(recording_id: str, body: S.AskRequest, db: Session = Depends(session)):
    recording_or_404(db, recording_id)
    return row(enqueue(db, recording_id, "ask", body.model_dump()))


@app.get("/api/recordings/{recording_id}/messages")
def messages(recording_id: str, db: Session = Depends(session)):
    recording_or_404(db, recording_id)
    return [row(m) for m in db.scalars(select(Message).where(Message.recording_id == recording_id).order_by(Message.created_at))]


@app.get("/api/recordings/{recording_id}/slides")
def get_slides(recording_id: str, db: Session = Depends(session)):
    recording_or_404(db, recording_id)
    segments = list(db.scalars(select(Segment).where(Segment.recording_id == recording_id).order_by(Segment.position)))
    result = []
    for slide in db.scalars(select(Slide).where(Slide.recording_id == recording_id).order_by(Slide.timestamp)):
        item = row(slide, ("image_path",))
        nearby = [s for s in segments if s.end >= slide.timestamp - 5 and s.start <= slide.timestamp + 20][:4]
        item["context"] = [{"id": s.id, "start": s.start, "end": s.end,
                            "speaker": s.speaker, "text": s.text} for s in nearby]
        result.append(item)
    return result


@app.get("/api/slides/{slide_id}/image")
def slide_image(slide_id: str, db: Session = Depends(session)):
    slide = db.get(Slide, slide_id)
    if not slide or not Path(slide.image_path).is_file():
        raise HTTPException(404, "Slide image not found")
    return FileResponse(slide.image_path)


@app.post("/api/recordings/{recording_id}/export")
def export(recording_id: str, body: S.ExportRequest, db: Session = Depends(session)):
    rec = recording_or_404(db, recording_id)
    content, mime = export_recording(db, rec, body.format, body.target)
    return Response(content, media_type=mime, headers={"Content-Disposition": f'attachment; filename="resonance-{rec.id[:8]}.{body.format}"'})


@app.get("/api/training/runs")
def training(db: Session = Depends(session)):
    return [row(r) for r in db.scalars(select(TrainingRun).order_by(TrainingRun.created_at.desc()).limit(100))]


@app.get("/api/evaluations")
def evaluations(db: Session = Depends(session)):
    return [row(e) for e in db.scalars(select(Evaluation).order_by(Evaluation.created_at.desc()).limit(100))]


@app.get("/api/settings", response_model=S.Preferences)
def preferences(db: Session = Depends(session)):
    pref = db.get(Preference, "workspace")
    return S.Preferences.model_validate(pref.value) if pref else S.Preferences()


@app.put("/api/settings", response_model=S.Preferences)
def save_preferences(body: S.Preferences, db: Session = Depends(session)):
    pref = db.get(Preference, "workspace")
    if pref:
        pref.value = body.model_dump()
    else:
        db.add(Preference(key="workspace", value=body.model_dump()))
    db.commit()
    return body


# Production local serving: the built React app shares the API origin.
dist = ROOT / "v1/frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")

