"""Local V2 workspace with shared recording workflows and a project-trained search model."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from uuid import UUID

import torch
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.app.config import get_settings
from backend.app.db import Recording, Slide, session
from backend.app.main import app as workspace
from backend.app.main import local_request_guard, conflict, value_error
from backend.app.jobs import JobConflict
from backend.app.main import health, lifespan, models, process, recording_or_404
from backend.app.schemas import ProcessRequest
from v2.speech_infer import checkpoint as speech_checkpoint
from backend.app.pipeline import ordered_segments
from ml.retrieval import terms as evidence_terms
from v2.retriever import ROOT, encode, load_model, terms, windows

app = FastAPI(title="Resonance V2", lifespan=lifespan)
app.middleware("http")(local_request_guard)
app.add_exception_handler(JobConflict, conflict)
app.add_exception_handler(ValueError, value_error)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


def media_file(path):
    file = Path(path).resolve()
    if not file.is_relative_to((get_settings().data_dir / "media").resolve()) or not file.is_file():
        raise HTTPException(404, "Media unavailable")
    return FileResponse(file)


def segments(db, recording_id):
    return [{"id": s.id, "start": s.start, "end": s.end, "speaker": s.speaker, "text": s.text}
            for s in ordered_segments(db, str(recording_id))]


def slides(db, recording_id):
    query = select(Slide.id, Slide.timestamp, Slide.text).where(
        Slide.recording_id == str(recording_id)).order_by(Slide.timestamp)
    return [dict(row) for row in db.execute(query).mappings()]


def checkpoint_path():
    return Path(os.environ.get("RESONANCE_V2_CHECKPOINT", ROOT / "runs/v2-retrieval-expanded/best.pt"))


@lru_cache(maxsize=1)
def retriever():
    path = checkpoint_path()
    if not path.is_file():
        raise HTTPException(503, "Train a V2 checkpoint or set RESONANCE_V2_CHECKPOINT")
    model, metadata = load_model(path)
    return model, {"architecture": metadata["architecture"], "origin": metadata["provenance"],
                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/workspace/")


@app.get("/workspace/api/health")
def workspace_health(db: Session = Depends(session)):
    return {**health(db), "features": {"v2_evidence_search": True}}


@app.post("/workspace/api/recordings/{recording_id}/process", status_code=202)
def workspace_process(recording_id: UUID, body: ProcessRequest, db: Session = Depends(session)):
    rec = recording_or_404(db, str(recording_id))
    if "transcribe" in body.stages:
        engine = body.asr_engine or rec.options.get("asr", {}).get("engine") or "custom"
        if engine != "whisper":
            try:
                if not speech_checkpoint(engine).is_file():
                    raise ValueError("The selected custom checkpoint is unavailable")
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
        body = body.model_copy(update={"asr_engine": engine})
    return process(str(recording_id), body, db)


@app.get("/workspace/api/models")
def workspace_models(db: Session = Depends(session)):
    shelf = models(db)
    path = checkpoint_path()
    ready = path.is_file()
    info = retriever()[1] if ready else {}
    shelf["models"].insert(0, {
        "task": "v2-evidence", "label": "V2 evidence search", "model": info.get("architecture", path.name),
        "status": "ready" if ready else "not_trained", "source": "project-trained", "mode": "local",
        "revision": info.get("sha256"), "bytes": path.stat().st_size if ready else None,
    })
    for engine, label in [("custom", "Primary custom ASR"), ("custom_experimental", "Experimental custom ASR")]:
        try:
            speech_path = speech_checkpoint(engine)
            available = speech_path.is_file()
        except ValueError:
            available = False
        shelf["models"].append({"task": engine, "label": label, "model": "Conformer-CTC",
                                "status": "ready" if available else "unavailable", "source": "project-trained",
                                "mode": "local", "revision": None, "bytes": speech_path.stat().st_size if available else None})
    return shelf


@app.get("/api/recordings")
def library(db: Session = Depends(session)):
    query = select(Recording.id, Recording.title, Recording.media_type, Recording.duration, Recording.kind)
    return [dict(row) for row in db.execute(query.order_by(Recording.created_at.desc())).mappings()]


@app.get("/api/recordings/{recording_id}")
def detail(recording_id: UUID, db: Session = Depends(session)):
    rec = recording_or_404(db, str(recording_id))
    return {"id": rec.id, "title": rec.title, "media_type": rec.media_type, "duration": rec.duration,
            "kind": rec.kind, "segments": segments(db, rec.id), "slides": slides(db, rec.id)}


@app.get("/api/recordings/{recording_id}/media")
@app.get("/workspace/api/recordings/{recording_id}/media", include_in_schema=False)
def media(recording_id: UUID, db: Session = Depends(session)):
    return media_file(recording_or_404(db, str(recording_id)).file_path)


@app.get("/api/slides/{slide_id}/image")
@app.get("/workspace/api/slides/{slide_id}/image", include_in_schema=False)
def image(slide_id: UUID, db: Session = Depends(session)):
    slide = db.get(Slide, str(slide_id))
    if slide is None:
        raise HTTPException(404, "Slide unavailable")
    return media_file(slide.image_path)


class Search(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    include_slides: bool = False


@app.post("/api/recordings/{recording_id}/search")
@app.post("/workspace/api/recordings/{recording_id}/search")
@torch.inference_mode()
def search(recording_id: UUID, body: Search, db: Session = Depends(session)):
    recording_or_404(db, str(recording_id))
    model, provenance = retriever()
    transcript = segments(db, recording_id)
    visual = slides(db, recording_id) if body.include_slides else []
    passages = windows([segment["text"] for segment in transcript])
    query_terms = set(evidence_terms(body.query))
    if not query_terms or not passages:
        return {"matches": [], "model": provenance}
    candidates = []
    for start, end, text in passages:
        first, last = transcript[start], transcript[end - 1]
        nearby = [slide for slide in visual if first["start"] - 5 <= slide["timestamp"] <= last["end"] + 5]
        slide_text = " ".join(slide["text"] for slide in nearby)
        if query_terms.intersection(terms(text + " " + slide_text)):
            candidates.append((start, end, text, nearby, slide_text))
    if not candidates:
        return {"matches": [], "model": provenance}
    query = model(torch.tensor([encode(body.query)]), query=True)[0]
    vectors = model(torch.tensor([encode(text) for _, _, text, _, _ in candidates]))
    scores = (vectors @ query).tolist()
    if visual:
        slide_vectors = model(torch.tensor([encode(item[4]) for item in candidates]))
        slide_scores = (slide_vectors @ query).tolist()
        scores = [(.8 * score + .2 * slide_score if item[3] else score)
                  for score, slide_score, item in zip(scores, slide_scores, candidates)]
    best = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))[:5]
    return {"model": provenance, "matches": [
        {"segments": transcript[candidates[i][0]:candidates[i][1]], "slides": candidates[i][3],
         "similarity": scores[i]} for i in best
    ]}


from v2.speech_studio import router as studio_router

app.include_router(studio_router)
app.mount("/workspace", workspace, name="workspace")
