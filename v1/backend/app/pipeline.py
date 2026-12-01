import json
import subprocess
import time
from pathlib import Path

import numpy as np
from sqlalchemy import delete, select

from .config import get_settings
from .db import Analysis, Chunk, Insight, Job, Message, Recording, Segment, SessionLocal, Slide, Speaker, Translation, utcnow
from .jobs import checkpoint
from .media import executable, extract_audio


def ordered_segments(db, recording_id):
    return list(db.scalars(select(Segment).where(Segment.recording_id == recording_id).order_by(Segment.position)))


def invalidate(db, recording_id, include_analysis=True):
    """Derived data must never silently survive a transcript correction."""
    tables = [Chunk, Translation]
    if include_analysis:
        tables.extend([Analysis, Insight])
    for model in tables:
        db.execute(delete(model).where(model.recording_id == recording_id))


def process_job(job_id):
    from ml.asr import transcribe
    from ml.nlp import analyze
    from ml.retrieval import chunk_segments, embeddings

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        recording = db.get(Recording, job.recording_id)
        recording.status = "processing"
        db.commit()
        requested = job.payload.get("stages", ["preprocess", "transcribe", "analyze", "index"])
        force = job.payload.get("force", False)
        audio = Path(recording.file_path).parent / "audio.wav"
        stages = [s for s in ["preprocess", "transcribe", "diarize", "analyze", "index", "slides"] if s in requested]
        if not stages:
            raise ValueError("Select at least one processing stage.")
        for index, stage in enumerate(stages):
            start = time.perf_counter()
            base, width = index * 100 / len(stages), 100 / len(stages)
            def progress(fraction, label):
                checkpoint(job_id, base + width * min(0.98, fraction), stage + ": " + label)
            checkpoint(job_id, base, stage, **{stage: {"status": "processing"}})
            db.expire_all()
            recording = db.get(Recording, job.recording_id)
            if stage == "preprocess":
                if not audio.exists() or force:
                    extract_audio(Path(recording.file_path), audio)
            elif stage == "transcribe":
                existing = ordered_segments(db, recording.id)
                engine = job.payload.get("asr_engine") or recording.options.get("asr", {}).get("engine", "whisper")
                previous_engine = recording.options.get("asr", {}).get("engine", "whisper")
                if existing and engine != previous_engine and not force:
                    raise ValueError("Changing recognizer requires explicit retranscription.")
                if not existing or force:
                    if not audio.exists():
                        extract_audio(Path(recording.file_path), audio)
                    if engine == "whisper":
                        rows, info = transcribe(audio, recording.options.get("language"), progress)
                        info["engine"] = engine
                    else:
                        from v2.speech_infer import transcribe as recognize_custom
                        rows, info = recognize_custom(audio, recording.options.get("language"), progress, engine)
                    invalidate(db, recording.id)
                    db.execute(delete(Segment).where(Segment.recording_id == recording.id))
                    for position, row in enumerate(rows):
                        row["start"] = min(recording.duration, max(0, row["start"]))
                        row["end"] = min(recording.duration, max(row["start"], row["end"]))
                        db.add(Segment(recording_id=recording.id, position=position, **row))
                    recording.language = info["language"]
                    recording.revision += 1
                    recording.options = {**recording.options, "asr": info}
            elif stage == "diarize":
                diarize(db, recording, audio, progress, job.payload.get("num_speakers"))
            elif stage == "analyze":
                existing = db.get(Analysis, recording.id)
                if force or not existing or existing.revision != recording.revision:
                    segments = ordered_segments(db, recording.id)
                    data, model = analyze(segments, recording.kind, job.payload.get("mode", "neural"), progress)
                    db.execute(delete(Analysis).where(Analysis.recording_id == recording.id))
                    db.execute(delete(Insight).where(Insight.recording_id == recording.id))
                    db.add(Analysis(recording_id=recording.id, revision=recording.revision, data=data,
                                    mode=job.payload.get("mode", "neural"), model=model))
                    for category in ["key_points", "decisions", "action_items", "risks", "study_notes"]:
                        for item in data.get(category, []):
                            db.add(Insight(recording_id=recording.id, kind=category, **item))
            elif stage == "index":
                existing = db.scalar(select(Chunk).where(Chunk.recording_id == recording.id,
                                                        Chunk.revision == recording.revision))
                if force or not existing:
                    chunks = chunk_segments(ordered_segments(db, recording.id))
                    if not chunks:
                        raise ValueError("A transcript is required before indexing.")
                    vectors, model = embeddings([c["text"] for c in chunks])
                    db.execute(delete(Chunk).where(Chunk.recording_id == recording.id))
                    for chunk, vector in zip(chunks, vectors):
                        db.add(Chunk(recording_id=recording.id, revision=recording.revision,
                                     embedding=vector, model=model, **chunk))
            elif stage == "slides":
                slides(db, recording, progress)
            db.commit()
            checkpoint(job_id, base + width, stage, **{
                stage: {"status": "completed", "seconds": round(time.perf_counter() - start, 3)}
            })
        db.expire_all()
        recording = db.get(Recording, job.recording_id)
        recording.status = "completed" if db.get(Analysis, recording.id) else "transcribed"
        recording.error = None
        db.commit()
    return {"recording_id": job.recording_id}


def translation_job(job_id):
    from ml.translation import translate
    with SessionLocal() as db:
        job = db.get(Job, job_id)
        rec = db.get(Recording, job.recording_id)
        segments = ordered_segments(db, rec.id)
        if not segments:
            raise ValueError("Transcribe this recording before translating it.")
        source = job.payload.get("source", "auto")
        source = rec.language if source == "auto" else source
        texts, model = translate([s.text for s in segments], source, job.payload["target"],
                                 job.payload.get("provider", "opus"),
                                 lambda f, label: checkpoint(job_id, f * 95, label))
        # Workers serialize per recording; this check also protects against out-of-band modifications.
        revision = rec.revision
        db.expire(rec)
        if rec.revision != revision:
            raise ValueError("The transcript changed during translation. Retry with the current revision.")
        db.execute(delete(Translation).where(Translation.recording_id == rec.id,
                                             Translation.target == job.payload["target"]))
        for segment, text in zip(segments, texts):
            db.add(Translation(recording_id=rec.id, segment_id=segment.id, target=job.payload["target"],
                               revision=rec.revision, text=text, model=model))
        db.commit()
    return {"target": job.payload["target"], "segments": len(texts), "model": model}


def ask_job(job_id):
    from ml.nlp import answer
    from ml.retrieval import embeddings, hybrid_rank
    with SessionLocal() as db:
        job = db.get(Job, job_id)
        rec = db.get(Recording, job.recording_id)
        chunks = list(db.scalars(select(Chunk).where(Chunk.recording_id == rec.id, Chunk.revision == rec.revision)))
        if not chunks:
            raise ValueError("Build this recording's retrieval index before asking questions.")
        start, end = job.payload.get("start"), job.payload.get("end")
        chunks = [c for c in chunks if (start is None or c.end >= start) and (end is None or c.start <= end)]
        checkpoint(job_id, 10, "Retrieving transcript evidence")
        vector, _ = embeddings([job.payload["question"]])
        ranked = hybrid_rank(job.payload["question"], chunks, vector[0])
        checkpoint(job_id, 35, "Answering from retrieved passages")
        analysis = db.get(Analysis, rec.id)
        overview = analysis.data.get("overview") if analysis and analysis.revision == rec.revision else None
        result = answer(job.payload["question"], ordered_segments(db, rec.id), ranked,
                        job.payload.get("mode", "neural"), overview)
        known = {s.id: s for s in ordered_segments(db, rec.id)}
        result["evidence"] = [{**e, "start": known[e["segment_id"]].start,
                                "end": known[e["segment_id"]].end,
                                "speaker": known[e["segment_id"]].speaker} for e in result["evidence"]]
        message = Message(recording_id=rec.id, question=job.payload["question"], revision=rec.revision, **result)
        db.add(message)
        db.commit()
        result["id"] = message.id
        return result


def diarize(db, rec, audio, progress, num_speakers=None):
    from ml.runtime import ModelUnavailable, model_entry, resource_lock
    try:
        import sherpa_onnx
        import soundfile as sf
    except ImportError as exc:
        raise ModelUnavailable("The local speaker-separation runtime is not installed.") from exc
    entry = model_entry("diarization")
    if not audio.is_file():
        extract_audio(Path(rec.file_path), audio)
    with resource_lock():
        path = Path(entry["path"])
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(path / "segmentation.onnx")),
                num_threads=get_settings().cpu_threads),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(path / "embedding.onnx"), num_threads=get_settings().cpu_threads),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=int(num_speakers or -1), threshold=0.5),
            min_duration_on=0.3, min_duration_off=0.5)
        if not config.validate():
            raise ModelUnavailable("The local speaker-separation checkpoint is incomplete or incompatible.")
        pipeline = sherpa_onnx.OfflineSpeakerDiarization(config)
        try:
            samples, rate = sf.read(audio, dtype="float32", always_2d=True)
            if rate != pipeline.sample_rate:
                raise ValueError(f"Speaker separation requires {pipeline.sample_rate} Hz audio; preprocessing produced {rate} Hz.")
            last_progress = [-1]
            def report_progress(done, total):
                fraction = done / max(total, 1)
                bucket = int(fraction * 20)
                if bucket > last_progress[0]:
                    last_progress[0] = bucket
                    progress(fraction, "Separating speaker turns")
                return 0
            turns = pipeline.process(samples[:, 0], callback=report_progress).sort_by_start_time()
            labels = {}
            for segment in ordered_segments(db, rec.id):
                overlaps = {}
                for turn in turns:
                    label = f"speaker_{turn.speaker:02d}"
                    overlap = max(0, min(segment.end, turn.end) - max(segment.start, turn.start))
                    overlaps[label] = overlaps.get(label, 0) + overlap
                if overlaps and max(overlaps.values()) > 0:
                    label = max(overlaps, key=overlaps.get)
                    labels.setdefault(label, f"Speaker {len(labels) + 1}")
                    segment.speaker = labels[label]
            db.execute(delete(Speaker).where(Speaker.recording_id == rec.id))
            for name in labels.values():
                db.add(Speaker(recording_id=rec.id, label=name, name=name))
        finally:
            del pipeline


def slides(db, rec, progress):
    import shutil
    from PIL import Image, ImageChops, ImageStat

    if rec.media_type != "video":
        raise ValueError("Slide OCR requires a video recording.")
    configured = Path(get_settings().tesseract)
    tesseract = str(configured) if configured.is_file() else shutil.which("tesseract")
    local_ocr = None
    if not tesseract:
        try:
            from rapidocr import RapidOCR
            local_ocr = RapidOCR()
        except (ImportError, RuntimeError) as exc:
            raise ValueError("Local OCR is unavailable. Install the project dependencies.") from exc
    directory = Path(rec.file_path).parent / "slides"
    directory.mkdir(parents=True, exist_ok=True)
    # Bounded coarse transition detection: at most 120 samples, not semantic visual understanding.
    interval = max(10, rec.duration / 120)
    timestamps = list(np.arange(0, rec.duration, interval))
    found = []
    previous = None
    for i, timestamp in enumerate(timestamps):
        frame = directory / f"{i:04d}.jpg"
        subprocess.run([executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-ss", str(timestamp),
                        "-i", rec.file_path, "-frames:v", "1", "-vf", "scale=1280:-2", str(frame)],
                       capture_output=True, check=True, timeout=30)
        with Image.open(frame) as image:
            thumb = image.convert("L").resize((160, 90))
            difference = 255 if previous is None else ImageStat.Stat(ImageChops.difference(thumb, previous)).mean[0]
            previous = thumb.copy()
        if difference >= 8:
            if tesseract:
                output = subprocess.run([tesseract, str(frame), "stdout", "-l", "eng", "--psm", "6"], capture_output=True,
                                        check=True, timeout=30)
                text = output.stdout.decode("utf-8", errors="replace").strip()
            else:
                result = local_ocr(str(frame))
                text = "\n".join(result.txts or []).strip()
            if text:
                found.append({"timestamp": float(timestamp), "image_path": str(frame), "text": text})
        # Avoid holding a SQLite write lock while checkpoint() updates progress in another session.
        progress((i + 1) / max(1, len(timestamps)), "Sampling slide transitions and OCR")
    db.execute(delete(Slide).where(Slide.recording_id == rec.id))
    for item in found:
        db.add(Slide(recording_id=rec.id, **item))


def dispatch(job_id):
    with SessionLocal() as db:
        kind = db.get(Job, job_id).kind
    return {"process": process_job, "translate": translation_job, "ask": ask_job}[kind](job_id)

