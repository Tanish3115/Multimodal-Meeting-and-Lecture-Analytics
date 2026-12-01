from datetime import timedelta

from sqlalchemy import select, update

from .db import Job, Recording, SessionLocal, utcnow

ACTIVE = ("queued", "processing")
TERMINAL = ("completed", "failed", "cancelled")


class JobConflict(ValueError):
    pass


class Cancelled(RuntimeError):
    pass


def enqueue(db, recording_id, kind, payload):
    existing = db.scalar(select(Job).where(Job.recording_id == recording_id, Job.status.in_(ACTIVE)))
    if existing:
        raise JobConflict(f"This recording already has an active job: {existing.id}")
    job = Job(recording_id=recording_id, kind=kind, payload=payload)
    db.add(job)
    if kind == "process":
        recording = db.get(Recording, recording_id)
        recording.status = "queued"
        recording.error = None
    db.commit()
    db.refresh(job)
    return job


def recover_stale(db, lease_seconds=90):
    stale = db.scalars(select(Job).where(
        Job.status == "processing", Job.heartbeat < utcnow() - timedelta(seconds=lease_seconds)
    )).all()
    for job in stale:
        if job.cancel_requested:
            job.status, job.stage = "cancelled", "cancelled"
        elif job.attempts >= 3:
            job.status = "failed"
            job.error = "Worker lease expired after three attempts. Inspect the stage before retrying."
        else:
            job.status, job.stage = "queued", "recovering"
        job.worker = None
        if job.kind == "process":
            rec = db.get(Recording, job.recording_id)
            if rec:
                rec.status = job.status
                rec.error = job.error
    db.commit()
    return len(stale)


def claim(db, worker):
    candidate = db.scalar(select(Job.id).where(Job.status == "queued").order_by(Job.created_at).limit(1))
    if not candidate:
        return None
    result = db.execute(update(Job).where(Job.id == candidate, Job.status == "queued").values(
        status="processing", worker=worker, heartbeat=utcnow(), attempts=Job.attempts + 1,
        updated_at=utcnow(), error=None,
    ))
    db.commit()
    return db.get(Job, candidate) if result.rowcount == 1 else None


def checkpoint(job_id, progress, stage, **extra):
    with SessionLocal() as db:
        job = db.get(Job, job_id)
        if not job or job.cancel_requested:
            raise Cancelled("Processing was cancelled.")
        job.progress = max(0, min(99.9, progress))
        job.stage = stage
        job.heartbeat = utcnow()
        if extra:
            job.stages = {**job.stages, **extra}
        db.commit()

