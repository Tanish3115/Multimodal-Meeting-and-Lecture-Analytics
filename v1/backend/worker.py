"""Single local durable worker. Run separately from the HTTP process."""
import argparse
import logging
import os
import socket
import threading
import time
import uuid

from sqlalchemy import update

from backend.app.config import get_settings
from backend.app.db import Job, Recording, Preference, SessionLocal, utcnow
from backend.app.jobs import Cancelled, claim, recover_stale

log = logging.getLogger("resonance.worker")


def heartbeat(job_id, owner, stop):
    while not stop.wait(5):
        with SessionLocal() as db:
            db.execute(update(Job).where(Job.id == job_id, Job.worker == owner, Job.status == "processing").values(
                heartbeat=utcnow(), updated_at=utcnow()))
            pref = db.get(Preference, "worker")
            state = {"heartbeat": utcnow().isoformat(), "owner": owner}
            if pref: pref.value = state
            else: db.add(Preference(key="worker", value=state))
            db.commit()


def execute(job, owner):
    from backend.app.pipeline import dispatch
    from ml.runtime import ModelUnavailable
    stop = threading.Event()
    pulse = threading.Thread(target=heartbeat, args=(job.id, owner, stop), daemon=True)
    pulse.start()
    started = time.perf_counter()
    try:
        result = dispatch(job.id)
        with SessionLocal() as db:
            current = db.get(Job, job.id)
            if current.cancel_requested:
                raise Cancelled("Processing was cancelled.")
            current.status, current.stage, current.progress = "completed", "completed", 100
            current.result = {**(result or {}), "processing_seconds": round(time.perf_counter() - started, 3)}
            db.commit()
    except Exception as exc:
        log.exception("Job %s failed", job.id)
        with SessionLocal() as db:
            current = db.get(Job, job.id)
            if not current:
                return
            current.status = "cancelled" if isinstance(exc, Cancelled) else "failed"
            current.error = str(exc)[:2000] if isinstance(exc, (ValueError, ModelUnavailable, Cancelled)) else (
                f"The {current.stage} stage failed ({type(exc).__name__}). See local worker logs for details.")
            failed_stage = current.stage.split(":")[0]
            current.stages = {**current.stages, failed_stage: {"status": current.status}}
            if current.kind == "process":
                rec = db.get(Recording, current.recording_id)
                rec.status, rec.error = current.status, current.error
            db.commit()
    finally:
        stop.set()
        pulse.join(timeout=6)


def run(once=False, standby=False):
    from filelock import FileLock, Timeout
    settings = get_settings()
    owner = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        with FileLock(str(settings.data_dir / "worker.lock"), timeout=-1 if standby else 0):
            log.info("Worker %s ready", owner)
            last_prune = 0
            while True:
                with SessionLocal() as db:
                    pulse = db.get(Preference, "worker")
                    state = {"heartbeat": utcnow().isoformat(), "owner": owner}
                    if pulse: pulse.value = state
                    else: db.add(Preference(key="worker", value=state))
                    preference = db.get(Preference, "workspace")
                    if preference: settings.cpu_threads = preference.value.get("cpu_threads", settings.cpu_threads)
                    if preference and preference.value.get("retention_days", 0) and time.monotonic() - last_prune > 3600:
                        from datetime import timedelta
                        from pathlib import Path
                        import shutil
                        from sqlalchemy import select
                        cutoff = utcnow() - timedelta(days=preference.value["retention_days"])
                        active = select(Job.recording_id).where(Job.status.in_(["queued", "processing"]))
                        expired = list(db.scalars(select(Recording).where(Recording.created_at < cutoff, ~Recording.id.in_(active))))
                        for rec in expired:
                            directory = Path(rec.file_path).resolve().parent
                            if directory.parent == (settings.data_dir / "media").resolve():
                                db.delete(rec)
                                db.flush()
                                shutil.rmtree(directory, ignore_errors=True)
                        last_prune = time.monotonic()
                    db.commit()
                    recover_stale(db)
                    job = claim(db, owner)
                if job:
                    execute(job, owner)
                elif once:
                    break
                else:
                    time.sleep(settings.worker_poll_seconds)
                if once:
                    break
    except Timeout as exc:
        raise SystemExit("A worker is already running for this data directory.") from exc


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument('--standby', action='store_true', help='Wait if another launcher owns the worker lock')
    args = parser.parse_args()
    run(args.once, args.standby)

