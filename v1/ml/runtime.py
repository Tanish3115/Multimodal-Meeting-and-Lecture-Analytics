import gc
import json
import os
from contextlib import contextmanager

from backend.app.config import get_settings


class ModelUnavailable(RuntimeError):
    pass


def model_manifest():
    path = get_settings().model_dir / "registry.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def model_entry(task):
    from pathlib import Path
    entry = model_manifest().get(task)
    if not entry or not Path(entry["path"]).is_dir():
        raise ModelUnavailable(f"Local {task} weights are missing. Run scripts/acquire_models.py {task}.")
    settings = get_settings()
    selected = {"nlp": settings.nlp_model, "embeddings": settings.embedding_model, "asr": "Systran/faster-whisper-" + settings.asr_model}
    if task in selected and entry["repo"] != selected[task]:
        raise ModelUnavailable(f"Configured {task} model differs from the acquired checkpoint.")
    required = entry.get("files", [])
    if any(not (Path(entry["path"]) / f).is_file() for f in required):
        raise ModelUnavailable(f"The {task} checkpoint is incomplete; reacquire it explicitly.")
    return entry


@contextmanager
def resource_lock():
    from filelock import FileLock
    settings = get_settings()
    with FileLock(str(settings.data_dir / "inference.lock"), timeout=settings.inference_timeout_seconds):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            yield
        finally:
            gc.collect()


def torch_setup():
    import torch
    torch.set_num_threads(get_settings().cpu_threads)
    return torch

