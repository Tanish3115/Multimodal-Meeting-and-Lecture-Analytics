"""Explicit, bounded acquisition. Inference itself never downloads weights."""
import argparse
import fnmatch
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ml.languages import OPUS_MODELS

CATALOG = {
    "asr": ("Systran/faster-whisper-base", ["config.json", "model.bin", "tokenizer.json", "vocabulary.*"]),
    "nlp": ("Qwen/Qwen2.5-0.5B-Instruct", ["*.json", "*.safetensors", "*.txt", "*.model"]),
    "training": ("google/flan-t5-small", ["*.json", "*.safetensors", "spiece.model"]),
    "embeddings": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", [
        "config.json", "model.safetensors", "tokenizer*", "special_tokens_map.json", "sentencepiece.bpe.model"
    ]),
    **{task: (repo, ["*.json", "*.spm", "pytorch_model.bin"]) for task, repo in OPUS_MODELS.items()},
}

DIARIZATION_URLS = {
    "segmentation": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    "embedding": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx",
}


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def download(url, destination, max_bytes):
    """Stop before exceeding the explicit download budget; leave no partial artifact."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial")
    size = 0
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as source, partial.open("wb") as target:
            if int(source.headers.get("Content-Length", 0)) > max_bytes:
                raise ValueError("Download exceeds configured byte budget")
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("Download exceeds configured byte budget")
                digest.update(chunk)
                target.write(chunk)
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return {"url": url, "bytes": size, "sha256": digest.hexdigest()}


def ffmpeg():
    if sys.platform != "win32":
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise SystemExit("Install FFmpeg and FFprobe through your operating system package manager.")
        return
    dest = ROOT / ".runtime/ffmpeg/bin"
    if (dest / "ffmpeg.exe").is_file() and (dest / "ffprobe.exe").is_file():
        print("FFmpeg and FFprobe already acquired")
        return
    archive = ROOT / ".cache/ffmpeg.zip"
    metadata = download("https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip", archive, 180 * 2**20)
    with zipfile.ZipFile(archive) as source:
        dest.mkdir(parents=True, exist_ok=True)
        for executable in ["ffmpeg.exe", "ffprobe.exe"]:
            names = [n for n in source.namelist() if n.endswith("/bin/" + executable)]
            if len(names) != 1:
                raise ValueError("Unexpected FFmpeg archive layout")
            with source.open(names[0]) as inp, (dest / executable).open("wb") as out:
                shutil.copyfileobj(inp, out)
    atomic_json(ROOT / ".runtime/ffmpeg/source.json", metadata)
    archive.unlink()
    print("Acquired FFmpeg and FFprobe", metadata["bytes"], "bytes")


def diarization():
    """Acquire the official sherpa-onnx CPU diarization pair without gated credentials."""
    from backend.app.config import get_settings
    destination = get_settings().model_dir / "diarization"
    archive = ROOT / ".cache/diarization-segmentation.tar.bz2"
    segmentation_meta = download(DIARIZATION_URLS["segmentation"], archive, 25 * 2**20)
    with tarfile.open(archive, "r:bz2") as source:
        members = [m for m in source.getmembers() if m.isfile() and m.name.endswith("/model.int8.onnx")]
        if len(members) != 1:
            raise ValueError("Unexpected speaker-segmentation archive layout")
        destination.mkdir(parents=True, exist_ok=True)
        with source.extractfile(members[0]) as inp, (destination / "segmentation.onnx").open("wb") as out:
            shutil.copyfileobj(inp, out)
    archive.unlink()
    embedding_meta = download(DIARIZATION_URLS["embedding"], destination / "embedding.onnx", 100 * 2**20)
    files = ["segmentation.onnx", "embedding.onnx"]
    manifest_path = get_settings().model_dir / "registry.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["diarization"] = {
        "repo": "k2-fsa/sherpa-onnx speaker diarization",
        "revision": "sherpa-onnx-1.12.34",
        "path": str(destination.resolve()), "files": files,
        "bytes": sum((destination / name).stat().st_size for name in files),
        "source": "pretrained", "downloads": [segmentation_meta, embedding_meta],
    }
    atomic_json(manifest_path, manifest)
    print("Ready: diarization", manifest["diarization"]["bytes"], "bytes")


def acquire(tasks, max_gb):
    from huggingface_hub import HfApi, snapshot_download
    from backend.app.config import get_settings

    root = get_settings().model_dir
    manifest_path = root / "registry.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    api = HfApi()
    planned = []
    budget = int(max_gb * 2**30)
    for task in tasks:
        repo, patterns = CATALOG[task]
        info = api.model_info(repo, files_metadata=True)
        files = [x for x in info.siblings if any(fnmatch.fnmatch(x.rfilename, p) for p in patterns)
                 and "/" not in x.rfilename]
        total = sum(x.size or 0 for x in files)
        if not files or any(x.size is None for x in files):
            raise ValueError(f"Missing bounded file metadata for {repo}")
        if total > budget:
            raise ValueError(f"{repo}: {total / 2**30:.2f} GiB exceeds remaining budget")
        budget -= total
        planned.append((task, repo, info.sha, [x.rfilename for x in files], total))
    if shutil.disk_usage(root).free < sum(x[4] for x in planned) + 2**30:
        raise ValueError("Insufficient disk space with 1 GiB safety margin")
    for task, repo, revision, files, total in planned:
        destination = root / task
        print(f"Acquiring {task}: {repo}@{revision}, {total / 2**20:.1f} MiB", flush=True)
        snapshot_download(repo, revision=revision, local_dir=destination, allow_patterns=files, max_workers=2)
        manifest[task] = {"repo": repo, "revision": revision, "path": str(destination.resolve()),
                          "bytes": total, "files": files, "source": "pretrained"}
        atomic_json(manifest_path, manifest)
        print(f"Ready: {task}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", choices=list(CATALOG))
    parser.add_argument("--max-gb", type=float, default=4)
    parser.add_argument("--ffmpeg", action="store_true")
    parser.add_argument("--diarization", action="store_true")
    parser.add_argument("--translations", action="store_true", help="Acquire every supported OPUS route")
    args = parser.parse_args()
    if not 0 < args.max_gb <= 10:
        parser.error("Budget must be between 0 and 10 GiB")
    if args.ffmpeg:
        ffmpeg()
    if args.diarization:
        diarization()
    if args.translations:
        args.tasks = list(dict.fromkeys([*args.tasks, *OPUS_MODELS]))
    if args.tasks:
        acquire(args.tasks, args.max_gb)

