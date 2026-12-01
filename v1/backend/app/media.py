import json
import shutil
import subprocess
from pathlib import Path

from .config import get_settings

EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mp4", ".mov", ".mkv", ".webm"}


class MediaError(ValueError):
    pass


def executable(name):
    configured = getattr(get_settings(), name)
    if Path(configured).is_file():
        return str(Path(configured).resolve())
    located = shutil.which(name)
    if located:
        return located
    raise MediaError(f"{name} is unavailable. Run: .\\.venv\\Scripts\\python.exe v1/scripts/acquire_models.py --ffmpeg")


def probe(path: Path):
    try:
        result = subprocess.run(
            [executable("ffprobe"), "-v", "error", "-protocol_whitelist", "file,pipe", "-show_format",
             "-show_streams", "-of", "json", str(path.resolve())],
            capture_output=True, timeout=30, check=True,
        )
        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        audio = [s for s in streams if s.get("codec_type") == "audio"]
        if not audio:
            raise MediaError("This file has no decodable audio stream.")
        duration = float(data.get("format", {}).get("duration") or audio[0].get("duration") or 0)
        if not 0 < duration <= get_settings().max_duration_seconds:
            raise MediaError(f"Recording must be between 0 and {get_settings().max_duration_seconds} seconds.")
        return {"duration": duration, "media_type": "video" if any(
            s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic") for s in streams
        ) else "audio", "format": data.get("format", {}).get("format_name"),
                "audio_codec": audio[0].get("codec_name"), "sample_rate": audio[0].get("sample_rate")}
    except (subprocess.CalledProcessError, json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc, MediaError):
            raise
        raise MediaError("The upload is not valid, readable audio/video media.") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError("Media inspection timed out.") from exc


def extract_audio(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial.wav")
    try:
        subprocess.run(
            [executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file,pipe",
             "-i", str(source.resolve()), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", "-t", str(get_settings().max_duration_seconds), str(partial.resolve())],
            capture_output=True, check=True, timeout=600,
        )
        partial.replace(destination)
    except (subprocess.SubprocessError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise MediaError("FFmpeg could not extract the audio within the processing limit.") from exc
    return destination

