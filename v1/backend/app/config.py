from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RESONANCE_", env_file=ROOT / ".env", extra="ignore"
    )
    data_dir: Path = ROOT / "data"
    database_url: str = f"sqlite:///{(ROOT / 'data/resonance.db').as_posix()}"
    model_dir: Path = ROOT / ".cache/models"
    ffmpeg: str = str(ROOT / ".runtime/ffmpeg/bin/ffmpeg.exe")
    ffprobe: str = str(ROOT / ".runtime/ffmpeg/bin/ffprobe.exe")
    tesseract: str = str(ROOT / ".runtime/tesseract/tesseract.exe")
    asr_model: str = "base"
    nlp_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    nlp_adapter: str = ""
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    cpu_threads: int = Field(default=4, ge=1, le=32)
    max_upload_mb: int = Field(default=512, ge=1, le=4096)
    max_duration_seconds: int = Field(default=3600, ge=1, le=14400)
    worker_poll_seconds: float = Field(default=2, ge=0.1, le=60)
    allowed_origins: list[str] = ["http://127.0.0.1:5178", "http://localhost:5178"]
    inference_timeout_seconds: int = Field(default=1200, ge=30, le=7200)

    def prepare(self):
        for path in [self.data_dir, self.data_dir / "media", self.model_dir, ROOT / "runs"]:
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings():
    settings = Settings()
    settings.prepare()
    return settings

