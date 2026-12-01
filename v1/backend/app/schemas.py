from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from ml.languages import LanguageCode, SourceLanguageCode


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProcessRequest(Strict):
    asr_engine: Literal['custom', 'custom_experimental', 'whisper'] | None = None
    stages: list[Literal["preprocess", "transcribe", "diarize", "analyze", "index", "slides"]] = [
        "preprocess", "transcribe", "analyze", "index"
    ]
    mode: Literal["neural", "extractive"] = "neural"
    force: bool = False
    num_speakers: int | None = Field(default=None, ge=1, le=20)


class SegmentEdit(Strict):
    id: str
    text: str = Field(max_length=10000)
    speaker: str | None = Field(default=None, max_length=80)


class TranscriptEdit(Strict):
    revision: int = Field(ge=0)
    segments: list[SegmentEdit] = Field(min_length=1, max_length=500)


class TranslationRequest(Strict):
    source: SourceLanguageCode = "auto"
    target: LanguageCode
    provider: Literal["opus", "indictrans2"] = "opus"


class AskRequest(Strict):
    question: str = Field(min_length=3, max_length=1500)
    mode: Literal["neural", "extractive"] = "neural"
    start: float | None = Field(default=None, ge=0)
    end: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def valid_range(self):
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("End must be later than start")
        return self


class ExportRequest(Strict):
    format: Literal["txt", "srt", "vtt", "json", "csv", "pdf", "docx"]
    target: LanguageCode | None = None


class InsightEdit(Strict):
    status: Literal["open", "in_progress", "done"]


class SpeakerEdit(Strict):
    label: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=80)


class RecordingEdit(Strict):
    title: str = Field(min_length=1, max_length=200)


class Preferences(Strict):
    theme: Literal["light", "dark", "system"] = "light"
    default_language: SourceLanguageCode = "auto"
    translation_target: LanguageCode = "kn"
    analysis_mode: Literal["neural", "extractive"] = "neural"
    retention_days: int = Field(default=0, ge=0, le=3650)
    cpu_threads: int = Field(default=4, ge=1, le=16)


class Evidence(Strict):
    segment_id: str
    quote: str = Field(min_length=1)


class GeneratedItem(Strict):
    text: str = Field(min_length=1, max_length=2000)
    evidence: list[Evidence] = Field(min_length=1)
    owner: str | None = None
    deadline: str | None = None
    status: Literal["confirmed", "proposed", "rejected", "open"] = "open"
    confidence: Literal["explicit", "review"] = "review"


class GeneratedAnalysis(Strict):
    overview: str = Field(max_length=8000)
    detailed_summary: str = Field(default="", max_length=20000)
    key_points: list[GeneratedItem] = Field(default_factory=list)
    decisions: list[GeneratedItem] = Field(default_factory=list)
    action_items: list[GeneratedItem] = Field(default_factory=list)
    risks: list[GeneratedItem] = Field(default_factory=list)
    study_notes: list[GeneratedItem] = Field(default_factory=list)
    revision_questions: list[str] = Field(default_factory=list)

