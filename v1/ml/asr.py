from pathlib import Path

from .runtime import model_entry, resource_lock


def transcribe(path: Path, language=None, progress=lambda *_: None):
    from faster_whisper import WhisperModel
    from backend.app.config import get_settings

    entry = model_entry("asr")
    settings = get_settings()
    with resource_lock():
        model = WhisperModel(entry["path"], device="cpu", compute_type="int8",
                             cpu_threads=settings.cpu_threads, num_workers=1, local_files_only=True)
        try:
            import soundfile as sf
            audio, sample_rate = sf.read(path, dtype="float32")
            if sample_rate != 16000 or audio.ndim != 1:
                raise ValueError("ASR requires the preprocessed 16 kHz mono waveform.")
            segments, info = model.transcribe(
                audio, language=language if language and language != "auto" else None,
                beam_size=5, vad_filter=True, vad_parameters={"min_silence_duration_ms": 600},
                word_timestamps=True, condition_on_previous_text=False,
                hallucination_silence_threshold=2, no_speech_threshold=0.6,
            )
            output = []
            for segment in segments:
                if segment.text.strip() and segment.no_speech_prob < 0.9:
                    output.append({"start": max(0, segment.start), "end": min(info.duration, segment.end),
                                   "raw_text": segment.text.strip(), "words": [
                                       {"word": w.word, "start": w.start, "end": w.end,
                                        "probability": w.probability} for w in segment.words or []
                                   ]})
                progress(segment.end / max(info.duration, 0.01), "Recognizing speech locally")
            if not output:
                raise ValueError("No intelligible speech was detected; the audio may be silent or too noisy.")
            return output, {"language": info.language, "language_probability": info.language_probability,
                            "duration": info.duration, "model": entry["repo"], "revision": entry["revision"]}
        finally:
            del model

