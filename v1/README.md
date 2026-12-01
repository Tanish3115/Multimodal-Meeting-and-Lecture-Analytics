# Resonance — Meeting & Lecture Analytics

A local React/TypeScript + FastAPI workspace for recordings, timestamped
transcripts, saved analysis, aligned translation and evidence-grounded questions.

**Project location:** `C:\Users\tanis\OneDrive\Documents\NLP\Meeting_Analysis`.
The handwriting-generation project is separate.

## Start now

The Python environment, frontend dependencies, built UI, FFmpeg and all required
local model checkpoints have already been acquired on this machine.

```powershell
cd C:\Users\tanis\OneDrive\Documents\NLP\Meeting_Analysis
.\.venv\Scripts\python.exe v1/scripts/run.py
```

Open **http://127.0.0.1:8018**. API documentation: **http://127.0.0.1:8018/docs**.
Ctrl+C stops the launcher and both child processes. If port 8018 is already in use,
the existing app may still be running; stop that process first or choose
`v1/scripts/run.py --port 8020`.

Run `.\.venv\Scripts\python.exe v1/scripts/run.py --v2` for the same interface with project-trained evidence search on port 8019. [V2 instructions](../v2/README.md)

Upload a recording, choose its language and session type, and start local analysis.
An acquired public AMI sample and actual generated results are already saved in the
library for inspection. It is only 5.05 seconds and is not a representative meeting.

## What works

- Streaming audio/video upload with actual FFprobe content validation, size and
  duration limits; FFmpeg extraction and 16 kHz mono preprocessing.
- Durable queued jobs, actual progress, stage timings, retry, cancellation and
  expired-lease recovery; a separate worker keeps inference off HTTP requests.
- Local Whisper-base INT8 transcription, language detection, segment/word timestamps.
- Saved raw ASR text and separate corrections, local CPU speaker separation,
  speaker-label editing, search and
  timestamp navigation through a Range-capable media endpoint.
- Local Qwen analysis, strict structured-item validation, source quotation checks,
  conservative owner/deadline handling, and an explicitly selected extractive baseline.
- Persistent multilingual MiniLM retrieval with hybrid ranking and source-linked QA.
- A dedicated Summary section presents the executive summary, detailed discussion
  summary, source-linked key points and session-level counts.
- Local OPUS translation among English, Kannada, Hindi, Tamil, Telugu, Malayalam,
  French, Spanish and German. Non-English pairs use an explicit English pivot and
  retain segment alignment.
- Seven export formats: TXT, SRT, VTT, JSON, action-item CSV, PDF and DOCX.
  PDF currently requires Latin text; use DOCX/JSON for Kannada or Hindi.
- Responsive light/dark UI, upload workspace, recording library, transcript explorer,
  overview, tasks, decisions, concerns, translation, chat, model lab and preferences.
- SQLite persistence, Alembic migrations, real training history and evaluation records.
- A real CPU LoRA experiment with a saved and reloaded FLAN-T5-small adapter.

## Honest limitations

This is a working local development build, **not a production-readiness claim**.
The small Qwen model can produce vague or inaccurate prose. Structured items without
valid quotes are discarded; valid quotes still do not guarantee correct interpretation.
Review important decisions, tasks and generated answers against the source.

Whisper's measured WER on the one short AMI sample was **46.15%**. Larger models
may improve recognition but require additional resources and separate acquisition.
One-hour recordings are allowed by validation, but their performance was not tested.

The research adapter is **not active**: a two-example held-out test with low, mixed
ROUGE scores does not justify promotion. No Qwen or Whisper fine-tuning is claimed.

Speaker separation is enabled with sherpa-onnx, an int8 Pyannote segmentation model,
and a TitaNet speaker embedding model. It assigns editable anonymous labels and does
not identify people by name. Diarization error rate has not been benchmarked here.
IndicTrans2 remains an optional adapter with gated setup requirements. Slide OCR uses a
bundled local ONNX OCR model, transition-sampled video frames, and nearby transcript
context. It extracts visible English text, not full visual understanding. Real-time transcription and external AssemblyAI/Gemini adapters are
not implemented. No recording is sent externally.

Edge checks cover the V1 library and recording view. The V2 browser regression
exercises the shared controls on desktop and mobile. [V2 verification](../v2/README.md)
includes the commands. Backend and model evaluations are recorded in docs/EVALUATION.md.

## Fresh installation

Python 3.11/3.12 are preferred. This machine's Python 3.13.5 was verified with the
installed CPU packages. Node 22.14 was used for the frontend build.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]' --extra-index-url https://download.pytorch.org/whl/cpu
npm.cmd --prefix v1/frontend ci
npm.cmd --prefix v1/frontend run build
.\.venv\Scripts\python.exe -m alembic -c v1/backend/alembic.ini upgrade head
.\.venv\Scripts\python.exe v1/scripts/acquire_models.py asr nlp embeddings training --translations --diarization --ffmpeg --max-gb 4
.\.venv\Scripts\python.exe v1/scripts/run.py
```

The lock file records the actually installed Python versions; npm has its own
package-lock.json. No environment activation or PowerShell policy change is needed.
Downloads are explicit and bounded; inference loads local files only. The acquisition
command downloads several GiB of model assets plus FFmpeg. Missing weights
produce an error rather than fake output. Keep cache directories out of Git.

For separate development terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8018
# Another terminal:
.\.venv\Scripts\python.exe -m backend.worker
# Another terminal, with hot reload:
npm.cmd --prefix v1/frontend run dev
```

Vite serves http://127.0.0.1:5178 and proxies API calls to port 8018.
The built UI is also served directly by FastAPI on port 8018.

## Training, evaluation and tests

```powershell
.\.venv\Scripts\python.exe v1/scripts/prepare_data.py --qmsum --max-meetings 4
.\.venv\Scripts\python.exe v1/scripts/train_nlp.py --max-train 16 --max-validation 2 --max-test 2 --epochs 2 --max-length 256 --output runs/flan-qmsum-cpu-02
.\.venv\Scripts\python.exe v1/scripts/evaluate.py --max-samples 1
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd --prefix v1/frontend test
npm.cmd --prefix v1/frontend run build
# Requires the running API and worker, plus the saved public sample:
.\.venv\Scripts\python.exe v1/scripts/validate_pipeline.py
```

Actual executed training is in `runs/flan-qmsum-cpu-01`. Use a new run directory
for another experiment. Acquisition preserves original annotations and official
splits; synthetic unit-test fixtures are not benchmark data.

## Configuration and privacy

Copy .env.example to .env only if overriding defaults. Configure CPU threads,
upload limits, duration, data paths, origins and model IDs on the server.
Changing a model ID requires acquiring a matching checkpoint; it does not trigger
a hidden download. The frontend never receives API keys.

Bind to loopback only. This build is a single-user workspace without authentication.
PostgreSQL dependencies and ORM support exist, but PostgreSQL deployment is untested.
Source media, datasets, model weights and generated research artifacts are ignored
by source control. Zero-cost inference still uses your hardware, electricity and disk.

- [Architecture](docs/ARCHITECTURE.md)
- [Hardware and ML feasibility](docs/ML_FEASIBILITY.md)
- [Actual datasets](docs/DATASETS.md)
- [Training and optional setup](docs/TRAINING.md)
- [Measured evaluation and verification limits](docs/EVALUATION.md)
