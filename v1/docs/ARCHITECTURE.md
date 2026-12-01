# Architecture

Resonance is a local React/TypeScript application served by FastAPI, with a separate
durable Python worker and a SQLAlchemy database. SQLite is the tested default.
PostgreSQL support uses the same ORM and Alembic migrations; deployment against a
PostgreSQL server has not been exercised here.

A streaming upload enforces a byte limit, generates a UUID storage directory, and
inspects actual streams with FFprobe. Files without audio, invalid media, unsupported
extensions, or excessive duration are rejected. FFmpeg produces 16 kHz mono PCM
without changing the recording's time origin. Speech recognition receives this
waveform directly, avoiding a verified PyAV 19/faster-whisper decode incompatibility.

Jobs persist status, progress, stages, attempts, heartbeats, cancellation requests,
errors, and result metadata. A single worker is enforced through a filesystem lock.
Database compare-and-update claiming prevents duplicate claims. A lease older than
90 seconds is recovered, up to three attempts. Cancellation is cooperative at stage
or segment boundaries; a running neural generation may finish before cancellation
takes effect. Completed stages survive later failures.

Whisper-base runs with CTranslate2 INT8 on CPU, VAD and word timestamps. Optional
per-recording speaker separation runs locally on CPU through sherpa-onnx with an int8
Pyannote segmentation checkpoint and TitaNet embeddings. Detected turns are aligned
to transcript segments by maximum time overlap and saved as editable anonymous labels.
Raw ASR text is immutable; corrections are saved separately with an optimistic
revision check. Editing invalidates analysis, translations and retrieval chunks.

Qwen2.5-0.5B runs locally with bounded context. Long sessions use overlapping source
packets and final overview synthesis. Structured items must pass Pydantic validation,
reference a stored segment, and contain an exact supporting quote. Unsupported
items are discarded; owners and deadlines absent from their quoted source are
cleared. Citation validity does not prove semantic correctness. Generated prose and
interpretations require review, especially with this small model.

The deliberately selectable extractive baseline returns verbatim transcript
passages and conservative cue classifications. It is labeled deterministic and is
never substituted silently after a neural failure.

MiniLM embeddings use attention-masked mean pooling and L2 normalization. Bounded
overlapping chunks store source segment IDs, timestamps, revision and model ID.
Question answering uses hybrid lexical/semantic retrieval, then a local model with
only retrieved context. Evidence IDs and quotations are checked before persistence.
Low-relevance or uncited answers are refused. Source text is separated from system
instructions; prompt-injection resistance is a mitigation, not a formal guarantee.

Translation uses explicitly selected OPUS Marian checkpoints for English, Kannada,
Hindi, Tamil, Telugu, Malayalam, French, Spanish and German. Non-English pairs pivot
through English and segment alignment is retained. IndicTrans2 is optional and unavailable
until gated assets, compatible dependencies and revision-specific custom-code
review are supplied. Optional video-frame OCR fails clearly without
breaking previously completed audio analytics.

All inference loads local assets only, under a shared resource lock, and unloads models
between stages. Model acquisition is a separate bounded CLI command recording exact
upstream revisions. No private files are sent to an inference service. External
AssemblyAI/Gemini adapters are not enabled or implemented in this build.

The API exposes OpenAPI at /docs and durable job events through SSE. The frontend
polls saved jobs and displays actual progress, failure states and model provenance.
Recordings support browser Range requests, timestamp navigation, edits and exports.
Settings persist theme, defaults, CPU threads and opt-in retention. Expired sessions
are removed by the running worker only when retention is explicitly nonzero.

This is a single-user loopback application. It has origin checks and restricted CORS,
not an authentication system. Do not bind it publicly or expose the database/media
directory. Internet deployment needs authentication, authorization, transport
security, operational monitoring and independent security review.
