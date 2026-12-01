# ML feasibility — assessed 15 November 2026

## Observed environment

Windows 11 build 26100, AMD64 Family 25 Model 117, 16 logical processors.
Physical memory: **13.79 GiB**; available at assessment: **1.35 GiB**.
Free workspace drive storage: **181.33 GiB**. This is a point-in-time measurement.
The unrelated InkForge environment contains Python **3.13.5**, Transformers **4.57.6**,
and PyTorch **2.15.0+cpu**. `torch.cuda.is_available()` returned false.
No CUDA device or VRAM was detected by PyTorch. WMI inspection was denied by the sandbox.
Python, FFmpeg and FFprobe are absent from PATH. The application uses an isolated environment
and configurable absolute executable paths. The existing handwriting project is not modified.

Initial outbound socket tests were blocked by the execution sandbox, rather than proving
that the internet is unavailable. Package/model acquisition requires the execution tool's
network permission. Web access verified upstream model and dataset cards.

## Selected local baseline

| Function | Selection | Estimated working memory, not a benchmark |
| --- | --- | --- |
| ASR | faster-whisper base, CPU INT8; small/large-v3-turbo configurable | 0.5–1.5 GiB for base |
| Structured NLP | Qwen2.5-0.5B-Instruct, CPU, bounded context | approximately 1.5–3 GiB |
| Research fine-tuning | FLAN-T5-small LoRA on real query/summary pairs | approximately 1–3 GiB for short sequences |
| Retrieval | multilingual MiniLM mean-pooled embeddings | approximately 0.6–1 GiB |
| Translation | IndicTrans2 distilled if acquired; explicitly selected OPUS alternative | approximately 0.5–2 GiB |
| Optional diarization | pyannote community-1 | gated assets, extra RAM and dependency constraints |

Models run serially under one resource lock. They are unloaded between stages. Inference
must use local files only: missing weights produce an actionable error and never trigger
an implicit network download. Model acquisition is an explicit bounded CLI operation.

Qwen3.5-0.8B and 4B exist upstream but use a newer multimodal architecture and additional
runtime requirements. The smaller native Qwen2.5 baseline is chosen for this constrained
CPU deployment, not presented as equivalent in quality. No QLoRA compatibility is assumed.

## Training assessment

Full Whisper-small fine-tuning (244M parameters plus gradients/optimizer/activations) and
4B language-model fine-tuning are unsuitable with current free RAM and no CUDA. They are
not started. Parameter-efficient, short-sequence FLAN-T5-small training is the bounded
local experiment. Any resulting adapter must be evaluated against the pretrained baseline
on disjoint source meetings; successful optimizer execution alone does not qualify it for
application use. A Qwen LoRA workflow and Whisper training workflow are provided for a
machine with adequate resources. Larger runs belong on a user-provided GPU environment.

## Data and privacy

Start with bounded QMSum official splits and selected AMI/FLEURS speech examples, preserving
source meeting/speaker identifiers. No private recording is used as training data.
MeetingBank and the examined DialogSum mirror carry noncommercial/share-alike conditions;
they are excluded from the default training run. Dataset cards do not substitute for the
original source conditions. IndicTrans2 and pyannote gates require the user to accept terms.

The prescribed FastAPI/SQLite/PyTorch application runs locally. Cloudflare Sites cannot host
this Python worker or its model weights (128 MB isolates); a static hosted shell would not
satisfy the requested application. No private media, model caches or datasets are published.

## Fallback

Use a transparent extractive analysis mode if deliberately selected. It returns verbatim
evidence and labels itself as deterministic, not custom AI training. A missing configured
neural model fails its stage while preserving completed transcripts. External providers
are optional and require explicit per-recording consent; no key or paid service is needed
for the chosen local baseline. Actual attempts and measurements are recorded in EVALUATION.md.

## Verified primary sources

- https://github.com/SYSTRAN/faster-whisper
- https://huggingface.co/Qwen/Qwen3.5-0.8B
- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M
- https://huggingface.co/Helsinki-NLP/opus-mt-en-dra
- https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- https://github.com/Yale-LILY/QMSum
- https://huggingface.co/datasets/edinburghcstr/ami
- https://huggingface.co/datasets/google/fleurs

