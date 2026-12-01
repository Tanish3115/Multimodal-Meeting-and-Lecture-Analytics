# Evaluation â€” actual results

## Automated software checks

Backend pytest: **26 passed**. Frontend Vitest: **3 passed**. React/TypeScript
production build passed. Tests cover media rejection, durable job claiming,
lease recovery, cancellation/retry, transcript revisions, derived-data invalidation,
source citations, refusal behavior, persistence, settings, origins and seven export
formats. Test fixture text is synthetic and is not an ML benchmark.

## Speech recognition

Whisper-base, CTranslate2 CPU INT8, one held-out AMI clip, 5.05 seconds:

| Metric | Measured value |
| --- | ---: |
| Word error rate | 0.46154 |
| Character error rate | 0.33962 |
| Processing time including model initialization | 1.86737 seconds |
| Real-time factor | 0.36978 |

Normalization: NFKC, lowercasing, punctuation removal and whitespace collapse.
These are poor recognition results on one short spontaneous-speech sample, not
a general accuracy estimate or multilingual evaluation. Raw reference, prediction
and source metadata are saved in runs/asr-ami-evaluation.json. Timing depends on
uncontrolled machine load and does not establish one-hour recording performance.

## Real LoRA experiment

FLAN-T5-small, QMSum original human annotations, 16 train / 2 validation / 2 test
examples, two epochs, eight optimizer updates, 344,064 trainable parameters.
The best saved adapter was reloaded for held-out predictions.

| Test metric | Pretrained baseline | Fine-tuned |
| --- | ---: | ---: |
| ROUGE-1 F1 | 0.08491 | 0.10759 |
| ROUGE-2 F1 | 0.04808 | 0.04487 |
| ROUGE-L F1 | 0.07547 | 0.08228 |

Training/validation loss: 3.37906/3.71076 in epoch 1;
3.30576/3.68400 in epoch 2. Run duration: 33.52 seconds.
The experiment verifies optimization, parameter change, checkpoint saving,
reloading and held-out comparison. It does not establish useful generalization.
The adapter is not active in the application.

## Core workflow and limits

A genuine AMI waveform was uploaded through FastAPI, validated by FFprobe,
preprocessed by FFmpeg and transcribed by Whisper with actual timestamps.
Local Qwen analysis and persistent MiniLM indexing completed. Malformed or
unsupported structured model items are discarded, not saved as fabricated tasks.
The tiny language model's prose can be vague or inaccurate; generated results
must be reviewed against source evidence.

API validation completed: aligned Kannada translation, a Qwen answer with two
valid transcript citations, an unsupported-question refusal, all seven exports,
HTTP 206 range playback and saved analysis reopened after two API process starts.
Actual results are in runs/pipeline-validation.json. This verifies integration and
citation structure, not human-rated answer or translation quality. No translation
quality metric is claimed without actual parallel references. Extraction F1 requires human-validated labels;
none exist. Diarization DER, lecture quality, multilingual ASR and optional slide OCR
have not been measured.

The local speaker pipeline was executed on the saved 5.05-second AMI sample. Its
configuration validated, accepted the 16 kHz waveform, and returned one timed turn
from 0.031 to 5.077 seconds. This is a functional check on a single-speaker excerpt,
not a diarization accuracy benchmark. All six added translation languages were run
in both directions against local checkpoints. Example English outputs were coherent;
no BLEU/chrF claim is made without a held-out parallel corpus.

The browser automation host was unavailable, so visual browser QA and interactive
browser end-to-end tests could not run in this environment. A successful build or
HTTP check does not replace that verification. PDF/DOCX exports passed structural
software checks; their rendered page layouts have not been independently reviewed.
This build is not claimed to be production-ready.
