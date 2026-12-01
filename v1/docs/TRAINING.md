# Training and checkpoints

Run commands from the Meeting_Analysis directory in PowerShell. No activation or
execution-policy change is required.

```powershell
.\.venv\Scripts\python.exe v1/scripts/acquire_models.py training --max-gb 1
.\.venv\Scripts\python.exe v1/scripts/prepare_data.py --qmsum --max-meetings 4
.\.venv\Scripts\python.exe v1/scripts/train_nlp.py --max-train 16 --max-validation 2 --max-test 2 --epochs 2 --max-length 256 --output runs/flan-qmsum-cpu-02
```

The executed run is **runs/flan-qmsum-cpu-01**. It uses original QMSum query/summary
annotations from official splits, with disjoint full-transcript fingerprints.
QMSum's combined JSONL files omit source meeting filenames; the loader records this
and computes stable SHA256 group IDs. It does not claim those hashes are original
corpus meeting identifiers. Query-relevant source spans are selected from the
actual annotations. This is a query-focused summarization experiment, not training
labels for actions, owners, risks or deadlines.

FLAN-T5-small receives supervised sequence-to-sequence loss with rank-8 LoRA on
attention q/v projections. The run uses AdamW, learning rate 0.001, accumulation 4,
gradient clipping, seed 42 and validation-selected checkpoint saving. It performed
eight optimizer steps across two epochs on 16 training examples, with two validation
and two test examples. Fifteen training inputs were truncated at 256 tokens.
The adapter's measured absolute parameter change was 706.06959.

The best checkpoint exists at:
`runs/flan-qmsum-cpu-01/best/adapter_model.safetensors`.
The training script reloads this saved adapter for held-out generation.
Configuration, library versions, history, predictions, evaluation and model registry
records are retained in the ignored runs directory and local database.

The adapter is **not promoted to application inference**: two test examples and
mixed low ROUGE scores cannot establish acceptable factual performance.
No Qwen or Whisper fine-tuning is claimed. The app uses pretrained Qwen.
The Qwen adapter loader requires a passing evaluation record and a checkpoint for
the correct base architecture. A FLAN adapter cannot be attached to Qwen.

## Optional Whisper training

`v1/scripts/train_asr.py` implements genuine Whisper LoRA optimization and validation
loss selection for a local Hugging Face Whisper checkpoint. It is not executed here.
Supply a JSONL manifest with actual audio paths, text, split, and meeting_id.
Training audio must already be 16 kHz mono and at most 30 seconds. Train and validation
meeting IDs must be disjoint. CPU training requires deliberate --allow-cpu.

```powershell
.\.venv\Scripts\python.exe v1/scripts/train_asr.py --checkpoint C:\Models\whisper-small --manifest data\asr-train.jsonl --max-samples 32 --epochs 2
```

Larger training needs a suitable user-provided GPU environment. No GPU resource is
created or paid for by this project.

## Optional IndicTrans2 and local speaker separation

IndicTrans2 distilled model cards require gated access and custom model code.
The build does not auto-accept conditions or execute unreviewed remote code.
Acquire an approved exact revision separately, review its Python files, install a
compatible IndicTransToolkit, and register its local path under indictrans-en-indic
or indictrans-indic-en in the model registry. A code-review.json matching the exact
revision is required. This setup has not been completed or validated; OPUS is the
tested alternative. Do not mark a code review complete without doing it.

Speaker separation uses the public sherpa-onnx conversion of Pyannote segmentation
3.0 with a TitaNet embedding checkpoint. Acquire both bounded artifacts with:

```powershell
.\.venv\Scripts\python.exe v1/scripts/acquire_models.py --diarization
```

The resulting labels are anonymous and editable. No speaker identity is inferred.
