# Resonance V2

V2 uses the V1 React interface and local processing worker. The recording library, uploads, transcript editing, playback, Summary, Decisions, Action items, Risks, Translate, Study notes, Ask AI, Slides, exports, model lab, and settings all use the shared application. Edits, new recordings, and saved settings are visible from both versions.

Open a recording and select **Evidence search** to rank source passages with the project-trained V2 model. For a video with saved slide text, enable **Include time-aligned slide text**. Each result links to the original media timestamp. **Ask AI** uses the V1 question-answering pipeline. The model lab labels project-trained and pretrained checkpoints.

## Run locally

From the Meeting_Analysis root in PowerShell, build the shared frontend after a frontend change and start V2.

```powershell
npm.cmd --prefix v1/frontend run build
.\.venv\Scripts\python.exe v1/scripts/run.py --v2
```

Open [V2](http://127.0.0.1:8019/). The launcher applies migrations and starts a worker. V1 and V2 can run at the same time, and one worker processes jobs from their shared queue. Ctrl+C stops the launcher. The default custom checkpoint is `runs/v2-retrieval-expanded/best.pt`. To select another trained checkpoint, set `$env:RESONANCE_V2_CHECKPOINT` before launch. A missing checkpoint produces an explicit search error. [Workspace API](http://127.0.0.1:8019/workspace/docs) · [V2 evidence API](http://127.0.0.1:8019/docs)

## Reproduce the training and tests

```powershell
.\.venv\Scripts\python.exe scripts\prepare_data.py --qmsum --max-meetings 16 --output data/datasets-v2
.\.venv\Scripts\python.exe -m v2.retriever --data data/datasets-v2 train --output runs/v2-retrieval-reproduction --epochs 8 --lr 0.001
.\.venv\Scripts\python.exe -m v2.retriever --data data/datasets-v2 evaluate --checkpoint runs/v2-retrieval-reproduction/best.pt --report runs/v2-retrieval-reproduction/test.json --exclude-test data/datasets --minilm
.\.venv\Scripts\python.exe -m v2.verify --temporal-probe
node v1/frontend/e2e/verify-v2.mjs
```

Use a fresh output path for a new run. Add `--resume` and increase `--epochs` to continue an existing run with the same configuration and corpus. The run saves the latest model, optimizer, scheduler, and validation history atomically at epoch boundaries, with a separate best-validation checkpoint. CPU bfloat16 autocast is opt-in with `--amp`. The evaluated runs used FP32. MiniLM evaluation requires the local V1 embedding checkpoint. Only explicit benchmark requests load it.

The model has 532,608 parameters. Its shared hashed-token embedding and separate query and passage projections start from random weights. Paired training uses human-annotated QMSum evidence windows, hard negatives from the same meeting, and a token-masked self-supervised contrastive objective. The ablation sets its auxiliary weight to zero. There is no model distillation in these runs.

## Measured results

The final comparison used 85 labeled queries from 12 previously unscored meetings, with four smoke-test meetings excluded. Checkpoint selection used validation only. Scores are averaged by meeting.

| Method | Recall@10 | nDCG@10 |
| --- | ---: | ---: |
| Custom V2 dual encoder | 0.119 | 0.116 |
| Token overlap | 0.322 | 0.332 |
| Frozen multilingual MiniLM | 0.325 | 0.353 |

**Parity gate failed.** The gate required 95% of MiniLM on both metrics. The custom model retrieved zero annotated windows for 43 of 85 queries. MiniLM missed 11 queries, and found evidence on 40 queries where the custom model missed. Token overlap also beat the custom model, so the learned ranking has yet to outperform even that simple baseline. The full report at `runs/v2-retrieval-expanded/test.json` contains per-query window rankings and meeting-bootstrap intervals.

The smaller 30-query training run completed six epochs, including a resume after epoch three. Its best validation nDCG@10 was 0.135 with masked contrastive learning versus 0.124 without it. This direction of change is from one small validation set and one seed. The expanded run used 105 labeled training queries and completed 420 optimizer updates. Its best validation nDCG@10 was 0.152 at epoch one, and it stopped early at epoch four.

The real-recording temporal probe (`python -m v2.verify --temporal-probe`) tested three title-derived questions from one syntax lecture. Adding OCR changed the expected timestamp rank from 1 → 1, 4 → 3, and 2 → 3. The mixed result is a smoke check of multimodal alignment. Estimating a fusion benefit requires a separate annotated corpus and an independent audio-only condition.

An isolated browser run uploaded the public five-second AMI clip, transcribed it, produced an extractive summary, built its index, saved an extractive Ask AI answer, and translated the transcript into French. The live API check uses saved audio and video recordings. The browser regression exercises all ten session tabs, library search, timestamp seeking, slide OCR, custom retrieval, JSON download, model lab, settings, and mobile navigation. Run the checks while V2 is running. The browser check uses installed Edge on Windows and accepts a Playwright browser channel via `PLAYWRIGHT_CHANNEL`.

## Data and model provenance

- QMSum official splits, source revision `83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e`. The repository license is MIT. Underlying meeting source conditions still apply. Acquisition reads a bounded JSONL prefix per split, and V2 verifies normalized transcript disjointness and records split hashes. [Upstream dataset](https://github.com/Yale-LILY/QMSum)
- The expanded acquisition transferred approximately 3.43 MB of source data. The local small QMSum corpus remains the smoke-test corpus. Its four scored test meetings are excluded from the expanded comparison. Training and evaluation use public data. The application’s recording library is only used for local serving and integration checks.
- V2 checkpoints use project-trained weights. MiniLM revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` is a frozen external comparator. V1 transcripts and slide text are outputs of existing V1 processing.

## Equipment and compute

Observed on this machine: Windows 11, 8 physical CPU cores and 16 logical processors, 13.79 GiB RAM with approximately 1.19 GiB available at inspection, and about 171 GiB free disk space. Windows reports AMD Radeon 780M with 2 GiB adapter memory. Installed PyTorch is a CPU build with MKL, oneDNN and OpenMP, and CUDA is unavailable. Training uses two CPU threads. The separately referenced standalone master prompt was unavailable locally, so implementation used the supplied research report and the execution requirements in the request.

## Implementation checklist

- [x] Inspect V1, hardware, source data, and existing model assets.
- [x] Acquire a bounded expanded dataset and verify meeting-level separation.
- [x] Train a random-initialized retriever with supervised and auxiliary self-supervised learning.
- [x] Exercise checkpoint resumption, validation-based model selection, and early stopping.
- [x] Train a matched supervised-only ablation and run a frozen MiniLM comparison.
- [x] Serve checkpoint-backed evidence retrieval, saved slide OCR, and synchronized media locally.
- [x] Verify real recording playback range requests, evidence round trips, absent-term handling, local host restrictions, and slide image serving through the live V2 API.
- [ ] Benchmark multimodal fusion on labeled meetings and lectures, including audio, transcript, and transcript-plus-slide conditions.
- [x] Train, benchmark and integrate experimental custom ASR. See [the ASR model card](ASR.md).
- [ ] Add trained custom diarization, language ID, translation, OCR, extraction, abstractive summaries, and generative QA.
- [x] Reuse V1 ingestion, processing, exports, and the responsive interface in V2. Add a browser regression for the shared controls and custom evidence tab.
- [ ] Expand browser and security coverage for all workflows and model configurations.
- [ ] Establish parity on a larger independent corpus before promoting a custom model as a V1 replacement.

V2 includes project-trained evidence retrieval and an experimental custom speech recognizer. [Custom ASR, training results and execution instructions](ASR.md) The retrieval experiment and functional checks do not establish production readiness.
