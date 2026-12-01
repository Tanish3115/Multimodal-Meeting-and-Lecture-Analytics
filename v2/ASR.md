# Custom speech recognition in V2

The English candidate is a 321,120-parameter Conformer-CTC initialized with random weights and trained locally with PyTorch. Open **New recording → Transcription engine → Experimental English Conformer** to test it, or use **Processing options → Transcribe again** in a recording. Both paths persist the engine and checkpoint SHA-256. V2 only offers the deployed primary engine when an administrator has promoted a passing checkpoint. All measured candidates failed. Whisper Base is available by explicit selection. V1 uses its existing Whisper workflow.

## Running and administering

Run these commands from the Meeting_Analysis root. The Studio credential command prompts privately for a local passphrase and stores its hash. Administrators can alternatively supply the environment variable `RESONANCE_STUDIO_TOKEN`.

```powershell
.\.venv\Scripts\python.exe -m v2.speech_studio
.\.venv\Scripts\python.exe v1/scripts/run.py --v2
```

[Local workspace](http://127.0.0.1:8019/workspace/) · [Administrator Training Studio](http://127.0.0.1:8019/training)

The Studio shows prepared datasets, CPU and memory, training configuration, epoch metrics, validation audio and decoded text, benchmark scores, and checkpoint history. Start a named experiment in a separate process. Pause and stop take effect after the next saved epoch. Resume restores its optimizer and scheduler. A sealed benchmark binds the promotion decision to a specific digest. Rollback requires a previously promoted version. Review saved errors in `runs/<run>/process.log`. Explicit approval of corrected segments records the source ID, revision, timestamps and edited text for future curation. The trainer reads only the manifest supplied for the experiment.

## Model and dataset card

Each frame contains 80 log-Mel features from mono 16 kHz audio. Two stride-two convolutions feed three 64-dimensional Conformer blocks with four attention heads, sinusoidal positions, two feed-forward modules and depthwise convolutions. SentencePiece learns the vocabulary from the selected training transcripts. CTC trains the mapping from audio to text. The deployed decoder implementation uses greedy CTC with aligned word timestamps, contextual chunk overlap and a central output region. Prefix beam search is available programmatically. Sentence-final punctuation uses a silence heuristic. Casing beyond the initial letter and overlapping speech remain limitations.

| Experiment | Actual training inputs | Outcome |
| --- | --- | --- |
| Pipeline overfit | 2 short Mini LibriSpeech utterances | Training WER reached 0 at epoch 4 |
| Foundational and augmentation ablation | 128 utterances, same split and seed | Augmented and unaugmented runs both reached 100% validation WER through the eight matched epochs. The unaugmented run resumed from disk |
| English candidate | 512 Mini LibriSpeech utterances, 32-piece tokenizer | 14 epochs. Best clean validation WER 95.4% |
| Meeting adaptation | 64 English replay clips and 20 AMI training clips | Initialized from a project checkpoint. The English parent won the common clean/meeting validation comparison |
| Multilingual adaptation | 16 English and 8 each Hindi, Kannada and Tamil training utterances | Native-script tokenizer and balanced sampling. Held-out WER was 100% in each of the three Indian languages |

The English dataset contains 1,473 train, 26 validation and 20 test utterances with speaker and source-book grouping. AMI contains 20 utterances in each official split. FLEURS contributes 8 per language per official split. The project checks known speaker, document, recording and file identities across splits. FLEURS withholds individual speaker identity, so speaker separation relies on its publisher-defined splits. Campus and user recordings supplied no training data. Data manifests and compressed audio are under `data/asr`. Training outputs and checkpoints are under `runs/asr-*`, outside version control.

Mini LibriSpeech and AMI are CC BY 4.0. FLEURS is CC BY 4.0. The long-form TED evaluation uses one public reassembly of a TED-LIUM test talk. The source importer also supports a locally authorized TED-LIUM STM/SPH release, Common Voice TSVs, and speaker/document-labelled segment manifests for GigaSpeech or Vistaar. GigaSpeech and Common Voice require publisher access. Vistaar components have their own data terms. Those three sources did not contribute to these runs. [Mini LibriSpeech](https://openslr.org/31/) · [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) · [FLEURS](https://huggingface.co/datasets/google/fleurs) · [Long-form TED source](https://huggingface.co/datasets/distil-whisper/tedlium-long-form)

## Measured accuracy

WER counts word substitutions, insertions and deletions relative to reference word count. Lower is better. Each system used the same test audio and normalization. These bounded splits have limited speaker and meeting diversity.

| Recognizer | Clean English WER | AMI meeting WER |
| --- | ---: | ---: |
| Project Conformer | 97.4% | 98.9% |
| Frozen Whisper Tiny | 6.6% | 28.7% |
| Frozen Whisper Base | 6.8% | 30.4% |
| Frozen Whisper Small | 6.8% | 27.1% |
| Frozen Wav2Vec2 Base 960h | 1.3% | 44.8% |

The Conformer produced short fragments and substitutions, including “B wort then des” for “Yeah we're gonna meet up”. On a separate 20.8-minute TED talk it reached 95.4% WER. Full per-utterance predictions, edit counts, CER, latency, real-time factor and process memory appear in `runs/asr-characters/benchmark.json`. Long-talk results are in `lecture.json`. Synthetic 10 dB noise and native-script tests have separate results. The release gate requires clean and meeting WER at most 35%, within five absolute points of Whisper Base, real-time factor at most one and minimum domain coverage. No candidate qualified. Broader meeting, accent, classroom and code-switch coverage, measured overlap handling and reliable transcription remain outstanding.

The 8-core laptop had 13.79 GiB total RAM and about 2.9 GiB available at initial inspection. PyTorch 2.15 CPU trained the models using FP32. The selected run spent 513 seconds inside training epochs. Four-second ONNX windows on six real clips took median 4.83 ms on CPU and 1.85 ms using DirectML on the Radeon 780M. CPU matched PyTorch at every greedy frame. DirectML matched about 60.2%, including with optimizations disabled. The application uses validated CPU execution for this experiment. These are encoder timings. FP16 checkpoint storage reduced size from 1,686,603 to 1,047,747 bytes with the same measured validation WER after loading in FP32. Separate validation clips reduced the word-confidence Brier score from 0.200 to 0.081 using isotonic calibration. See `diagnostics.json`, `acceleration.json` and `curves.svg` beside the selected checkpoint.

## Reproduction

Use a fresh output directory per experiment. Keep final test scores sealed during tuning. The commands below address the local Python environment as `python` after activation.

```powershell
.\.venv\Scripts\Activate.ps1
python -m v2.speech_data
python -m v2.speech_sources ami --count 20
python -m v2.speech_sources fleurs --count 8 --config hi_in
python -m v2.speech_sources fleurs --count 8 --config kn_in
python -m v2.speech_sources fleurs --count 8 --config ta_in
python -m v2.speech_train --output runs/asr-reproduce --limit 512 --validation 16 --vocab 32 --lr 0.001 --batch 4 --accum 1 --epochs 16 --patience 6
python -m v2.speech_baselines tiny small wav2vec2 --max-mb 930
python -m v2.speech_eval --run runs/asr-reproduce --models custom whisper_base tiny small wav2vec2
python -m v2.speech_diagnostics --run runs/asr-reproduce
python -m v2.speech_verify
python -m v2.speech_verify --lecture
```

For adaptation, use `python -m v2.speech_select mix --help` to combine manifests and `--init runs/asr-characters/best.pt` to initialize from project weights. For a GPU server, copy the repository and authorized manifests with their associated audio, install a CUDA-enabled PyTorch build compatible with its driver and the project dependencies, then run the training command. Example for a provisioned GPU:

```sh
python -m v2.speech_train --preset standard --limit 0 --batch 8 --accum 4 --vocab 1024 --augment --epochs 40 --output runs/asr-gpu
```

`--limit 0` uses every training row in the specified manifest. Add `--resume` to the same command to restore the last epoch. The trainer enables BF16 mixed precision on supported CUDA devices. Fit and evaluate a new candidate on a newly sealed independent corpus before promotion. No remote GPU run or paid inference was used for the reported experiments.
