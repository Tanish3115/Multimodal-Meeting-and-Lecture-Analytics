# Actual data acquired

## QMSum

Source: https://github.com/Yale-LILY/QMSum

The local bounded subset contains four meetings from each official combined JSONL
split: **30 training, 23 validation, 28 test query/summary examples**. Acquisition
records the exact upstream Git revision in data/datasets/qmsum-provenance.json.
The files omit original meeting filenames, so a normalized full-transcript SHA256
fingerprint is the recorded grouping key. Fingerprints are checked for cross-split
overlap; examples are globally deduplicated. Official source annotations, queries
and relevant transcript spans are preserved. Sampling order uses seed 42.

The executed LoRA experiment used 16/2/2 examples, not the entire acquired subset.
The repository is MIT-licensed; underlying AMI, ICSI and committee material retains
its source conditions. Keep original provenance with derived research data.

## AMI

Source: https://huggingface.co/datasets/edinburghcstr/ami

One genuine public audio segment was acquired using the dataset viewer's bounded
audio asset: ihm/test row 192, meeting EN2002a, speaker MEE071. It is 5.05 seconds,
from original source times 1452.09–1457.14. The original transcript and checksum
are in data/datasets/speech-test.jsonl. License: CC-BY-4.0; attribute the AMI corpus
and University of Edinburgh CSTR. The waveform is used for ASR evaluation and
local end-to-end tests, not training.

## Unavailable or excluded

FLEURS English, Kannada and Hindi test metadata requests each returned HTTP 500
from the dataset viewer. No FLEURS audio was acquired; multilingual ASR benchmark
scores are not claimed. Failures are recorded in speech-provenance.json.

MeetingBank and the examined DialogSum mirror have noncommercial/share-alike
conditions and were not acquired. Vistaar, SAMSum, BPCC and IN22 were not acquired
or used. No human-validated custom extraction dataset exists yet; synthetic test
fixtures are not treated as ground truth or benchmark data.

Caches, datasets, private recordings and checkpoints are ignored by source control.
The application never automatically trains on user recordings.
