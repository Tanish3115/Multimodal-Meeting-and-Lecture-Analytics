"""Acquire bounded public examples, preserving official splits and source identifiers."""
import argparse
import hashlib
import json
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.acquire_models import atomic_json, download


def normalized(text):
    return " ".join(str(text).split())


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def qmsum(output, max_meetings=8, seed=42, max_bytes=80 * 2**20):
    # Resolve the source revision before reading any data; no mutable-main training manifest.
    with urllib.request.urlopen("https://api.github.com/repos/Yale-LILY/QMSum/commits/main", timeout=30) as response:
        revision = json.load(response)["sha"]
    base = f"https://raw.githubusercontent.com/Yale-LILY/QMSum/{revision}/data/ALL/jsonl/"
    seen_meetings, seen_examples, report = {}, set(), {}
    budget = max_bytes
    for split, filename in [("train", "train.jsonl"), ("validation", "val.jsonl"), ("test", "test.jsonl")]:
        records, meetings = [], []
        consumed = 0
        with urllib.request.urlopen(base + filename, timeout=60) as source:
            for raw in source:
                consumed += len(raw)
                if consumed > budget:
                    raise ValueError("QMSum download budget exceeded")
                item = json.loads(raw)
                transcript_key = "\n".join(normalized(t.get("content", "")) for t in item.get("meeting_transcripts", []))
                meeting_id = "qmsum-" + hashlib.sha256(transcript_key.encode()).hexdigest()[:24]
                item = {**item, "meeting_id": meeting_id, "source_id_method": "normalized full-transcript SHA256; official files omit meeting IDs"}
                if meeting_id in seen_meetings and seen_meetings[meeting_id] != split:
                    raise ValueError(f"Source meeting leaks across official splits: {meeting_id}")
                seen_meetings[meeting_id] = split
                transcripts = item.get("meeting_transcripts", [])
                if not transcripts:
                    continue
                meetings.append(item)
                queries = item.get("specific_query_list", [])
                for query in queries:
                    spans = query.get("relevant_text_span", [])
                    if not spans:
                        continue
                    indices = sorted({i for lo, hi in spans for i in range(int(lo), int(hi) + 1) if 0 <= i < len(transcripts)})
                    if not indices:
                        continue
                    content = "\n".join(f"[{i}] {transcripts[i].get('speaker', 'Speaker')}: " +
                                        normalized(transcripts[i]["content"]) for i in indices)
                    question, answer = normalized(query.get("query", "")), normalized(query.get("answer", ""))
                    if not question or not answer:
                        continue
                    digest = hashlib.sha256((content + question + answer).encode()).hexdigest()
                    if digest in seen_examples:
                        continue
                    seen_examples.add(digest)
                    records.append({"id": digest[:20], "meeting_id": meeting_id, "split": split,
                                    "source": "Yale-LILY/QMSum", "source_revision": revision,
                                    "license": "MIT repository; underlying AMI/ICSI/committee source conditions also apply",
                                    "instruction": "Answer the question using only the meeting excerpt.",
                                    "question": question, "input": content, "output": answer,
                                    "evidence_indices": indices, "annotation": "original QMSum human annotation",
                                    "selection": "query-relevant annotated spans; source token truncation logged by trainer"})
                if len(meetings) >= max_meetings:
                    break
        budget -= consumed
        # Reproducible order, meeting-level official splits; no random sentence leakage.
        random.Random(seed).shuffle(records)
        write_jsonl(output / f"qmsum-{split}.jsonl", records)
        write_jsonl(output / f"qmsum-{split}-meetings.jsonl", meetings)
        report[split] = {"meetings": len(meetings), "examples": len(records), "download_bytes": consumed,
                         "meeting_ids": [m["meeting_id"] for m in meetings]}
    atomic_json(output / "qmsum-provenance.json", {"dataset": "QMSum", "revision": revision, "seed": seed,
                "max_meetings_per_split": max_meetings, "splits": report,
                "leakage_check": "disjoint meeting IDs and globally deduplicated source/target examples"})
    print(json.dumps(report, indent=2))


def speech(output, languages, max_samples=2, max_duration=25):
    records = []
    failures = []
    sources = [("edinburghcstr/ami", "ihm", "test", 190)] + [("google/fleurs", lang, "test", 0) for lang in languages]
    for dataset, config, split, offset in sources:
        query = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                        "offset": offset, "length": 30})
        try:
            with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=60) as source:
                # Viewer metadata only, not a full audio shard; limit the response too.
                raw = source.read(4 * 2**20 + 1)
                if len(raw) > 4 * 2**20:
                    raise ValueError("Dataset metadata exceeded budget")
                rows = json.loads(raw)["rows"]
        except Exception as exc:
            failures.append({"dataset": dataset, "config": config, "error": str(exc)})
            print(f"Unavailable: {dataset}/{config}: {exc}", flush=True)
            continue
        selected = 0
        for wrapped in rows:
            row = wrapped["row"]
            text = row.get("text") or row.get("transcription")
            audio = row.get("audio")
            if not text or len(text.split()) < 8 or not audio:
                continue
            item = audio[0] if isinstance(audio, list) else audio
            src = item.get("src")
            if not src or not src.startswith("https://"):
                continue
            filename = f"{dataset.split('/')[-1]}-{config}-{split}-{wrapped['row_idx']}.wav"
            path = output / "speech" / filename
            info = download(src, path, 10 * 2**20)
            import soundfile as sf
            with sf.SoundFile(path) as f:
                duration = len(f) / f.samplerate
            if duration > max_duration:
                path.unlink()
                continue
            language = "en" if dataset.endswith("/ami") else config.split("_")[0]
            records.append({"id": filename, "path": str(path.resolve()), "text": normalized(text),
                            "language": language, "duration": duration, "dataset": dataset, "config": config,
                            "split": split, "row_index": wrapped["row_idx"], "license": "CC-BY-4.0",
                            "meeting_id": row.get("meeting_id"), "speaker_id": row.get("speaker_id"),
                            "sha256": info["sha256"], "source": "Hugging Face dataset viewer audio asset",
                            "source_begin_time": row.get("begin_time"), "source_end_time": row.get("end_time")})
            selected += 1
            if selected >= max_samples:
                break
        print(f"Acquired {selected} clips from {dataset}/{config}/{split}", flush=True)
    write_jsonl(output / "speech-test.jsonl", records)
    atomic_json(output / "speech-provenance.json", {"samples": len(records), "languages": languages,
                "max_duration": max_duration, "max_samples_per_source": max_samples,
                "unavailable_sources": failures, "usage": "held-out ASR evaluation and local end-to-end smoke tests, not training"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qmsum", action="store_true")
    parser.add_argument("--speech", action="store_true")
    parser.add_argument("--max-meetings", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=2)
    parser.add_argument("--max-duration", type=int, default=25)
    parser.add_argument("--languages", nargs="+", default=["en_us", "kn_in", "hi_in"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "data/datasets")
    args = parser.parse_args()
    if not 1 <= args.max_meetings <= 30 or not 1 <= args.max_samples <= 20 or not 1 <= args.max_duration <= 60:
        parser.error("Requested subset exceeds this bounded acquisition tool's limits")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.qmsum:
        qmsum(args.output, args.max_meetings, args.seed)
    if args.speech:
        speech(args.output, args.languages, args.max_samples, args.max_duration)

