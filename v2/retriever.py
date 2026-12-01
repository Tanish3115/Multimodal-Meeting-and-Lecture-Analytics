"""Random-initialized evidence retriever with resumable CPU training."""

import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
BUCKETS = 8192
WIDTH = 64
TOKENS = 96
GATE = 0.95


def terms(text):
    return re.findall(r"[^\W_]+", text.casefold())


def encode(text):
    ids = [
        1 + int.from_bytes(hashlib.blake2s(word.encode(), digest_size=4).digest(), "little") % (BUCKETS - 1)
        for word in terms(text)[:TOKENS]
    ]
    return ids + [0] * (TOKENS - len(ids))


class Retriever(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(BUCKETS, WIDTH, padding_idx=0)
        self.query = nn.Linear(WIDTH, WIDTH)
        self.passage = nn.Linear(WIDTH, WIDTH)

    def forward(self, ids, query=False):
        pooled = self.embedding(ids).sum(dim=1) / ids.ne(0).sum(dim=1, keepdim=True).clamp_min(1)
        projection = self.query if query else self.passage
        return F.normalize(projection(pooled), dim=-1)


def windows(turns, size=4):
    return [(i, min(i + size, len(turns)), " ".join(turns[i:i + size]))
            for i in range(0, len(turns), size)]


def meetings(directory, split):
    with (directory / f"qmsum-{split}-meetings.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            yield row


def inventory(directory):
    seen = set()
    result = {}
    for split in ("train", "validation", "test"):
        digest = hashlib.sha256()
        ids = set()
        with (directory / f"qmsum-{split}-meetings.jsonl").open("rb") as source:
            for line in source:
                digest.update(line)
                row = json.loads(line)
                content = "\n".join(" ".join(t["content"].casefold().split())
                                    for t in row["meeting_transcripts"])
                fingerprint = hashlib.sha256(content.encode()).hexdigest()
                if fingerprint in seen:
                    raise ValueError(f"Repeated transcript in {split}: {row['meeting_id']}")
                seen.add(fingerprint)
                ids.add(row["meeting_id"])
        if not ids:
            raise ValueError(f"Empty {split} split")
        result[split] = {"meetings": len(ids), "sha256": digest.hexdigest()}
    return result


def examples(directory, split):
    for row in meetings(directory, split):
        passages = windows([turn["content"] for turn in row["meeting_transcripts"]])
        queries = []
        for item in row["specific_query_list"]:
            spans = item.get("relevant_text_span") or []
            positives = {i for i, (start, end, _) in enumerate(passages)
                         if any(start <= int(hi) and end > int(lo) for lo, hi in spans)}
            if positives and len(positives) < len(passages) and item["query"].strip():
                queries.append((item["query"], positives))
        if queries:
            yield row["meeting_id"], [text for _, _, text in passages], queries


def lexical(query, passage_terms):
    return len(query & passage_terms)


def training_batches(directory, seed):
    rng = random.Random(seed)
    for _, passages, queries in examples(directory, "train"):
        passage_terms = [set(terms(text)) for text in passages]
        for query, positives in queries:
            query_terms = set(terms(query))
            negatives = sorted(set(range(len(passages))) - positives,
                               key=lambda i: (-lexical(query_terms, passage_terms[i]), i))
            positive = rng.choice(sorted(positives))
            hard = negatives[:3]
            remaining = negatives[3:]
            sampled = rng.sample(remaining, min(3, len(remaining)))
            yield torch.tensor([encode(query)]), torch.tensor(
                [encode(passages[i]) for i in [positive, *hard, *sampled]]
            )


@torch.inference_mode()
def score(directory, split, model, baseline=None, excluded=()):
    results = {}
    for meeting_id, passages, queries in examples(directory, split):
        if meeting_id in excluded:
            continue
        started = time.perf_counter()
        sets = [set(terms(text)) for text in passages]
        vectors = model(torch.tensor([encode(text) for text in passages]))
        external = baseline(passages + [q for q, _ in queries]) if baseline else None
        result = []
        for i, (query, relevant) in enumerate(queries):
            scores = {
                "custom": (vectors @ model(torch.tensor([encode(query)]), query=True)[0]).tolist(),
                "lexical": [lexical(set(terms(query)), entry) for entry in sets],
            }
            if external is not None:
                scores["minilm"] = (external[:len(passages)] @ external[len(passages) + i]).tolist()
            metrics = {}
            for name, values in scores.items():
                top = sorted(range(len(values)), key=lambda j: (-values[j], j))[:10]
                dcg = sum(1 / math.log2(rank + 2) for rank, j in enumerate(top) if j in relevant)
                ideal = sum(1 / math.log2(rank + 2) for rank in range(min(10, len(relevant))))
                metrics[name] = {"recall_at_10": len(relevant.intersection(top)) / len(relevant),
                                 "ndcg_at_10": dcg / ideal,
                                 "top_turn_windows": top}
            result.append({"query_index": i, "relevant_windows": sorted(relevant), "metrics": metrics})
        results[meeting_id] = {"results": result, "seconds_including_all_methods": time.perf_counter() - started}
    if not results:
        raise ValueError(f"No labeled examples in {split}")
    return results


def aggregate(results):
    groups = [[item["metrics"] for item in meeting["results"]] for meeting in results.values()]
    return {method: {metric: sum(sum(q[method][metric] for q in meeting) / len(meeting)
                                 for meeting in groups) / len(groups)
                     for metric in ("recall_at_10", "ndcg_at_10")}
            for method in groups[0][0]}


def intervals(results):
    rng = random.Random(42)
    meeting_metrics = [aggregate({key: value}) for key, value in results.items()]
    samples = [rng.choices(meeting_metrics, k=len(meeting_metrics)) for _ in range(1000)]
    return {
        method: {
            metric: [
                sorted(sum(meeting[method][metric] for meeting in sample) / len(sample)
                       for sample in samples)[index]
                for index in (24, 974)
            ] for metric in values
        } for method, values in meeting_metrics[0].items()
    }


def write_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != "hashed-dual-encoder-v1":
        raise ValueError("Incompatible V2 retriever checkpoint")
    model = Retriever()
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint


def train(args):
    lineage = inventory(args.data)
    run = args.output
    run.mkdir(parents=True, exist_ok=True)
    latest = run / "latest.pt"
    if latest.exists() != args.resume:
        raise ValueError("Use --resume with an existing run, or select a fresh output path")
    configuration = {"seed": args.seed, "lr": args.lr, "ssl_weight": args.ssl_weight,
                     "patience": args.patience, "amp": args.amp}
    torch.manual_seed(args.seed)
    model = Retriever()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=1)
    history = []
    best, stale = -1.0, 0
    if args.resume:
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        if checkpoint["data"] != lineage or checkpoint["configuration"] != configuration:
            raise ValueError("Resume requires identical data and configuration")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history, best, stale = checkpoint["history"], checkpoint["best"], checkpoint["stale"]
        if stale >= args.patience:
            raise ValueError("This run stopped early. Start a fresh run to change patience.")
    for epoch in range(len(history), args.epochs):
        torch.manual_seed(args.seed + epoch)
        model.train()
        losses = []
        ssl_losses = []
        for query, passages in training_batches(args.data, args.seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.amp):
                doc = model(passages)
                query_vector = model(query, query=True)
                labels = torch.zeros(1, dtype=torch.long)
                supervised = F.cross_entropy(query_vector @ doc.T * 12, labels)
                # Each observed passage is its own label after independently masking token positions.
                masked = passages.masked_fill(torch.rand(passages.shape) < .25, 0)
                ssl = F.cross_entropy(model(masked) @ doc.T * 12, torch.arange(len(doc)))
                loss = supervised + args.ssl_weight * ssl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
            ssl_losses.append(ssl.item())
        if not losses:
            raise ValueError("No trainable query and passage pairs")
        validation = aggregate(score(args.data, "validation", model.eval()))["custom"]
        metric = validation["ndcg_at_10"]
        scheduler.step(metric)
        history.append({"epoch": epoch + 1, "loss": sum(losses) / len(losses),
                        "self_supervised_loss": sum(ssl_losses) / len(ssl_losses),
                        "updates": len(losses), "validation": validation})
        improved = metric > best
        stale = 0 if improved else stale + 1
        best = max(best, metric)
        payload = {"architecture": "hashed-dual-encoder-v1", "provenance": "random_init_with_auxiliary_ssl",
                   "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "history": history, "best": best,
                   "stale": stale, "data": lineage, "configuration": configuration}
        if improved:
            write_checkpoint(run / "best.pt", payload)
        write_checkpoint(latest, payload)
        print(json.dumps(history[-1]), flush=True)
        if stale >= args.patience:
            break


def evaluate(args):
    if args.report.exists():
        raise ValueError("Select a new report path to preserve prior test results")
    model, checkpoint = load_model(args.checkpoint)
    lineage = inventory(args.data)
    if checkpoint["data"] != lineage:
        raise ValueError("Evaluation corpus differs from the recorded training protocol")
    baseline = None
    baseline_provenance = None
    if args.minilm:
        from v2.reference import MiniLM
        baseline = MiniLM()
        baseline_provenance = baseline.provenance
    excluded = ({row["meeting_id"] for row in meetings(args.exclude_test, "test")}
                if args.exclude_test else set())
    results = score(args.data, "test", model, baseline, excluded)
    metrics = aggregate(results)
    passed = (all(metrics["custom"][key] >= GATE * metrics["minilm"][key]
                  for key in ("recall_at_10", "ndcg_at_10")) if baseline else None)
    report = {"data": lineage, "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "provenance": checkpoint["provenance"], "baseline": baseline_provenance,
              "relative_gate": GATE, "passed": passed, "metrics": metrics,
              "meeting_bootstrap_95": intervals(results), "excluded_prior_test_ids": sorted(excluded),
              "test_meetings": len(results), "query_count": sum(len(m["results"]) for m in results.values()),
              "meetings": results}
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "meetings"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/datasets")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--epochs", type=int, default=6)
    train_parser.add_argument("--patience", type=int, default=3)
    train_parser.add_argument("--seed", type=int, default=31)
    train_parser.add_argument("--lr", type=float, default=.003)
    train_parser.add_argument("--ssl-weight", type=float, default=.25)
    train_parser.add_argument("--resume", action="store_true")
    train_parser.add_argument("--amp", action="store_true", help="Opt in to CPU bfloat16 autocast")
    eval_parser = commands.add_parser("evaluate")
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--report", type=Path, required=True)
    eval_parser.add_argument("--minilm", action="store_true")
    eval_parser.add_argument("--exclude-test", type=Path, help="Exclude test meetings from a previously inspected corpus")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "train":
        if args.epochs < 1 or args.patience < 1 or args.lr <= 0 or args.ssl_weight < 0:
            parser.error("Training hyperparameters are out of range")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
