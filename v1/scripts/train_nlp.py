"""Bounded, reproducible supervised LoRA optimization on actual QMSum labels."""
import argparse
import hashlib
import importlib.metadata
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.acquire_models import atomic_json


def load_rows(path, limit):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No examples in {path}")
    return rows[:limit]


def train(args):
    import numpy as np
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from backend.app.db import Evaluation, ModelVersion, SessionLocal, TrainingRun
    from ml.evaluation import rouge
    from ml.runtime import model_entry, resource_lock, torch_setup

    train_rows = load_rows(args.train, args.max_train)
    validation = load_rows(args.validation, args.max_validation)
    test_rows = load_rows(args.test, args.max_test)
    groups = [{row["meeting_id"] for row in rows} for rows in [train_rows, validation, test_rows]]
    if any(groups[i] & groups[j] for i, j in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("Meeting leakage detected")
    hashes = [{hashlib.sha256((r["input"] + r["output"]).encode()).hexdigest() for r in rows}
              for rows in [train_rows, validation, test_rows]]
    if any(hashes[i] & hashes[j] for i, j in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("Duplicate source/target examples across splits")
    args.output.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "train": str(args.train), "validation": str(args.validation), "test": str(args.test),
              "output": str(args.output), "model": "google/flan-t5-small", "method": "LoRA supervised seq2seq",
              "source_meeting_ids": {key: sorted(group) for key, group in zip(["train", "validation", "test"], groups)},
              "versions": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "peft"]}}
    atomic_json(args.output / "config.json", config)
    run_id = args.output.name
    with SessionLocal() as db:
        if db.get(TrainingRun, run_id):
            raise ValueError("This run ID already exists; choose a new output directory.")
        db.add(TrainingRun(id=run_id, status="running", model=config["model"], dataset="QMSum", config=config))
        db.commit()
    start = time.perf_counter()
    try:
        with resource_lock():
            torch_setup()
            random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
            entry = model_entry("training")
            tokenizer = AutoTokenizer.from_pretrained(entry["path"], local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(entry["path"], local_files_only=True).to("cpu")
            def source(row):
                return row["instruction"] + "\nQuestion: " + row["question"] + "\nMeeting excerpt: " + row["input"]
            def tensors(row):
                inputs = tokenizer(source(row), return_tensors="pt", truncation=True, max_length=args.max_length)
                labels = tokenizer(text_target=row["output"], return_tensors="pt", truncation=True, max_length=128).input_ids
                return inputs, labels
            def predict(rows):
                model.eval()
                predictions = []
                with torch.inference_mode():
                    for record in rows:
                        inp, _ = tensors(record)
                        result = model.generate(**inp, max_new_tokens=96, do_sample=False, num_beams=2)
                        predictions.append(tokenizer.decode(result[0], skip_special_tokens=True))
                return predictions
            baseline_validation = predict(validation)
            baseline_test = predict(test_rows)
            model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=16,
                                                   lora_dropout=0.05, target_modules=["q", "v"]))
            trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
            before = {n: p.detach().clone() for n, p in trainable.items()}
            optimizer = torch.optim.AdamW(trainable.values(), lr=args.learning_rate, weight_decay=0.01)
            steps = max(1, (len(train_rows) + args.accumulation - 1) // args.accumulation * args.epochs)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.1, 1 - step / steps))
            log, optimizer_steps, best_loss, best_epoch = [], 0, float("inf"), 0
            for epoch in range(args.epochs):
                model.train()
                shuffled = list(train_rows)
                random.Random(args.seed + epoch).shuffle(shuffled)
                total_loss = 0
                optimizer.zero_grad()
                for index, record in enumerate(shuffled):
                    inputs, labels = tensors(record)
                    loss = model(**inputs, labels=labels).loss
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite training loss")
                    total_loss += loss.item()
                    (loss / args.accumulation).backward()
                    if (index + 1) % args.accumulation == 0 or index + 1 == len(shuffled):
                        torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0)
                        optimizer.step(); scheduler.step(); optimizer.zero_grad()
                        optimizer_steps += 1
                model.eval()
                with torch.inference_mode():
                    losses = []
                    for record in validation:
                        inputs, labels = tensors(record)
                        losses.append(model(**inputs, labels=labels).loss.item())
                val_loss = sum(losses) / len(losses)
                log.append({"epoch": epoch + 1, "train_loss": total_loss / len(shuffled),
                            "validation_loss": val_loss, "optimizer_steps": optimizer_steps})
                print(json.dumps(log[-1]), flush=True)
                atomic_json(args.output / "history.json", log)
                if val_loss < best_loss:
                    best_loss, best_epoch = val_loss, epoch + 1
                    model.save_pretrained(args.output / "best", safe_serialization=True)
                    tokenizer.save_pretrained(args.output / "best")
                if epoch + 1 - best_epoch >= args.patience:
                    break
            changed = sum(float((p.detach() - before[n]).abs().sum()) for n, p in trainable.items())
            if optimizer_steps == 0 or changed == 0:
                raise ValueError("No parameter change detected; training is not successful")
            from peft import PeftModel
            # Reload the saved best adapter, rather than evaluating unsaved in-memory weights.
            model = model.unload()
            model = PeftModel.from_pretrained(model, args.output / "best", is_trainable=False)
            fine_validation = predict(validation)
            fine_test = predict(test_rows)
            val_ref, test_ref = [r["output"] for r in validation], [r["output"] for r in test_rows]
            baseline = rouge(test_ref, baseline_test)
            fine = rouge(test_ref, fine_test)
            result = {"baseline_test": baseline, "fine_tuned_test": fine,
                      "baseline_validation": rouge(val_ref, baseline_validation),
                      "fine_tuned_validation": rouge(val_ref, fine_validation), "history": log,
                      "train_samples": len(train_rows), "validation_samples": len(validation), "test_samples": len(test_rows),
                      "trainable_parameters": sum(p.numel() for p in trainable.values()),
                      "parameter_absolute_change": changed, "optimizer_steps": optimizer_steps,
                      "best_epoch": best_epoch, "seconds": time.perf_counter() - start,
                      "approved_for_inference": False,
                      "reason": "Bounded research experiment; no human factual-consistency review. Adapter is not promoted.",
                      "source_revision": entry["revision"],
                      "truncated_train_inputs": sum(len(tokenizer.encode(source(r))) > args.max_length for r in train_rows)}
            atomic_json(args.output / "evaluation.json", result)
            atomic_json(args.output / "best/evaluation.json", result)
            atomic_json(args.output / "predictions.json", {"test": [
                {"id": r["id"], "reference": r["output"], "baseline": base, "fine_tuned": tuned}
                for r, base, tuned in zip(test_rows, baseline_test, fine_test)]})
            with SessionLocal() as db:
                run = db.get(TrainingRun, run_id)
                run.status, run.metrics, run.checkpoint = "completed", result, str((args.output / "best").resolve())
                db.add(ModelVersion(id=run_id, task="research_qa", base_model=entry["repo"], checkpoint=run.checkpoint,
                                    metrics=result, provenance={"dataset": "QMSum", "revision": train_rows[0]["source_revision"]}))
                for label, metrics in [("pretrained", baseline), ("fine_tuned", fine)]:
                    db.add(Evaluation(id=run_id + "-" + label, task="query_summary", model=entry["repo"] + "/" + label,
                                      dataset="QMSum official test (bounded subset)", metrics={**metrics, "samples": len(test_rows)},
                                      details={"run_id": run_id, "human_review": False}))
                db.commit()
            print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        with SessionLocal() as db:
            run = db.get(TrainingRun, run_id)
            run.status, run.metrics = "failed", {"error": str(exc), "seconds": time.perf_counter() - start}
            db.commit()
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=ROOT / "data/datasets/qmsum-train.jsonl")
    p.add_argument("--validation", type=Path, default=ROOT / "data/datasets/qmsum-validation.jsonl")
    p.add_argument("--test", type=Path, default=ROOT / "data/datasets/qmsum-test.jsonl")
    p.add_argument("--output", type=Path, default=ROOT / "runs/flan-qmsum-cpu-01")
    p.add_argument("--max-train", type=int, default=24)
    p.add_argument("--max-validation", type=int, default=4)
    p.add_argument("--max-test", type=int, default=4)
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not 1 <= args.max_train <= 1000 or not 1 <= args.epochs <= 10 or not 32 <= args.max_length <= 1024:
        p.error("Bounded local run limits: 1–1000 examples, 1–10 epochs, 32–1024 input tokens")
    train(args)

