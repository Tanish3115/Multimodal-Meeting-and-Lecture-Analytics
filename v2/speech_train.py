"""Bounded Conformer training with per-epoch recovery and sealed test IDs."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import jiwer
import numpy as np
import psutil
import sentencepiece as sp
import soundfile as sf
import torch
from filelock import FileLock
from torch.nn.utils.rnn import pad_sequence

from ml.evaluation import normalize_asr
from v2.speech_data import DATA, ROOT, save
from v2.speech_model import Conformer, PRESETS, decode, features

RUNS = ROOT / "runs"
DEFAULT = RUNS / "asr-foundation"


def atomic_weights(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def audit(rows):
    seen = {}
    ids = set()
    for r in rows:
        if r["id"] in ids or r["split"] not in {"train","validation","test"} or not r["text"].strip():
            raise ValueError("Duplicate ID, invalid split or empty transcript")
        ids.add(r["id"])
        for field in ("speaker", "book", "meeting", "sha256", "path"):
            val = r.get(field)
            if val:
                key = (field, val)
                if seen.setdefault(key, r["split"]) != r["split"]:
                    raise ValueError(f"Split leakage: {key}")


def subset(rows, split, limit, seed, overfit=False):
    result = sorted([r for r in rows if r["split"] == split], key=lambda r:r["id"])
    if overfit:
        result.sort(key=lambda r: r["duration"])
    else:
        random.Random(seed).shuffle(result)
    return result[:limit] if limit else result


def tokenizer_for(rows, output, vocab):
    text = [r["text"].casefold() for r in rows]
    import io
    buf = io.BytesIO()
    sp.SentencePieceTrainer.train(sentence_iterator=iter(text), model_writer=buf, model_type="unigram",
        vocab_size=vocab, hard_vocab_limit=False, character_coverage=1.0, pad_id=0, unk_id=1,
        bos_id=-1, eos_id=-1, shuffle_input_sentence=False, num_threads=1, minloglevel=2)
    proto = buf.getvalue()
    (output/"tokenizer.model").write_bytes(proto)
    return sp.SentencePieceProcessor(model_proto=proto)


def batch_items(rows, base, tokenizer, device, rng=None):
    values, targets = [], []
    for r in rows:
        wave, rate = sf.read(base / r["path"], dtype="float32")
        if rate != 16000 or wave.ndim != 1:
            raise ValueError(f"Expected 16 kHz mono: {r['id']}")
        f = features(wave, rng is not None, rng)
        target = tokenizer.encode(r["text"].casefold())
        if len(target) + sum(a==b for a,b in zip(target,target[1:])) > (len(f)+3)//4:
            raise ValueError(f"Infeasible CTC alignment: {r['id']}")
        values.append(f)
        targets.append(torch.tensor(target, dtype=torch.long))
    return (pad_sequence(values,batch_first=True).to(device),
            torch.tensor([len(x) for x in values],device=device),
            torch.cat(targets).to(device), torch.tensor([len(x) for x in targets]))


def step(model, batch, amp):
    data, lengths, target, target_lengths = batch
    with torch.autocast(device_type=data.device.type, enabled=amp, dtype=torch.bfloat16):
        probs, lengths = model(data, lengths)
    loss = torch.nn.functional.ctc_loss(probs.transpose(0,1), target, lengths.cpu(), target_lengths, blank=0)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite CTC loss")
    return loss, probs, lengths


@torch.inference_mode()
def measure(model, rows, base, tok, device, batch_size=4):
    model.eval()
    ref, hyp, losses = [], [], []
    for i in range(0,len(rows),batch_size):
        group = rows[i:i+batch_size]
        loss, probs, lengths = step(model,batch_items(group,base,tok,device),False)
        losses.extend([loss.item()]*len(group))
        ref.extend(normalize_asr(r["text"]) for r in group)
        hyp.extend(normalize_asr(decode(p[:n],tok)) for p,n in zip(probs,lengths.tolist()))
    detail = jiwer.process_words(ref,hyp)
    return dict(loss=float(np.mean(losses)), wer=detail.wer, cer=jiwer.cer(ref,hyp),
                substitutions=detail.substitutions, deletions=detail.deletions, insertions=detail.insertions,
                examples=[dict(id=r["id"],reference=a,prediction=b) for r,a,b in zip(rows,ref,hyp)])


def train(a):
    rows = json.loads(a.manifest.read_text(encoding="utf-8"))
    audit(rows)
    train_rows = subset(rows,"train",a.limit,a.seed,a.overfit)
    valid = subset(rows,"validation",a.validation,a.seed)
    if not train_rows or not valid:
        raise ValueError("Need separate train and validation data")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1,min(4,psutil.cpu_count(logical=False) or 1)))
    torch.manual_seed(a.seed)
    preset = a.preset or ("standard" if device.type=="cuda" and torch.cuda.get_device_properties(0).total_memory>=8*2**30 else "light")
    batch_size = a.batch or (8 if device.type=="cuda" else 4)
    accum = a.accum or max(1,8//batch_size)
    amp = device.type=="cuda" and torch.cuda.is_bf16_supported()
    config = dict(preset=preset, seed=a.seed, batch=batch_size, accum=accum, lr=a.lr, vocab=a.vocab,
                  augment=a.augment, overfit=a.overfit, manifest=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                  train_ids=[r["id"] for r in train_rows], validation_ids=[r["id"] for r in valid])
    if a.init:
        with a.init.open("rb") as f: config["initial_checkpoint_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    last = a.output/"last.pt"
    if a.resume and not last.exists(): raise ValueError("Missing last checkpoint")
    if not a.resume and (last.exists() or (a.output/"best.pt").exists()): raise ValueError("Use --resume or a new output directory")
    saved = torch.load(last,map_location="cpu",weights_only=True) if a.resume else None
    if saved and saved["config"] != config: raise ValueError("Data or training configuration changed")
    tok = sp.SentencePieceProcessor(model_proto=saved["tokenizer"]) if saved else tokenizer_for(train_rows,a.output,a.vocab)
    model = Conformer(len(tok),preset,dropout=0 if a.overfit else .1).to(device)
    if a.init and not saved:
        parent=torch.load(a.init,map_location="cpu",weights_only=True)
        if parent["provenance"]!="random_init_conformer_ctc" or parent["config"]["preset"]!=preset:
            raise ValueError("Expected a project-trained parent of matching architecture")
        old_tok=sp.SentencePieceProcessor(model_proto=parent["tokenizer"])
        old_weights=parent["model"]
        weights=model.state_dict()
        for key in weights:
            if key.startswith("head."):
                for i in range(len(tok)):
                    previous=old_tok.piece_to_id(tok.id_to_piece(i))
                    if old_tok.id_to_piece(previous)==tok.id_to_piece(i):weights[key][i].copy_(old_weights[key][previous])
            else: weights[key].copy_(old_weights[key])
        model.load_state_dict(weights)
    optim = torch.optim.AdamW(model.parameters(),lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(optim,lambda n:min((n+1)/6,1)*math.sqrt(100/max(100,n+1)))
    history, best, best_epoch = [], float("inf"), 0
    if saved:
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        history,best,best_epoch=saved["history"],saved["best"],saved["best_epoch"]
    loss_key = "train_probe" if a.overfit else "validation"
    for epoch in range(len(history)+1,a.epochs+1):
        rng = np.random.default_rng(a.seed+epoch)
        torch.manual_seed(a.seed+epoch)
        pool=train_rows
        if len({r["language"] for r in train_rows})>1:
            groups={lang:[r for r in train_rows if r["language"]==lang] for lang in {r["language"] for r in train_rows}}
            target=max(map(len,groups.values()))
            pool=[rows[int(i)] for lang,rows in sorted(groups.items()) for i in rng.choice(len(rows),target,replace=len(rows)<target)]
        ordering = sorted(pool,key=lambda r:r["duration"]*(.8+.4*rng.random()))
        batches = [ordering[i:i+batch_size] for i in range(0,len(ordering),batch_size)]
        rng.shuffle(batches)
        if a.overfit: batches *= 12
        started = time.perf_counter()
        model.train()
        losses = []
        for offset in range(0,len(batches),accum):
            window = batches[offset:offset+accum]
            microbatch = max(map(len, window))
            while True:
                optim.zero_grad(set_to_none=True)
                block_losses = []
                try:
                    for group in window:
                        for offset_in_group in range(0, len(group), microbatch):
                            part = group[offset_in_group:offset_in_group+microbatch]
                            b = batch_items(part,a.manifest.parent,tok,device,rng if a.augment else None)
                            loss = step(model,b,amp)[0]
                            (loss*(len(part)/len(group))/len(window)).backward()
                            block_losses.extend([loss.item()]*len(part))
                            del loss,b
                    losses.extend(block_losses)
                    break
                except torch.cuda.OutOfMemoryError:
                    if microbatch == 1: raise
                    microbatch = max(1, microbatch//2)
                optim.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            optim.step()
            sched.step()
        seconds = time.perf_counter()-started
        val = measure(model,valid,a.manifest.parent,tok,device)
        probe = measure(model,train_rows,a.manifest.parent,tok,device) if a.overfit else None
        score = (probe or val)["wer"]
        entry = dict(epoch=epoch, train_loss=float(np.mean(losses)),validation_loss=val["loss"],
                     wer=val["wer"],cer=val["cer"], train_seconds=seconds,lr=sched.get_last_lr()[0],
                     utterances_per_second=len(losses)/seconds,rss_mb=psutil.Process().memory_info().rss/2**20,
                     gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20 if amp or device.type=="cuda" else 0)
        if probe: entry["train_wer"]=probe["wer"]
        history.append(entry)
        improved = score < best or (score==best and val["loss"] <= min(h["validation_loss"] for h in history))
        if improved: best,best_epoch=score,epoch
        state = dict(model=model.state_dict(),tokenizer=tok.serialized_model_proto(), config=config,
                     provenance="random_init_conformer_ctc",parameters=sum(p.numel() for p in model.parameters()),
                     history=history,best=best,best_epoch=best_epoch,selection=loss_key, languages=sorted({r["language"] for r in train_rows}))
        if improved: atomic_weights(a.output/"best.pt",state)
        atomic_weights(last,{**state,"optimizer":optim.state_dict(),"scheduler":sched.state_dict()})
        save(a.output/"history.json",dict(device=str(device),parameters=state["parameters"],history=history,
                                         validation=val, train_probe=probe, config=config))
        print(f"epoch {epoch} train {entry['train_loss']:.3f} val WER {val['wer']:.3f} train probe {probe['wer'] if probe else '-'}",flush=True)
        if (a.output/"pause").exists() or (a.output/"stop").exists() or epoch-best_epoch>=a.patience or (a.overfit and score==0):
            break


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=DATA/"manifest.json")
    p.add_argument("--output",type=Path,default=DEFAULT)
    p.add_argument("--preset",choices=PRESETS)
    p.add_argument("--init",type=Path,help="Initialize from a project-trained checkpoint for domain adaptation")
    for name, default in [("epochs",12),("limit",128),("validation",16),("batch",0),("accum",0),("seed",42),("vocab",96),("patience",6)]:
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--lr",type=float,default=.002)
    for flag in ("resume","augment","overfit"):
        p.add_argument("--"+flag,action="store_true")
    a=p.parse_args()
    if min(a.epochs,a.validation,a.vocab,a.patience)<1 or min(a.limit,a.batch,a.accum)<0 or not 0<a.lr<=.1:
        p.error("Invalid training configuration")
    a.output.mkdir(parents=True,exist_ok=True)
    with FileLock(str(a.output/"training.lock"),timeout=0):
        train(a)

if __name__=="__main__": main()
