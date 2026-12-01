"""Matched local ASR benchmark. Use a frozen candidate after validation selection."""
import argparse
import gc
import io
import json
import statistics
import threading
import time
from pathlib import Path

import jiwer
import numpy as np
import psutil
import soundfile as sf
import torch

from ml.evaluation import normalize_asr
from ml.runtime import model_entry
from v2.speech_baselines import CACHE,SOURCES
from v2.speech_data import DATA, save
from v2.speech_infer import digest, load, recognize
from v2.speech_train import DEFAULT, audit, subset

GATE=dict(max_wer=.35,max_gap=.05,min_clips=20,min_speakers=2,min_documents=2,max_rtf=1.)


def stats(rows):
    refs=[normalize_asr(x["reference"]) for x in rows]
    preds=[normalize_asr(x["prediction"]) for x in rows]
    result=jiwer.process_words(refs,preds)
    n=sum(len(r.split()) for r in refs)
    return dict(wer=result.wer,cer=jiwer.cer(refs,preds),substitutions=result.substitutions/n,
                insertions=result.insertions/n,deletions=result.deletions/n,
                rtf=sum(r["latency"] for r in rows)/sum(r["duration"] for r in rows),
                median_latency_seconds=statistics.median(r["latency"] for r in rows),samples=len(rows),examples=rows)


def corpus(limit):
    groups={}
    for name,manifest in [("clean",DATA/"manifest.json"),("meeting",DATA/"ami-ihm/manifest.json")]:
        rows=json.loads(manifest.read_text(encoding="utf-8"))
        audit(rows)
        groups[name]=[{**r,"file":manifest.parent/r["path"]} for r in subset(rows,"test",limit,42)]
    groups["clean_noise_10db"]=groups["clean"][:5]
    for config in ("hi_in","ta_in","kn_in"):
        manifest=DATA/("fleurs-"+config)/"manifest.json"
        if manifest.exists():
            groups[config]=[{**r,"file":manifest.parent/r["path"]} for r in subset(json.loads(manifest.read_text(encoding="utf-8")),"test",limit,42)]
    return groups


def recognizer(name,run):
    if name=="custom":
        model,tok,_=load(run/"best.pt")
        def predict(x,lang):
            stream=io.BytesIO()
            sf.write(stream,x,16000,format="WAV",subtype="FLOAT")
            stream.seek(0)
            seg,_=recognize(stream,model,tok)
            return " ".join(r["raw_text"] for r in seg)
        return predict,digest(run/"best.pt")
    if name=="wav2vec2":
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        folder=CACHE/name
        processor=AutoProcessor.from_pretrained(folder,local_files_only=True)
        model=Wav2Vec2ForCTC.from_pretrained(folder,local_files_only=True).eval()
        def predict(x,lang):
            inp=processor(x,sampling_rate=16000,return_tensors="pt")
            return processor.batch_decode(model(**inp).logits.argmax(-1))[0]
        return predict,SOURCES[name][1]
    from faster_whisper import WhisperModel
    entry=model_entry("asr") if name=="whisper_base" else {"path":str(CACHE/name),"revision":SOURCES[name][1]}
    model=WhisperModel(str(entry["path"]),device="cpu",compute_type="int8",cpu_threads=3,local_files_only=True)
    def predict(x,lang):
        seg,_=model.transcribe(x,language=lang,beam_size=5,condition_on_previous_text=False)
        return " ".join(s.text for s in seg)
    return predict,entry["revision"]


@torch.inference_mode()
def compare(run,limit,names):
    torch.set_num_threads(3)
    groups=corpus(limit)
    # Read-only score cache tied to the exact test IDs and checkpoint identity.
    signature={k:[r["id"] for r in rows] for k,rows in groups.items()}
    target=run/"benchmark.json"
    report=json.loads(target.read_text(encoding="utf-8")) if target.exists() else dict(
        checkpoint_sha256=digest(run/"best.pt"),gate=GATE,test_ids=signature,domains={},origins={},resources={},
        size_bytes=(run/"best.pt").stat().st_size,passed=False)
    if report["checkpoint_sha256"]!=digest(run/"best.pt") or report["test_ids"]!=signature:
        raise ValueError("Existing sealed comparison uses other weights or test IDs")
    for name in names:
        if name in report["origins"]:continue
        if name in SOURCES and not (CACHE/name/"origin.json").is_file():raise ValueError(f"Frozen benchmark unavailable: {name}")
        stop=threading.Event()
        peaks=[psutil.Process().memory_info().rss]
        def monitor():
            proc=psutil.Process()
            while not stop.wait(.05): peaks[0]=max(peaks[0],proc.memory_info().rss)
        sampler=threading.Thread(target=monitor,daemon=True);sampler.start()
        try:
            predict,revision=recognizer(name,run)
            for domain,items in groups.items():
                results=[]
                for i,r in enumerate(items):
                    x,sr=sf.read(r["file"],dtype="float32")
                    if sr!=16000:raise ValueError("Invalid evaluation rate")
                    if domain=="clean_noise_10db":
                        rng=np.random.default_rng(i+26)
                        x=x+rng.normal(0,np.sqrt(np.mean(x*x)/10),len(x)).astype("float32")
                    started=time.perf_counter()
                    txt=predict(x,r["language"])
                    results.append(dict(id=r["id"],reference=r["text"],prediction=txt,
                        duration=len(x)/sr,latency=time.perf_counter()-started))
                metrics=stats(results)
                report["domains"].setdefault(domain,{})[name]=metrics
                print(name,domain,"WER",round(metrics["wer"],3),"CER",round(metrics["cer"],3),flush=True)
            del predict
            gc.collect()
        finally:
            stop.set();sampler.join()
        report["origins"][name]=revision
        report["resources"][name]={"sampled_process_peak_mib":peaks[0]/2**20}
        save(target,report)
    def passed(domain):
        results=report["domains"][domain]
        if "whisper_base" not in results or "custom" not in results:return False
        c=results["custom"]; rows=groups[domain]
        return (c["samples"]>=GATE["min_clips"] and c["wer"]<=GATE["max_wer"] and c["rtf"]<=GATE["max_rtf"]
                and len({r["speaker"] for r in rows})>=GATE["min_speakers"]
                and len({r.get("meeting") or r.get("book") for r in rows})>=GATE["min_documents"]
                and c["wer"]<=results["whisper_base"]["wer"]+GATE["max_gap"])
    report["passed"]=all(passed(d) for d in ("clean","meeting"))
    save(target,report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=DEFAULT)
    p.add_argument("--limit",type=int,default=20)
    p.add_argument("--models",nargs="+",choices=["custom","whisper_base",*SOURCES],default=["custom","whisper_base"])
    a=p.parse_args();compare(a.run,a.limit,a.models)
