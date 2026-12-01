"""Local CTC inference using overlapping contexts and disjoint center regions."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import sentencepiece as sp
import soundfile as sf
import torch

from ml.runtime import resource_lock
from v2.speech_model import Conformer, decode, features
from v2.speech_train import DEFAULT, RUNS

DEPLOYMENT = RUNS / "asr-deployment.json"


def checkpoint(engine):
    if engine == "custom_experimental":
        override=os.getenv("RESONANCE_ASR_EXPERIMENT")
        if override: return Path(override)
        selection=RUNS/"asr-candidate.json"
        if not selection.is_file(): return DEFAULT/"best.pt"
        candidate=json.loads(selection.read_text(encoding="utf-8"))
        path=RUNS/candidate["run"]/"best.pt"
        if not path.resolve().is_relative_to(RUNS.resolve()) or not path.is_file() or digest(path)!=candidate["sha256"]:
            raise ValueError("Selected experimental checkpoint changed. Repeat validation selection.")
        return path
    if not DEPLOYMENT.is_file():
        raise ValueError("No quality-validated custom ASR checkpoint is deployed. Choose the experimental checkpoint or Whisper Base explicitly.")
    active = json.loads(DEPLOYMENT.read_text(encoding="utf-8"))["active"]
    path = RUNS / active["run"] / "best.pt"
    if not path.resolve().is_relative_to(RUNS.resolve()) or not path.is_file() or digest(path)!=active["sha256"]:
        raise ValueError("Deployed ASR checkpoint is unavailable or changed")
    return path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(path):
    if not path.is_file():
        raise ValueError("The selected custom ASR checkpoint has not been trained")
    data = torch.load(path,map_location="cpu",weights_only=True)
    if data["provenance"]!="random_init_conformer_ctc":
        raise ValueError("Unexpected checkpoint origin")
    tok=sp.SentencePieceProcessor(model_proto=data["tokenizer"])
    model=Conformer(len(tok),data["config"]["preset"])
    model.load_state_dict(data["model"])
    return model.eval(),tok,data["languages"]


def aligned_words(logp,tok,offset,limit,previous):
    # Group CTC frame runs, then join SentencePiece fragments at word boundaries.
    from itertools import groupby
    labels=logp.argmax(-1).tolist()
    words=[]
    cursor=0
    for idx, group in groupby(labels):
        length=sum(1 for _ in group)
        start=cursor
        cursor+=length
        if idx in (0,tok.unk_id()) or (start==0 and idx==previous):
            continue
        piece=tok.id_to_piece(idx)
        boundary=piece.startswith("▁")
        fragment=piece.lstrip("▁")
        if not words or boundary:
            words.append({"word":"","start":min(limit,offset+.04*start),"end":0.,"scores":[]})
        words[-1]["word"]+=fragment
        words[-1]["end"]=min(limit,offset+.04*cursor)
        words[-1]["scores"].append(float(logp[start:cursor,idx].exp().mean()))
    return [dict(word=w["word"],start=w["start"],end=w["end"],probability=float(np.mean(w["scores"])))
            for w in words if w["word"]], labels[-1] if labels else 0


@torch.inference_mode()
def recognize(path, model, tok, progress=lambda *_:None, beam=1):
    rows=[]
    previous=0
    with sf.SoundFile(path) as f:
        if f.channels!=1 or f.samplerate!=16000:raise ValueError("Expected preprocessed 16 kHz mono audio")
        duration=len(f)/16000
        for start in range(0,len(f),12*16000):
            end=min(len(f),start+12*16000)
            left=max(0,start-16000)
            f.seek(left)
            wav=f.read(min(len(f),end+16000)-left,dtype="float32")
            core=wav[start-left:end-left]
            if np.sqrt(np.mean(core**2))>.0003:
                x=features(wav)
                logp,_=model(x[None],torch.tensor([len(x)]))
                lo=(start-left)//640
                span=logp[0,lo:lo+(end-start+639)//640]
                words,previous=aligned_words(span,tok,start/16000,end/16000,previous)
                text=" ".join(w["word"] for w in words) if beam==1 else decode(span,tok,beam)
                if text:
                    if len(core)>6400 and np.sqrt(np.mean(core[-6400:]**2))<.002 and text[-1].isalnum():
                        text+="."
                    rows.append(dict(start=words[0]["start"] if words and beam==1 else start/16000,
                                     end=words[-1]["end"] if words and beam==1 else end/16000,
                                     raw_text=text[:1].upper()+text[1:],words=words if beam==1 else []))
            else:
                previous=0
            progress(end/max(1,len(f)),"Custom Conformer speech recognition")
    return rows,duration


def transcribe(path,language=None,progress=lambda *_:None,engine="custom"):
    with resource_lock():
        from backend.app.config import get_settings
        torch.set_num_threads(get_settings().cpu_threads)
        selected=checkpoint(engine)
        model,tok,languages=load(selected)
        if language not in (None,"auto",*languages):
            raise ValueError("This checkpoint only supports "+", ".join(languages))
        if len(languages)>1 and language in ("auto",None):
            raise ValueError("Select the spoken language for this multilingual checkpoint")
        rows,duration=recognize(path,model,tok,progress)
        if not rows:raise ValueError("The custom ASR returned no speech tokens")
        sha=digest(selected)
        calibrated=False
        diagnostics=selected.parent/"diagnostics.json"
        if diagnostics.is_file():
            report=json.loads(diagnostics.read_text(encoding="utf-8"))
            curve=report.get("calibration",{})
            if (report.get("sha256")==sha and curve.get("holdout_words",0)>0
                    and curve.get("calibrated_brier",1)<curve.get("raw_brier",0)):
                for row in rows:
                    for word in row["words"]:
                        raw=word["probability"]
                        word["acoustic_probability"]=raw
                        word["probability"]=float(np.interp(raw,curve["thresholds"],curve["values"]))
                calibrated=True
        return rows,dict(language=language if language not in ("auto",None) else languages[0],
                         language_probability=None,duration=duration,model="custom-conformer-ctc",
                         engine=engine,revision=sha,experimental=engine=="custom_experimental",
                         timestamp_method="greedy CTC token peaks at 40 ms stride",confidence_calibrated=calibrated)
