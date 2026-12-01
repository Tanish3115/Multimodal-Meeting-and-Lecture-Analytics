"""Measure compression, confidence calibration, boundaries and long-chunk behavior."""
import io
import json
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from sklearn.isotonic import IsotonicRegression
from reportlab.graphics import renderSVG
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing,String
from reportlab.lib import colors

from ml.evaluation import normalize_asr
from v2.speech_data import DATA
from v2.speech_data import save
from v2.speech_infer import load, recognize, digest
from v2.speech_train import RUNS, subset, atomic_weights


def observations(model,tok,rows):
    examples=[]
    for r in rows:
        segments,_=recognize(DATA/r["path"],model,tok)
        pairs=[(t,w["probability"]) for s in segments for w in s["words"] for t in normalize_asr(w["word"]).split()]
        result=jiwer.process_words(normalize_asr(r["text"])," ".join(t for t,_ in pairs))
        correct=set()
        for op in result.alignments[0]:
            if op.type=="equal":correct.update(range(op.hyp_start_idx,op.hyp_end_idx))
        examples.extend((p,int(i in correct)) for i,(_,p) in enumerate(pairs))
    return np.asarray(examples)


def curve(run):
    h=json.loads((run/"history.json").read_text(encoding="utf-8"))["history"]
    chart=Drawing(680,340)
    for y,keys,title in [(184,("train_loss","validation_loss"),"CTC loss · training / validation"),
                         (35,("wer","cer"),"Validation error rate · words / characters")]:
        graph=LinePlot();graph.x=52;graph.y=y;graph.width=585;graph.height=100
        graph.data=[[(r["epoch"],r[k]) for r in h] for k in keys]
        graph.lines[0].strokeColor=colors.HexColor("#6043a1");graph.lines[1].strokeColor=colors.HexColor("#168373")
        graph.yValueAxis.valueMin=0;graph.xValueAxis.valueMin=1
        graph.xValueAxis.valueMax=max(2,len(h));graph.xValueAxis.valueStep=max(1,len(h)//6)
        chart.add(graph);chart.add(String(52,y+112,title,fontSize=10))
    chart.add(String(52,319,run.name+" · measured training history",fontSize=14))
    chart.add(String(318,10,"Epoch",fontSize=9));renderSVG.drawToFile(chart,str(run/"curves.svg"))


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--run",type=Path,required=True);a=parser.parse_args()
    run=a.run
    torch.set_num_threads(3)
    model,tok,_=load(run/"best.pt")
    state=torch.load(run/"best.pt",map_location="cpu",weights_only=True)
    compressed={**state,"model":{k:v.half() if v.is_floating_point() else v for k,v in state["model"].items()}}
    atomic_weights(run/"storage-fp16.pt",compressed)
    compact,other,_=load(run/"storage-fp16.pt")
    data=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    validation=subset(data,"validation",0,42)
    fit=observations(model,tok,validation[:16]);held=observations(model,tok,validation[16:])
    calibration={"fit_words":len(fit),"holdout_words":len(held)}
    if len(held) and len(fit) and len(set(fit[:,1]))==2:
        iso=IsotonicRegression(out_of_bounds="clip").fit(fit[:,0],fit[:,1])
        calibration.update(raw_brier=float(np.mean((held[:,0]-held[:,1])**2)),
            calibrated_brier=float(np.mean((iso.predict(held[:,0])-held[:,1])**2)),
            thresholds=iso.X_thresholds_.tolist(),values=iso.y_thresholds_.tolist())
    test_rows=subset(data,"test",20,42)
    long_audio=[]; refs=[]
    for row in test_rows:
        x,_=sf.read(DATA/row["path"],dtype="float32");long_audio.extend([x,np.zeros(3200,dtype="float32")]);refs.append(row["text"])
    stream=io.BytesIO();sf.write(stream,np.concatenate(long_audio),16000,format="WAV",subtype="FLOAT");stream.seek(0)
    segs,duration=recognize(stream,model,tok)
    boundary=[]
    folder=DATA/"ami-ihm"
    for r in json.loads((folder/"manifest.json").read_text(encoding="utf-8")):
        if r["split"]=="test":
            out,_=recognize(folder/r["path"],model,tok)
            if out:boundary.append([out[0]["start"],r["duration"]-out[-1]["end"]])
    def val(model,tok):
        hyp=[]
        for r in validation:
            out,_=recognize(DATA/r["path"],model,tok)
            hyp.append(normalize_asr(" ".join(s["raw_text"] for s in out)))
        return jiwer.wer([normalize_asr(r["text"]) for r in validation],hyp)
    report=dict(sha256=digest(run/"best.pt"),calibration=calibration,
        long_concatenated_read_speech={"seconds":duration,"segments":len(segs),"wer":jiwer.wer(
            normalize_asr(" ".join(refs)),normalize_asr(" ".join(s["raw_text"] for s in segs)))},
        ami_utterance_boundary={"coverage":len(boundary),"mean_begin_and_end_gap_seconds":np.mean(boundary,axis=0).tolist() if boundary else None},
        storage={"original_bytes":(run/"best.pt").stat().st_size,"fp16_bytes":(run/"storage-fp16.pt").stat().st_size,
                 "fp32_validation_wer":val(model,tok),"fp16_storage_validation_wer":val(compact,other)})
    save(run/"diagnostics.json",report)
    for h in RUNS.glob("asr-*/history.json"):curve(h.parent)
    print(json.dumps({k:v for k,v in report.items() if k!="calibration"},ensure_ascii=True))


if __name__=="__main__":main()
