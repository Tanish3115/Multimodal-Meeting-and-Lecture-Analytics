"""Mix authorized manifests and select an experimental English candidate on validation only."""
import argparse
import json
import os
from pathlib import Path

import torch

from v2.speech_data import DATA, ROOT, save
from v2.speech_infer import digest, load
from v2.speech_train import audit, measure, subset


def mix(output, sources, seed=42):
    rows=[]
    for path,limit in sources:
        items=json.loads(path.read_text(encoding="utf-8"))
        for split in ("train","validation","test"):
            for r in subset(items,split,limit if split=="train" else 0,seed):
                rows.append({**r,"path":os.path.relpath(path.parent/r["path"],output.parent)})
    audit(rows)
    output.parent.mkdir(exist_ok=True,parents=True)
    save(output,rows)


def select(paths):
    torch.set_num_threads(3)
    groups=[("clean",DATA/"manifest.json"),("meeting",DATA/"ami-ihm/manifest.json")]
    comparison={}
    for run in paths:
        model,tok,langs=load(run/"best.pt")
        results={}
        for group,manifest in groups:
            items=subset(json.loads(manifest.read_text(encoding="utf-8")),"validation",16,42)
            result=measure(model,items,manifest.parent,tok,torch.device("cpu"))
            results[group]={k:result[k] for k in ("wer","cer","loss")}
        comparison[run.name]=dict(domains=results,sha256=digest(run/"best.pt"),
                                  score=sum(x["wer"] for x in results.values())/len(results))
    chosen=min(comparison,key=lambda name:(comparison[name]["score"],name))
    save(ROOT/"runs/asr-candidate.json",dict(run=chosen,sha256=comparison[chosen]["sha256"],validation=comparison))
    print(chosen,comparison,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="op",required=True)
    m=sub.add_parser("mix")
    m.add_argument("--output",type=Path,required=True)
    m.add_argument("--source",nargs=2,action="append",required=True,metavar=("MANIFEST","TRAIN_LIMIT"))
    c=sub.add_parser("select");c.add_argument("runs",nargs="+",type=Path)
    a=p.parse_args()
    if a.op=="mix":mix(a.output,[(Path(path),int(n)) for path,n in a.source])
    else:select(a.runs)
