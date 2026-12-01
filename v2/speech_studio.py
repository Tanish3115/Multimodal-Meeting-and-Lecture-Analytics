"""Local administrator controls for isolated ASR experiments."""
import hashlib
import json
import os
import secrets
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

import psutil
from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import FileResponse
from filelock import FileLock, Timeout
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.db import Recording, session
from backend.app.pipeline import ordered_segments
from v2.speech_data import DATA, ROOT, save
from v2.speech_infer import DEPLOYMENT, digest, load, recognize
from v2.speech_train import RUNS

router=APIRouter()
TOKEN_HASH=ROOT/".cache/asr-studio.sha256"


def admin(authorization: str=Header(default="")):
    value=authorization.removeprefix("Bearer ")
    secret=os.environ.get("RESONANCE_STUDIO_TOKEN")
    expected=hashlib.sha256(secret.encode()).hexdigest() if secret else (
        TOKEN_HASH.read_text(encoding="utf-8").strip() if TOKEN_HASH.is_file() else "")
    if not authorization.startswith("Bearer ") or not expected or not secrets.compare_digest(
            hashlib.sha256(value.encode()).hexdigest(),expected):
        raise HTTPException(401,"Use the local Studio administrator token")


controls=APIRouter(prefix="/training/api",dependencies=[Depends(admin)])


@router.get("/training",include_in_schema=False)
def page():
    return FileResponse(Path(__file__).with_name("speech_studio.html"),headers={"Cache-Control":"no-store"})


def read(path,default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def running(path):
    try:
        with FileLock(str(path/"training.lock"),timeout=0): return False
    except Timeout: return True


def active_process(path):
    meta=read(path/"process.json",{})
    if not meta: return False
    try:
        p=psutil.Process(meta["pid"])
        return abs(p.create_time()-meta["created"])<.01 and p.is_running()
    except psutil.NoSuchProcess:
        return False


MANIFESTS={"clean":"manifest.json","meetings":"ami-ihm/manifest.json","english-meetings":"adaptation.json",
           "multilingual":"multilingual.json"}


def dataset_stats(manifest):
    if not manifest.is_file():return {}
    rows=read(manifest)
    return {"utterances":len(rows),"hours":sum(r["duration"] for r in rows)/3600,
            "splits":dict(Counter(r["split"] for r in rows)),"languages":dict(Counter(r["language"] for r in rows))}


@controls.get("/state")
def state():
    experiments=[]
    for path in sorted(RUNS.glob("asr-*")):
        if not path.is_dir():continue
        report=read(path/"history.json",{})
        evaluation=read(path/"benchmark.json",{})
        experiments.append(dict(name=path.name,running=running(path) or active_process(path),history=report.get("history",[]),
            parameters=report.get("parameters"),device=report.get("device"),best=(path/"best.pt").exists(),
            paused=(path/"pause").exists(),stopped=(path/"stop").exists(),passed=evaluation.get("passed"),
            comparison={k:{m:{v:x[v] for v in ("wer","cer","rtf","samples")} for m,x in methods.items()}
                        for k,methods in evaluation.get("domains",{}).items()}))
    return dict(dataset=dataset_stats(DATA/"manifest.json"),datasets={name:dataset_stats(DATA/file) for name,file in MANIFESTS.items() if (DATA/file).is_file()}, memory_available_gib=psutil.virtual_memory().available/2**30,
                cpu_percent=psutil.cpu_percent(),deployment=read(DEPLOYMENT,{}),runs=experiments)


class Command(BaseModel):
    action:Literal["start","pause","resume","stop","evaluate","deploy","rollback"]
    run:str=Field(pattern=r"^asr-[a-z0-9][a-z0-9-]{0,48}$")
    epochs:int=Field(12,ge=1,le=300)
    limit:int=Field(128,ge=2,le=100000)
    preset:Literal["light","standard","advanced"]="light"
    dataset:Literal["clean","meetings","english-meetings","multilingual"]="clean"
    augment:bool=True


@controls.post("/command")
def command(c:Command):
    path=RUNS/c.run
    with FileLock(str(RUNS/"asr-studio.lock"),timeout=10):
        if c.action in ("deploy","rollback"):
            previous=read(DEPLOYMENT,{"history":[]})
            if c.action=="rollback":
                versions=previous["history"][:-1]
                if not versions: raise HTTPException(409,"No prior deployment")
                target=RUNS/versions[-1]["run"]
            else:
                target=path
                versions=list(previous["history"])
            report=read(target/"benchmark.json",{})
            ck=target/"best.pt"
            if not ck.is_file() or not report.get("passed") or digest(ck)!=report.get("checkpoint_sha256"):
                raise HTTPException(409,"This checkpoint has no passing matched evaluation")
            item={"run":target.name,"sha256":report["checkpoint_sha256"]}
            if c.action=="deploy": versions.append(item)
            elif versions[-1]!=item: raise HTTPException(409,"Prior weights changed")
            save(DEPLOYMENT,dict(active=item,history=versions))
            return item
        if c.action=="start":
            if not (DATA/MANIFESTS[c.dataset]).is_file(): raise HTTPException(409,"Dataset has not been prepared")
            if path.exists(): raise HTTPException(409,"Choose a new run name")
            path.mkdir()
        elif not path.is_dir(): raise HTTPException(404,"Run not found")
        busy=running(path) or active_process(path)
        if c.action in ("pause","stop"):
            if not busy: raise HTTPException(409,"Run has already finished")
            (path/c.action).touch()
            return {"state":"requested at next training epoch boundary"}
        if busy: raise HTTPException(409,"Run is active")
        if c.action=="evaluate":
            if not (path/"best.pt").is_file() or (path/"benchmark.json").exists():
                raise HTTPException(409,"Need an unscored trained candidate")
            args=["-m","v2.speech_eval","--run",str(path)]
        elif c.action=="start":
            args=["-m","v2.speech_train","--output",str(path),"--preset",c.preset,"--limit",str(c.limit)]
            args.extend(["--manifest",str(DATA/MANIFESTS[c.dataset])])
            if c.dataset=="multilingual":args.extend(["--vocab","256"])
            if c.augment:args.append("--augment")
            save(path/"arguments.json",args)
            args=args+["--epochs",str(c.epochs)]
        else:
            args=read(path/"arguments.json")
            if not args or not (path/"last.pt").exists() or (path/"benchmark.json").is_file():
                raise HTTPException(409,"Resume a Studio run with a recovery checkpoint and an unscored test set")
            for flag in ["pause","stop"]:
                (path/flag).unlink(missing_ok=True)
            args=args+["--resume","--epochs",str(c.epochs)]
        with (path/"process.log").open("ab") as log:
            proc=subprocess.Popen([sys.executable,*args],cwd=ROOT,stdout=log,stderr=log,
                                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        save(path/"process.json",dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time()))
        return {"pid":proc.pid}


class Audition(BaseModel):
    run:str=Field(pattern=r"^asr-[a-z0-9][a-z0-9-]{0,48}$")
    clip:str=Field(pattern=r"^\d+-\d+-\d+$")


@controls.get("/clips")
def clips():
    return [{"id":r["id"],"reference":r["text"]} for r in read(DATA/"manifest.json",[]) if r["split"]=="validation"]


def clip_path(key):
    row=next((r for r in read(DATA/"manifest.json",[]) if r["id"]==key and r["split"]=="validation"),None)
    if not row: raise HTTPException(404,"Validation clip not found")
    return DATA/row["path"]


@controls.get("/listen/{key}")
def listen(key:str): return FileResponse(clip_path(key))


@controls.post("/audition")
def audition(body:Audition):
    ck=RUNS/body.run/"best.pt"
    if not ck.is_file():raise HTTPException(404,"Checkpoint unavailable")
    model,tok,_=load(ck)
    rows,_=recognize(clip_path(body.clip),model,tok)
    return {"prediction":" ".join(r["raw_text"] for r in rows),"sha256":digest(ck)}


class Consent(BaseModel):
    recording_id:str
    revision:int
    approved:Literal[True]


@controls.post("/corrections")
def corrections(body:Consent,db:Session=Depends(session)):
    rec=db.get(Recording,body.recording_id)
    if not rec or rec.revision!=body.revision:raise HTTPException(409,"Recording or revision changed")
    rows=[{"segment":s.id,"start":s.start,"end":s.end,"text":s.text}
          for s in ordered_segments(db,rec.id) if s.corrected_text is not None]
    if not rows:raise HTTPException(422,"No corrected segments in this recording")
    folder=DATA/"consented"
    folder.mkdir(exist_ok=True,parents=True)
    save(folder/f"{rec.id}-{rec.revision}.json",dict(recording=rec.id,revision=rec.revision,
        language=rec.language,approved=True,segments=rows))
    return {"approved_segments":len(rows)}


@controls.post("/prepare")
def prepare_data():
    if (DATA/"manifest.json").is_file():
        return {"state":"Verified corpus already prepared"}
    DATA.mkdir(exist_ok=True,parents=True)
    with FileLock(str(DATA/"studio.lock"),timeout=3):
        if active_process(DATA): return {"state":"Acquisition is running"}
        with (DATA/"acquisition.log").open("ab") as log:
            proc=subprocess.Popen([sys.executable,"-m","v2.speech_data"],cwd=ROOT,stdout=log,stderr=log,
                                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        save(DATA/"process.json",dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time()))
    return {"state":"Preparing corpus; the dataset counts will update when ready"}


router.include_router(controls)


if __name__=="__main__":
    import getpass
    token=getpass.getpass("Choose a Studio administrator passphrase (at least 16 characters): ")
    if len(token)<16: raise SystemExit("Use at least 16 characters")
    TOKEN_HASH.parent.mkdir(exist_ok=True)
    TOKEN_HASH.write_text(hashlib.sha256(token.encode()).hexdigest())
    print("Studio credential configured on this machine.")
