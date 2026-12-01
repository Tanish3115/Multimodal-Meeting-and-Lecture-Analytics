"""Download bounded publisher-hosted AMI/FLEURS clips or import authorized local corpus releases."""
import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import requests
import soundfile as sf

from backend.app.media import executable
from v2.speech_data import DATA, save
from v2.speech_train import audit

CARDS = {
    "ami": ("edinburghcstr/ami","CC BY 4.0"),
    "fleurs": ("google/fleurs","CC BY 4.0"),
    "gigaspeech": ("https://github.com/SpeechColab/GigaSpeech","Publisher access agreement"),
    "tedlium": ("https://openslr.org/51/","CC BY-NC-ND 3.0"),
    "vistaar": ("https://github.com/AI4Bharat/vistaar","Component-specific terms"),
    "commonvoice": ("https://commonvoice.mozilla.org/","Mozilla Data Collective release terms"),
}


def fleurs_rows(config,split,count,folder,revision):
    import tarfile
    part="dev" if split=="validation" else split
    base=f"https://huggingface.co/datasets/google/fleurs/resolve/{revision}/data/{config}"
    labels=requests.get(f"{base}/{part}.tsv",timeout=30)
    labels.raise_for_status()
    by_file={row[1]:row for row in csv.reader(io.StringIO(labels.content.decode("utf-8")),delimiter="\t") if len(row)>=4}
    budget=20*2**20
    rows=[]
    with requests.get(f"{base}/audio/{part}.tar.gz",headers={"Range":f"bytes=0-{budget-1}"},stream=True,
                      timeout=(20,50)) as r:
        r.raise_for_status()
        if r.status_code!=206:raise ValueError("Audio host did not honor bounded range")
        with tarfile.open(fileobj=r.raw,mode="r|gz") as tar:
            for member in tar:
                name=Path(member.name).name
                if not member.isfile() or name not in by_file or member.size>2**20:continue
                row=by_file[name]
                samples,rate=sf.read(io.BytesIO(tar.extractfile(member).read()),dtype="float32")
                if rate!=16000 or samples.ndim!=1 or not .4<=len(samples)/rate<=25:continue
                path=folder/(part+"-"+Path(name).stem+".flac")
                if not path.is_file():
                    tmp=path.with_suffix(".part")
                    sf.write(tmp,samples,rate,format="FLAC")
                    tmp.replace(path)
                rows.append(dict(id=f"fleurs-{config}-{part}-{name}",path=path.name,text=row[2],
                    speaker=None,speaker_audit="publisher-disjoint official splits",book="fleurs-prompt-"+row[0],
                    split=split,language=config.split("_")[0],duration=len(samples)/rate,revision=revision,
                    dataset="google/fleurs",license="CC BY 4.0",sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                if len(rows)>=count:break
    return rows


def public_rows(name,config,split,count,folder):
    dataset,license_name=CARDS[name]
    rev=requests.get("https://huggingface.co/api/datasets/"+dataset,timeout=20).json()["sha"]
    metadata=folder/f"{split}-{config}-{count}.json"
    if metadata.is_file():return json.loads(metadata.read_text(encoding="utf-8"))
    if name=="fleurs":
        rows=fleurs_rows(config,split,count,folder,rev)
        save(metadata,rows)
        return rows
    rows=[]
    for offset in range(0,2000,75):
        response=requests.get("https://datasets-server.huggingface.co/rows",params=dict(
            dataset=dataset,config=config,split=split,offset=offset,length=75),timeout=30)
        response.raise_for_status()
        commit=response.headers.get("x-revision")
        if commit and commit!=rev:raise ValueError("Viewer revision changed")
        items=response.json()["rows"]
        for entry in items:
            r=entry["row"]
            text=(r.get("text") or r.get("raw_transcription") or "").strip()
            if len(text.split())<3:continue
            if name=="ami" and not .4<=r["end_time"]-r["begin_time"]<=20:continue
            key=str(r.get("audio_id") or r.get("path","").split("/")[-1])
            if not re.fullmatch(r"[\w.-]+",key):continue
            filename=f"{name}-{config}-{split}-{key}.flac"
            path=folder/filename
            audio=r["audio"][0] if isinstance(r["audio"],list) else r["audio"]
            if not path.exists():
                with requests.get(audio["src"],timeout=25,stream=True) as res:
                    res.raise_for_status()
                    content=bytearray()
                    for block in res.iter_content(65536):
                        content.extend(block)
                        if len(content)>2**20:break
                    if len(content)>2**20:continue
                samples,rate=sf.read(io.BytesIO(content),dtype="float32")
                if samples.ndim!=1 or rate!=16000 or not .4<=len(samples)/rate<=25:continue
                temp=path.with_suffix(".part")
                sf.write(temp,samples,rate,format="FLAC")
                temp.replace(path)
            speaker=r.get("speaker_id")
            meeting=r.get("meeting_id")
            rows.append(dict(id=filename,path=filename,text=text,duration=sf.info(path).duration,
                split=split,language="en" if name=="ami" else config.split("_")[0],
                speaker=f"{name}-{speaker}" if speaker else None,
                meeting=f"ami-{meeting}" if meeting else None,
                book=f"fleurs-prompt-{r['id']}" if name=="fleurs" else None,
                speaker_audit="observed" if speaker else "publisher-disjoint official splits; individual identities withheld",dataset=dataset,
                revision=commit or rev,license=license_name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            if len(rows)==count:break
        if len(rows)==count or len(items)<75:break
    save(metadata,rows)
    return rows


def local_entries(name,root,split):
    if name=="commonvoice":
        with (root/{"validation":"dev"}.get(split,split)).with_suffix(".tsv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f,delimiter="\t"):
                yield root/"clips"/row["path"],row["sentence"],row["client_id"],row.get("sentence_id") or row["sentence"],None,None
    elif name=="tedlium":
        base=root/{"validation":"dev"}.get(split,split)
        for stm in sorted((base/"stm").glob("*.stm")):
            for line in stm.read_text(encoding="utf-8").splitlines():
                if line.startswith(";;"):continue
                talk,_,speaker,start,end,_,txt=line.split(maxsplit=6)
                if "ignore_time_segment" not in txt.lower():yield base/"sph"/(talk+".sph"),txt,speaker,talk,float(start),float(end)
    else:
        # Authorized segment export from the publisher, including upstream split and identity.
        # Works for individual Vistaar components and GigaSpeech releases with different metadata schemas.
        with (root/(split+".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                row=json.loads(line)
                yield root/row["path"],row["text"],row["speaker"],row["document"],row.get("start"),row.get("end")


def local_rows(args,split,folder):
    rows=[]
    for path,text,speaker,document,start,end in local_entries(args.source,args.local,split):
        if not text.strip() or not speaker or not document:continue
        path=path.resolve()
        if not path.is_relative_to(args.local.resolve()):raise ValueError("Audio outside release root")
        key=hashlib.sha256(f"{path.relative_to(args.local.resolve())}:{start}:{end}".encode()).hexdigest()[:24]
        target=folder/(key+".flac")
        if not target.exists():
            info=sf.info(path) if start is None else None
            duration=info.duration if info else end-start
            if not .4<=duration<=30:continue
            trim=[] if start is None else ["-ss",str(start),"-t",str(duration)]
            temp=target.with_suffix(".part")
            subprocess.run([executable("ffmpeg"),"-nostdin","-v","error","-y","-i",str(path),*trim,
                "-vn","-ac","1","-ar","16000","-f","flac",str(temp)],check=True)
            temp.replace(target)
        rows.append(dict(id=key,path=target.name,text=text,duration=sf.info(target).duration,split=split,
            speaker=args.source+"-"+speaker,book=args.source+"-"+document,language=args.language,
            dataset=CARDS[args.source][0],license=args.license,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        if len(rows)>=args.count:break
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",choices=CARDS)
    p.add_argument("--config",default="ihm")
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--local",type=Path)
    p.add_argument("--license")
    p.add_argument("--language",default="en")
    a=p.parse_args()
    if not 1<=a.count<=500 or not re.fullmatch(r"[\w-]+",a.config):p.error("Invalid subset or count")
    if a.source not in ("ami","fleurs") and not (a.local and a.license):
        p.error("Supply an authorized local release and its applicable --license")
    folder=DATA/(a.source+"-"+a.config)
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for split in ("train","validation","test"):
        part=local_rows(a,split,folder) if a.local else public_rows(a.source,a.config,split,a.count,folder)
        rows.extend(part)
    # Fail closed when speaker identity cannot be audited. Cached audio can be curated separately.
    if a.source!="fleurs" and any(not r.get("speaker") for r in rows):raise ValueError("Speaker IDs unavailable; clips quarantined pending speaker-disjoint verification")
    if len({r["split"] for r in rows})!=3:raise ValueError("Incomplete splits")
    audit(rows)
    save(folder/"manifest.json",rows)
    print(len(rows),"authorized pairs",flush=True)


if __name__=="__main__":main()
