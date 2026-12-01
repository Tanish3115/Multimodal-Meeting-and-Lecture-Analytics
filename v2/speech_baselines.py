"""Acquire pinned frozen ASR comparison weights within an explicit byte budget."""
import argparse
import hashlib
import os

import requests

from v2.speech_data import ROOT, save

SOURCES={
    "tiny":("Systran/faster-whisper-tiny","d90ca5fe260221311c53c58e660288d3deb8d356",["model.bin","config.json","vocabulary.txt","tokenizer.json"]),
    "small":("Systran/faster-whisper-small","536b0662742c02347bc0e980a01041f333bce120",["model.bin","config.json","vocabulary.txt","tokenizer.json"]),
    "wav2vec2":("facebook/wav2vec2-base-960h","22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
                ["model.safetensors","config.json","vocab.json","preprocessor_config.json","tokenizer_config.json","special_tokens_map.json"])
}
CACHE=ROOT/".cache/asr-baselines"


def acquire(names,budget):
    for name in names:
        repo,rev,files=SOURCES[name]
        metadata=requests.get(f"https://huggingface.co/api/models/{repo}/revision/{rev}",params={"blobs":"true"},timeout=30)
        metadata.raise_for_status()
        siblings={f["rfilename"]:f for f in metadata.json()["siblings"]}
        folder=CACHE/name
        folder.mkdir(parents=True,exist_ok=True)
        for file in files:
            item=siblings[file]
            dest=folder/file
            checksum=item.get("lfs",{}).get("sha256")
            if dest.exists() and dest.stat().st_size==item["size"]:
                if not checksum:continue
                with dest.open("rb") as f:
                    if hashlib.file_digest(f,"sha256").hexdigest()==checksum:continue
            tmp=dest.with_suffix(".partial")
            offset=tmp.stat().st_size if tmp.exists() else 0
            need=item["size"]-offset
            if need>budget:raise ValueError("Requested weights exceed byte budget")
            url=f"https://huggingface.co/{repo}/resolve/{rev}/{file}"
            with requests.get(url,headers={"Range":f"bytes={offset}-"} if offset else {},stream=True,timeout=(20,40)) as response:
                response.raise_for_status()
                if offset and response.status_code!=206:raise ValueError("Publisher did not resume the partial file")
                with tmp.open("ab") as f:
                    for block in response.iter_content(1024*1024):
                        budget-=len(block)
                        if budget<0 or f.tell()+len(block)>item["size"]:raise ValueError("Transfer size exceeded")
                        f.write(block)
            if tmp.stat().st_size!=item["size"]:raise ValueError("Incomplete model file")
            if checksum:
                with tmp.open("rb") as f:
                    if hashlib.file_digest(f,"sha256").hexdigest()!=checksum: raise ValueError("Checkpoint checksum mismatch")
            os.replace(tmp,dest)
        save(folder/"origin.json",dict(repo=repo,revision=rev,usage="frozen benchmark"))
        print(name,"ready",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("models",nargs="+",choices=SOURCES)
    p.add_argument("--max-mb",type=int,required=True)
    a=p.parse_args()
    acquire(a.models,a.max_mb*2**20)
