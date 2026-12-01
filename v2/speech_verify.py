"""Exercise the custom recognizer through the real API, worker, and downstream consumers."""
import json
import os
import secrets
import tempfile
from pathlib import Path


def main(lecture=False):
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="resonance-custom-asr-") as tmp:
        os.environ.update(RESONANCE_DATA_DIR=tmp,RESONANCE_DATABASE_URL="sqlite:///"+(Path(tmp)/"test.db").as_posix(),
                          RESONANCE_STUDIO_TOKEN=secrets.token_urlsafe(32),RESONANCE_CPU_THREADS="2")
        from fastapi.testclient import TestClient
        from backend.app.db import Base,engine
        from backend.worker import run
        from v2.app import app
        from v2.speech_data import DATA
        from v2.speech_infer import checkpoint,digest
        sample=next(r for r in json.loads((DATA/"ami-ihm/manifest.json").read_text(encoding="utf-8")) if r["split"]=="test")
        media=DATA/"ami-ihm"/sample["path"]
        if lecture:
            import subprocess
            from backend.app.media import executable
            source=root/"data/media/793c364b-725b-4a20-a856-1b0bf012610a/original.mp4"
            media=Path(tmp)/"lecture.mp4"
            subprocess.run([executable("ffmpeg"),"-nostdin","-v","error","-i",str(source),"-t","30","-map","0:v:0","-map","0:a:0","-c","copy",str(media)],check=True)
            sample={"id":"TOC_REC2-first-30s","text":"No human reference for this integration clip"}
        Base.metadata.create_all(engine)
        try:
            with TestClient(app,base_url="http://localhost") as c:
                prefix="/workspace/api"
                admin={"Authorization":"Bearer "+os.environ["RESONANCE_STUDIO_TOKEN"]}
                assert c.get("/training/api/state").status_code==401
                assert c.get("/training/api/state",headers=admin).json()["dataset"]["utterances"]>0
                assert c.post("/training/api/command",headers=admin,json={"action":"deploy","run":"asr-overfit"}).status_code==409
                with media.open("rb") as f:
                    response=c.post(prefix+"/recordings",files={"file":(media.name,f,"video/mp4" if lecture else "audio/flac")},
                                    data={"title":"ASR verification","kind":"lecture" if lecture else "meeting","language":"en"})
                rec=response.raise_for_status().json()["id"]
                url=prefix+"/recordings/"+rec
                if not (root/"runs/asr-deployment.json").exists():
                    assert c.post(url+"/process",json={"stages":["transcribe"]}).status_code==409
                job=c.post(url+"/process",json={"asr_engine":"custom_experimental","mode":"extractive",
                           "stages":["preprocess","transcribe","analyze","index"]}).raise_for_status().json()
                run(once=True)
                completed=c.get(prefix+"/jobs/"+job["id"]).raise_for_status().json()
                assert completed["status"]=="completed", completed["error"]
                meta=c.get(url).json()["options"]["asr"]
                assert meta["engine"]=="custom_experimental" and meta["revision"]==digest(checkpoint(meta["engine"]))
                rows=c.get(url+"/transcript").json()["segments"]
                assert rows and all(0<=s["start"]<=s["end"] for s in rows)
                assert c.get(url+"/analysis").json()["analysis"]["data"]["overview"]
                for fmt in ("txt","json","srt","vtt"):
                    exported=c.post(url+"/export",json={"format":fmt}).raise_for_status()
                    assert exported.content
                job=c.post(url+"/ask",json={"question":"What were the main topics?","mode":"extractive"}).raise_for_status().json()
                run(once=True)
                assert c.get(prefix+"/jobs/"+job["id"]).json()["status"]=="completed"
                assert c.get(url+"/messages").json()
                print(json.dumps(dict(sample=sample["id"],reference=sample["text"],prediction=" ".join(s["text"] for s in rows),
                    model=meta["model"],sha256=meta["revision"],exports=["txt","json","srt","vtt"],ask="completed"),ensure_ascii=True))
        finally:
            engine.dispose()


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--lecture",action="store_true")
    main(p.parse_args().lecture)
