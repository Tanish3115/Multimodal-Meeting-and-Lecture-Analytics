"""Exercise actual inference through a running local server and verify database reopen."""
import json,subprocess,sys,time
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parents[2]
BASE="http://127.0.0.1:8018"
def wait_job(client,jid):
 for _ in range(1200):
  job=client.get("/api/jobs/"+jid).json()
  if job["status"] in ["completed","failed","cancelled"]:
   if job["status"]!="completed":raise RuntimeError(job.get("error") or job["status"])
   return job
  time.sleep(0.5)
 raise TimeoutError("Job exceeded validation deadline")
def submit(c,rid,route,payload):
 r=c.post(f"/api/recordings/{rid}/"+route,json=payload);r.raise_for_status()
 return wait_job(c,r.json()["id"])
def main():
 rid=(ROOT/"runs/smoke-recording-id.txt").read_text().strip()
 report={"recording_id":rid}
 with httpx.Client(base_url=BASE,timeout=30) as c:
  rec=c.get(f"/api/recordings/{rid}").json()
  for j in rec["jobs"]:
   if j["status"] in ["queued","processing"]:wait_job(c,j["id"])
  assert c.get(f"/api/recordings/{rid}").json()["indexed"]
  translations=c.get(f"/api/recordings/{rid}/translations?target=kn").json()
  if not translations:submit(c,rid,"translate",{"target":"kn","provider":"opus"})
  translations=c.get(f"/api/recordings/{rid}/translations?target=kn").json()
  assert translations and any("\u0c80"<=ch<="\u0cff" for t in translations for ch in t["text"])
  report["translation"]={"segments":len(translations),"model":translations[0]["model"],"kannada_script_present":True,"quality_benchmark":False}
  print("Translation completed",flush=True)
  question=submit(c,rid,"ask",{"question":"What did the speaker say about work?","mode":"neural"})
  report["qa"]=question["result"]
  print("Question answered",flush=True)
  refusal=submit(c,rid,"ask",{"question":"What is the capital city of Jupiter?","mode":"neural"})
  report["unsupported_question"]=refusal["result"]
  expected="I couldn't find enough information in this recording to answer that confidently."
  assert refusal["result"]["answer"]==expected
  segments=c.get(f"/api/recordings/{rid}/transcript").json()["segments"]
  known={s["id"]:s for s in segments}
  for e in question["result"]["evidence"]:
   assert e["segment_id"] in known and e["quote"].casefold() in known[e["segment_id"]]["text"].casefold()
  report["citation_structure_valid"]=True
  report["supported_answer_has_evidence"]=bool(question["result"]["evidence"])
  folder=ROOT/".cache/validation-exports";folder.mkdir(parents=True,exist_ok=True)
  report["exports"]={}
  for fmt in ["txt","srt","vtt","json","csv","pdf","docx"]:
   r=c.post(f"/api/recordings/{rid}/export",json={"format":fmt});r.raise_for_status()
   (folder/f"meeting.{fmt}").write_bytes(r.content);report["exports"][fmt]=len(r.content)
  assert b"00:00:" in (folder/"meeting.srt").read_bytes()
  r=c.get(f"/api/recordings/{rid}/media",headers={"Range":"bytes=0-99"})
  assert r.status_code==206 and len(r.content)==100
  report["range_playback"]=True
 # Start, stop, then start a separate API process against the same persistent database.
 for restart in range(2):
  child=subprocess.Popen([sys.executable,"-m","uvicorn","backend.app.main:app","--host","127.0.0.1","--port","8019"],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  try:
   for _ in range(100):
    try:
     r=httpx.get(f"http://127.0.0.1:8019/api/recordings/{rid}/analysis",timeout=2)
     if r.status_code==200:break
    except httpx.HTTPError:pass
    time.sleep(0.1)
   else:raise RuntimeError("Restarted API was unavailable")
   assert r.json()["analysis"]["recording_id"]==rid
  finally:
   child.terminate();child.wait(timeout=15)
 report["api_restart_persistence"]=True
 (ROOT/"runs/pipeline-validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
 print(json.dumps(report,ensure_ascii=True,indent=2),flush=True)
if __name__=="__main__":main()
