"""Run actual held-out ASR, translation, or labeled extraction evaluation."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.acquire_models import atomic_json
from backend.app.db import Evaluation,SessionLocal

def run(args):
 rows=[json.loads(s) for s in args.manifest.read_text(encoding="utf-8").splitlines() if s.strip()][:args.max_samples]
 if not rows:raise ValueError("No evaluation records")
 details=[]
 if args.task=="asr":
  from ml.asr import transcribe
  from ml.evaluation import asr_metrics
  started=time.perf_counter()
  for row in rows:
   segments,info=transcribe(Path(row["path"]),row.get("language"))
   details.append({**row,"prediction":" ".join(s["raw_text"] for s in segments),"model":info["model"]})
  elapsed=time.perf_counter()-started
  metrics=asr_metrics([r["text"] for r in rows],[r["prediction"] for r in details],sum(r["duration"] for r in rows),elapsed)
  model=details[0]["model"]
 elif args.task=="translation":
  from ml.translation import translate
  from ml.evaluation import translation_metrics
  if any(not r.get("reference") for r in rows):raise ValueError("Translation quality requires actual parallel references")
  predictions,model=translate([r["text"] for r in rows],args.source,args.target)
  metrics=translation_metrics([r["reference"] for r in rows],predictions)
  details=[{**r,"prediction":p} for r,p in zip(rows,predictions)]
 else:
  from ml.evaluation import extraction_metrics
  metrics=extraction_metrics(rows);details=rows;model="supplied labeled predictions"
 result={"task":args.task,"model":model,"dataset":str(args.manifest),"metrics":metrics,"records":details}
 atomic_json(args.output,result)
 with SessionLocal() as db:
  previous=db.get(Evaluation,args.output.stem)
  if previous:db.delete(previous);db.flush()
  db.add(Evaluation(id=args.output.stem,task=args.task,model=model,dataset=rows[0].get("dataset",str(args.manifest)),metrics=metrics,details={"output":str(args.output),"sample_ids":[r.get("id") for r in rows]}));db.commit()
 print(json.dumps(metrics,indent=2))

if __name__=="__main__":
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--task",choices=["asr","translation","extraction"],default="asr")
 p.add_argument("--manifest",type=Path,default=ROOT/"data/datasets/speech-test.jsonl")
 p.add_argument("--max-samples",type=int,default=10)
 p.add_argument("--source",default="en");p.add_argument("--target",default="kn")
 p.add_argument("--output",type=Path,default=ROOT/"runs/asr-ami-evaluation.json")
 args=p.parse_args()
 if not 1<=args.max_samples<=1000:p.error("Use a bounded 1–1000 sample evaluation")
 run(args)
