"""Optional genuine Whisper LoRA trainer; not executed on the assessed constrained CPU."""
import argparse,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.acquire_models import atomic_json

def train(args):
 import torch,soundfile as sf
 from transformers import WhisperForConditionalGeneration,WhisperProcessor
 from peft import LoraConfig,get_peft_model
 from ml.runtime import resource_lock
 rows=[json.loads(s) for s in args.manifest.read_text(encoding="utf-8").splitlines() if s.strip()]
 train_rows=[r for r in rows if r["split"]=="train"][:args.max_samples]
 val_rows=[r for r in rows if r["split"]=="validation"][:args.max_validation]
 if not train_rows or not val_rows:raise ValueError("Supply genuine train and validation audio records")
 groups=[{r["meeting_id"] for r in subset} for subset in [train_rows,val_rows]]
 if groups[0]&groups[1]:raise ValueError("Meeting leakage")
 if not torch.cuda.is_available() and not args.allow_cpu:raise ValueError("No CUDA device. Explicit --allow-cpu is required after checking memory.")
 args.output.mkdir(parents=True,exist_ok=True);torch.manual_seed(args.seed);random.seed(args.seed)
 with resource_lock():
  processor=WhisperProcessor.from_pretrained(args.checkpoint,local_files_only=True)
  base=WhisperForConditionalGeneration.from_pretrained(args.checkpoint,local_files_only=True)
  model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,target_modules=["q_proj","v_proj"]))
  device="cuda" if torch.cuda.is_available() else "cpu";model.to(device)
  trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
  before={n:p.detach().cpu().clone() for n,p in trainable.items()}
  optimizer=torch.optim.AdamW(trainable.values(),lr=args.learning_rate)
  def tensors(row):
   audio,rate=sf.read(row["path"],dtype="float32")
   if rate!=16000 or audio.ndim!=1 or len(audio)>30*16000:raise ValueError("Use <=30s 16kHz mono training examples")
   inp=processor.feature_extractor(audio,sampling_rate=rate,return_tensors="pt").input_features.to(device)
   labels=processor.tokenizer(row["text"],return_tensors="pt").input_ids.to(device)
   return inp,labels
  history=[];best=float("inf");steps=0
  for epoch in range(args.epochs):
   model.train();losses=[]
   for row in train_rows:
    inp,labels=tensors(row);optimizer.zero_grad()
    loss=model(input_features=inp,labels=labels).loss
    loss.backward();torch.nn.utils.clip_grad_norm_(trainable.values(),1)
    optimizer.step();steps+=1;losses.append(loss.item())
   model.eval()
   with torch.inference_mode():
    validation=[]
    for row in val_rows:
     inp,labels=tensors(row);validation.append(model(input_features=inp,labels=labels).loss.item())
   val=sum(validation)/len(validation)
   history.append({"epoch":epoch+1,"train_loss":sum(losses)/len(losses),"validation_loss":val})
   if val<best:
    best=val;model.save_pretrained(args.output/"best",safe_serialization=True);processor.save_pretrained(args.output/"best")
   atomic_json(args.output/"history.json",history)
  changed=sum(float((p.detach().cpu()-before[n]).abs().sum()) for n,p in trainable.items())
  if not changed:raise ValueError("Parameters did not change")
  atomic_json(args.output/"training.json",{"steps":steps,"parameter_absolute_change":changed,"history":history,"seed":args.seed,"base":str(args.checkpoint),"held_out_wer_cer":"Run evaluation on the reloaded adapter; not measured by this trainer."})
if __name__=="__main__":
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True)
 p.add_argument("--output",type=Path,default=ROOT/"runs/whisper-lora")
 p.add_argument("--epochs",type=int,default=2);p.add_argument("--max-samples",type=int,default=32);p.add_argument("--max-validation",type=int,default=8)
 p.add_argument("--seed",type=int,default=42);p.add_argument("--learning-rate",type=float,default=1e-4);p.add_argument("--allow-cpu",action="store_true")
 a=p.parse_args()
 if not 1<=a.max_samples<=1000 or not 1<=a.epochs<=10:p.error("Bound the training run")
 train(a)
