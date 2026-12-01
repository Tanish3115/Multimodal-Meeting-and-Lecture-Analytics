"""Measure ONNX CPU and DirectML on the same real 4-second feature window."""
import json
import statistics
import sys
import time

import numpy as np
import soundfile as sf
import torch

from v2.speech_data import DATA, ROOT, save
from v2.speech_infer import checkpoint,load
from v2.speech_model import features


class FixedWindow(torch.nn.Module):
    """Export the fixed-size, unpadded inference graph with explicit self-attention."""
    def __init__(self, model, frames):
        super().__init__()
        self.model=model
        pos=torch.arange((frames+3)//4)[:,None]*model.frequency
        self.register_buffer("position",torch.stack((pos.sin(),pos.cos()),-1).flatten(1))

    def forward(self, feat):
        import torch.nn.functional as F
        m=self.model
        x=F.silu(m.conv2(F.silu(m.conv1(feat.transpose(1,2))))).transpose(1,2)+self.position
        for b in m.blocks:
            x=x+.5*b.ff1(x)
            att=b.attention
            packed=F.linear(b.norm(x),att.in_proj_weight,att.in_proj_bias)
            q,k,v=[part.reshape(1,x.shape[1],att.num_heads,att.head_dim).transpose(1,2) for part in packed.chunk(3,-1)]
            weights=((q*att.head_dim**-.5)@k.transpose(-1,-2)).softmax(-1)
            output=(weights@v).transpose(1,2).reshape_as(x)
            x=x+att.out_proj(output)
            y=b.gate(b.conv_norm(x)).transpose(1,2)
            x=x+b.project(b.depth(y).transpose(1,2))
            x=b.out(x+.5*b.ff2(x))
        return m.head(x).float().log_softmax(-1)


def main():
    # Isolate the optional DirectML wheels from the normal application runtime.
    sys.path.insert(0,str(ROOT/".cache/asr-directml"))
    import onnxruntime as ort
    run=checkpoint("custom_experimental").parent
    model,_,_=load(run/"best.pt");torch.set_num_threads(3)
    torch.backends.mha.set_fastpath_enabled(False)
    row=next(r for r in json.loads((DATA/"manifest.json").read_text(encoding="utf-8")) if r["split"]=="validation" and r["duration"]>=4)
    x,_=sf.read(DATA/row["path"],dtype="float32");feat=features(x[:64000])[None]
    length=torch.tensor([feat.shape[1]])
    dst=run/"conformer-4s.onnx"
    with torch.inference_mode():
        expected=model(feat,length)[0].numpy()
        fixed=FixedWindow(model,feat.shape[1]).eval()
        torch.testing.assert_close(fixed(feat),model(feat,length)[0],rtol=1e-4,atol=1e-4)
        torch.onnx.export(fixed,(feat,),dst,dynamo=False,opset_version=17,input_names=["features"],
                          output_names=["log_probs"])
    feeds={"features":feat.numpy()}
    records={}
    validation=[r for r in json.loads((DATA/"manifest.json").read_text(encoding="utf-8")) if r["split"]=="validation" and r["duration"]>=4][:6]
    for provider,optimize in [("CPUExecutionProvider",True),("DmlExecutionProvider",True),("DmlExecutionProvider",False)]:
        if provider not in ort.get_available_providers():continue
        options=ort.SessionOptions()
        if not optimize:options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads=3;options.inter_op_num_threads=1
        options.enable_mem_pattern=False;options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_profiling=True;options.profile_file_prefix=str(run/"ort-profile")
        sess=ort.InferenceSession(str(dst),sess_options=options,providers=[provider])
        if sess.get_providers()[0]!=provider:raise ValueError("Execution provider unavailable")
        agreements=[];errors=[];lat=[]
        for clip in validation:
            wav,_=sf.read(DATA/clip["path"],dtype="float32")
            sample=features(wav[:64000])[None]
            with torch.inference_mode(): expected=model(sample,length)[0].numpy()
            feeds["features"]=sample.numpy()
            sess.run(None,feeds)
            for _ in range(3):
                t=time.perf_counter();out=sess.run(None,feeds)[0];lat.append((time.perf_counter()-t)*1000)
            agreements.append(float(np.mean(expected.argmax(-1)==out.argmax(-1))))
            errors.append(float(np.max(np.abs(expected-out))))
        from pathlib import Path
        profile=Path(sess.end_profiling())
        nodes={e.get("args",{}).get("provider") for e in json.loads(profile.read_text(encoding="utf-8")) if e.get("cat")=="Node"}
        profile.unlink()
        label=provider if optimize else provider+"_unoptimized"
        records[label]=dict(executed_providers=sorted(n for n in nodes if n),median_ms=statistics.median(lat),
            max_logprob_error=max(errors),greedy_frame_agreement=float(np.mean(agreements)),per_clip_agreement=agreements)
        save(run/"acceleration.json",dict(input_seconds=4,shape=list(feat.shape),timed_calls=len(lat),clips=[r["id"] for r in validation],results=records))
        print(label,records[label],flush=True)


if __name__=="__main__":main()
