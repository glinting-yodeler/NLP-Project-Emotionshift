from __future__ import annotations
import json, os, random, time, traceback, math
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from .data import LABELS
from .metrics import evaluate, dump_metrics

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def optimizer_for(model,cfg):
    enc,new=[],[]
    for n,p in model.named_parameters(): (enc if n.startswith("encoder.") else new).append(p)
    return torch.optim.AdamW([{"params":enc,"lr":cfg["encoder_lr"]},{"params":new,"lr":cfg["head_lr"]}],weight_decay=cfg["weight_decay"])

def _move(batch,device): return {k:(v.to(device) if torch.is_tensor(v) else v) for k,v in batch.items()}
def _inputs(batch): return {k:v for k,v in batch.items() if k not in ("labels","keys")}

@torch.no_grad()
def infer(model,loader,device,frame,windows,split):
    model.eval(); rows=[]; index={(r.split,int(r.dialogue_id),int(r.utterance_id)):r for r in frame.itertuples()}; win={x["key"]:x for x in windows}
    for batch in loader:
        keys=batch["keys"]; batch=_move(batch,device); prob=model(**_inputs(batch)).softmax(-1).cpu().numpy()
        for key,ps in zip(keys,prob):
            r=index[key]; rows.append({"split":split,"dialogue_id":key[1],"utterance_id":key[2],"local_speaker_id":int(r.local_speaker_id),"text":r.Utterance,"gold_emotion":r.Emotion,"predicted_emotion":LABELS[int(ps.argmax())],"class_probabilities":json.dumps({l:float(p) for l,p in zip(LABELS,ps)}),"previous_gold_emotion":r.previous_gold_emotion,"gold_shift":bool(r.gold_shift),"first_appearance":bool(r.first_appearance),"previous_same_speaker_retained":bool(win[key]["previous_retained"])})
    return pd.DataFrame(rows)

def save_state(path,model,opt,sched,scaler,epoch,best,bad,seed):
    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":sched.state_dict(),"scaler":scaler.state_dict(),"epoch":epoch,"best":best,"bad_epochs":bad,"seed":seed,"python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},path)

@torch.no_grad()
def latency(model,loader,device):
    model.eval(); batch=_move(next(iter(loader)),device); inputs=_inputs(batch)
    for _ in range(3): model(**inputs)
    if device.type=="cuda": torch.cuda.synchronize()
    t=time.perf_counter()
    for _ in range(10): model(**inputs)
    if device.type=="cuda": torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    return {"scope":"model forward only; tokenization excluded","device":str(device),"batch_size":len(batch["labels"]),"warmup_batches":3,"timed_batches":10,"milliseconds_per_batch":elapsed*100,"milliseconds_per_example":elapsed*100/len(batch["labels"])}

def plot_confusion(matrix,path,title):
    fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(matrix,cmap="Blues"); ax.set(xticks=range(7),yticks=range(7),xticklabels=LABELS,yticklabels=LABELS,xlabel="Predicted",ylabel="Gold",title=title); plt.setp(ax.get_xticklabels(),rotation=45,ha="right"); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)

def train_run(model,loaders,frames,windows,cfg,run_dir,seed,kind):
    run_dir=Path(run_dir); run_dir.mkdir(parents=True,exist_ok=True); seed_all(seed); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device)
    opt=optimizer_for(model,cfg); accum=max(1,math.ceil(cfg["effective_batch_size"]/loaders["train"].batch_size)); steps=(len(loaders["train"])+accum-1)//accum*cfg["max_epochs"]
    sched=get_linear_schedule_with_warmup(opt,int(steps*cfg["warmup_ratio"]),steps); amp=torch.cuda.is_available(); scaler=torch.amp.GradScaler("cuda",enabled=amp); loss_fn=torch.nn.CrossEntropyLoss(); start=0; best=-1; bad=0; history=[]
    last=run_dir/"last_checkpoint.pt"; best_path=run_dir/"best_model.pt"
    if last.exists():
        s=torch.load(last,map_location="cpu",weights_only=False); model.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"]); sched.load_state_dict(s["scheduler"]); scaler.load_state_dict(s["scaler"]); start=s["epoch"]+1; best=s["best"]; bad=s["bad_epochs"]
    status={"run_id":run_dir.name,"model":kind,"seed":seed,"state":"running","started":time.time()}; (run_dir/"status.json").write_text(json.dumps(status,indent=2))
    try:
        for epoch in range(start,cfg["max_epochs"]):
            model.train(); opt.zero_grad(set_to_none=True); total=0
            for step,batch in enumerate(loaders["train"]):
                batch=_move(batch,device)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp): loss=loss_fn(model(**_inputs(batch)),batch["labels"])/accum
                if not torch.isfinite(loss): raise FloatingPointError("Non-finite loss")
                scaler.scale(loss).backward(); total+=float(loss)*accum
                if (step+1)%accum==0 or step+1==len(loaders["train"]):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip"]); scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            vp=infer(model,loaders["validation"],device,frames["validation"],windows["validation"],"validation"); vm,vp=evaluate(vp); score=vm["macro_f1"]
            history.append({"epoch":epoch,"train_loss":total/len(loaders["train"]),"validation_macro_f1":score}); pd.DataFrame(history).to_csv(run_dir/"history.csv",index=False)
            improved=score>best
            if improved: best=score; bad=0; torch.save(model.state_dict(),best_path)
            else: bad+=1
            save_state(last,model,opt,sched,scaler,epoch,best,bad,seed)
            if bad>=cfg["early_stopping_patience"]: break
        model.load_state_dict(torch.load(best_path,map_location=device,weights_only=True))
        (run_dir/"latency.json").write_text(json.dumps(latency(model,loaders["test"],device),indent=2))
        for split in ("validation","test"):
            pred=infer(model,loaders[split],device,frames[split],windows[split],split); met,pred=evaluate(pred); pred.to_csv(run_dir/f"{split}_predictions.csv",index=False); dump_metrics(met,run_dir/f"{split}_metrics.json"); plot_confusion(met["confusion_matrix"],run_dir/f"{split}_confusion.png",f"{kind} seed {seed} — {split}")
        status.update(state="complete",finished=time.time(),best_validation_macro_f1=best)
    except Exception as e:
        status.update(state="failed",finished=time.time(),error=repr(e),traceback=traceback.format_exc()); raise
    finally: (run_dir/"status.json").write_text(json.dumps(status,indent=2))
    return status
