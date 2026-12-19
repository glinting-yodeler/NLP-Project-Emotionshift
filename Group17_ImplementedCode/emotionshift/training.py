from __future__ import annotations

import json, math, os, random, shutil, time, traceback
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from .evaluation import enrich_predictions, metrics_from_records


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def balanced_sqrt_weights(rows):
    counts=np.bincount([r["label"] for r in rows],minlength=7).astype(float)
    w=np.sqrt(len(rows)/(7*counts)); return torch.tensor(w/w.mean(),dtype=torch.float32)


def _move(batch,device): return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}


@torch.inference_mode()
def predict(model,loader,device):
    model.eval(); all_probs=[]; meta=[]; total_loss=0; count=0
    loss_fn=torch.nn.CrossEntropyLoss()
    for batch in loader:
        batch=_move(batch,device); logits=model(**batch); loss=loss_fn(logits,batch["labels"])
        probs=torch.softmax(logits.float(),-1).cpu().numpy(); all_probs.extend(probs); meta.extend(batch["meta"])
        total_loss+=loss.item()*len(probs); count+=len(probs)
    records=enrich_predictions(meta,all_probs)
    return records,metrics_from_records(records),total_loss/max(count,1)


def train_run(model,train_loader,val_loader,test_loader,cfg,run_dir,seed,class_weights=None,resume=True):
    run_dir=Path(run_dir); run_dir.mkdir(parents=True,exist_ok=True); seed_everything(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device)
    encoder_params=list(model.encoder.parameters()); enc_ids={id(p) for p in encoder_params}
    head_params=[p for p in model.parameters() if id(p) not in enc_ids]
    opt=AdamW([{"params":encoder_params,"lr":cfg["learning_rate"]},{"params":head_params,"lr":cfg["head_learning_rate"]}],
              weight_decay=cfg["weight_decay"])
    accum=max(1,cfg["effective_batch_size"]//cfg["micro_batch_size"])
    steps=math.ceil(len(train_loader)/accum)*cfg["epochs"]
    sched=get_linear_schedule_with_warmup(opt,int(steps*cfg["warmup_ratio"]),steps)
    amp=torch.cuda.is_available(); scaler=torch.amp.GradScaler("cuda",enabled=amp)
    loss_fn=torch.nn.CrossEntropyLoss(weight=None if class_weights is None else class_weights.to(device))
    state_path=run_dir/"last_state.pt"; start_epoch=0; best=-1.; bad=0; history=[]
    if resume and state_path.exists():
        s=torch.load(state_path,map_location=device,weights_only=False); model.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"])
        sched.load_state_dict(s["scheduler"]); scaler.load_state_dict(s["scaler"]); start_epoch=s["epoch"]+1
        best=s["best"]; bad=s["bad"]; history=s["history"]; torch.set_rng_state(s["torch_rng"]); np.random.set_state(s["numpy_rng"]); random.setstate(s["python_rng"])
    try:
        for epoch in range(start_epoch,cfg["epochs"]):
            model.train(); opt.zero_grad(set_to_none=True); running=0.; seen=0
            for step,batch in enumerate(train_loader):
                batch=_move(batch,device)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                    logits=model(**batch); loss=loss_fn(logits,batch["labels"])/accum
                scaler.scale(loss).backward(); running+=loss.item()*accum*len(batch["labels"]); seen+=len(batch["labels"])
                if (step+1)%accum==0 or step+1==len(train_loader):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["max_grad_norm"])
                    old_scale=scaler.get_scale(); scaler.step(opt); scaler.update()
                    # GradScaler skips optimizer.step on overflow. Do not advance the LR schedule then.
                    if scaler.get_scale() >= old_scale: sched.step()
                    opt.zero_grad(set_to_none=True)
            _,vm,vl=predict(model,val_loader,device); row={"epoch":epoch,"train_loss":running/seen,"val_loss":vl,**{f"val_{k}":v for k,v in vm.items() if isinstance(v,(int,float))}}
            history.append(row); improved=vm["macro_f1"]>best
            if improved: best=vm["macro_f1"]; bad=0; torch.save(model.state_dict(),run_dir/"best_model.pt")
            else: bad+=1
            state={"epoch":epoch,"model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":sched.state_dict(),"scaler":scaler.state_dict(),
                   "best":best,"bad":bad,"history":history,"torch_rng":torch.get_rng_state(),"numpy_rng":np.random.get_state(),"python_rng":random.getstate()}
            free=shutil.disk_usage(run_dir).free
            if free < int(cfg.get("min_checkpoint_free_gb",4.0)*1024**3):
                raise RuntimeError(f"Insufficient free space for safe checkpoint: {free/1024**3:.2f} GiB")
            # Remove the previous large state before writing; a failed write is detected on the next run.
            state_path.unlink(missing_ok=True)
            torch.save(state,state_path)
            (run_dir/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
            if bad>=cfg["patience"]: break
        model.load_state_dict(torch.load(run_dir/"best_model.pt",map_location=device,weights_only=True))
        vr,vm,_=predict(model,val_loader,device); tr,tm,_=predict(model,test_loader,device)
        for name,records,metrics in (("validation",vr,vm),("test",tr,tm)):
            import pandas as pd
            pd.DataFrame(records).to_json(run_dir/f"{name}_predictions.jsonl",orient="records",lines=True)
            (run_dir/f"{name}_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
            pd.DataFrame(metrics["per_class"]).T.to_csv(run_dir/f"{name}_per_class.csv")
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(5.2,4.5)); im=ax.imshow(metrics["confusion_matrix"],cmap="Blues")
            ax.set(xlabel="Predicted",ylabel="Gold",title=f"{name.title()} confusion matrix",
                   xticks=range(7),yticks=range(7)); ax.set_xticklabels(["ang","dis","fear","joy","neu","sad","sur"],rotation=45)
            ax.set_yticklabels(["ang","dis","fear","joy","neu","sad","sur"]); fig.colorbar(im,ax=ax); fig.tight_layout()
            fig.savefig(run_dir/f"{name}_confusion.png",dpi=160); plt.close(fig)
        status={"status":"complete","best_validation_macro_f1":best,"completed_at":time.time()}
    except Exception as e:
        status={"status":"failed","error":repr(e),"traceback":traceback.format_exc(),"completed_at":time.time()}
        (run_dir/"status.json").write_text(json.dumps(status,indent=2),encoding="utf-8"); raise
    (run_dir/"status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    # A completed run needs its best weights and predictions, not a second optimizer-sized resume copy.
    if status["status"]=="complete": state_path.unlink(missing_ok=True)
    return status
