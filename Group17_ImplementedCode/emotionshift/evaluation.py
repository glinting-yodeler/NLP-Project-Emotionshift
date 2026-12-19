from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from .data import LABELS


def enrich_predictions(meta, probs):
    pred=np.asarray(probs).argmax(1); records=[]; previous_pred={}
    for m,p,pr in zip(meta,pred,probs):
        key=(m["split"],m["dialogue_id"],m["speaker_id"]); prevp=previous_pred.get(key)
        first=bool(m["first_appearance"]); gold_shift=None if first else bool(m["label"]!=m["previous_gold"])
        pred_shift=None if first else bool(p!=prevp)
        records.append({**m,"gold_emotion":LABELS[m["label"]],"predicted_emotion":LABELS[p],
            "probabilities":list(map(float,pr)),"previous_predicted":None if prevp is None else LABELS[prevp],
            "previous_gold_emotion":None if first else LABELS[m["previous_gold"]],
            "gold_shift":gold_shift,"predicted_shift":pred_shift})
        previous_pred[key]=int(p)
    return records


def metrics_from_records(records):
    y=np.array([r["label"] for r in records]); p=np.array([LABELS.index(r["predicted_emotion"]) for r in records])
    report=classification_report(y,p,labels=range(7),target_names=LABELS,output_dict=True,zero_division=0)
    out={"macro_f1":f1_score(y,p,labels=range(7),average="macro",zero_division=0),
         "weighted_f1":f1_score(y,p,labels=range(7),average="weighted",zero_division=0),
         "accuracy":accuracy_score(y,p),"per_class":{k:report[k] for k in LABELS},
         "confusion_matrix":confusion_matrix(y,p,labels=range(7)).tolist()}
    eligible=[r for r in records if not r["first_appearance"]]
    for name,value in (("shift",True),("nonshift",False)):
        sub=[r for r in eligible if r["gold_shift"] is value]
        sy=[r["label"] for r in sub]; sp=[LABELS.index(r["predicted_emotion"]) for r in sub]
        out[name]={"support":len(sub),"macro_f1":f1_score(sy,sp,labels=range(7),average="macro",zero_division=0) if sub else None,
                   "accuracy":accuracy_score(sy,sp) if sub else None}
    gs=[int(r["gold_shift"]) for r in eligible]; ps=[int(r["predicted_shift"]) for r in eligible]
    precision,recall,f1,_=precision_recall_fscore_support(gs,ps,average="binary",zero_division=0)
    out["binary_shift"]={"precision":precision,"recall":recall,"f1":f1,"support":sum(gs),"eligible":len(gs)}
    shifts=[r for r in eligible if r["gold_shift"]]
    persistence=sum(r["predicted_emotion"]==r["previous_gold_emotion"] for r in shifts)
    out["persistence_error"]={"count":persistence,"gold_shift_support":len(shifts),
                              "rate":persistence/len(shifts) if shifts else None,
                              "definition":"gold shift and current prediction equals previous same-speaker gold emotion"}
    return out


def dialogue_paired_bootstrap(records_a,records_b,metric="macro_f1",n=2000,seed=2026):
    a={(r["dialogue_id"],r["utterance_id"]):r for r in records_a}; b={(r["dialogue_id"],r["utterance_id"]):r for r in records_b}
    if set(a)!=set(b): raise ValueError("Paired predictions do not cover identical utterances")
    dialogues=sorted({k[0] for k in a}); rng=np.random.default_rng(seed); diffs=[]
    by_dialogue={d:[k for k in a if k[0]==d] for d in dialogues}
    for _ in range(n):
        sampled=rng.choice(dialogues,len(dialogues),replace=True); ra=[]; rb=[]
        for instance,d in enumerate(sampled):
            for k in by_dialogue[d]:
                # Duplicate dialogue samples receive unique IDs to preserve cluster resampling semantics.
                ra.append({**a[k],"dialogue_id":instance}); rb.append({**b[k],"dialogue_id":instance})
        diffs.append(metrics_from_records(ra)[metric]-metrics_from_records(rb)[metric])
    return {"metric":metric,"a_minus_b_mean":float(np.mean(diffs)),"ci95":[float(np.quantile(diffs,.025)),float(np.quantile(diffs,.975))],
            "resamples":n,"unit":"dialogue"}


def measure_latency(model,batch,device,warmup=5,repeats=20):
    clean={k:v.to(device) for k,v in batch.items() if torch.is_tensor(v) and k!="labels"}
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup): model(**clean)
        if device.type=="cuda": torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(repeats): model(**clean)
        if device.type=="cuda": torch.cuda.synchronize()
    return 1000*(time.perf_counter()-start)/(repeats*len(batch["labels"]))
