from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from .data import LABELS

def add_transition_fields(pred):
    pred=pred.sort_values(["split","dialogue_id","utterance_id"],kind="stable").copy()
    prev_pred=[]
    for (_,did),g in pred.groupby(["split","dialogue_id"],sort=False):
        last={}
        for r in g.itertuples(): prev_pred.append(last.get(r.local_speaker_id)); last[r.local_speaker_id]=r.predicted_emotion
    pred["previous_predicted_emotion"]=prev_pred
    pred["predicted_shift"]=(~pred.first_appearance)&(pred.predicted_emotion!=pred.previous_predicted_emotion)
    return pred

def evaluate(pred):
    pred=add_transition_fields(pred); y=pred.gold_emotion; p=pred.predicted_emotion; ids=list(range(7))
    yi=y.map({x:i for i,x in enumerate(LABELS)}); pi=p.map({x:i for i,x in enumerate(LABELS)})
    report=classification_report(yi,pi,labels=ids,target_names=LABELS,output_dict=True,zero_division=0)
    out={"support":len(pred),"accuracy":accuracy_score(yi,pi),"macro_f1":f1_score(yi,pi,labels=ids,average="macro",zero_division=0),"weighted_f1":f1_score(yi,pi,labels=ids,average="weighted",zero_division=0),"per_class":report,"confusion_matrix":confusion_matrix(yi,pi,labels=ids).tolist()}
    eligible=pred[~pred.first_appearance]
    for name,sub in [("shift",eligible[eligible.gold_shift]),("non_shift",eligible[~eligible.gold_shift])]:
        sy=sub.gold_emotion.map({x:i for i,x in enumerate(LABELS)}); sp=sub.predicted_emotion.map({x:i for i,x in enumerate(LABELS)})
        out[name]={"support":len(sub),"macro_f1":f1_score(sy,sp,labels=ids,average="macro",zero_division=0),"weighted_f1":f1_score(sy,sp,labels=ids,average="weighted",zero_division=0),"accuracy":accuracy_score(sy,sp) if len(sub) else None}
    pr=precision_recall_fscore_support(eligible.gold_shift.astype(int),eligible.predicted_shift.astype(int),average="binary",zero_division=0)
    out["binary_shift"]={"support":len(eligible),"precision":pr[0],"recall":pr[1],"f1":pr[2]}
    gold_shift=eligible[eligible.gold_shift]; persistence=gold_shift.predicted_emotion==gold_shift.previous_gold_emotion
    out["persistence_error"]={"count":int(persistence.sum()),"support":len(gold_shift),"rate":float(persistence.mean()) if len(gold_shift) else None}
    return out,pred

def dump_metrics(metrics,path):
    with open(path,"w",encoding="utf-8") as f: json.dump(metrics,f,indent=2,default=lambda x: x.item() if hasattr(x,"item") else x)
