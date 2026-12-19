from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

LABELS=["anger","disgust","fear","joy","neutral","sadness","surprise"]
L2I={x:i for i,x in enumerate(LABELS)}

def recompute(df):
    y=df.label.astype(int); p=df.predicted_emotion.map(L2I)
    eligible=df[~df.first_appearance.astype(bool)]
    shift=eligible[eligible.gold_shift.astype(bool)]; non=eligible[~eligible.gold_shift.astype(bool)]
    def macro(x): return f1_score(x.label.astype(int),x.predicted_emotion.map(L2I),labels=range(7),average="macro",zero_division=0)
    pr=precision_recall_fscore_support(eligible.gold_shift.astype(int),eligible.predicted_shift.astype(int),average="binary",zero_division=0)
    return {"macro_f1":f1_score(y,p,labels=range(7),average="macro",zero_division=0),
            "weighted_f1":f1_score(y,p,labels=range(7),average="weighted",zero_division=0),
            "accuracy":accuracy_score(y,p),"shift_macro_f1":macro(shift),"nonshift_macro_f1":macro(non),
            "shift_precision":pr[0],"shift_recall":pr[1],"shift_f1":pr[2],
            "persistence_error":float((shift.predicted_emotion==shift.previous_gold_emotion).mean())}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--runs-root",type=Path,required=True); ap.add_argument("--output",type=Path,default=Path("results/no_bypass_summary.csv")); a=ap.parse_args()
    rows=[]
    for seed in (17,29,43):
        run=a.runs_root/f"no_bypass_seed{seed}"; pred=run/"test_predictions.jsonl"
        if not pred.exists(): raise FileNotFoundError(f"Missing completed prediction file: {pred}")
        status=json.loads((run/"status.json").read_text())
        if status.get("status")!="complete": raise RuntimeError(f"Run is not complete: {run}")
        rows.append({"seed":seed,**recompute(pd.read_json(pred,lines=True))})
    per=pd.DataFrame(rows); summary={"model":"EmotionShift (no bypass)","seeds":3}
    for col in per.columns[1:]: summary[col+"_mean"]=per[col].mean(); summary[col+"_sd"]=per[col].std(ddof=1)
    a.output.parent.mkdir(parents=True,exist_ok=True); per.to_csv(a.output.with_name("no_bypass_per_seed.csv"),index=False); pd.DataFrame([summary]).to_csv(a.output,index=False)
    print(pd.DataFrame([summary]).to_string(index=False))
if __name__=="__main__": main()

