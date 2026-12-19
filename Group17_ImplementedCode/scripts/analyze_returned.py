from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

LABELS=["anger","disgust","fear","joy","neutral","sadness","surprise"]
MODELS={"baseline_a":"Current RoBERTa","baseline_b":"History RoBERTa","emotionshift":"EmotionShift"}
SEEDS=[17,29,43]

def metrics(d):
    y=d.label.astype(int).to_numpy(); p=d.predicted_emotion.map({x:i for i,x in enumerate(LABELS)}).to_numpy()
    eligible=d[~d.first_appearance.astype(bool)]; shift=eligible[eligible.gold_shift.astype(bool)]; non=eligible[~eligible.gold_shift.astype(bool)]
    def mf(x):
        yy=x.label.astype(int); pp=x.predicted_emotion.map({z:i for i,z in enumerate(LABELS)})
        return f1_score(yy,pp,labels=range(7),average="macro",zero_division=0)
    pr=precision_recall_fscore_support(eligible.gold_shift.astype(int),eligible.predicted_shift.astype(int),average="binary",zero_division=0)
    persist=(shift.predicted_emotion==shift.previous_gold_emotion).mean()
    return {"macro_f1":f1_score(y,p,labels=range(7),average="macro",zero_division=0),"weighted_f1":f1_score(y,p,labels=range(7),average="weighted",zero_division=0),"accuracy":accuracy_score(y,p),"shift_macro_f1":mf(shift),"nonshift_macro_f1":mf(non),"predicted_shift_precision":pr[0],"predicted_shift_recall":pr[1],"predicted_shift_f1":pr[2],"persistence_rate":persist}

def load(model,seed,split="test"):
    return pd.read_json(Path("runs")/f"{model}_seed{seed}"/f"{split}_predictions.jsonl",lines=True)

def ensemble(model):
    frames=[load(model,s) for s in SEEDS]; base=frames[0].copy(); probs=np.mean(np.stack([np.stack(f.probabilities) for f in frames]),0); pred=probs.argmax(1)
    base["predicted_emotion"]=[LABELS[i] for i in pred]; previous={}; pp=[]; ps=[]
    for r in base.itertuples():
        key=(r.dialogue_id,r.speaker_id); prior=previous.get(key); pp.append(None if prior is None else LABELS[prior]); ps.append(None if prior is None else bool(pred[r.Index]!=prior)); previous[key]=pred[r.Index]
    base["previous_predicted"]=pp; base["predicted_shift"]=ps
    return base

def paired_boot(a,b,n=5000,seed=2026):
    assert list(zip(a.dialogue_id,a.utterance_id))==list(zip(b.dialogue_id,b.utterance_id))
    dialogues=np.array(sorted(a.dialogue_id.unique())); rng=np.random.default_rng(seed)
    def cms(d):
        out=[]
        for did in dialogues:
            x=d[d.dialogue_id==did]; y=x.label.astype(int).to_numpy(); p=x.predicted_emotion.map({z:i for i,z in enumerate(LABELS)}).to_numpy(); cm=np.zeros((7,7),dtype=np.int64); np.add.at(cm,(y,p),1); out.append(cm)
        return np.stack(out)
    ca,cb=cms(a),cms(b); counts=rng.multinomial(len(dialogues),np.full(len(dialogues),1/len(dialogues)),size=n); ac=np.einsum("nd,dij->nij",counts,ca); bc=np.einsum("nd,dij->nij",counts,cb)
    def macro(cm):
        tp=np.diagonal(cm,axis1=1,axis2=2); denom=cm.sum(1)+cm.sum(2); f=np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom!=0); return f.mean(1)
    diffs=macro(ac)-macro(bc)
    return {"difference":"first_minus_second macro-F1","estimate":metrics(a)["macro_f1"]-metrics(b)["macro_f1"],"bootstrap_mean":float(np.mean(diffs)),"ci95":[float(np.quantile(diffs,.025)),float(np.quantile(diffs,.975))],"resamples":n,"unit":"dialogue","seed_handling":"probabilities averaged across the three matched seeds before one prediction per utterance"}

def persistence_bootstrap(models,n=5000,seed=2026):
    dialogues=np.array(sorted(next(iter(models.values())).dialogue_id.unique())); rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(dialogues),np.full(len(dialogues),1/len(dialogues)),size=n)
    numerators={}; denominator=[]
    for model,d in models.items():
        nums=[]; dens=[]
        for did in dialogues:
            x=d[(d.dialogue_id==did)&d.gold_shift.fillna(False).astype(bool)]
            nums.append(int((x.predicted_emotion==x.previous_gold_emotion).sum())); dens.append(len(x))
        numerators[model]=np.asarray(nums); 
        if not len(denominator): denominator=np.asarray(dens)
        elif not np.array_equal(denominator,dens): raise ValueError("Gold-shift supports differ across paired models")
    denom=counts@denominator
    rates={m:(counts@v)/denom for m,v in numerators.items()}
    point={m:numerators[m].sum()/denominator.sum() for m in models}
    out={}
    for name,first,second in [("history_minus_current","baseline_b","baseline_a"),("emotionshift_minus_history","emotionshift","baseline_b"),("emotionshift_minus_current","emotionshift","baseline_a")]:
        diff=rates[first]-rates[second]; out[name]={"difference":"first_minus_second persistence-error rate","estimate":float(point[first]-point[second]),"bootstrap_mean":float(diff.mean()),"ci95":[float(np.quantile(diff,.025)),float(np.quantile(diff,.975))],"resamples":n,"unit":"dialogue","seed_handling":"probabilities averaged across the three matched seeds before one prediction per utterance"}
    return out

rows=[]
for model in MODELS:
    for seed in SEEDS:
        d=load(model,seed); m=metrics(d); saved=json.loads((Path("runs")/f"{model}_seed{seed}"/"test_metrics.json").read_text())
        for k in ("macro_f1","weighted_f1","accuracy"):
            if not np.isclose(m[k],saved[k],atol=1e-12): raise ValueError(f"Metric mismatch {model} {seed} {k}")
        rows.append({"model_key":model,"model":MODELS[model],"seed":seed,**m})
out=Path("results"); out.mkdir(exist_ok=True); per=pd.DataFrame(rows); per.to_csv(out/"per_seed_results.csv",index=False)
agg=per.groupby(["model_key","model"],sort=False).agg({c:["mean","std"] for c in ["macro_f1","weighted_f1","accuracy","shift_macro_f1","nonshift_macro_f1","predicted_shift_precision","predicted_shift_recall","predicted_shift_f1","persistence_rate"]})
agg.columns=[f"{a}_{b}" for a,b in agg.columns]; agg.reset_index().to_csv(out/"summary.csv",index=False)
ens={m:ensemble(m) for m in MODELS}; boot={"history_minus_current":paired_boot(ens["baseline_b"],ens["baseline_a"]),"emotionshift_minus_history":paired_boot(ens["emotionshift"],ens["baseline_b"])}
(out/"bootstrap.json").write_text(json.dumps(boot,indent=2)); print(agg); print(json.dumps(boot,indent=2))
pboot=persistence_bootstrap(ens); (out/"persistence_bootstrap.json").write_text(json.dumps(pboot,indent=2)); print(json.dumps(pboot,indent=2))
