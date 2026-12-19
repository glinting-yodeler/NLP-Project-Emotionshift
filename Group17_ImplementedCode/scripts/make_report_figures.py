from pathlib import Path
import json
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

out=Path("report/figures"); out.mkdir(parents=True,exist_ok=True)
per=pd.read_csv("results/per_seed_results.csv")
summary=pd.read_csv("results/summary.csv")
models=["baseline_a","baseline_b","emotionshift"]
model_labels=["Current", "History", "EmotionShift"]
seeds=[17,29,43]
labels=["anger","disgust","fear","joy","neutral","sadness","surprise"]
plt.rcParams.update({"font.family":"Times New Roman","font.size":8,"axes.labelsize":8,"axes.titlesize":8,"legend.fontsize":8,"xtick.labelsize":8,"ytick.labelsize":8})

# Paired seeds expose stability that an aggregate bar chart hides.
fig,ax=plt.subplots(figsize=(3.45,2.05)); x=np.arange(3)
styles=[("#4C78A8","o"),("#F58518","s"),("#54A24B","^")]
for seed,(color,marker) in zip(seeds,styles):
    vals=[100*float(per[(per.model_key==m)&(per.seed==seed)].macro_f1.iloc[0]) for m in models]
    ax.plot(x,vals,color=color,marker=marker,linewidth=1.25,markersize=4,label=f"Seed {seed}")
means=[100*float(per[per.model_key==m].macro_f1.mean()) for m in models]
ax.scatter(x,means,color="black",marker="D",s=18,zorder=5,label="Mean")
ax.set_ylabel("Test macro-F1 (%)"); ax.set_xticks(x,model_labels); ax.set_ylim(44.5,50.5); ax.set_yticks(np.arange(45,51,1))
ax.grid(axis="y",color="0.88",linewidth=.5); ax.set_axisbelow(True); ax.legend(frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.5,1.02),borderaxespad=0)
for spine in ("top","right"): ax.spines[spine].set_visible(False)
fig.tight_layout(rect=(0,0,1,.80),pad=.35); fig.savefig(out/"seed_variability.pdf",bbox_inches="tight"); fig.savefig(out/"seed_variability.png",dpi=220,bbox_inches="tight"); plt.close(fig)

# Class-wise deltas identify where context helps or hurts.
class_means={}
for model in models:
    vals=[]
    for seed in seeds:
        d=json.loads((Path("runs")/f"{model}_seed{seed}"/"test_metrics.json").read_text())
        vals.append([100*d["per_class"][lab]["f1-score"] for lab in labels])
    class_means[model]=np.mean(vals,axis=0)
delta=np.vstack([class_means["baseline_b"]-class_means["baseline_a"],class_means["emotionshift"]-class_means["baseline_a"]])
limit=max(3,float(np.abs(delta).max())); norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
fig,ax=plt.subplots(figsize=(3.45,1.18)); im=ax.imshow(delta,cmap="RdBu",norm=norm,aspect="auto")
ax.set_xticks(range(7),["Ang.","Dis.","Fear","Joy","Neu.","Sad.","Sur."],rotation=35,ha="right")
ax.set_yticks([0,1],["B - A","C - A"])
for i in range(2):
    for j in range(7):
        ax.text(j,i,f"{delta[i,j]:+.1f}",ha="center",va="center",fontsize=8,
                color="white" if abs(delta[i,j])>limit*.55 else "black")
cbar=fig.colorbar(im,ax=ax,fraction=.035,pad=.025); cbar.set_label("F1 change (points)",fontsize=8); cbar.ax.tick_params(labelsize=8)
fig.tight_layout(pad=.3); fig.savefig(out/"class_delta.pdf",bbox_inches="tight"); fig.savefig(out/"class_delta.png",dpi=220,bbox_inches="tight"); plt.close(fig)

# Aggregate metrics retained for the report's descriptive overview.
fig,ax=plt.subplots(figsize=(3.45,1.38)); x=np.arange(3); w=.34
ax.bar(x-w/2,100*summary.macro_f1_mean,w,yerr=100*summary.macro_f1_std,label="Macro-F1",color="#4C78A8",capsize=2)
ax.bar(x+w/2,100*summary.weighted_f1_mean,w,yerr=100*summary.weighted_f1_std,label="Weighted-F1",color="#F58518",capsize=2,hatch="//")
ax.set_ylabel("Test F1 (%)"); ax.set_xticks(x,model_labels); ax.set_ylim(0,80); ax.grid(axis="y",color="0.88",linewidth=.5); ax.set_axisbelow(True); ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,1.08),borderaxespad=0)
for spine in ("top","right"): ax.spines[spine].set_visible(False)
fig.tight_layout(pad=.35); fig.savefig(out/"overall_results.pdf",bbox_inches="tight"); fig.savefig(out/"overall_results.png",dpi=220,bbox_inches="tight"); plt.close(fig)

# Transition means show the stable-turn/shift/persistence trade-off.
fig,ax=plt.subplots(figsize=(3.45,1.42)); x=np.arange(3); w=.23
ax.bar(x-w,100*summary.shift_macro_f1_mean,w,label="Gold-shift macro-F1",color="#4C78A8")
ax.bar(x,100*summary.nonshift_macro_f1_mean,w,label="Non-shift macro-F1",color="#F58518",hatch="//")
ax.bar(x+w,100*summary.persistence_rate_mean,w,label="Persistence error ↓",color="#54A24B",hatch="xx")
ax.set_ylabel("Test metric (%)"); ax.set_xticks(x,model_labels); ax.set_ylim(0,65); ax.grid(axis="y",color="0.88",linewidth=.5); ax.set_axisbelow(True); ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,1.09),borderaxespad=0,ncol=3)
for spine in ("top","right"): ax.spines[spine].set_visible(False)
fig.tight_layout(pad=.35); fig.savefig(out/"transition_results.pdf",bbox_inches="tight"); fig.savefig(out/"transition_results.png",dpi=220,bbox_inches="tight"); plt.close(fig)
