from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family":"Times New Roman"})
out=Path("report/figures"); out.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(figsize=(3.45,2.55)); ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis("off")

def box(x,y,w,h,text,fc="#EAF2F8",ec="#315A7D",size=8):
    p=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.08",facecolor=fc,edgecolor=ec,linewidth=.9)
    ax.add_patch(p); ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=size); return p
def arrow(a,b,**kw):
    color=kw.pop("color","#333333")
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=8,linewidth=.9,color=color,**kw))

box(1.3,8.85,7.4,.75,"Causal window: 8 prior turns + target $t$",fc="#F5F5F5",ec="#555555")
box(2.2,7.25,5.6,.95,"Shared RoBERTa + mean pooling\n$u_i$ (768-D)")
box(.05,5.75,2.55,.95,"Speaker ID\n$e_i$ (32-D)",fc="#FFF2CC",ec="#8A6D1D")
box(3.0,5.75,4.45,.95,"$x_i=[u_i;e_i]$\n800-D per turn")
box(3.0,4.05,4.45,.95,"Causal GRU (256 units)\nReset per window",fc="#E8F5E9",ec="#357A38")
box(3.0,2.35,4.45,.95,"Fuse $u_t$ and $h_t$\n1,024-D input",fc="#FCE8E6",ec="#A33A2B")
box(3.0,.65,4.45,.95,"Dropout + linear\n7 logits $z_t$",fc="#F3E5F5",ec="#6A3D78")

arrow((5,8.85),(5,8.2)); arrow((5,7.25),(5,6.7)); arrow((2.6,6.25),(3.0,6.25)); arrow((5,5.75),(5,5.0)); arrow((5,4.05),(5,3.3)); arrow((5,2.35),(5,1.6))
arrow((7.8,7.7),(8.8,7.7),color="#B23A2B")
arrow((8.8,7.7),(8.8,2.82),color="#B23A2B")
arrow((8.8,2.82),(7.45,2.82),color="#B23A2B")
ax.text(9.15,5.3,"current $u_t$ bypass",rotation=90,ha="center",va="center",fontsize=8,color="#9B2C20")
fig.tight_layout(pad=.1); fig.savefig(out/"architecture.pdf",bbox_inches="tight"); fig.savefig(out/"architecture.png",dpi=240,bbox_inches="tight"); plt.close(fig)
