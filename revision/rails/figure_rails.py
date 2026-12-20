"""Draw directly from the independently recounted results."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
root=Path(sys.argv[1])
df=pd.read_csv(root/"verified/intervals.csv").query("protocol=='group'").set_index(["mode","channel"])
folds=pd.read_csv(root/"verified/folds.csv").query("protocol=='group'")
stress=pd.read_csv(root/"verified/stress.csv").query("channel=='rails' and gain=='changed'")
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout="constrained",gridspec_kw=dict(width_ratios=[1.25,1,1]))
for ax,title in zip(axs,["A   Recorded power deviations","B   Injected rail deviations","C   False-positive rate"]):
    ax.set_title(title,loc="left",pad=14,fontsize=12,weight="bold")
    ax.grid(axis="x",alpha=.2)
    ax.set_axisbelow(True)
for i,mode in enumerate(["standard","optimized"]):
    for j,channel in enumerate(["HR","HL"]):
        r=df.loc[(mode,channel)]
        y=3-(2*i+j)
        a,b=100*r.old_tp/r.positive,100*r.recall
        axs[0].plot([a,b],[y,y],color="#adb4bc",lw=3)
        for val,c,label in [(a,"#778390","Previous"),(b,"#006b64","New")]:
            axs[0].scatter(val,y,c=c,s=55,label=label if y==3 else None,zorder=3)
        axs[0].text(b+3,y,f"{b:.1f}",va="center",color="#00534e")
    f=folds[folds["mode"]==mode]
    for j,source in enumerate(["gated/matched.csv","locked/challenge.csv"]):
        y=3-(2*i+j)
        v=stress[(stress["mode"]==mode)&(stress.source==source)].rate.item()*100
        axs[1].barh(y,v,height=.54,color=["#45708c","#006b64"][j])
        axs[1].text(v+2,y,f"{v:.1f}",va="center")
    for j,(col,den) in enumerate([("fp",f.fp+f.tn),("clean_fp",f.clean_n)]):
        y=3-(2*i+j)
        v=f[col]/den*100
        axs[2].scatter(v,np.full(len(v),y),s=35,color="#9aa5ae",alpha=.9)
        axs[2].scatter(100*f[col].sum()/den.sum(),y,s=72,marker="D",color="#006b64")
for ax,labels in zip(axs,[["Standard HR","Standard HL","Optimized HR","Optimized HL"],
                          ["Standard I","Standard II","Optimized I","Optimized II"],
                          ["Standard","Clean","Optimized","Clean"]]):
    ax.set_yticks([3,2,1,0],labels)
    ax.set_ylim(-.9,3.55)
    ax.set_xlim(0,2.2 if ax==axs[2] else 100)
    ax.set_xlabel("False-positive rate (%)" if ax==axs[2] else "Recall (%)")
axs[0].legend(loc="lower center",ncol=2,frameon=False,fontsize=9)
axs[2].axvline(1,color="#a44820",ls="--")
axs[2].text(.06,-.68,"Dots = folds    Diamond = pooled",fontsize=9)
for ext in ["png","pdf"]:
    with (root/"verified"/("rails."+ext)).open("xb") as f:
        fig.savefig(f,format=ext,dpi=120)
