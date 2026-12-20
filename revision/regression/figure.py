"""Render directly from the audited counts."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

root=Path(sys.argv[1])
d=pd.read_csv(root/"verified/summary.csv")
d=d[(d.protocol=="group")&d.policy.isin(["old_split","selected"])]
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
fig,axs=plt.subplots(1,3,figsize=(11.6,4.5))
fig.subplots_adjust(top=.77,bottom=.23,wspace=.35)
for ax,metric,title,lim in zip(axs,["recall","fp","clean_fp"],
        ["Power recall (%)","False positives","Clean-run false positives"],[101,600,600]):
    for j,(key,label,color) in enumerate([("old_split","Previous split budget","#828b9b"),
                                          ("selected","Validation-selected rule","#006d65")]):
        v=d[d.policy==key].set_index("mode").loc[["standard","optimized"],metric]
        if metric=="recall":
            v=v*100
        bars=ax.bar(np.arange(2)+(j-.5)*.36,v,width=.345,label=label,color=color)
        ax.bar_label(bars,fmt="%.1f" if metric=="recall" else "%d",padding=3,fontsize=11)
    ax.set_xticks([0,1],["Standard","Optimized"])
    ax.set_ylim(0,lim)
    ax.set_title(title,fontsize=13,pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
axs[0].axhline(70,color="#99451a",ls="--",lw=1,zorder=1)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=2,loc="lower center",frameon=False)
fig.suptitle("Run-disjoint evaluation across five folds",fontsize=16)
for ext in ["png","pdf"]:
    with (root/"verified"/("comparison."+ext)).open("xb") as f:
        fig.savefig(f,format=ext,dpi=125)
