from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(sys.argv[1])
df = pd.read_csv(out/"split_summary.csv").set_index(["source","protocol","model"])
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42})
fig, axes = plt.subplots(1,2,figsize=(11,5),layout="constrained")
for ax, metric, title in zip(axes, ["f1","ap"], ["A   Random forest by split", "B   Unseen runs by method"]):
    labels = (["Random rows","Held-out runs","Other mode"] if metric=="f1" else
              ["RF + lags","LOF","LSTM","RF","RF + SMOTE"])
    keys = ([(p,"RF") for p in ["row","group","transfer"]] if metric=="f1" else
            [("group",m) for m in ["RF_delta","LOF","LSTM","RF","RF_smote"]])
    for mode,offset,color,mk in [("standard",-.12,"#00685c","o"),("optimized",.12,"#a9410a","s")]:
        rows = df.loc[[(mode,*k) for k in keys]]
        ax.errorbar(rows[metric], np.arange(len(labels))+offset, xerr=rows[metric+"_sd"].fillna(0),
                    color=color, fmt=mk, label=mode.capitalize()+" source", capsize=3)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.5,-.5)
    ax.set_xlim((0,1.02) if metric=="f1" else (.15,.55))
    ax.grid(axis="x",alpha=.25)
    ax.set_xlabel("F1 score" if metric=="f1" else "Average precision")
    ax.set_title(title,loc="left",pad=14)
axes[0].legend(loc="lower right",frameon=False,fontsize=10)
for ext in ["pdf","png"]:
    with (out/f"comparison.{ext}").open("xb") as f:
        fig.savefig(f,format=ext,dpi=180)
