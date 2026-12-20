"""Summarize results, keeping target/source direction explicit."""
import pandas as pd
from pathlib import Path
import sys

root=Path(sys.argv[1])
d=pd.read_csv(root/"results/metrics.csv")
c=pd.read_csv(root/"controls/stress.csv")
aug=pd.read_csv(root/"augmentation/augmentation.csv")
c["mode"]=c.target
c["protocol"]=c.scenario
c["model"]="full"
aug["protocol"]=aug.protocol+"_"+aug.clock
frame=pd.concat([d,c,aug],ignore_index=True)
stats=frame.groupby(["protocol","mode","model"]).agg(
    n=("fold","size"),f1=("f1","mean"),sd=("f1","std"),ap=("ap","mean"),
    precision=("precision","mean"),recall=("recall","mean"),fpr=("fpr","mean"),
    hits=("hits","sum"),segments=("segments","sum"),inconsistent=("inconsistent","mean"))
assert len(frame)==218
stats.to_csv(root/"summary.csv",mode="x")
print(stats.loc[["group_clean_clock","group_-0.25","group_0.25","ordered_clean_clock"],
                ["f1","ap","inconsistent"]].round(4))
