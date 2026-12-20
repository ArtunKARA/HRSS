"""Post-hoc diagnostics. No selection logic."""
from states import ROOT,pd,np,Path,sys


def summarize(out):
    out.mkdir(exist_ok=False)
    base=ROOT/"sync"
    rows=[]
    for f in sorted(base.glob("*/by_fold.csv")):
        d=pd.read_csv(f)
        if len(d)!=46:
            continue
        for mode,part in d.groupby("mode"):
            t=part.query("split=='block4'").iloc[0]
            rows.append(dict(variant=f.parent.name,mode=mode,tail_f1=t.f1,tail_power=t.power,
                             failures=sum(part.fpr>=.01),max_fpr=part.fpr.max(),max_normal=part.clean_fpr.max()))
    pd.DataFrame(rows).to_csv(out/"variants.csv",index=False)
    rows=[]
    for source in ["stable","holdout","grid_fit"]:
        d=pd.read_csv(base/source/("stress.csv" if source=="stable" else "cases.csv"))
        d["drive"]=np.array(["BLO","BHL","BHR","BRU","HR","HL"])[d.channel//3]
        for (mode,drive,kind),q in d.query("family=='voltage' and amp==.03").groupby(["mode","drive","kind"]):
            rows.append(dict(source=source,mode=mode,drive=drive,kind=kind,
                             hits=q.hits.sum(),changed=q.changed.sum(),recall=q.hits.sum()/q.changed.sum()))
    pd.DataFrame(rows).to_csv(out/"drives.csv",index=False)
    d=pd.read_csv(base/"holdout/cases.csv")
    rng=np.random.default_rng(866)
    rows=[]
    for (mode,kind),q in d.groupby(["mode","kind"]):
        b=q.groupby("group")[["hits","changed"]].sum().values
        h,n=b[rng.integers(len(b),size=(5000,len(b)))].sum(axis=1).T
        lo,hi=np.quantile(h/n,[.025,.975])
        rows.append(dict(mode=mode,kind=kind,cycles=len(b),low=lo,high=hi))
    print(pd.DataFrame(rows))
    pd.DataFrame(rows).to_csv(out/"intervals.csv",index=False)


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
