from bench import read,MODES,plan,np,pd,Path,sys,cutoff
from check_shift import recount,paired

root=Path(sys.argv[1])
scores=pd.read_csv(root/"power_group/scores.csv")
assert len(scores)==10
cycles=pd.read_csv(root/"report/cycles.csv")
channels=[]
folds=[]
for mode in MODES:
    a=read(mode)
    preds=[]
    for name,tr,va,te in plan(a):
        if name in ("block2","block3"):
            continue
        ordered=name=="block4"
        folder="power" if ordered else "power_group"
        data=np.load(root/folder/f"{mode}_{name}.npz")
        old=np.load(root/("ordered" if ordered else "group")/f"{mode}_{name}.npz")
        for key,ix in zip(["train","val","test"],[tr,va,te]):
            np.testing.assert_array_equal(data[key],ix)
        v,s=np.split(data["LightGBM"],[len(va)])
        th=cutoff(a["y"][va],v)
        y=a["y"][te]
        flag=s>=th
        if ordered:
            for row in cycles.query("mode==@mode and part=='tail'").itertuples():
                mask=a["g"][te]==row.group
                kind=row.channels.split("_")[-1] if row.kind=="single" else row.kind
                channels.append(dict(mode=mode,group=row.group,kind=kind,positive=y[mask].sum(),
                                     tp=sum(y[mask]&flag[mask]),fp=sum((y[mask]==0)&flag[mask])))
        else:
            row=scores.query("mode==@mode and split==@name").iloc[0]
            recount(row,y,a["e"][te],s,th)
            u,p=np.split(old["baseline"],[len(va)])
            preds.append((te,p>=cutoff(a["y"][va],u),flag))
    ix,p,q=[np.concatenate(r) for r in zip(*preds)]
    np.testing.assert_array_equal(np.sort(ix),np.arange(len(a["g"])))
    folds.append(dict(mode=mode,**paired(a["y"][ix],p,q,a["g"][ix])))
print(scores.groupby("mode")[["f1","ap","fpr"]].mean())
print(pd.DataFrame(folds))
print(pd.DataFrame(channels).groupby(["mode","kind"])[["tp","positive","fp"]].sum())
pd.DataFrame(channels).to_csv(root/"report/power_channels.csv",index=False,mode="x")
pd.DataFrame(folds).to_csv(root/"report/power_group_effect.csv",index=False,mode="x")
