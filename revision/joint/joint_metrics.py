"""Post-inference attribution and cycle bootstrap for the two frozen candidates."""
from bag import *
from joint import measure,summarize


def audit(out):
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in splits(a):
            z=np.load(out/f"{mode}_{name}.npz")
            for key,idx in zip(("tr","va","te"),(tr,va,te)):
                np.testing.assert_array_equal(z[key],idx)
            clean=z["clean"]
            np.testing.assert_array_equal(clean,np.flatnonzero(np.isin(n["g"],a["g"][te])))
            p=(z["power"]>=z["limit"])|z["motion"]
            v,t,c,_=np.split(p,np.cumsum([len(va),len(te),len(clean)]))
            for i in np.unique(a["g"][te]):
                k=a["g"][te]==i
                y=a["y"][te][k]
                ctrl=c[n["g"][clean]==i]
                rows.append(dict(mode=mode,split=name,group=i,limit=z["limit"].item(),
                                 cutoff=z["cutoff"].item(),tp=sum(y&t[k]),pos=sum(y),
                                 fp=sum((y==0)&t[k]),neg=sum(y==0),clean_fp=sum(ctrl),clean_n=len(ctrl)))
    df=pd.DataFrame(rows)
    df.to_csv(out/"cases.csv",index=False,mode="x")
    return df


def report(df,out):
    meta=pd.read_csv(ROOT/"specialists/provenance.csv")
    d=df.merge(meta[["mode","group","kind","channels"]],on=["mode","group"],validate="many_to_one")
    assert len(d)==len(df)
    d["protocol"]=d.split.str.replace(r"^(group|repeat|check|fresh)\d$",r"\1",regex=True)
    for kind in ["power","HR","HL"]:
        k=d.kind.eq("power")
        if kind!="power":
            k &= d.channels.str.contains("_"+kind+"_")
        for value in ["pos","tp"]:
            d[kind+"_"+value]=d[value].where(k,0)
    fields=["pos","tp","fp","neg","clean_fp","clean_n","power_pos","power_tp","HR_pos","HR_tp","HL_pos","HL_tp"]
    def scores(b):
        b["f1"]=2*b.tp/(b.pos+b.tp+b.fp)
        b["fpr"]=b.fp/b.neg
        b["clean_fpr"]=b.clean_fp/b.clean_n
        for key in ["power","HR","HL"]:
            b[key]=b[key+"_tp"]/b[key+"_pos"].replace(0,np.nan)
        return b
    folds=scores(d.groupby(["mode","split"])[fields].sum())
    pooled=scores(d.groupby(["mode","protocol"])[fields].sum())
    pooled["max_fpr"]=d.groupby(["mode","protocol"]).apply(
        lambda x:folds.loc[x.name[0]].loc[x.split.unique()].fpr.max(),include_groups=False)
    print(pooled[["f1","power","fpr","max_fpr","clean_fpr","HR","HL"]].round(5).to_string())
    folds.to_csv(out/"by_fold.csv",mode="x")
    pooled.to_csv(out/"pooled.csv",mode="x")
    d.groupby(["mode","protocol","kind"])[fields[:4]].sum().to_csv(out/"families.csv",mode="x")
    rng=np.random.default_rng(731)
    intervals=[]
    for (mode,protocol),x in d.groupby(["mode","protocol"]):
        if protocol.startswith("block"):
            continue
        assert x.group.is_unique and x.pos.sum()+x.neg.sum()==len(read(mode)["y"])
        b=x[fields].to_numpy()
        boot=scores(pd.DataFrame(b[rng.integers(len(x),size=(5000,len(x)))].sum(1),columns=fields))
        for metric in ["f1","fpr","power","HR","HL"]:
            q=boot[metric].dropna()
            intervals.append(dict(mode=mode,protocol=protocol,metric=metric,valid=len(q),
                                  low=q.quantile(.025),high=q.quantile(.975)))
    pd.DataFrame(intervals).to_csv(out/"intervals.csv",mode="x",index=False)


if __name__=="__main__":
    out=Path(sys.argv[1])
    if out.name=="ensemble":
        cases=measure(out.parent,out.name).query("policy=='joint'")
    else:
        cases=audit(out)
    report(cases,out)
