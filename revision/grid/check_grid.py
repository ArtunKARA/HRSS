"""Audit cached decisions, prefix independence, clean controls and uncertainty."""
from policy_grid import *


def run(out):
    d=pd.read_csv(out/"by_fold.csv").set_index(["mode","split"])
    assert len(d)==46
    results=[]
    for m in MODES:
        a,n=read(m),normal(m)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            x,g,s,old,c=load_fold(m,a,n,name,tr,va,te)
            file=np.load(out/f"{m}_{name}.npz")
            cut=file["limits"]
            x,g,s=x[:-c],g[:-c],s[:-c]
            pred=file["p"]
            for k in [slice(None),slice(len(va)+117),g==g[len(va)],g==g[-1]]:
                z=evidence(x[k],g[k],s[k])
                q=policy(x[k],g[k],z,old[k],cut)
                np.testing.assert_array_equal(pred[k],old[k]|q.any(1))
            t=pred[len(va):len(va)+len(te)]
            y=a["y"][te]
            r=d.loc[m,name]
            assert r.tp==sum(t&y) and r.fp==sum(t&(y==0))
            assert r.clean_fp==sum(pred[len(va)+len(te):])
            assert np.all(pred>=old)
            if name=="block4":
                x,g,s,X,h,q,delta=validation(m)
                extra=policy(X,h,evidence(X,h,q),np.zeros(len(h),bool),cut)
                for f,label in enumerate(["position","voltage"]):
                    mask=delta[:,2*f::3].any(1)
                    results.append(dict(mode=m,family=label,changed=sum(mask),hits=sum(extra.any(1)&mask)))
    print("Verified",len(d),"splits. FPR violations",sum(d.fpr>=.01),sum(d.clean_fpr>=.01))
    pd.DataFrame(results).to_csv(out/"validation.csv",index=False,mode="x")
    for folder in ("blind","replication"):
        uncertainty(out/folder)


def uncertainty(folder):
    rng=np.random.default_rng(1221)
    trials=pd.read_csv(folder/"trials.csv")
    records=[]
    for (mode,kind),rows in trials.groupby(["mode","family"]):
        b=rows.groupby("group")[["hits","prior_hits","changed"]].sum().values
        hit,old,total=b[rng.integers(len(b),size=(5000,len(b)))].sum(axis=1).T
        lo,hi=np.quantile(hit/total,[.025,.975])
        records.append(dict(mode=mode,family=kind,cycles=len(b),low=lo,high=hi))
    pd.DataFrame(records).to_csv(folder/"uncertainty.csv",index=False,mode="x")
    print(pd.DataFrame(records))


if __name__=="__main__":
    run(Path(sys.argv[1]))
