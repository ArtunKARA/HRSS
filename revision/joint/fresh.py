"""Independent end-to-end replay without cached model scores."""
from budget import *
from rail import fit as original
from sklearn.model_selection import GroupKFold


def fresh(a):
    g=a["g"]
    folds=[te for _,te in GroupKFold(5,shuffle=True,random_state=20261222).split(g,groups=g)]
    for i,te in enumerate(folds):
        va=folds[(i+1)%5]
        yield f"fresh{i}",np.flatnonzero(~np.isin(g,g[np.r_[va,te]])),va,te


def run(out,partition=fresh):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in partition(a):
            print(mode,name,flush=True)
            groups=np.unique(g[tr])
            assert not set(groups)&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            ref=np.isin(n["g"],groups)
            tau=tolerance(n["x"][ref],n["t"][ref],n["g"][ref])
            tree=cKDTree(phase(n["x"][ref],n["t"][ref]))
            ix=np.r_[va,te]
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            x=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]]).round()
            t=np.r_[a["t"][ix],n["t"][clean],n["t"][cal]]
            dist,stall=detect(tree,x,t,ids)
            motion=prior((np.minimum(dist,prior(dist,ids))>100*tau)|stall,ids)
            motion[np.r_[True,ids[1:]!=ids[:-1]]]=False
            scores=[]
            for fn,args in [(original,()),(fit,())]+[(fit,(s,2)) for s in SEEDS]:
                support,models,r,h=fn(n,groups,*args)
                np.testing.assert_array_equal(np.sort(np.r_[r,h]),groups)
                scores.append(predict(x,ids,support,models))
            bag=combine(scores[2:],ids).max(1)
            e=(combine(scores[:2],ids).max(1)+bag)/2
            held=confidence(e,bag,ids)
            limit=max(-np.log(.04),limits(held[:len(va)],a["y"][va]==0,held[-len(cal):],.004))
            p=motion|(held>=limit)
            np.savez_compressed(out/f"{mode}_{name}.npz",te=te,va=va,tr=tr,power=held,
                                limit=limit,motion=motion,cutoff=100*tau,clean=clean)
            pred=p[len(va):len(ix)]
            for i in np.unique(g[te]):
                k=g[te]==i
                y=a["y"][te][k]
                ctrl=p[len(ix):-len(cal)][n["g"][clean]==i]
                rows.append(dict(mode=mode,split=name,group=i,limit=limit,cutoff=100*tau,
                                 tp=sum(y&pred[k]),pos=sum(y),fp=sum((y==0)&pred[k]),
                                 neg=sum(y==0),clean_fp=sum(ctrl),clean_n=len(ctrl)))
    df=pd.DataFrame(rows)
    df.to_csv(out/"cases.csv",mode="x",index=False)
    report(df,out)


if __name__=="__main__":
    run(Path(sys.argv[1]),splits if "--main" in sys.argv else fresh)
