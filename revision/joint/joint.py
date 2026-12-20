"""Causal position and update-time monitoring alongside the frozen power expert."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rails"))
from rail import np,pd,read,normal,plan,MODES,ROOT,prior
from locked import evidence_limit
from gated import evidence
from measure import measure,summarize
from scipy.spatial import cKDTree


def phase(x,t):
    return np.column_stack([x[:,::3].round(),100*t])


def detect(tree,x,t,g):
    x=x.round()
    distance=tree.query(phase(x,t))[0]
    reset=np.r_[True,g[1:]!=g[:-1]]
    i=np.arange(len(t))
    changed=reset|(x!=prior(x,g)).any(1)
    age=t-t[np.maximum.accumulate(i*changed)]
    # Keep a missed update alarm until the next cycle reset.
    stalled=np.maximum.accumulate(np.where(age>.45,i,-1))>=np.maximum.accumulate(i*reset)
    return distance,stalled


def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            key=f"{mode}_{name}.npz"
            d=np.load(ROOT/"joint/refit"/key)
            groups=np.unique(a["g"][tr])
            for k,idx in zip(("train","val","test"),(tr,va,te)):
                np.testing.assert_array_equal(d[k],idx)
            np.testing.assert_array_equal(np.sort(np.r_[d["ref"],d["training"]]),groups)
            assert not set(groups)&set(a["g"][np.r_[va,te]]) and not set(a["g"][va])&set(a["g"][te])
            ref=np.isin(n["g"],groups)
            tree=cKDTree(phase(n["x"][ref],n["t"][ref]))
            clean=d["clean"]
            np.testing.assert_array_equal(clean,np.flatnonzero(np.isin(n["g"],a["g"][te])))
            ix=np.r_[va,te]
            x=np.vstack([a["x"][ix],n["x"][clean]])
            t=np.r_[a["t"][ix],n["t"][clean]]
            g=np.r_[a["g"][ix],n["g"][clean]+len(a["g"])]
            dist,stall=detect(tree,x,t,g)
            old=np.load(ROOT/"rails"/("group" if name.startswith("group") else "ordered")/key)
            for k in ("train","val","test","ref","training","cal","clean"):
                np.testing.assert_array_equal(old[k],d[k])
            scores=1-np.sqrt((1-old["scores"])*(1-d["scores"]))
            power=dict(evidence(scores[:len(g)],g))["accum"].max(1)
            cal=d["cal"]
            np.testing.assert_array_equal(cal,np.flatnonzero(np.isin(n["g"],a["g"][va])))
            c=dict(evidence(scores[len(g):],n["g"][cal]))["accum"]
            limit=evidence_limit(power[:len(va),None],a["y"][va]==0,c)
            motor=power>=limit
            motion=prior(((np.minimum(dist,prior(dist,g))>35))|stall,g)
            motion[np.r_[True,g[1:]!=g[:-1]]]=False
            policies=dict(motor=motor,motion=motion,joint=motor|motion)
            np.savez_compressed(out/key,**policies)
            rows.append(dict(mode=mode,split=name,threshold=limit))
    pd.DataFrame(rows).to_csv(out/"limits.csv",index=False)
    cases=measure(out.parent,out.name)
    cases.to_csv(out/"cases.csv",index=False)
    summarize(cases).to_csv(out/"summary.csv",index=False)
    f=cases.groupby(["mode","split","policy"])[["pos","tp","fp","neg","clean_fp","clean_n"]].sum()
    f["fpr"]=f.fp/f.neg
    f["clean_fpr"]=f.clean_fp/f.clean_n
    f["f1"]=2*f.tp/(f.pos+f.tp+f.fp)
    f.to_csv(out/"folds.csv")
    print(f.fp.unstack().assign(f1=f.f1.unstack().joint,fpr=f.fpr.unstack().joint).round(4))
    print(summarize(cases).query("protocol=='group'")[["mode","policy","f1","power","fpr","clean_fpr"]])


if __name__=="__main__":
    run(Path(sys.argv[1]))
