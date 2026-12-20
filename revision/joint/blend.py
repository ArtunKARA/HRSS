"""Fuse the two power ensembles with the original fixed motion monitor."""
from bag import *
from rail import fit as legacy
from locked import evidence_limit
from joint_metrics import audit,report


def run(out):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in splits(a):
            key=f"{mode}_{name}.npz"
            z=np.load(ROOT/"joint/bagged"/key)
            for idx,k in [(tr,"tr"),(va,"va"),(te,"te")]:
                np.testing.assert_array_equal(z[k],idx)
            groups=np.unique(g[tr])
            ref=np.isin(n["g"],groups)
            tree=cKDTree(phase(n["x"][ref],n["t"][ref]))
            ix=np.r_[va,te]
            clean=z["clean"]
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            x=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]])
            t=np.r_[a["t"][ix],n["t"][clean],n["t"][cal]]
            if name.startswith(("group","block")):
                old=np.load(ROOT/"rails"/("group" if name.startswith("group") else "ordered")/key)
                scores=[old["scores"],np.load(ROOT/"joint/refit"/key)["scores"]]
            else:
                scores=[]
                for fn in (legacy,fit):
                    support,models,*_=fn(n,groups)
                    scores.append(predict(x,ids,support,models))
            # Average the two system-level alarms before validation calibration.
            e=(combine(scores,ids).max(1)+z["power"])/2
            limit=evidence_limit(e[:len(va),None],a["y"][va]==0,e[-len(cal):,None])
            dist,stall=detect(tree,x,t,ids)
            motion=prior((np.minimum(dist,prior(dist,ids))>35)|stall,ids)
            motion[np.r_[True,ids[1:]!=ids[:-1]]]=False
            np.savez_compressed(out/key,te=te,va=va,tr=tr,power=e,limit=limit,motion=motion,
                                cutoff=35,clean=clean)
    report(audit(out),out)


if __name__=="__main__":
    run(Path(sys.argv[1]))
