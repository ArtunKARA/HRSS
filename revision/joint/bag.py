"""Repeated training with validation-only limits. Never read test labels during inference."""
from joint import np,pd,ROOT,read,normal,MODES,plan,phase,detect,prior,cKDTree,evidence,evidence_limit,Path,sys
from recovery import fit,predict
from sklearn.model_selection import GroupKFold
from policy import upper

SEEDS=(811,812,813)


def splits(a):
    yield from plan(a)
    g=a["g"]
    for seed,label in [(20261220,"repeat"),(20261221,"check")]:
        folds=[te for _,te in GroupKFold(5,shuffle=True,random_state=seed).split(g,groups=g)]
        for i,te in enumerate(folds):
            va=folds[(i+1)%5]
            tr=np.flatnonzero(~np.isin(g,g[np.r_[va,te]]))
            yield f"{label}{i}",tr,va,te


def combine(probs,g):
    scores=1-np.exp(np.mean(np.log(np.maximum(1-np.array(probs),1e-8)),axis=0))
    return dict(evidence(scores,g))["accum"]


def run(out):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in splits(a):
            print(mode,name,flush=True)
            groups=np.unique(g[tr])
            assert not set(groups)&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            ref=np.isin(n["g"],groups)
            tree=cKDTree(phase(n["x"][ref],n["t"][ref]))
            ix=np.r_[va,te]
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            x=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]])
            t=np.r_[a["t"][ix],n["t"][clean],n["t"][cal]]
            scores=[]
            for seed in SEEDS:
                support,models,r,h=fit(n,groups,seed,2)
                np.testing.assert_array_equal(np.sort(np.r_[r,h]),groups)
                scores.append(predict(x,ids,support,models))
            e=combine(scores,ids).max(1)
            limit=evidence_limit(e[:len(va),None],a["y"][va]==0,e[-len(cal):,None])
            dist,stall=detect(tree,x,t,ids)
            cutoff=upper(dist[-len(cal):],.002)
            motion=prior((np.minimum(dist,prior(dist,ids))>cutoff)|stall,ids)
            motion[np.r_[True,ids[1:]!=ids[:-1]]]=False
            np.savez_compressed(out/f"{mode}_{name}.npz",te=te,va=va,tr=tr,
                                power=e,limit=limit,motion=motion,cutoff=cutoff,clean=clean)


if __name__=="__main__":
    run(Path(sys.argv[1]))
