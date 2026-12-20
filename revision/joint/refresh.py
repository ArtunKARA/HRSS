"""Set phase tolerance from the longest training refresh interval plus a sample."""
from bag import *
from joint_metrics import audit,report


def tolerance(x,t,g):
    reset=np.r_[True,g[1:]!=g[:-1]]
    update=reset|(x!=prior(x,g)).any(1)
    intervals=np.diff(t[update])
    return intervals.max()+np.median(np.diff(t)[~reset[1:]])


def power_alarm(e,g,limit):
    # A single weaker reading may follow a strong alarm. No recursive hold.
    return np.maximum(e,np.minimum(prior(e,g),2*e))>=limit


def run(out):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in splits(a):
            key=f"{mode}_{name}.npz"
            z=np.load(ROOT/"joint/blend"/key)
            for k,idx in zip(("tr","va","te"),(tr,va,te)):
                np.testing.assert_array_equal(z[k],idx)
            ref=np.isin(n["g"],g[tr])
            tau=tolerance(n["x"][ref],n["t"][ref],n["g"][ref])
            tree=cKDTree(phase(n["x"][ref],n["t"][ref]))
            ix=np.r_[va,te]
            clean=z["clean"]
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            x=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]]).round()
            t=np.r_[a["t"][ix],n["t"][clean],n["t"][cal]]
            dist,stall=detect(tree,x,t,ids)
            motion=prior((np.minimum(dist,prior(dist,ids))>100*tau)|stall,ids)
            motion[np.r_[True,ids[1:]!=ids[:-1]]]=False
            e=z["power"]
            held=np.maximum(e,np.minimum(prior(e,ids),2*e))
            limit=evidence_limit(held[:len(va),None],a["y"][va]==0,held[-len(cal):,None])
            np.testing.assert_array_equal(held>=limit,power_alarm(e,ids,limit))
            np.savez_compressed(out/key,te=te,va=va,tr=tr,power=held,limit=limit,motion=motion,
                                cutoff=100*tau,clean=clean)
    report(audit(out),out)


if __name__=="__main__":
    run(Path(sys.argv[1]))
