"""Replay old backbone to score clean controls, checking archived scores first."""
from pilot import read,normal,MODES,plan,np,pd,Path,sys,ROOT
from bench import design,train
from speed import probe
from power import consistency


def run(out):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            part="group" if name.startswith("group") else "ordered"
            print(mode,name,flush=True)
            g=a["g"]
            groups=np.unique(g[tr])
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            cache={}
            X=np.hstack(design(a,n,tr,cache))
            ext=[]
            for i in np.unique(g):
                ref=n["x"][np.isin(n["g"],groups[groups!=i])]
                ext.append(consistency(a["x"][g==i],ref))
            X=np.hstack([X,np.vstack(ext)])
            ref=n["x"][np.isin(n["g"],groups)]
            ctrl=probe(n["x"][clean],n["t"][clean],n["g"][clean],n,groups,cache)
            extra=np.vstack([consistency(n["x"][n["g"]==i],ref) for i in np.unique(g[te])])
            all_x=np.vstack([X,np.hstack([ctrl,extra])])
            s=train(all_x,a["y"],g,tr,np.r_[va,te,len(X)+np.arange(len(clean))],"LightGBM")
            old=np.load(ROOT/"specialists"/part/f"{mode}_{name}.npz")
            np.testing.assert_allclose(old["base"],s[:-len(clean)],atol=1e-8)
            np.savez_compressed(out/f"{mode}_{name}.npz",scores=s,clean=clean)


if __name__=="__main__":
    run(Path(sys.argv[1]))
