"""Generate evidence for all historical splits, without test labels."""
from drives import *
import drives,context_model


def train(n,groups):
    return [fit(n,groups),context_model.fit(n,groups,seed=983)]


def predict(x,g,models):
    return np.stack([fn.score(x,g,*m) for fn,m in zip((drives,context_model),models)],axis=-1)


def run(out):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            groups=np.unique(g[tr])
            assert not set(groups)&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            models=train(n,groups)
            ix=np.r_[va,te]
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            x=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]])
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            s=predict(x,ids,models)
            np.testing.assert_allclose(s[:99],predict(x[:99],ids[:99],models))
            assert np.isfinite(s).all()
            k=events(x.round(),ids)
            np.savez_compressed(out/f"{mode}_{name}.npz",s=s[k].astype('float32'),tr=tr,va=va,te=te,clean=clean,cal=cal)
            print(mode,name,flush=True)
            if name=="block4":
                ref=n["x"][np.isin(n["g"],groups)]
                X,h,cases=series(n,np.unique(g[va]),ref,7123,2)
                np.savez_compressed(out/f"{mode}_val.npz",s=predict(X,h,models))


if __name__=="__main__":
    run(Path(sys.argv[1]))
