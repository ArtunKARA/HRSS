"""Replay 46 folds and verify prefix, group and metric invariants."""
from stable import BASE,plus,grids,detect
from states import *


def verify():
    out=BASE/"stable"
    folds=pd.read_csv(out/"by_fold.csv").set_index(["mode","split"])
    assert len(folds)==46
    assert (folds.fpr<.01).all() and (folds.clean_fpr<.01).all()
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            file=f"{mode}_{name}.npz"
            d=np.load(BASE/("final_tail" if name=="block4" else "scores")/file)
            z=np.load(BASE/("refresh_tail" if name=="block4" else "refresh")/file)
            old=np.load(ROOT/"position"/("repeat" if name.startswith("fresh") else "confirmed")/file)["p"]
            for k,idx in zip(("tr","va","te"),(tr,va,te)):
                np.testing.assert_array_equal(d[k],idx)
                np.testing.assert_array_equal(z[k],idx)
            assert not set(g[tr])&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            ref=grids(n["x"][np.isin(n["g"],g[tr])])
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            np.testing.assert_array_equal(d["clean"],clean)
            ix=np.r_[va,te]
            ids=np.r_[g[ix],n["g"][clean]+len(g)]
            x=np.vstack([a["x"][ix],n["x"][clean]])
            first=d["s"][:len(x)]
            second=z["s"][:len(x)]
            def predict(k):
                pos,volt=detect(x[k],ids[k],first[k],old[k])
                prev=old[k]|pos|volt
                return prev|plus(x[k],ids[k],second[k],prev,ref)
            p=np.load(out/file)["p"]
            for k in [slice(None),slice(len(va)+103),ids==ids[len(va)],ids==ids[-1]]:
                np.testing.assert_array_equal(p[k],predict(k))
            t=p[len(va):len(ix)]
            y=a["y"][te]
            r=folds.loc[mode,name]
            assert r.tp==sum(y&t) and r.fp==sum((y==0)&t)
            assert r.clean_fp==sum(p[len(ix):])
            if name=="block4":
                assert r.power>.8 and r.f1>.85
        print(mode,"23 splits verified")
    old=pd.read_csv(ROOT/"position/independent/cases.csv")
    replay=pd.read_csv(BASE/"replay/cases.csv")
    pd.testing.assert_frame_equal(old,replay)
    print(folds.loc[folds.fpr.idxmax()])


if __name__=="__main__":
    verify()
