"""Exercise cycle boundaries, prefix invariance and synthetic replay alignment."""
from fresh import fresh
from budget import *
from rail import cache_ref,drive_features


def check():
    for mode in MODES:
        a,n=read(mode),normal(mode)
        _,tr,va,te=next(plan(a))
        mask=np.isin(n["g"],a["g"][tr])
        tree=cKDTree(phase(n["x"][mask],n["t"][mask]))
        support=cache_ref(n["x"][mask])
        x,t,g=(a[k][te] for k in ("x","t","g"))
        prob=np.random.default_rng(37).uniform(size=(3,len(g),6))

        def features(idx):
            return np.column_stack([*detect(tree,x[idx],t[idx],g[idx]),
                                    combine(prob[:,idx],g[idx]),
                                    *[drive_features(x[idx],g[idx],j,support) for j in range(6)]])

        full=features(slice(None))
        for end in [1,17,len(g)//2,len(g)-1]:
            np.testing.assert_allclose(full[:end],features(slice(end)))
        for i in np.unique(g):
            np.testing.assert_allclose(full[g==i],features(g==i))
        print(mode,"prefix and cycle checks passed")
        for folder,partition in [("budget",splits),("fresh",fresh)]:
            root=ROOT/"joint"/folder
            folds=pd.read_csv(root/"by_fold.csv").query("mode==@mode").set_index("split")
            for name,tr,va,te in partition(a):
                z=np.load(root/f"{mode}_{name}.npz")
                for key,idx in zip(("tr","va","te"),(tr,va,te)):
                    np.testing.assert_array_equal(z[key],idx)
                p=(z["power"]>=z["limit"])|z["motion"]
                pred=p[len(va):len(va)+len(te)]
                y=a["y"][te]
                ctrl=p[len(va)+len(te):][:len(z["clean"])]
                row=folds.loc[name]
                assert sum(pred&y)==row.tp and sum(pred&(y==0))==row.fp
                assert sum(ctrl)==row.clean_fp and sum(y==0)==row.neg
                assert 100*row.fp<row.neg and 100*row.clean_fp<len(ctrl)
            pooled=pd.read_csv(root/"pooled.csv").query("mode==@mode and not protocol.str.startswith('block')",engine="python")
            assert (pooled.f1>.85).all() and (pooled.power>.8).all()
            print(folder,mode,len(folds),"folds verified")
    for directory in ("ensemble","bagged","blend","budget"):
        folder=ROOT/"joint"/directory
        data=pd.read_csv(folder/"stress.csv")
        keys=["mode","group","drive","start","duration","gain"]
        for grid,file in enumerate(["regression/verified/matched.csv","rails/locked/challenge.csv"],1):
            def ordered(d):
                return d[keys].sort_values(keys).reset_index(drop=True)
            pd.testing.assert_frame_equal(ordered(data[data.grid==grid]),ordered(pd.read_csv(ROOT/file)))
        b=data.groupby(["mode","grid",data.gain!=1])[["hits","duration"]].sum()
        print(directory,b.assign(rate=b.hits/b.duration))


if __name__=="__main__":
    check()
