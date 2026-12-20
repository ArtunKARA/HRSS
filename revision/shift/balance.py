"""Exploratory training-only reweighting. No inference-time fault identifiers."""
from bench import read,normal,MODES,np,pd,Path,sys,plan,design,cutoff,metrics,RandomForestClassifier,CatBoostClassifier


def weights(a,n,tr):
    # Give equal total positive weight to length-changed and length-preserving records.
    same=np.zeros(len(tr),bool)
    for i in np.unique(a["g"][tr]):
        k=a["g"][tr]==i
        same[k]=k.sum()==sum(n["g"]==i)
    pos=a["y"][tr]==1
    w=np.ones(len(tr))
    for v in [True,False]:
        k=pos&(same==v)
        assert k.any()
        w[k]=pos.sum()/(2*k.sum())
    np.testing.assert_allclose(w.sum(),len(tr))
    return w


def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            if not name.startswith("block"):
                continue
            print(mode,name,flush=True)
            X=np.hstack(design(a,n,tr))
            w=weights(a,n,tr)
            trace=dict(train=tr,val=va,test=te,weights=w)
            for method,model in [
                ("RF",RandomForestClassifier(n_estimators=100,n_jobs=3,random_state=42,min_samples_leaf=2)),
                ("Cat",CatBoostClassifier(iterations=150,depth=6,learning_rate=.06,random_seed=42,
                                          thread_count=3,verbose=False,allow_writing_files=False))]:
                model.fit(X[tr],a["y"][tr],sample_weight=w)
                s=model.predict_proba(X[np.r_[va,te]])[:,1]
                trace[method]=s
                th=cutoff(a["y"][va],s[:len(va)])
                rows.append(dict(mode=mode,split=name,model=method,
                                 **metrics(a["y"][te],s[len(va):],th,a["e"][te])))
            np.savez_compressed(out/f"{mode}_{name}.npz",**trace)
            pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
