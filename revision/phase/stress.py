"""Known-mode clean controls, onset error, and normal-reference adaptation."""
from run import (read,normal,MODES,partitions,features,np,pd,Path,sys,
                 CatBoostClassifier,cutoff,metrics)


def select(a,ix):
    return {k:a[k][ix] for k in ("x","t","g")}


def model(x,y):
    return CatBoostClassifier(iterations=150,depth=6,learning_rate=.06,random_seed=42,
                              thread_count=3,verbose=False,allow_writing_files=False).fit(x,y)


def run(root,out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        dest=MODES[1-MODES.index(mode)]
        b,m=read(dest),normal(dest)
        # Only source labels. Hold source model and threshold fixed for all target folds.
        tr,va,te=next(partitions(a,False))
        train=np.sort(np.r_[tr,te])
        x=np.hstack(features(a,n,np.unique(a["g"][train])))
        clf=model(x[train],a["y"][train])
        th=cutoff(a["y"][va],clf.predict_proba(x[va])[:,1])
        for f,(tr,va,te) in enumerate(partitions(b,False)):
            print(dest,f,flush=True)
            ref=np.unique(b["g"][tr])
            test=np.unique(b["g"][te])
            assert not set(ref)&set(test)
            z=np.hstack(features(select(b,te),m,ref,True))
            score=clf.predict_proba(z)[:,1]
            info=metrics(b["y"][te],score,th,b["e"][te])
            rows.append(dict(target=dest,fold=f,scenario="adapt",**info))
            # Independent same-mode controls. No fitting or threshold changes on controls.
            base=np.hstack(features(b,m,ref))
            local=model(base[tr],b["y"][tr])
            v=local.predict_proba(base[va])[:,1]
            local_th=cutoff(b["y"][va],v)
            orig=np.load(root/f"{dest}_group_{f}.npz")
            np.testing.assert_allclose(np.r_[v,local.predict_proba(base[te])[:,1]],orig["full"],atol=1e-8)
            ix=np.flatnonzero(np.isin(m["g"],test))
            clean=select(m,ix)
            control=local.predict_proba(np.hstack(features(clean,m,ref,True)))[:,1]
            flag=control>=local_th
            alarms=sum(flag[clean["g"]==i].any() for i in test)
            rows.append(dict(target=dest,fold=f,scenario="clean",fp=flag.sum(),tn=(~flag).sum(),
                             fpr=flag.mean(),hits=alarms,segments=len(test),threshold=local_th))
            trace=dict(adapt=score,clean=control,clean_ix=ix,test=te,ref=ref)
            for drift in [-.25,.25]:
                shifted=select(b,te)
                shifted["t"]=np.maximum(0,shifted["t"]+drift)
                pred=local.predict_proba(np.hstack(features(shifted,m,ref,True)))[:,1]
                trace[str(drift)]=pred
                rows.append(dict(target=dest,fold=f,scenario=f"offset{drift}",
                                 **metrics(b["y"][te],pred,local_th,b["e"][te])))
            np.savez_compressed(out/f"{dest}_{f}.npz",**trace)
            pd.DataFrame(rows).to_csv(out/"stress.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
