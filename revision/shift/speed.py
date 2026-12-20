"""Test clock dilation, with no changes to the order or values of observations."""
from bench import (read,normal,features,aligned,design,plan,MODES,np,pd,sys,Path,
                   CatBoostClassifier,metrics,cutoff)


def probe(x,t,g,n,groups,cache):
    data=dict(x=x,t=t,g=g)
    motion,base=features(data,n,groups,target=True,cache=cache)
    support=[np.unique(v) for v in n["x"][np.isin(n["g"],groups)].T]
    extra=np.vstack([aligned(x[g==i],t[g==i],*cache[-1],support) for i in np.unique(g)])
    return np.hstack([motion,base,extra])


def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            if name not in ["block4","group0","group1","group2","group3","group4"]:
                continue
            print(mode,name,flush=True)
            cache={}
            groups=np.unique(a["g"][tr])
            X=np.hstack(design(a,n,tr,cache))
            rng=np.random.default_rng(42)
            factors=rng.uniform(.85,1.15,len(np.unique(a["g"])))
            varied=dict(a,t=a["t"]*factors[a["g"]])
            X2=np.hstack(design(varied,n,tr,cache))
            tests={"nominal":X[te]}
            t=a["t"][te]
            for case,time in [("fast",.90*t),("slow",1.10*t),("variable",t+.30*np.sin(.65*t))]:
                tests[case]=probe(a["x"][te],time,a["g"][te],n,groups,cache)
            clean=np.flatnonzero(np.isin(n["g"],np.unique(a["g"][te])))
            assert not set(groups)&set(n["g"][clean])
            tests["normal"]=probe(n["x"][clean],n["t"][clean],n["g"][clean],n,groups,cache)
            trace=dict(train=tr,val=va,test=te,clean=clean)
            for method in ["fixed","adaptive","speed_train"]:
                width=168 if method=="fixed" else X.shape[1]
                assert X.shape[1]-width in (0,108)
                u,y=X[tr,:width],a["y"][tr]
                if method=="speed_train":
                    u,y=np.vstack([u,X2[tr]]),np.tile(y,2)
                clf=CatBoostClassifier(iterations=150,depth=6,learning_rate=.06,random_seed=42,
                                       thread_count=3,verbose=False,allow_writing_files=False).fit(u,y)
                val=clf.predict_proba(X[va,:width])[:,1]
                th=cutoff(a["y"][va],val)
                trace[method+"_val"]=val
                for case,z in tests.items():
                    s=clf.predict_proba(z[:,:width])[:,1]
                    trace[method+"_"+case]=s
                    if case=="normal":
                        info=dict(fpr=(s>=th).mean(),fp=(s>=th).sum(),tn=(s<th).sum(),threshold=th)
                    else:
                        info=metrics(a["y"][te],s,th,a["e"][te])
                    rows.append(dict(mode=mode,split=name,model=method,case=case,**info))
            np.savez_compressed(out/f"{mode}_{name}.npz",**trace)
            pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
