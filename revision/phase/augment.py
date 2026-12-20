"""Compare balancing and robustness to cycle-start offsets, using training rows only."""
from run import read,normal,MODES,features,np,pd,Path,sys,cutoff,metrics,splits
from stress import model,select

from imblearn.over_sampling import SMOTE


def impossible(z):
    # After a nonzero one-step change the corresponding age MUST be zero.
    age = z[:,19:37]
    first_delta = z[:,42:60]
    return ((np.abs(first_delta)>1e-8)&(age>1e-8)).any(1)


def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for kind,f,tr,va,te,_ in splits(a,a):
            if kind=="transfer":
                continue
            print(mode,kind,f,flush=True)
            groups=np.unique(a["g"][tr])
            cache={}
            x=np.hstack(features(a,n,groups,cache=cache))
            assert not impossible(x).any()
            y=a["y"][tr]
            rng=np.random.default_rng(42)
            xx=[x[tr]]
            for sign in [-1,1]:
                u=select(a,tr)
                offset=sign*rng.uniform(.05,.35,a["g"].max()+1)
                u["t"]=np.maximum(0,u["t"]+offset[u["g"]])
                xx.append(np.hstack(features(u,n,groups,cache=cache)))
            tests={"clean_clock":x[te]}
            for drift in [-.25,.25]:
                u=select(a,te)
                u["t"]=np.maximum(0,u["t"]+drift)
                tests[str(drift)]=np.hstack(features(u,n,groups,True,cache))
            trace=dict(train=tr,val=va,test=te)
            for method in ["jitter","blocks","smote"]:
                if method=="jitter":
                    X,Y=np.vstack(xx),np.tile(y,3)
                elif method=="blocks":
                    events=a["e"][tr]
                    ids=np.unique(events[y==1])
                    add=[]
                    chooser=np.random.default_rng(42)
                    need=len(y)-2*y.sum()
                    while len(add)<need:
                        add.extend(tr[events==chooser.choice(ids)])
                    ix=np.r_[tr,add[:need]]
                    X,Y=x[ix],a["y"][ix]
                else:
                    X,Y=SMOTE(random_state=42).fit_resample(x[tr],y)
                rate=impossible(X[len(y):]).mean()
                clf=model(X,Y)
                val=clf.predict_proba(x[va])[:,1]
                trace[method+"_val"]=val
                th=cutoff(a["y"][va],val)
                for clock,z in tests.items():
                    score=clf.predict_proba(z)[:,1]
                    trace[method+clock]=score
                    rows.append(dict(mode=mode,protocol=kind,fold=f,model=method,clock=clock,
                                     inconsistent=rate,added=len(Y)-len(y),
                                     **metrics(a["y"][te],score,th,a["e"][te])))
            np.savez_compressed(out/f"{mode}_{kind}_{f}.npz",**trace)
            pd.DataFrame(rows).to_csv(out/"augmentation.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
