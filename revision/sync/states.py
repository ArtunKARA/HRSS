"""Causal state-change classifiers. Input arrays contain sensors and cycle boundaries only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"position"))
from monitor import np,pd,read,normal,prior,splits,fresh,ROOT,MODES
from rail import compatible,cache_ref,LGBMClassifier,plan
from scipy.spatial import cKDTree


def events(x,g):
    start=np.r_[True,g[1:]!=g[:-1]]
    return start|(x!=prior(x,g)).any(1)


def reference(x):
    return (cache_ref(x),[np.unique(col) for col in x.T],
            cKDTree(np.unique(x[:,::3],axis=0)),[np.unique(p*4096+v) for p,v in zip(x[:,1::3].T,x[:,2::3].T)])


def features(x,g,j,f,ref):
    support,cols,tree,pairs=ref
    prev=prior(x,g)
    count=(x!=prev).sum(1)
    w,p,v=x[:,3*j:3*j+3].T
    dw,dp,dv=(x[:,3*j:3*j+3]-prev[:,3*j:3*j+3]).T
    peer=[3,2,1,0,5,4][j]
    a,b,c=x[:,3*peer:3*peer+3].T
    u=x[:,3*j+f]
    d=u-prior(u,g)
    isolated=(count==1)&(d!=0)
    i=np.arange(len(g))
    start=np.r_[True,g[1:]!=g[:-1]]
    last=np.maximum.accumulate(np.where(isolated|start,i,0))
    age=np.where(isolated[last],i-last,99)
    values=cols[3*j+f]
    k=np.searchsorted(values,u).clip(1,len(values)-1)
    gap=np.minimum(abs(u-values[k]),abs(u-values[k-1]))
    if f==2:
        dist,cost,q,possible,near=compatible(p,v,support[j],j>=4)
        exact=np.isin(p*4096+v,pairs[j])
        extra=[dist,cost,q,possible,near,exact,p/np.maximum(1,v),v-c,
               (p==0)&(v>1),(v<0),abs(v-prior(v,g))]
    else:
        distance=tree.query(x[:,::3])[0]
        extra=[distance,abs(w-a),abs(dw-(a-prior(a,g))),abs(dw)-abs(prior(dw,g)),abs(dw)/(1+abs(v))]
    fields=[w,p,v,dw,dp,dv,abs(dw),abs(dv),a,b,c,count,isolated,age,gap,*extra]
    past=np.column_stack([isolated,gap,abs(d),count,*extra]).astype(float)
    h=[prior(past,g,k) for k in range(1,6)]
    return np.column_stack([np.full(len(g),j),*fields,h[0],h[1],np.mean(h,axis=0),np.max(h,axis=0)]).astype('float32')


def fit(n,groups):
    rng=np.random.default_rng(317)
    r,h=np.array_split(rng.permutation(groups),2)
    ref=reference(n["x"][np.isin(n["g"],r)].astype(int))
    mask=np.isin(n["g"],h)
    a=n["x"][mask].astype(int)
    ids=n["g"][mask]
    scale=np.maximum(1,np.ptp(np.percentile(a,[1,99],axis=0),axis=0))
    models=[]
    runs=[np.flatnonzero(ids==i) for i in h]
    for f in [0,2]:
        xx,yy=[],[]
        for j in range(6):
            col=3*j+f
            for repeat in range(5):
                z=a.copy()
                if repeat:
                    for run in runs:
                        # Broad range of amplitudes and durations, sampled independently of test cases.
                        start=rng.integers(1,22)
                        while start<len(run)-8:
                            take=run[start:start+rng.integers(9,54)]
                            amp=scale[col]*np.exp(rng.uniform(np.log(.01),np.log(.25)))
                            if repeat%2:
                                dx=rng.choice([-1,1])*amp
                            else:
                                change=(a[take]!=a[take-1]).any(1)
                                idx=np.maximum.accumulate(change*np.arange(len(take)))
                                dx=rng.normal(size=len(take))[idx]*amp
                            z[take,col]+=np.rint(dx).astype(int)
                            start+=len(take)+rng.integers(16,40)
                k=events(z,ids)
                xx.append(features(z[k],ids[k],j,f,ref))
                yy.append(z[k,col]!=a[k,col])
        model=LGBMClassifier(n_estimators=160,num_leaves=24,learning_rate=.075,
                             min_child_samples=45,random_state=317,n_jobs=4,verbosity=-1)
        models.append(model.fit(np.vstack(xx),np.concatenate(yy)).booster_)
    return ref,models


def score(x,g,ref,models):
    x=x.round().astype(int)
    k=events(x,g)
    vals=[]
    for f,model in zip([0,2],models):
        X=np.vstack([features(x[k],g[k],j,f,ref) for j in range(6)])
        assert np.isfinite(X).all()
        vals.append(model.predict(X,num_threads=4).reshape(6,-1).max(0))
    return np.column_stack(vals)[np.cumsum(k)-1]


def run(out,tail_only):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            if tail_only!=(name=="block4"):
                continue
            print(mode,name,flush=True)
            groups=np.unique(g[tr])
            assert not set(groups)&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            models=fit(n,groups)
            ix=np.r_[va,te]
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            x=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]])
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            s=score(x,ids,*models)
            np.testing.assert_allclose(s[:123],score(x[:123],ids[:123],*models))
            np.savez_compressed(out/f"{mode}_{name}.npz",s=s,tr=tr,va=va,te=te,clean=clean,cal=cal)
            if tail_only:
                for part in range(4):
                    key=f"{mode}_{part}.npz"
                    data=np.load(ROOT/"sync/replay"/key)
                    np.savez_compressed(out/key,s=score(data["x"],data["g"],*models))


if __name__=="__main__":
    run(Path(sys.argv[1]),"--tail" in sys.argv)
