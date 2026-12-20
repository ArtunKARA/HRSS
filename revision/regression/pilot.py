"""Training-only power regression and sensor consistency study, with chronological stress tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"specialists"))
from run_power import read,normal,plan,metrics,cutoff,MODES,np,pd,ROOT
from lightgbm import LGBMRegressor,LGBMClassifier


def prior(z,g,lag=1):
    i=np.arange(len(g))
    start=np.maximum.accumulate(i*np.r_[True,g[1:]!=g[:-1]])
    return z[np.maximum(i-lag,start)]


def design(x,g):
    w,p,v=x.round().reshape(-1,6,3).transpose(2,0,1)
    drive=np.broadcast_to(np.arange(6),p.shape)
    parts=[drive,w,v,w[:,[1,2,3,0,5,4]],v[:,[1,2,3,0,5,4]]]
    for lag in (1,4,12):
        parts.extend([w-prior(w,g,lag),v-prior(v,g,lag)])
    return np.stack(parts,axis=2),p,v


def regress(n,groups):
    k=np.isin(n["g"],groups)
    X,p,_=design(n["x"][k],n["g"][k])
    model=LGBMRegressor(n_estimators=120,num_leaves=48,learning_rate=.08,random_state=42,
                        verbosity=-1,n_jobs=3,objective="regression_l1")
    model.fit(X.reshape(-1,X.shape[-1]),p.ravel())
    return model.booster_


def encoding(p,v):
    # Empirical compatibility, not a calibrated electrical law.
    result=[]
    for start,end,bound,steps in [(0,4,900,5),(4,6,2700,48)]:
        a,b=p[:,start:end],v[:,start:end]
        best=np.full_like(a,8,dtype=float)
        estimate=np.zeros_like(a,dtype=float)
        for delta in [0,1,-1,2,-2,3,-3,4,-4,5,-5]:
            voltage=b+delta
            for j in range(steps):
                q=(a+j*32768)/np.maximum(voltage,1)
                valid=(voltage>0)&(q==np.rint(q))&(q>0)&(q<=bound)&(best>abs(delta))
                estimate[valid]=q[valid]
                best[valid]=abs(delta)
        best[a==0]=0
        result.append((best,estimate))
    return [np.hstack(pair) for pair in zip(*result)]


def inputs(x,g,reg):
    X,p,v=design(x,g)
    pred=reg.predict(X.reshape(-1,X.shape[-1]),num_threads=3).reshape(p.shape)
    err=p-pred
    gap,q=encoding(p,v)
    unknown=(gap==8).astype(float)
    changed=(p!=prior(p,g))|(v!=prior(v,g))
    prev=prior(unknown,g)
    fields=[X[:,:,0],v,p,pred,err,abs(err),err/(pred+500),p-prior(p,g),v-prior(v,g)]
    for k in (4,12):
        fields.extend([err-prior(err,g,k),abs(err-prior(err,g,k))])
    plain=np.stack(fields,axis=2)
    fields.extend([gap,q,prev,unknown,changed])
    for lag in (2,5,12):
        fields.extend([prior(gap,g,lag),prior(unknown,g,lag)])
    return plain,np.stack(fields,axis=2),gap,pred


def corrupt(x,g,seed):
    rng=np.random.default_rng(seed)
    z=x.round().astype(float)
    for i in np.unique(g):
        ix=np.flatnonzero(g==i)
        for j in range(1,18,3):
            vals=z[ix,j]
            active=np.flatnonzero(vals!=0)
            if not len(active):
                continue
            mid=rng.choice(active)
            width=rng.integers(5,35)
            take=ix[max(0,mid-width):mid+width]
            strength=rng.choice([-1,1])*rng.uniform(.08,.48)
            if rng.random()<.75:
                z[take,j]*=1+strength
            else:
                z[take,j]+=np.quantile(np.abs(vals),.9)*strength
    return z.round()


def fit(n,groups):
    # Disjoint normal runs for power regression and specialist training.
    order=np.random.default_rng(42).permutation(groups)
    r,h=np.array_split(order,2)
    reg=regress(n,r)
    k=np.isin(n["g"],h)
    x,g=n["x"][k],n["g"][k]
    base=inputs(x,g,reg)
    xx=[[],[]]
    labels=[]
    for seed in range(81,85):
        z=corrupt(x,g,seed)
        diff=z[:,1::3]!=x[:,1::3]
        fx=inputs(z,g,reg)
        for j in range(2):
            xx[j].extend([base[j][diff],fx[j][diff]])
        labels.extend([np.zeros(diff.sum()),np.ones(diff.sum())])
    models=[]
    for cols in xx:
        clf=LGBMClassifier(n_estimators=90,num_leaves=20,learning_rate=.08,min_child_samples=45,
                           n_jobs=3,random_state=42,verbosity=-1)
        models.append(clf.fit(np.vstack(cols),np.concatenate(labels)).booster_)
    return reg,models,r,h


def score(x,g,reg,models):
    plain,full,gap,pred=inputs(x,g,reg)
    scores=[m.predict(X.reshape(-1,X.shape[-1]),num_threads=3).reshape(-1,6)
            for m,X in zip(models,[plain,full])]
    return *scores,gap,pred


def run(out,kind):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            if not name.startswith(kind):
                continue
            print(mode,name,flush=True)
            g=a["g"]
            groups=np.unique(g[tr])
            assert not np.isin(g[np.r_[va,te]],groups).any() and not set(g[va])&set(g[te])
            ref=set(map(tuple,n["x"][np.isin(n["g"],groups)]))
            assert not any(tuple(x) in ref for x in a["x"][np.r_[va,te]])
            reg,models,r,h=fit(n,groups)
            clean=np.flatnonzero(np.isin(n["g"],np.unique(g[te])))
            ix=np.r_[va,te]
            obs=np.vstack([a["x"][ix],n["x"][clean]])
            ids=np.r_[g[ix],n["g"][clean]+len(g)]
            plain,full,gap,pred=score(obs,ids,reg,models)
            for prefix,all_rows in zip(score(obs[:40],ids[:40],reg,models),[plain,full,gap,pred]):
                np.testing.assert_allclose(prefix,all_rows[:40])
            np.savez_compressed(out/f"{mode}_{name}.npz",train=tr,val=va,test=te,clean=clean,
                                regression=r,specialist=h,plain=plain,full=full,gap=gap,pred=pred)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
