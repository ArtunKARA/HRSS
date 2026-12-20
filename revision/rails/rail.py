"""Separate rail and conveyor specialists. No paired diagnostic labels in this module."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"regression"))
from pilot import read,normal,plan,MODES,np,pd,ROOT,prior,LGBMClassifier


def cache_ref(x):
    out=[]
    for j in range(6):
        p,v=x[:,3*j+1:3*j+3].round().astype(int).T
        out.append((np.unique(p),np.bincount(v,minlength=1024)))
    return out


def compatible(p,v,ref,rail):
    # Empirical measurement-grid hypothesis inherited from the previous round.
    values,hist=ref
    pairs,inv=np.unique(np.column_stack([p,v]),axis=0,return_inverse=True)
    a,b=pairs.T
    dist=np.full(len(a),9.)
    fit=np.full(len(a),99.)
    closest=np.zeros(len(a))
    count=np.zeros(len(a))
    k=np.searchsorted(values,a).clip(1,len(values)-1)
    near=np.minimum(abs(values[k]-a),abs(values[k-1]-a))
    for delta in range(-5,6):
        u=b+delta
        valid=(u>0)&(a>0)
        for step in range(48 if rail else 5):
            q=(a+step*32768)/np.maximum(u,1)
            match=valid&(q==np.rint(q))&(q>0)&(q<=(2700 if rail else 900))
            dist[match]=np.minimum(dist[match],abs(delta))
            freq=hist[u.clip(0,len(hist)-1)]
            loss=abs(delta)+2*(freq==0)+np.abs(q-(1650 if rail else 350))/(250 if rail else 180)
            better=match&(fit>loss)
            fit[better]=loss[better]
            closest[better]=q[better]
            count+=match&(freq>0)
    return [z[inv] for z in (dist,fit,closest,count,near)]


def drive_features(x,g,j,ref):
    w,p,v=x[:,3*j:3*j+3].round().T
    rail=j>=4
    peer=5 if j==4 else 4
    rw,rp,rv=x[:,3*peer:3*peer+3].round().T
    def lag(a,k=1):
        return prior(a,g,k)
    gap,cost,q,count,near=compatible(p.astype(int),v.astype(int),ref[j],rail)
    change=(p!=lag(p))|(v!=lag(v))|(w!=lag(w))
    i=np.arange(len(g))
    first=np.r_[True,g[1:]!=g[:-1]]
    start=np.maximum.accumulate(i*first)
    update=np.maximum.accumulate(i*(change|first))
    previous=np.maximum(start,update-1)
    prev2=previous[previous]
    # Track preceding distinct drive states instead of counting repeated samples as new evidence.
    fields=[np.full(len(w),j),w,p,v,abs(w-w[previous]),abs(v-v[previous]),p-p[previous],
            abs(w-lag(w,4)),i-update,change,abs(w-rw),rv,abs(rw-lag(rw,4))]
    if rail:
        fields.extend([rp,rp-p,rv-v,abs(rw-rw[previous]),(rp!=lag(rp))])
    for a in (gap,cost,q,count,near,p/np.maximum(1,v)):
        fields.extend([a,a[previous],a[prev2],a-a[previous]])
    return np.column_stack(fields).astype(np.float32)


def fit(n,groups):
    rng=np.random.default_rng(811)
    refs,training=np.array_split(rng.permutation(groups),2)
    ref=cache_ref(n["x"][np.isin(n["g"],refs)])
    mask=np.isin(n["g"],training)
    x=n["x"][mask].astype(float)
    g=n["g"][mask]
    models=[]
    for drives in [range(4),range(4,6)]:
        xx,yy=[],[]
        for j in drives:
            clean=drive_features(x,g,j,ref)
            xx.append(clean)
            yy.append(np.zeros(len(x)))
            for repeat in range(4):
                z=x.copy()
                for i in training:
                    ix=np.flatnonzero(g==i)
                    p=x[ix,3*j+1]
                    active=np.flatnonzero(p!=0)
                    if not len(active):
                        continue
                    mid=rng.choice(active)
                    half=rng.integers(4,32)
                    take=ix[max(0,mid-half):mid+half]
                    perturb=rng.choice([-1,1])*rng.uniform(.08,.48)
                    if repeat<3:
                        z[take,3*j+1]*=1+perturb
                    else:
                        z[take,3*j+1]+=np.quantile(abs(p),.9)*perturb
                z=z.round()
                diff=x[:,3*j+1]!=z[:,3*j+1]
                xx.extend([drive_features(z,g,j,ref)[diff],clean[diff]])
                yy.extend([np.ones(diff.sum()),np.zeros(diff.sum())])
        m=LGBMClassifier(n_estimators=120,num_leaves=18,learning_rate=.07,min_child_samples=55,
                         random_state=811,n_jobs=3,verbosity=-1)
        models.append(m.fit(np.vstack(xx),np.concatenate(yy)).booster_)
    return ref,models,refs,training


def predict(x,g,ref,models):
    return np.column_stack([models[int(j>=4)].predict(drive_features(x,g,j,ref),num_threads=3)
                            for j in range(6)])


def run(out,kind):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in plan(a):
            if not name.startswith(kind):
                continue
            print(mode,name,flush=True)
            groups=np.unique(g[tr])
            assert not np.isin(g[np.r_[va,te]],groups).any() and not set(g[va])&set(g[te])
            ref,models,r,h=fit(n,groups)
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            ix=np.r_[va,te]
            X=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]])
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            scores=predict(X,ids,ref,models)
            np.testing.assert_allclose(scores[:48],predict(X[:48],ids[:48],ref,models))
            np.savez_compressed(out/f"{mode}_{name}.npz",train=tr,val=va,test=te,ref=r,training=h,
                                clean=clean,cal=cal,scores=scores)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
