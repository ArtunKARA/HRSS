"""Drive-specific evidence on distinct sensor refreshes. No labels at inference."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sync"))
from states import np,pd,events,ROOT,MODES,read,normal,plan,prior,LGBMClassifier,cKDTree,splits,fresh
from stable import grids


def project(v,u):
    k=np.searchsorted(u,v).clip(1,len(u)-1)
    return np.where(abs(v-u[k-1])<=abs(v-u[k]),u[k-1],u[k])


def state(x,g,j):
    w,p,v=x[:,3*j:3*j+3].T
    a=x[:,::3]/40
    dw=w-prior(w,g)
    return np.column_stack([a,dw/10,np.log1p(abs(p)),np.log1p(abs(prior(p,g))),x[:,14 if j!=4 else 17]/15])


def design(x,g,j,f,ref):
    w,p,v=x[:,3*j:3*j+3].T
    mate=[3,2,1,0,5,4][j]
    a,b,c=x[:,3*mate:3*mate+3].T
    def lag(u):
        return prior(u,g)
    dw=w-lag(w)
    da=a-lag(a)
    dv=v-lag(v)
    dp=p-lag(p)
    col=x[:,3*j+f]
    z=[w,p,v,dw,dp,dv,abs(dw),abs(dp),abs(dv),a,b,c,da,abs(w-a),abs(v-c),
       abs(dw-da),(dw!=0)&(p==0),abs(dw)/(1+abs(v)),abs(dw)/(1+abs(lag(v))),(x!=lag(x)).sum(1)]
    if f==2:
        pairs,tree,rv=ref[j]
        _,neighbors=tree.query(state(x,g,j),k=12)
        normal=rv[neighbors]
        med=np.median(normal,axis=1)
        z.extend([normal[:,0],med,v-med,abs(v-med),abs(v-normal[:,0]),
                  np.min(abs(normal-v[:,None]),axis=1),np.std(normal,axis=1),
                  abs(v-med)/(np.std(normal,axis=1)+.5)])
        key=v*65536+p
        pairgap=abs(key-project(key,pairs))
        residual=[]
        for u in [v,lag(v)]:
            # Empirical integer product relation with wraparound. No current is observed.
            count=48 if j>=4 else 4
            q=(p[:,None]+32768*np.arange(count))/np.maximum(1,u[:,None])
            ideal=1600 if j>=4 else 350
            err=abs(q-q.round())*np.maximum(1,u[:,None])
            best=(err+abs(q-ideal)/ideal).argmin(1)
            residual.extend([q[np.arange(len(w)),best],err.min(1),
                             (err+abs(q-ideal)/ideal).min(1)])
        # Most stationary segments repeat zero-power plateaus.
        n0=(p==0)&(lag(p)==0)
        hist_zero=np.stack([prior(p,g,k)==0 for k in range(1,7)])
        z.extend([hist_zero.sum(0),v*n0,abs(dv)*n0,abs(v-lag(v))*abs(dp),
                  v*(dw==0),np.maximum(0,v-1)*(p==0),np.log1p(abs(p))/(abs(v)+1),
                  abs(dw)-v*1.4,abs(dw)-v*.85])
        z.extend([*residual,pairgap,p==0,(p==0)&(v>=2),v==0,v==1,(v>0)&(p==0),
                  (p==lag(p))&(dv!=0),v*(p==0),v-(abs(dw)*.7),p/np.maximum(1,v),
                  (v-c)/(1+abs(c)),abs(v-c),v-lag(c)])
    else:
        # Residual relative to a state having a similar configuration on all axes.
        dist,k=ref[j].query(x[:,::3])
        diff=x[:,::3]-ref[j].data[k]
        err=diff[:,j]
        other=np.max(abs(np.delete(diff,j,axis=1)),axis=1)
        z.extend([dist,err,abs(err),other,abs(err)/(1+other),abs(err-lag(err)),
                  abs(dw-lag(dw)),abs(dw+lag(dw)),(dw!=0)&(dp==0)&(dv==0),
                  (dw<0)&(w!=0),abs(dw)-v,dw*lag(dw)<0,abs(w-a),abs(dw-da)])
    z=np.column_stack(z).astype(np.float32)
    hist=[z]+[prior(z,g,k) for k in range(1,6)]
    return np.column_stack([np.full(len(x),j,dtype='float32'),z,hist[1],
                            np.max(hist[:3],0),np.mean(hist,0),np.min(hist,0)])


def fit(n,groups,seed=701):
    rng=np.random.default_rng(seed)
    mask=np.isin(n["g"],groups)
    x=n["x"][mask].astype(int)
    ids=n["g"][mask]
    scale=np.maximum(1,np.ptp(np.percentile(x,[1,99],axis=0),axis=0))
    grid=grids(x)
    ev=events(x,ids)
    x,g=x[ev],ids[ev]
    r,h=np.array_split(rng.permutation(groups),2)
    refx=x[np.isin(g,r)]
    refg=g[np.isin(g,r)]
    tree=cKDTree(np.unique(refx[:,::3],axis=0))
    refs=[[tree]*6,[(np.unique(v*65536+p),cKDTree(state(refx,refg,j)),v) for j,(p,v) in enumerate(zip(refx[:,1::3].T,refx[:,2::3].T))]]
    train=np.isin(g,h)
    a,g=x[train],g[train]
    models=[]
    for f,ref in zip([0,2],refs):
        X,Y=[],[]
        for j in range(6):
            col=3*j+f
            for k in range(6):
                z=a.copy()
                if k:
                    # Train on a range of fault lengths, directions and intensities.
                    width=rng.integers(5,14)
                    step=np.arange(len(z))+rng.integers(2*width)
                    on=(step%(2*width))<width
                    amp=rng.uniform(.015,.055,len(step)//width+4)[step//width]
                    z[on,col]+=np.rint(rng.normal(size=len(z))*amp*scale[col])[on].astype(int)
                    if f==2:
                        z[:,col]=project(z[:,col],grid[int(j>=4)])
                X.append(design(z,g,j,f,ref))
                Y.append(z[:,col]!=a[:,col])
        m=LGBMClassifier(n_estimators=210,num_leaves=24,min_child_samples=70,
                         learning_rate=.075,n_jobs=4,verbosity=-1,random_state=seed)
        models.append(m.fit(np.vstack(X),np.concatenate(Y)).booster_)
    return refs,models


def score(x,g,refs,models):
    x=x.round().astype(int)
    k=events(x,g)
    vals=[]
    for f,ref,m in zip([0,2],refs,models):
        X=np.vstack([design(x[k],g[k],j,f,ref) for j in range(6)])
        assert np.isfinite(X).all()
        proba=m.predict(X,num_threads=4).reshape(6,-1).T
        vals.append(proba)
    return np.stack(vals,axis=1)[np.cumsum(k)-1]


def inject(n,groups,ref,seed,per=1):
    rng=np.random.default_rng(seed)
    grid=grids(ref)
    scale=np.maximum(1,np.ptp(np.percentile(ref,[1,99],axis=0),axis=0))
    for i in groups:
        x=n["x"][n["g"]==i].astype(int)
        changes=np.flatnonzero(np.r_[False,(x[1:]!=x[:-1]).any(1)])
        for j in range(18):
            if j%3==1:
                continue
            for _ in range(per):
                start=rng.choice(changes[(changes>=12)&(changes<len(x)-35)])
                ix=slice(start,start+32)
                z=x.copy()
                noise=rng.normal(size=32)
                idx=np.maximum.accumulate(np.arange(32)*np.isin(np.arange(start,start+32),changes))
                z[ix,j]+=np.rint(noise[idx]*scale[j]*.03).astype(int)
                if j%3==2:
                    z[ix,j]=project(z[ix,j],grid[int(j>=12)])
                yield z,i,j,start


def series(n,groups,ref,seed,per=1):
    cases=list(inject(n,groups,ref,seed,per))
    X=np.vstack([z for z,*_ in cases])
    ids=np.concatenate([np.full(len(z),k) for k,(z,*_) in enumerate(cases)])
    return X,ids,cases


def pilot(out):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        n,a=normal(mode),read(mode)
        _,tr,va,te=next(plan(a))
        groups=np.unique(a["g"][tr])
        val=np.unique(a["g"][va])
        assert not set(groups)&set(val)
        ref=n["x"][np.isin(n["g"],groups)]
        models=fit(n,groups)
        clean=np.isin(n["g"],val)
        x,g=n["x"][clean],n["g"][clean]
        s=score(x,g,*models)
        X,ids,cases=series(n,val,ref,7123,2)
        q=score(X,ids,*models)
        np.savez_compressed(out/f"{mode}.npz",s=s,q=q)
        print(mode,flush=True)


if __name__=="__main__":
    pilot(Path(sys.argv[1]))
