"""Causal voltage regression with cross-fitted residuals and refresh-level classification."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'voltage_pair'))
from evaluate import *
import pair,sequence
from lightgbm import LGBMRegressor
OUT=Path(__file__).resolve().parent
NEW=918351
CFG=[.75,.8,10]


def design(x,g,j):
    w,p=x[:,3*j:3*j+2].T
    d=w-prior(w,g)
    dp=p-prior(p,g)
    return np.column_stack([w,p,d,abs(d),dp,prior(p,g),prior(d,g),abs(prior(d,g)),
                            p/np.maximum(1,abs(d)),x[:,::3],x[:,1::3]])


def regressor(X,y,k):
    return LGBMRegressor(objective='regression_l1',n_estimators=100,learning_rate=.09,
                num_leaves=14,min_child_samples=15,verbosity=-1,n_jobs=3,
                random_state=726).fit(X[k],y[k]).booster_


def signature(x,g,j,v,mu,grid):
    w,p=x[:,3*j:3*j+2].T
    dw=w-prior(w,g)
    pos=np.searchsorted(grid,v)
    steps=np.arange(-6,7)
    cand=grid[(pos[:,None]+steps).clip(0,len(grid)-1)]
    product=p[:,None,None]+32768*np.arange(3)
    amps=product/np.maximum(cand[:,:,None],1)
    compat=(amps==np.rint(amps))&(amps>=40)&(amps<=850)&(cand[:,:,None]>0)
    plausible=(np.abs(amps-400)/250+abs(cand-mu[:,None])[:,:,None]*.55)
    cost=np.where(compat,plausible,100).min(-1)
    best=steps[cost.argmin(1)]
    match=compat.any(2)
    distance=np.where(match,abs(steps),10).min(1)
    error=v-mu
    return np.column_stack([np.full(len(v),j),p,v,mu,dw,abs(dw),w,
          error,abs(error),abs(v-prior(v,g)),v-prior(v,g),distance,
          cost.min(1),best,abs(best),abs(cand[np.arange(len(v)),cost.argmin(1)]-mu),
          match[:,3:10],(pos-prior(pos,g)),abs(dw)-1.4*v,
          abs(abs(dw)-1.4*v),prior(p,g),p-prior(p,g),
          abs(error)/(1+np.abs(mu-prior(mu,g))),abs(error-prior(error,g))]).astype('float32')


def temporal(z,g):
    stack=np.stack([z]+[prior(z,g,r) for r in range(1,6)])
    hist=stack[:,:,[8,9,11,12,14,15,25,28,29]]
    return np.column_stack([z,stack[1],hist[:3].mean(0),hist.mean(0),hist.max(0),
                            hist[:3].min(0),hist[:3].max(0)])


def fit_models(n,groups):
    sel=np.isin(n['g'],groups)
    x=n['x'][sel].astype(int)
    g=n['g'][sel]
    scale=np.ptp(np.percentile(x,[1,99],axis=0),axis=0)
    grid=grids(x)[0].astype(int)
    k=events(x,g)
    x,g=x[k],g[k]
    rng=np.random.default_rng(610)
    halves=np.array_split(rng.permutation(groups),2)
    regs=[]
    A,Y,W=[],[],[]
    for j in [0,1]:
        X=design(x,g,j)
        v=x[:,3*j+2]
        p=x[:,3*j+1]
        use=p>=1000
        mu=np.zeros(len(g))
        for hold in halves:
            test=np.isin(g,hold)
            m=regressor(X,v,~test&(p>200))
            mu[test]=m.predict(X[test],num_threads=3)
        regs.append(regressor(X,v,p>200))
        for r in range(18):
            width=rng.integers(6,14)
            on=((np.arange(len(x))+rng.integers(2*width))%(2*width)<width)&(r>0)
            delta=np.rint(rng.normal(size=len(v))*scale[3*j+2]*rng.uniform(.02,.045))
            u=v.copy()
            u[on]=project(v[on]+delta[on],grid)
            a=temporal(signature(x,g,j,u,mu,grid),g)
            A.append(a[use])
            Y.append(on[use])
            W.append(np.where(on&(u==v),.15,1)[use])
    model=LGBMClassifier(n_estimators=120,num_leaves=14,min_child_samples=90,
             learning_rate=.085,verbosity=-1,n_jobs=4,random_state=127)
    clf=model.fit(np.vstack(A),np.concatenate(Y),sample_weight=np.concatenate(W)).booster_
    return grid,regs,clf


def score_loaded(x,g,models):
    grid,regs,clf=models
    e=events(x,g)
    x,g=x[e],g[e]
    out=[]
    for j in (0,1):
        mu=regs[j].predict(design(x,g,j),num_threads=3)
        z=signature(x,g,j,x[:,3*j+2],mu,grid)
        prob=clf.predict(temporal(z,g),num_threads=3)
        out.append(np.column_stack([prob,mu,z[:,11],z[:,19]]))
    return np.stack(out,axis=1).astype('float32')


def generate(m,a,n,tr,idx,seed,reps):
    groups=np.unique(a['g'][idx])
    ref=n['x'][np.isin(n['g'],a['g'][tr])]
    for part,chunk in enumerate(np.array_split(groups,4)):
        yield series(n,chunk,ref,seed+part,reps)


def build(folder):
    folder.mkdir(exist_ok=False)
    for m in MODES:
        a,n=read(m),normal(m)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            key=f'{m}_{name}'
            x,g,_,_,c=load_fold(m,a,n,name,tr,va,te)
            groups=np.unique(a['g'][tr])
            model=fit_models(n,groups)
            q=score_loaded(x,g,model)
            prefix=score_loaded(x[:317],g[:317],model)
            np.testing.assert_allclose(q[:len(prefix)],prefix)
            np.savez_compressed(folder/(key+'.npz'),q=q,tr=tr,va=va,te=te)
            if name=='block4':
                point=pair.train(n,groups)
                burst=sequence.train_sequence(n,groups)
                for label,idx,seed,reps in [('dev',va,34218,4),('new',te,NEW,1)]:
                    for part,(y,h,cases) in enumerate(generate(m,a,n,tr,idx,seed,reps)):
                        q=score_loaded(y,h,model)
                        args={}
                        if label=='new':
                            args=dict(s=pair.score(y,h,point),b=pair.score(y,h,burst))
                        np.savez_compressed(folder/f'{m}_{label}_{part}.npz',q=q,**args)
            print(key,flush=True)


if __name__=='__main__':
    build(OUT/sys.argv[1])
