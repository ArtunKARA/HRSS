"""Train only on the normal cycles of each training partition."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'grid'))
from policy_grid import *
HERE=Path(__file__).resolve().parent


def features(x,g,j,v):
    w,p,_=x[:,3*j:3*j+3].T
    i=np.arange(len(g))
    first=np.r_[True,g[1:]!=g[:-1]]
    def age(c):
        return i-np.maximum.accumulate(np.where(first|c,i,0))
    def lag(a):
        return prior(a,g)
    dw=w-lag(w)
    dv=v-lag(v)
    dp=p-lag(p)
    idle=age(p!=0)
    # Empirical distance from the closest plausible product on the integer grid.
    fit=[]
    for h in range(-5,6):
        u=v+h
        q=(p[:,None]+32768*np.arange(3))/np.maximum(u[:,None],1)
        ok=(q==np.round(q))&(q<=950)&(q>0)&(u[:,None]>0)
        value=np.min(np.where(ok,abs(q-400)/400+abs(h),20),axis=1)
        fit.append(value)
    gap=np.min(fit,axis=0)
    gap=np.where(p==0,v,gap)
    extreme=(p==0)&(v>0)&(idle>=3)
    small=(p<120)&(v>=3)
    a=np.column_stack([p,v,abs(dw),abs(dv),dp,dv,idle,age(abs(dw)>0),
                       age(p>1000),p==0,extreme,small,gap,fit[5],
                       p/np.maximum(1,v),abs(dw)-v,
                       (dv!=0)&(dp==0),v*(p==0),v*(p<120),
                       v*(idle>=3),gap*(v>5)])
    hist=[a]+[prior(a,g,k) for k in range(1,6)]
    return np.column_stack([np.full(len(g),j),w,age(first),
                            a,hist[1],hist[2],np.max(hist[:3],0),np.mean(hist,0),
                            np.min(hist[:3],0),np.mean(hist[:3],0)]).astype('float32')


def train(n,groups):
    mask=np.isin(n["g"],groups)
    x=n["x"][mask].astype(int)
    g=n["g"][mask]
    grid=grids(x)[0]
    scale=np.ptp(np.percentile(x,[1,99],axis=0),axis=0)
    e=events(x,g)
    x,g=x[e],g[e]
    rng=np.random.default_rng(194)
    X,Y=[],[]
    for j in (0,1):
        v=x[:,3*j+2]
        for r in range(13):
            u=v.copy()
            if r:
                width=rng.integers(5,14)
                step=np.arange(len(v))+rng.integers(2*width)
                on=(step%(2*width))<width
                noise=rng.normal(size=len(v))*rng.uniform(.019,.045)*scale[3*j+2]
                u[on]=project(u[on]+np.rint(noise[on]),grid)
            X.append(features(x,g,j,u))
            Y.append(u!=v)
    m=LGBMClassifier(n_estimators=145,num_leaves=18,min_child_samples=55,
                     learning_rate=.085,n_jobs=4,verbosity=-1,random_state=194)
    return m.fit(np.vstack(X),np.concatenate(Y)).booster_


def score(x,g,model):
    k=events(x,g)
    y,h=x[k],g[k]
    a=np.vstack([features(y,h,j,y[:,3*j+2]) for j in (0,1)])
    s=model.predict(a,num_threads=4).reshape(2,-1).T
    return s[np.cumsum(k)-1]


def trials(m,n,a,tr,va,te,kind):
    seed={'hold':821479,'replication':690301,'dev':34218}[kind]
    ix=va if kind=='dev' else te
    groups=np.unique(a['g'][ix])
    ref=n['x'][np.isin(n['g'],a['g'][tr])]
    for part,chunk in enumerate(np.array_split(groups,4)):
        yield series(n,chunk,ref,seed+part,4 if kind=='dev' else 1)


def build(out):
    out.mkdir(exist_ok=False)
    for m in MODES:
        a,n=read(m),normal(m)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            x,g,_,_,c=load_fold(m,a,n,name,tr,va,te)
            model=train(n,np.unique(a['g'][tr]))
            s=score(x,g,model)
            np.testing.assert_allclose(s[:500],score(x[:500],g[:500],model))
            np.savez_compressed(out/f'{m}_{name}.npz',s=s,tr=tr,va=va,te=te)
            if name=='block4':
                for kind in ('dev','replication','hold'):
                    for part,(y,h,_) in enumerate(trials(m,n,a,tr,va,te,kind)):
                        np.savez_compressed(out/f'{m}_{kind}_{part}.npz',s=score(y,h,model))
            print(m,name,flush=True)


if __name__=='__main__':
    build(Path(sys.argv[1]))
