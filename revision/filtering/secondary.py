"""Train a separate veto score from loaded training refreshes, without test labels."""
from draws import *
from drives import project


def signal(x,g,j,v,grid):
    w,p=x[:,3*j:3*j+2].T
    prev=lambda z:prior(z,g)
    dw=np.abs(w-prev(w))
    dv=v-prev(v)
    dp=p-prev(p)
    pos=np.searchsorted(grid,v)
    steps=np.arange(-7,8)
    cand=grid[(pos[:,None]+steps).clip(1,len(grid)-1)]
    amp=(p[:,None,None]+32768*np.arange(3))/cand[:,:,None]
    valid=np.zeros(grid.max()+1,bool)
    valid[grid]=True
    ok=(amp==amp.round())&(amp>=30)&(amp<=850)&valid[amp.astype(int).clip(0,grid.max())]
    # Infer a nearby product-compatible voltage, preferring plausible currents.
    cost=abs(steps)[None,:,None]+abs(amp-400)/430
    rank=np.where(ok,cost,99).reshape(len(v),-1)
    best=rank.argmin(1)
    i=np.arange(len(v))
    est=cand[i,best//3]
    cur=amp.reshape(len(v),-1)[i,best]
    signed=steps[best//3]
    gap=np.where(rank.min(1)==99,8,abs(signed))
    err=dw-1.4*v
    alt=dw-1.4*est
    normal=(dw>4)&(dw<165)&(p>=1000)&(v>=6)
    d=np.where(normal,gap,0)
    fast=(v>=75)|(dw>110)
    residual=np.where(normal,v-est,0)
    z=np.column_stack([d,d>=2,d>=3,d/(1+fast.astype(int)),residual,
        abs(residual),abs(dv),abs(err),abs(alt),abs(err)-abs(alt),
        abs(dv)-abs(est-prev(v)),abs(v-prev(est)),abs(dw-prev(dw)),
        abs(cur-prev(cur)),abs(residual-prev(residual)),d*prev(d),normal,
        (v!=prev(v))&(p==prev(p)),v-(prev(v)+prev(prev(v)))*.5,
        abs(dv)/(1+abs(dp)/1000),abs(dv)/(1+abs(dw-prev(dw)))])
    hist=np.stack([z]+[prior(z,g,t) for t in range(1,6)])
    return np.column_stack([np.full(len(v),j),v,p,cur,est,dw,dv,dp,w,fast,
         prev(v),prev(p),prev(est),prev(cur),rank.min(1),ok.sum((1,2)),
         z,hist[1],hist[:3].mean(0),hist[:3].max(0),hist.mean(0),hist.max(0),
         hist[1:].min(0)]).astype(np.float32)


def train_filter(n,groups,ref):
    mask=np.isin(n['g'],groups)
    x=n['x'][mask].astype(int)
    g=n['g'][mask]
    scale=np.ptp(np.percentile(x,[1,99],axis=0),axis=0)
    k=events(x,g)
    x,g=x[k],g[k]
    grid=ref[1]
    rng=np.random.default_rng(10541)
    features,targets,weights=[],[],[]
    for j in (0,1):
        p,v=x[:,3*j+1:3*j+3].T
        loaded=p>=1000
        for r in range(15):
            width=rng.integers(6,14)
            phase=(np.arange(len(x))+rng.integers(2*width))%(2*width)
            on=(phase<width)&(r>0)
            offset=np.rint(rng.normal(size=len(x))*scale[3*j+2]*rng.uniform(.02,.04))
            u=v.copy()
            u[on]=project(v[on]+offset[on],grid)
            features.append(signal(x,g,j,u,grid)[loaded])
            targets.append((u!=v)[loaded])
            weights.append(np.where(on&(u==v),.25,1)[loaded])
    clf=LGBMClassifier(n_estimators=150,num_leaves=12,learning_rate=.075,min_child_samples=80,
                       reg_lambda=2.,n_jobs=4,random_state=540,verbosity=-1)
    return clf.fit(np.vstack(features),np.concatenate(targets),sample_weight=np.concatenate(weights)).booster_


def predict_filter(x,g,ref,clf):
    k=events(x,g)
    y,h=x[k],g[k]
    z=np.vstack([signal(y,h,j,y[:,3*j+2],ref[1]) for j in [0,1]])
    return clf.predict(z,num_threads=4).reshape(2,-1).T


def build(out):
    out.mkdir(exist_ok=False)
    for m in MODES:
        a,n=read(m),normal(m)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            x,g,c,q,s,b,cut=prepare(m,a,n,name,tr,va,te)
            ref=training(a,n,tr)
            model=train_filter(n,np.unique(a['g'][tr]),ref)
            score=predict_filter(x,g,ref,model)
            prefix=predict_filter(x[:271],g[:271],ref,model)
            np.testing.assert_allclose(prefix,score[:len(prefix)])
            np.savez_compressed(out/f'{m}_{name}.npz',score=score,tr=tr,va=va,te=te)
            if name=='block4':
                raw=n['x'][np.isin(n['g'],a['g'][tr])]
                for label,seed in [('old',582097),('new',SEED_F)]:
                    for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
                        u,h,_=loaded_series(n,chunk,raw,seed+part)
                        np.savez_compressed(out/f'{m}_{label}_{part}.npz',score=predict_filter(u,h,ref,model))
                for part,(u,h,_) in enumerate(generate(m,a,n,tr,va,34218,4)):
                    np.savez_compressed(out/f'{m}_dev_{part}.npz',score=predict_filter(u,h,ref,model))
            print(m,name,flush=True)


if __name__=='__main__':
    build(ROOT_F/sys.argv[1])
