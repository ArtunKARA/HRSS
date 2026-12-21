"""Out-of-fold conditional quantiles, phase likelihoods and HR/HL gain evidence."""
from context_seq import *
from fit_x import geometry,rail,KW,LGBMClassifier,LGBMRegressor


def quantiles(x,g,j,grid,models=None):
    f,c=geometry(x,g,j,grid)
    active=x[:,3*j+1]>=1000
    if models is None:
        y=x[:,3*j+2]-c
        return [LGBMRegressor(objective='quantile',alpha=q,n_estimators=95,**KW).fit(
            f[active],y[active]).booster_ for q in (.1,.5,.9)]
    return c[:,None]+np.sort(np.column_stack([m.predict(f,num_threads=1) for m in models]),axis=1)


def regime(x,g,j):
    w=x[:,3*j]
    speed=abs(w-prior(w,g))
    diff=speed-prior(speed,g)
    return np.where(diff>12,1,np.where(diff< -12,2,0))


def bins(v,q):
    lo,med,hi=q.T
    residual=abs(v-med)
    spread=np.maximum(.75,np.where(v>=med,hi-med,med-lo))
    return np.digitize(residual/spread,[.35,.75,1.,1.5,2.,2.7,3.5,5.,8.])+10*np.digitize(
        hi-lo,[2.,5.,12.])


def table(train,phase):
    counts=np.zeros((2,3,40))
    for label,key in enumerate(train):
        np.add.at(counts[label],(phase,key),1)
    pooled=counts.sum(1)+1
    pooled/=pooled.sum(1,keepdims=True)
    smooth=counts+90*pooled[:,None,:]
    smooth/=smooth.sum(2,keepdims=True)
    return np.log(pooled[1]/pooled[0]),np.log(smooth[1]/smooth[0])


def rail_input(x,g,j,p):
    base=rail(x,g,j,p)
    mate=x[:,3*(9-j)+1]
    ratio=np.log((p+1)/(mate+1))
    aux=np.column_stack([ratio,abs(ratio),p,abs(p-mate),p/np.maximum(1,x[:,3*j+2])])
    return np.column_stack([base,*[prior(aux,g,i) for i in (0,1,2,3,4,5,6)]])


def fit(n,groups,grid):
    mask=np.isin(n['g'],groups)
    x,g=n['x'][mask].astype(int),n['g'][mask]
    scale=np.ptp(np.percentile(x,[1,99],axis=0),axis=0)
    k=events(x,g)
    x,g=x[k],g[k]
    rng=np.random.default_rng(73619)
    parts=np.array_split(rng.permutation(groups),3)
    bank=[]
    for j in (0,1):
        q=np.empty((len(g),3))
        for block in parts:
            ix=np.isin(g,block)
            assert not set(g[ix])&set(g[~ix])
            support=grids(x[~ix])[0].astype(int)
            models=quantiles(x[~ix],g[~ix],j,support)
            q[ix]=quantiles(x[ix],g[ix],j,support,models)
        live=x[:,3*j+1]>=1000
        v=x[live,3*j+2]
        phase=regime(x,g,j)[live]
        base=bins(v,q[live])
        noisy=[]
        for _ in range(12):
            u=project(v+np.rint(rng.normal(size=len(v))*scale[3*j+2]*rng.uniform(.018,.043)),grid)
            noisy.append(bins(u,q[live]))
        pooled,local=table([np.tile(base,12),np.concatenate(noisy)],np.tile(phase,12))
        p=x[:,13+3*j]
        features=[]
        labels=[]
        for rep in range(9):
            gain=rng.uniform(.63,.85,len(groups)) if rep%2 else rng.uniform(1.15,1.37,len(groups))
            step=np.searchsorted(groups,g)
            idx=np.arange(len(g))+rng.integers(0,28,len(groups))[step]
            changed=(idx%28<rng.integers(7,22))&(rep>1)
            pp=np.where(changed,np.rint(p*gain[step]),p)
            labels.append(pp!=p)
            features.append(rail_input(x,g,j+4,pp))
        power=LGBMClassifier(n_estimators=105,**KW).fit(np.vstack(features),np.concatenate(labels)).booster_
        bank.append((quantiles(x,g,j,grid),pooled,local,power))
    return bank,parts


def predict(x,g,grid,models):
    k=events(x,g)
    x,g=x[k].astype(int),g[k]
    z=np.empty((len(g),2,7))
    for j,(regs,pooled,local,power) in enumerate(models[0]):
        q=quantiles(x,g,j,grid,regs)
        b=bins(x[:,3*j+2],q)
        phase=regime(x,g,j)
        z[:,j,:3]=q
        z[:,j,3]=pooled[b]
        z[:,j,4]=local[phase,b]
        z[:,j,5]=phase
        z[:,j,6]=power.predict(rail_input(x,g,j+4,x[:,13+3*j]),num_threads=1,raw_score=True)
    return z.astype(np.float32)


def worker(out,i,count):
    for m in MODES:
        a,n=read(m),normal(m)
        for name,tr,va,te in [*splits(a),*fresh(a)][i::count]:
            groups=np.unique(a['g'][tr])
            assert not (set(groups)&set(a['g'][va]) or set(groups)&set(a['g'][te]) or set(a['g'][va])&set(a['g'][te]))
            raw=n['x'][np.isin(n['g'],groups)]
            grid=grids(raw)[0].astype(int)
            models=fit(n,groups,grid)
            x,g,*_=prepare(m,a,n,name,tr,va,te)
            z=predict(x,g,grid,models)
            np.testing.assert_allclose(predict(x[:401],g[:401],grid,models),z[:sum(events(x[:401],g[:401]))])
            np.savez_compressed(out/f'{m}_{name}.npz',z=z,tr=tr,va=va,te=te,inner=np.array([next(i for i,v in enumerate(models[-1]) if t in v) for t in groups]))
            if name=='block4':
                for label,seed,idx in [('val',41994,va),('old',NEW_SEED,te),('new',SEED_NP,te)]:
                    for part,chunk in enumerate(np.array_split(np.unique(a['g'][idx]),4)):
                        u,h,_=loaded_series(n,chunk,raw,seed+part)
                        np.savez_compressed(out/f'{m}_{label}_{part}.npz',z=predict(u,h,grid,models))
            print(m,name,flush=True)


if __name__=='__main__':
    assert SEQ_ROOT==Path(__file__).resolve().parent and Path(sys.argv[1]).name==sys.argv[1] and sys.argv[1]!='..'
    worker(SEQ_ROOT/sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
