"""Two causal classifiers for first and subsequent voltage changes."""
from context_h import *
from lightgbm import LGBMClassifier
from drive_nets import product_voltage


def design(x,g,j,grid):
    w,p,v=x[:,3*j:3*j+3].astype(int).T
    step=w-prior(w,g)
    motion=abs(step)
    est,num,cost=product_voltage(p,motion,grid).T
    est=np.where(num>0,est,motion/1.4)
    pick=np.flatnonzero(p>=1000)
    def encode(u):
        # Arithmetic consistency of power and candidate quantized voltages.
        div=[]
        for delta in (0,-1,1,-2,2,-3,3):
            b=np.maximum(1,u+delta)[:,None]
            a=(p[:,None]+32768*np.arange(3))/b
            d=np.abs(a-a.round())
            rank=np.where((a>=30)&(a<=900),d*300+abs(a-400)/120,200.)
            div.append(rank.min(1))
        lag=lambda f:prior(f,g)
        residual=u-est
        delta=u-lag(u)
        mismatch=motion-1.4*u
        speed=motion-.7*(u+lag(u))
        vals=[p,step,motion,w,u,est,num,cost,residual,abs(residual),delta,abs(delta),mismatch,
              abs(mismatch),speed,abs(speed),p-lag(p),motion-lag(motion),*div]
        for r in (residual,mismatch,speed,delta,div[0],u,motion,p):
            vals.extend([lag(r),r-lag(r)])
        basic=np.column_stack(vals)
        context=np.column_stack([basic,*[prior(basic[:,[0,4,8,11,12,14,17,18]],g,i) for i in (1,2,3,4,5)]])
        return basic[pick],context[pick]
    return v,pick,encode


def fit(n,groups,grid):
    keep=np.isin(n['g'],groups)
    x,g=n['x'][keep],n['g'][keep]
    scale=np.ptp(np.percentile(x,[1,99],axis=0),axis=0)
    k=events(x,g)
    x,g=x[k],g[k]
    rng=np.random.default_rng(51273)
    models=[]
    for j in range(2):
        v,pick,encode=design(x,g,j,grid)
        data=[[],[]]
        for rep in range(7):
            u=v.copy()
            if rep:
                noise=np.rint(rng.normal(size=len(u))*scale[3*j+2]*rng.uniform(.018,.043))
                u=project(u+noise,grid).astype(int)
            for i,X in enumerate(encode(u)):
                data[i].append((X,(u!=v)[pick]))
        bank=[]
        for i,items in enumerate(data):
            X=np.vstack([item[0] for item in items])
            y=np.concatenate([item[1] for item in items])
            if i==0:
                X=X[:,INSTANT]
            clf=LGBMClassifier(n_estimators=115,num_leaves=19,min_child_samples=24,
                learning_rate=.085,random_state=19,n_jobs=1,verbosity=-1,force_col_wise=True)
            clf.fit(X,y)
            bank.append(clf.booster_)
        models.append(bank)
    return models


INSTANT=[*range(10),12,13,*range(16,25)]


def predict(x,g,grid,models):
    k=events(x,g)
    z=np.full((sum(k),2,2),-30.)
    for j,bank in enumerate(models):
        v,pick,encode=design(x[k],g[k],j,grid)
        if len(pick):
            for i,X in enumerate(encode(v)):
                z[pick,j,i]=bank[i].predict(X if i else X[:,INSTANT],raw_score=True,num_threads=1)
    return z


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
            np.savez_compressed(out/f'{m}_{name}.npz',z=z,tr=tr,va=va,te=te)
            if name=='block4':
                for label,seed,idx in [('val',41994,va),('old',NEW_SEED,te),('new',SEED_NP,te)]:
                    for part,chunk in enumerate(np.array_split(np.unique(a['g'][idx]),4)):
                        u,h,_=loaded_series(n,chunk,raw,seed+part)
                        np.savez_compressed(out/f'{m}_{label}_{part}.npz',z=predict(u,h,grid,models))
            print(m,name,flush=True)


if __name__=='__main__':
    assert HIER_DIR==Path(__file__).resolve().parent and Path(sys.argv[1]).name==sys.argv[1] and sys.argv[1]!='..'
    worker(HIER_DIR/sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
