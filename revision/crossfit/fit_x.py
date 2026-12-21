"""Grouped out-of-fold voltage prediction, learned confirmation and rail gain detection."""
from context_x import *
from lightgbm import LGBMRegressor,LGBMClassifier
from drive_nets import product_voltage

KW=dict(num_leaves=17,min_child_samples=22,learning_rate=.08,n_jobs=1,
        random_state=474,verbosity=-1,force_col_wise=True)


def geometry(x,g,j,grid):
    w,p=x[:,3*j:3*j+2].T
    step=w-prior(w,g)
    motion=abs(step)
    est,num,cost=product_voltage(p,motion,grid).T
    center=np.where(num>0,est,motion/1.4)
    # No observed voltage channels. Work on refreshes already available to the system.
    f=np.column_stack([w,p,step,motion,center,num,cost,motion-1.4*center,
        p/np.maximum(center,1),x[:,::3],x[:,1::3]])
    return np.column_stack([f,prior(f,g)[:,:9],prior(f,g,2)[:,:6]]),center


def regress(x,g,j,grid):
    f,center=geometry(x,g,j,grid)
    active=x[:,3*j+1]>=1000
    y=x[:,3*j+2]-center
    return LGBMRegressor(objective='regression_l1',n_estimators=75,**KW).fit(
        f[active],y[active]).booster_


def expected(x,g,j,grid,reg):
    f,c=geometry(x,g,j,grid)
    return c+reg.predict(f,num_threads=1),c


def confirm(x,g,j,u,pred,c):
    w,p=x[:,3*j:3*j+2].T
    on=p>=1000
    motion=abs(w-prior(w,g))
    div=[]
    for offset in (0,-1,1,-2,2):
        a=(p[:,None]+32768*np.arange(3))/np.maximum(1,u[:,None]+offset)
        div.append(np.minimum(200,abs(a-a.round())*300+abs(a-400)/120).min(1))
    r=np.where(on,u-pred,0)
    d=u-prior(u,g)
    a=np.column_stack([r,abs(r),u-c,abs(u-c),d,abs(d),motion-1.4*u,*div])
    b=np.column_stack([a,*[prior(a,g,i) for i in (1,2,3,4,5)]])
    return np.column_stack([b,p,motion,u,c,pred,pred-c,w,prior(p,g),prior(motion,g)])


def rail(x,g,j,p):
    v=x[:,3*j+2]
    mate=x[:,3*(9-j)+1]
    dv=abs(v-prior(v,g))
    q=(p[:,None]+32768*np.arange(48))/np.maximum(1,v[:,None])
    consistency=np.minimum(100,abs(q-q.round())*180+abs(q-1600)/500).min(1)
    a=np.column_stack([p,v,mate,dv,consistency,p-mate,p/np.maximum(mate,1),
                       p-prior(p,g),abs(x[:,3*j]-prior(x[:,3*j],g))])
    return np.column_stack([a,prior(a,g),prior(a,g,2),prior(a,g,3)])


def fit(n,groups,grid):
    k=np.isin(n['g'],groups)
    x,g=n['x'][k].astype(int),n['g'][k]
    scale=np.ptp(np.percentile(x,[1,99],axis=0),axis=0)
    k=events(x,g)
    x,g=x[k],g[k]
    rng=np.random.default_rng(21191)
    parts=np.array_split(rng.permutation(groups),3)
    regs=[]
    rows=[]
    powers=[]
    for j in (0,1):
        regs.append(regress(x,g,j,grid))
        pred=np.zeros(len(x))
        center=np.zeros(len(x))
        seen=np.zeros(len(x),int)
        for groups_out in parts:
            test=np.isin(g,groups_out)
            train=~test
            assert not set(g[train])&set(g[test])
            support=grids(x[train])[0].astype(int)
            reg=regress(x[train],g[train],j,support)
            pred[test],center[test]=expected(x[test],g[test],j,support,reg)
            seen[test]+=1
        assert np.all(seen==1)
        v=x[:,3*j+2]
        p=x[:,3*(4+j)+1]
        live=x[:,3*j+1]>=1000
        for rep in range(7):
            u=v.copy()
            pp=p.copy()
            if rep:
                # Random contiguous bursts, never using held-out labels or times.
                phase=rng.integers(0,13,size=len(groups))[np.searchsorted(groups,g)]
                t=np.arange(len(g))+phase
                change=(t%13)<rng.integers(6,12)
                noise=np.rint(rng.normal(size=len(v))*scale[3*j+2]*rng.uniform(.018,.043))
                u[change]=project(v[change]+noise[change],grid)
                gain=rng.choice([.65,.7,.75,1.25,1.3,1.35],size=len(groups))[np.searchsorted(groups,g)]
                pp[change]=np.rint(p[change]*gain[change])
            rows.append((confirm(x,g,j,u,pred,center)[live],(u!=v)[live],rep==0))
            powers.append((rail(x,g,4+j,pp),pp!=p))
    X=np.vstack([t[0] for t in rows])
    Y=np.concatenate([t[1] for t in rows])
    clean=np.concatenate([np.full(len(t[1]),t[2]) for t in rows])
    def model(weights):
        return LGBMClassifier(n_estimators=130,**KW).fit(X,Y,sample_weight=weights).booster_
    plain=model(None)
    logits=plain.predict(X,num_threads=1,raw_score=True)
    hard=clean&(logits>=np.quantile(logits[clean],.96))
    mined=model(np.where(hard,10.,1.))
    power=LGBMClassifier(n_estimators=110,**KW).fit(np.vstack([r[0] for r in powers]),
        np.concatenate([r[1] for r in powers])).booster_
    baseline=LGBMClassifier(n_estimators=130,**KW).fit(without_reg(X),Y).booster_
    return regs,plain,mined,power,baseline,parts


def without_reg(X):
    # Remove forecast residuals at all six updates plus the forecast and correction.
    return np.delete(X,[12*i+k for i in range(6) for k in [0,1]]+[76,77],axis=1)


def predict(x,g,grid,models):
    regs,plain,mined,power,baseline,_=models
    k=events(x,g)
    x,g=x[k].astype(int),g[k]
    z=np.empty((len(x),2,6))
    for j in (0,1):
        pred,c=expected(x,g,j,grid,regs[j])
        u=x[:,3*j+2]
        X=confirm(x,g,j,u,pred,c)
        z[:,j,0]=abs(u-pred)
        z[:,j,1]=abs(u-c)
        for i,model in enumerate((plain,mined)):
            z[:,j,2+i]=model.predict(X,num_threads=1,raw_score=True)
        z[:,j,5]=baseline.predict(without_reg(X),num_threads=1,raw_score=True)
        z[:,j,4]=power.predict(rail(x,g,j+4,x[:,13+3*j]),raw_score=True,num_threads=1)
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
    assert XDIR==Path(__file__).resolve().parent and Path(sys.argv[1]).name==sys.argv[1] and sys.argv[1]!='..'
    worker(XDIR/sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
