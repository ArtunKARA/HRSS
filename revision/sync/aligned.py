"""Learn only from refresh-aligned faults at new state boundaries."""
from states import *
from states import fit as first_fit,score as first_score


def inputs(x,g,j,f,ref):
    X=features(x,g,j,f,ref)
    w,p,v=x[:,3*j:3*j+3].T
    dw=w-prior(w,g)
    if f==2:
        pairs=ref[-1][j]
        values=np.sort((pairs%4096)*65536+pairs//4096)
        key=v*65536+p
        k=np.searchsorted(values,key).clip(1,len(values)-1)
        gap=np.minimum(abs(values[k]-key),abs(values[k-1]-key))
        z=np.column_stack([gap,abs(dw)/(abs(v)+1),p==0,(p==0)&(v>0),
                           abs(v-prior(v,g)),v,abs(dw),p,abs(v)-abs(dw)])
    else:
        tree=ref[2]
        d,k=tree.query(x[:,::3])
        err=x[:,::3]-tree.data[k]
        rest=np.delete(abs(err),j,axis=1)
        z=np.column_stack([err[:,j],abs(err[:,j]),rest.max(1),d,abs(dw),
                           dw,abs(dw-prior(dw,g)),(dw!=0)&(p==0),v])
    h=[prior(z,g,k) for k in range(1,7)]
    return np.column_stack([X,z,h[0],h[1],np.mean(h,0),np.max(h,0),np.min(h,0)]).astype('float32')


def fit_aligned(n,groups,grid=None):
    rng=np.random.default_rng(4177)
    r,h=np.array_split(rng.permutation(groups),2)
    ref=reference(n["x"][np.isin(n["g"],r)].astype(int))
    mask=np.isin(n["g"],h)
    raw=n["x"][mask].astype(int)
    ids=n["g"][mask]
    scale=np.maximum(1,np.ptp(np.percentile(raw,[1,99],axis=0),axis=0))
    k=events(raw,ids)
    a,g=raw[k],ids[k]
    models=[]
    for f in ([0,2] if grid is None else [2]):
        xx,yy=[],[]
        for j in range(6):
            col=3*j+f
            for repeat in range(5):
                z=a.copy()
                if repeat:
                    # Alternating short runs of independent refresh noise and clean samples.
                    i=np.arange(len(g))
                    b=rng.integers(5,14)
                    on=(i+rng.integers(2*b))%(2*b)<b
                    amplitude=rng.uniform(.012,.065,len(i)//b+1)[i//b]
                    z[on,col]+=np.rint(rng.normal(size=len(i))*amplitude*scale[col])[on].astype(int)
                    if grid is not None:
                        values=grid[int(j>=4)]
                        v=z[:,col]
                        k=np.searchsorted(values,v).clip(1,len(values)-1)
                        z[:,col]=np.where(abs(v-values[k-1])<=abs(v-values[k]),values[k-1],values[k])
                xx.append(inputs(z,g,j,f,ref))
                yy.append(z[:,col]!=a[:,col])
        m=LGBMClassifier(n_estimators=180,num_leaves=31,learning_rate=.08,
                         min_child_samples=50,random_state=4177,n_jobs=4,verbosity=-1)
        models.append(m.fit(np.vstack(xx),np.concatenate(yy)).booster_)
    return ref,models


def infer(x,g,ref,models):
    x=x.round().astype(int)
    k=events(x,g)
    vals=[]
    for f,m in zip([0,2] if len(models)==2 else [2],models):
        X=np.vstack([inputs(x[k],g[k],j,f,ref) for j in range(6)])
        assert np.isfinite(X).all()
        vals.append(m.predict(X,num_threads=4).reshape(6,-1).max(0))
    return np.column_stack(vals)[np.cumsum(k)-1]


def train(out,tail_only):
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
            models=fit_aligned(n,groups)
            ix=np.r_[va,te]
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            x=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]])
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            s=infer(x,ids,*models)
            np.testing.assert_allclose(s[:123],infer(x[:123],ids[:123],*models))
            np.savez_compressed(out/f"{mode}_{name}.npz",s=s,tr=tr,va=va,te=te)
            if tail_only:
                for part in range(4):
                    key=f"{mode}_{part}.npz"
                    data=np.load(ROOT/"sync/replay"/key)
                    np.savez_compressed(out/key,s=infer(data["x"],data["g"],*models))


if __name__=="__main__":
    train(Path(sys.argv[1]),"--tail" in sys.argv)
