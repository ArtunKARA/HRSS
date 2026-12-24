from run import OUT,HERE,inputs,paired,load,np,pd,prior
from lightgbm import LGBMClassifier
from functools import lru_cache
GAINS=np.array([.5,.6,.7,.8,.9,1.1,1.2,1.3,1.4,1.5])

@lru_cache(None)
def table(v):
    # Empirical compatibility model, not a verified electrical identity.
    u=np.arange(max(1,v-8),v+9)[:,None]
    q=np.arange(1,2701)
    a=np.full(32768,12.,dtype=np.float32)
    np.minimum.at(a,((u*q)%32768).ravel(),(abs(u-v)+abs(q-1650)/450).ravel())
    return a

def compatibility(p,v):
    out=np.full(p.shape,12.,dtype=np.float32)
    for val in np.unique(v):
        i=np.flatnonzero(v==val)
        out[i]=table(val)[p[i].clip(0,32767)]
    return np.where((p<0)|(p>=32768),12.,out)

def features(x,g,j,ref,gains):
    a=x[:,3*j:3*j+3].round().astype(int)
    ix=np.flatnonzero(np.r_[True,(g[1:]!=g[:-1])|(np.diff(a,axis=0)!=0).any(1)])
    w,p,v=a[ix].T
    h=g[ix]
    P=np.rint(p[:,None]*gains).astype(int)
    c=compatibility(P,v)
    div=np.gcd(P,32768)
    back=np.rint(P[:,:,None]/GAINS).astype(int)
    loss=compatibility(back,v)
    loss[np.rint(back*GAINS)!=P[:,:,None]]=15
    fields=[P,c,div,ref[P.clip(0,65535)],np.broadcast_to(v[:,None],P.shape),
            np.broadcast_to(abs(w-prior(w,h))[:,None],P.shape),loss.min(2)]
    for z in [c,div,*np.moveaxis(loss,2,0)]:
        b=prior(z,h)
        fields.extend([z,b,prior(b,h)])
    return np.stack(fields,axis=2),P!=p[:,None],np.searchsorted(ix,np.arange(len(g)),side='right')-1

def scores(nx,ng,train,x,g):
    refset,fitset=np.array_split(np.random.default_rng(810317).permutation(np.unique(train)),2)
    ref=np.bincount(nx[np.isin(ng,refset),13::3].round().astype(int).ravel(),minlength=65536)
    use=np.isin(ng,fitset)
    xx=[];yy=[]
    for j in (4,5):
        z,y,_=features(nx[use],ng[use],j,ref,np.r_[1.,GAINS])
        xx.append(z.reshape(-1,z.shape[-1]))
        yy.extend(y.ravel())
    model=LGBMClassifier(n_estimators=90,num_leaves=16,min_child_samples=50,
                         learning_rate=.08,random_state=810317,n_jobs=2,verbosity=-1)
    model.fit(np.vstack(xx),yy)
    pred=[]
    for j in (4,5):
        z,_,ix=features(x,g,j,ref,np.array([1.]))
        pred.append(model.predict_proba(z[:,0,:])[:,1][ix])
    return np.maximum(*pred)

def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for m in ('standard','optimized'):
        x,g,y,kind=inputs(m)
        n=pd.read_csv(f'Data/HRSS_normal_{m}.csv')
        nx=n.iloc[:,2:].to_numpy()
        ng=n.Timestamp.diff().lt(0).cumsum().to_numpy()
        for path in sorted((HERE/'flags').glob(m+'_*.npz')):
            d,_=load(path)
            tr,va,k=d['tr'],d['va'],d['te']
            assert not set(g[tr])&set(g[np.r_[va,k]]) and not set(g[va])&set(g[k])
            cal=np.flatnonzero(np.isin(ng,g[va]))
            ctrl=d['clean']
            ids=np.r_[va,k]
            ref=np.r_[cal,ctrl]
            score=scores(nx,ng,g[tr],np.vstack([x[ids],nx[ref]]),np.r_[g[ids],ng[ref]+len(g)])
            val,test,clean,control=np.split(score,np.cumsum([len(va),len(k),len(cal)]))
            ok=paired(g,va)
            neg=[val[ok][~y[va[ok]+i]] for i in (0,1)]
            limit=max(np.quantile(z,.9995,method='higher') for z in [clean,*neg])
            pred=np.load(OUT/'evaluation'/path.name)['rounded']|(test>limit)
            np.savez_compressed(out/path.name,index=k,pred=pred,score=test,limit=limit)
            for i in (0,1):
                ok=paired(g,k)
                a=y[k[ok]+i];p=pred[ok];power=a&(kind[k[ok]]=='power')
                rows.append([m,path.stem.split('_')[1],i,limit,sum(p&power),sum(power),sum(p&~a),sum(~a),
                             sum(p&a),sum(a),sum(control>limit),len(ctrl)])
        print(m,flush=True)
    r=pd.DataFrame(rows,columns='mode split offset limit hit power fp neg tp pos extra_clean clean_n'.split())
    r['fpr']=r.fp/r.neg
    r.to_csv(out/'folds.csv',index=False)
    print(r.query("mode=='optimized' and split in ['group1','block4']").to_string())
    print(r.groupby('offset').fpr.agg(['max',lambda x:sum(x>=.01)]))

if __name__=='__main__':
    run(OUT/'integer')
