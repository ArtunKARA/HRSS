"""Training-only distributional diagnostics; these cannot establish physical validity."""
from compare import *
from scipy.stats import wasserstein_distance
from scipy.spatial import cKDTree

def pairs(x):
    return np.stack([x[:,1::3],x[:,2::3]],axis=-1)

def rows(x):
    return set(map(tuple,x))

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    quality=[];lineage=[];temporal=[]
    for m,i,a,tr,va,te in cases():
        x=a['x'][tr]
        y=a['y'][tr]
        pos=x[y==1]
        std=np.maximum(x.std(0),1.)
        table=rows(x)
        positive=rows(pos)
        scales=np.maximum(np.ptp(x,axis=0),1.)
        ref=cKDTree(pos/std)
        def summary(name,z,overflow,seconds):
            keys=list(map(tuple,z))
            unsupported=np.column_stack([np.array([tuple(u) not in rows_j for u in pairs(z)[:,j]])
                                         for j,rows_j in enumerate(support)])
            def correlation(q):
                centered=(q-q.mean(0))/np.maximum(q.std(0),1e-8)
                return centered.T@centered/len(q)
            group=np.array([13,16])
            quality.append(dict(mode=m,fold=i,method=name,n=len(z),unique=len(set(keys))/len(keys),
                copy_train=np.mean([u in table for u in keys]),copy_positive=np.mean([u in positive for u in keys]),
                median_nearest=np.median(ref.query(z/std)[0]),
                unsupported_pairs=unsupported.mean(),rail_pairs=unsupported[:,4:].mean(),
                rail_gap_gt10=np.mean(abs(z[:,12]-z[:,15])>10),
                train_range_overflow=overflow,seconds=seconds,
                correlation_mae=np.abs(correlation(pos)-correlation(z)).mean(),
                wasserstein=np.mean([wasserstein_distance(u,v)/s for u,v,s in zip(pos.T,z.T,scales)])))
        support=[rows(pairs(x)[:,j]) for j in range(6)]
        def transition(name,w):
            step=np.abs(np.diff(w,axis=1))
            temporal.append([m,i,name,len(w),np.mean((step==0).all(2)),np.mean(step/scales)])
        for name,z,target in tabular(m,i,a,tr):
            if name in ('none','under'):continue
            extra=z[len(x):]
            assert np.isfinite(extra).all() and (target[len(x):]==1).all()
            runtime=np.nan;overflow=np.nan
            if name in GEN:
                d=generated(name,m,i,tr)
                np.testing.assert_array_equal(d['lo'],x.min(0))
                np.testing.assert_array_equal(d['hi'],x.max(0))
                runtime=float(d['seconds']);overflow=float(d['overflow'])
                assert len(d['loss'])==(2048 if name=='TabQuantile' else STEPS)
                if name=='DiffusionTS':
                    local=d['window_starts'][:,None]+np.arange(16)
                    w=tr[local]
                    assert (np.diff(w)==1).all() and a['y'][w].all()
                    assert (a['g'][w]==a['g'][w[:,0:1]]).all()
                    transition('train_positive',a['x'][w])
                    transition(name,d['samples'])
            summary(name,extra,overflow,runtime)
        lineage.append([m,i,len(tr),len(va),len(te),sum(y),len(y)-2*sum(y),len(w),a['sha']])
    q=pd.DataFrame(quality)
    q.to_csv(out/'folds.csv',index=False)
    avg=q.groupby('method').mean(numeric_only=True)
    avg.to_csv(out/'quality_means.csv')
    pd.DataFrame(lineage,columns='mode fold train validation test positive added positive_windows sha256'.split()).to_csv(out/'splits.csv',index=False)
    t=pd.DataFrame(temporal,columns='mode fold method windows unchanged_step mean_scaled_step'.split())
    t.to_csv(out/'temporal.csv',index=False)
    print(avg.round(4).to_string())
    print(t.groupby('method').mean(numeric_only=True))
if __name__=='__main__':
    run(HERE/'results')
