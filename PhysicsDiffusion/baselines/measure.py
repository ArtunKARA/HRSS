"""Score every frozen prediction with validation-only thresholds."""
from common import *
from experiment import metrics

def measure(out):
    out.mkdir(parents=True,exist_ok=True)
    folds=[];cycles=[];counts=[]
    for m,i,a,tr,va,te in cases():
        for folder in ['tables','sequence']:
            data=np.load(HERE/folder/f'{m}_{i}.npz')
            for key,ix in [('train',tr),('val',va),('test',te)]:
                np.testing.assert_array_equal(data[key],ix)
            for key in sorted(set(data.files)-{'train','val','test'}):
                model,method=key.split('_')
                v,t=np.split(data[key],[len(va)])
                assert np.isfinite(v).all() and np.isfinite(t).all() and len(t)==len(te)
                threshold=cutoff(a['y'][va],v)
                r=metrics(a['y'][te],t,threshold,a['e'][te])
                folds.append(dict(mode=m,fold=i,model=model,method=method,**r))
                y=a['y'][te].astype(bool)
                p=t>=threshold
                groups=a['g'][te]
                for cycle in np.unique(groups):
                    k=groups==cycle
                    cycles.append([m,i,model,method,cycle,sum(k&p&y),sum(k&y),sum(k&p),sum(k&~y)])
    r=pd.DataFrame(folds)
    assert len(r)==310
    r.to_csv(out/'folds.csv',index=False)
    z=r.groupby(['mode','model','method'])
    avg=z[['f1','ap','precision','recall','fpr','auc','accuracy']].mean()
    avg['f1_sd']=z.f1.std()
    avg['delta_smote']=avg.f1-avg.f1.xs('smote',level='method').reindex(avg.index.droplevel('method')).to_numpy()
    avg.to_csv(out/'classification_means.csv')
    print(avg.f1.unstack().round(4).to_string())
    c=pd.DataFrame(cycles,columns='mode fold model method cycle tp pos pred neg'.split())
    c.to_csv(out/'cycles.csv',index=False)
    for (mode,model),frame in c.groupby(['mode','model']):
        def get(name):
            p=frame[frame.method==name].sort_values('cycle')
            assert np.array_equal(p.cycle,np.arange(len(p))) and len(p)==(106 if mode=='standard' else 111)
            return p[['tp','pos','pred','neg']].to_numpy()
        def f1(x):
            tp,pos,pred,neg=x.sum(axis=-2).T
            return 2*tp/np.maximum(1,pred+pos)
        base=get('smote')
        draw=np.random.default_rng(75942).integers(len(base),size=(5000,len(base)))
        for method in frame.method.unique():
            x=get(method)
            np.testing.assert_array_equal(x[:,[1,3]],base[:,[1,3]])
            delta=f1(x[draw])-f1(base[draw])
            counts.append([mode,model,method,f1(x),f1(base),f1(x)-f1(base),*np.quantile(delta,[.025,.975])])
    pd.DataFrame(counts,columns='mode model method pooled_f1 smote delta low high'.split()).to_csv(out/'bootstrap.csv',index=False)

if __name__=='__main__':
    measure(HERE/'results')

