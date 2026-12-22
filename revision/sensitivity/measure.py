"""No test-time alignment search. Contrast y[t] versus y[t+1] on the same input x[t]."""
from refit import BASE,MODELS,b,np,paired
import pandas as pd
from sklearn.metrics import average_precision_score

def stats(y,p):
    tp,fp,fn,tn=[np.sum(v,axis=-1) for v in (p&y,p&~y,~p&y,~p&~y)]
    return dict(n=tp+fp+fn+tn,tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/(2*tp+fp+fn),
                recall=tp/(tp+fn),precision=tp/(tp+fp) if tp+fp else 0,fpr=fp/(fp+tn))


def main(out):
    out.mkdir(exist_ok=False)
    rows=[]; groups=[]; shifts=[]
    old=pd.read_csv(BASE.parent/'checklist/tables/all_folds.csv')
    kinds=pd.read_csv(BASE.parent/'specialists/provenance.csv')
    for mode in b.MODES:
        a=b.read(mode)
        y=a['y'].astype(bool)
        meta=kinds[kinds['mode']==mode].set_index('group').kind
        assert y[np.r_[True,np.diff(a['g'])!=0]].sum()==0
        allix=paired(a,np.arange(len(y)))
        shifts.append([mode,len(y),len(allix),sum(y[allix]),sum(y[allix+1]),sum(y[allix]!=y[allix+1])])
        def record(split,model,stage,k,d,p,s=None,th=None):
            truth=y[k+d]
            g=a['g'][k]
            result=stats(truth,p)
            if s is not None:
                result.update(ap=average_precision_score(truth,s),threshold=th)
            rows.append(dict(mode=mode,split=split,model=model,stage=stage,**result))
            if split.startswith('group') and model in (*MODELS,'high'):
                for i in np.unique(g):
                    ix=g==i
                    t=truth[ix]; pred=p[ix]
                    groups.append([mode,split,model,stage,i,meta[i],sum(t&pred),sum(t),sum(pred),len(t)])
        for i,(tr,va,te) in enumerate(b.partitions(a,False)):
            split=f'group{i}'
            k=paired(a,te)
            for folder in ('benchmark','networks'):
                data=np.load(BASE.parent/'checklist'/folder/f'{mode}_{i}.npz')
                for key,ix in zip(['train','val','test'],[tr,va,te]):
                    np.testing.assert_array_equal(ix,data[key])
                for model in sorted(set(data.files)-{'train','val','test'}):
                    v,t=np.split(data[model],[len(va)])
                    th=b.cutoff(y[va].astype(int),v)
                    r=old[(old['mode']==mode)&(old.model==model)&(old.fold==i)].iloc[0]
                    np.testing.assert_allclose(th,r.threshold,atol=1e-10)
                    np.testing.assert_allclose(stats(y[te],t>=th)['f1'],r.f1,atol=1e-10)
                    t=t[np.isin(te,k)]
                    for d in (0,1):
                        record(split,model,'fixed'+str(d),k,d,t>=th,t,th)
            data=np.load(BASE/'paired'/f'{mode}_{i}.npz')
            for key,ix in zip(['train','val','test'],[tr,va,te]):
                np.testing.assert_array_equal(paired(a,ix),data[key])
            val=data['val']
            for model in MODELS:
                for stage,train,cal,test in [('original',0,0,0),('rescore',0,0,1),
                                             ('recalibrate',0,1,1),('retrain',1,1,1)]:
                    v,t=np.split(data[model+str(train)],[len(val)])
                    th=b.cutoff(y[val+cal].astype(int),v)
                    record(split,model,stage,k,test,t>=th,t,th)
        for path in sorted((BASE/'high').glob(mode+'_*.npz')):
            h=np.load(path)
            te=h['test']
            k=paired(a,te)
            p=h['flag'][np.isin(te,k)].astype(bool)
            for d in (0,1):
                record(path.stem.split('_')[1],'high','fixed'+str(d),k,d,p)
    pd.DataFrame(shifts,columns='mode full paired original_positive earlier_positive changed'.split()).to_csv(out/'support.csv',index=False)
    df=pd.DataFrame(rows)
    assert len(df)==260*2+120+92
    df.to_csv(out/'folds.csv',index=False)
    gg=df[df.split.str.startswith('group')]
    avg=gg.groupby(['mode','model','stage'])[['f1','recall','precision','fpr','ap']].mean()
    avg.to_csv(out/'means.csv')
    diff=avg.xs('fixed1',level='stage')-avg.xs('fixed0',level='stage')
    diff.to_csv(out/'fixed_delta.csv')
    g=pd.DataFrame(groups,columns='mode split model stage cycle kind tp pos pred n'.split())
    g.to_csv(out/'cycles.csv',index=False)
    summary=[]
    for (mode,model),part in g.groupby(['mode','model']):
        rng=np.random.default_rng(20261222)
        values={}
        for stage,block in part.groupby('stage'):
            block=block.sort_values('cycle')
            assert np.array_equal(block.cycle,np.arange(len(block)))
            values[stage]=block[['tp','pos','pred','n']].to_numpy()
        draws=rng.integers(len(block),size=(5000,len(block)))
        def pooled(arr):
            tp,pos,pred,n=arr.sum(axis=-2).T
            return 2*tp/(pos+pred)
        for before,after in [('fixed0','fixed1'),('original','retrain'),('recalibrate','retrain')]:
            if before not in values: continue
            u,v=values[before],values[after]
            d=pooled(v[draws])-pooled(u[draws])
            summary.append([mode,model,before,after,pooled(u),pooled(v),pooled(v)-pooled(u),*np.quantile(d,[.025,.975])])
    boot=pd.DataFrame(summary,columns='mode model before after f1_before f1_after delta low high_ci'.split())
    boot.to_csv(out/'bootstrap.csv',index=False)
    print(boot.round(5).to_string(index=False))
    print(df[df.model=='high'].groupby('stage').fpr.agg(['max',lambda v:sum(v>=.01)]))


if __name__=='__main__':
    main(BASE/'results')
