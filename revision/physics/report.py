from evaluate import *
from itertools import product

def report(folder,out):
    out.mkdir(exist_ok=False)
    records=[]; quality_rows=[]; integration=[]; cycles=[]
    names=['DGOT','TabQuantile']
    models=['LGB','RF','XGB']
    for m,i,a,tr,va,te in cases():
        basename=f'{m}_{i}.npz'
        prefix=f'{m}_group{i}.npz'
        ref=np.load(HERE.parent/'joint/budget'/prefix)
        archive=np.load(HERE.parent/'dual/te'/prefix)
        hist=np.load(HERE/'tables'/basename)
        for key,b,ix in zip(['tr','va','te'],['train','val','test'],[tr,va,te]):
            np.testing.assert_equal(ref[key],ix)
            np.testing.assert_equal(hist[b],ix)
        np.testing.assert_equal(archive['index'],te)
        base=archive['guard0.8'].astype(bool)
        pos=a['x'][tr][a['y'][tr]==1]
        g=a['g'][te]
        meta=pd.read_csv(HERE.parent/'specialists/provenance.csv')
        power=meta[meta['mode']==m].set_index('group').kind[g].to_numpy()=='power'
        ix=np.flatnonzero(g[:-1]==g[1:])
        assert (te[ix]+1==te[ix+1]).all()
        def cascade(name,key,p,h):
            for shift in [0,1]:
                y=a['y'][te[ix]+shift].astype(bool)
                pred=p[ix]
                tp=(pred&y).sum(); fp=(pred&~y).sum()
                integration.append([m,i,name,key,shift,h,tp,fp,y.sum(),(~y).sum(),(pred&power[ix]&y).sum(),(power[ix]&y).sum(),
                                    2*tp/(pred.sum()+y.sum()),fp/(~y).sum()])
        cascade('baseline','guard',base,np.nan)
        def score(name,key,scores):
            for model,s in zip(models,scores):
                v,t=np.split(s,[len(va)])
                assert len(t)==len(te) and np.isfinite(s).all()
                threshold=cutoff(a['y'][va],v)
                r=metrics(a['y'][te],t,threshold,a['e'][te])
                records.append(dict(mode=m,fold=i,method=name,arm=key,model=model,**r))
                pred=t>=threshold
                y=a['y'][te].astype(bool)
                for group in np.unique(g):
                    mask=g==group
                    cycles.append([m,name,key,model,group,(mask&y&pred).sum(),(mask&y).sum(),(mask&pred).sum()])
            avg=np.mean(np.asarray(scores,dtype=float),axis=0)
            h=avg[:len(va)][a['y'][va]==0].max()
            cascade(name,key,base|(avg[len(va):]>h),h)
        for control in ('none','smote'):
            score(control,'reference',[hist[model+'_'+control] for model in models])
        for name in names:
            data=np.load(folder/(name+'_eval')/basename)
            for k,idx in zip(['train','val','test'],[tr,va,te]):np.testing.assert_equal(data[k],idx)
            for budget in ['short','long']:
                src=folder if budget=='long' else (HERE if folder.name=='cpu' else folder/'short')
                origin=np.load(src/name/basename)
                np.testing.assert_equal(origin['train'],tr)
                if folder.name=='cuda':
                    assert 'NVIDIA' in str(origin['device']) and str(origin['sha'])==a['sha']
                assert len(origin['loss'])==dict(DGOT=[256,1280],TabQuantile=[2048,4096])[name][int(budget=='long')]
                assert np.isfinite(origin['loss']).all() and np.std(origin['loss'],axis=0).min()>0
                for kind in ['raw','linked']:
                    key=budget+'_'+kind
                    q=data['quality_'+key]
                    if kind=='linked':
                        z=data['samples_'+key]
                        assert z.shape==origin['samples'].shape and (z==z.round()).all()
                        for b in blocks: assert not set(map(tuple,z[:,b]))-set(map(tuple,pos[:,b]))
                        assert max(q[:3])==0
                    quality_rows.append([m,i,name,key,*q])
                    score(name,key,[data[model+'_'+key] for model in models])
    r=pd.DataFrame(records)
    assert len(r)==300
    r.to_csv(out/'folds.csv',index=False)
    mean=r.groupby(['mode','method','arm'])[['f1','ap','precision','recall','fpr','auc']].mean()
    mean.to_csv(out/'means.csv')
    print(mean[['f1','ap','fpr']].round(5))
    quality_frame=pd.DataFrame(quality_rows,columns='mode fold method arm unseen_pair worst_block unseen_rails copy_positive corr_mae unique'.split())
    quality_frame.to_csv(out/'quality.csv',index=False)
    print(quality_frame.groupby(['method','arm'])[['unseen_pair','copy_positive','corr_mae','unique']].mean().round(4))
    f=pd.DataFrame(integration,columns='mode fold method arm shift threshold tp fp pos neg power_tp power_pos f1 fpr'.split())
    assert len(f)==220
    f.to_csv(out/'cascade.csv',index=False)
    g=f.groupby(['mode','method','arm','shift'])
    summary=g.agg(mean_f1=('f1','mean'),max_fpr=('fpr','max'),fp=('fp','sum'),power_tp=('power_tp','sum'),power_pos=('power_pos','sum'))
    summary['power_recall']=summary.power_tp/summary.power_pos
    summary.to_csv(out/'cascade_means.csv')
    c=pd.DataFrame(cycles,columns='mode method arm model cycle tp pos pred'.split())
    c.to_csv(out/'cycles.csv',index=False)
    rows=[]
    for mode,group in c.groupby('mode'):
        n=group.cycle.nunique()
        rng=np.random.default_rng(75942)
        weights=rng.multinomial(n,np.full(n,1/n),size=5000)
        weights=np.vstack([np.ones(n),weights])
        def stat(name,key):
            results=[]
            for model in models:
                t=group[(group.method==name)&(group.arm==key)&(group.model==model)].sort_values('cycle')
                np.testing.assert_equal(t.cycle.to_numpy(),np.arange(n))
                tp,pos,pred=(weights@t[['tp','pos','pred']].values).T
                results.append(2*tp/np.maximum(1,pos+pred))
            return np.mean(results,axis=0)
        for name in names:
            for arm,other,ref in [('long_raw',name,'short_raw'),('long_linked',name,'short_linked'),('long_linked',name,'long_raw'),('long_linked',name,'short_raw'),('long_linked','smote','reference'),('long_linked','none','reference')]:
                delta=stat(name,arm)-stat(other,ref)
                rows.append([mode,name,arm,other,ref,delta[0],*np.quantile(delta[1:],[.025,.975])])
    pd.DataFrame(rows,columns='mode method arm comparison reference delta low high'.split()).to_csv(out/'bootstrap.csv',index=False)
if __name__=='__main__':
    folder=ROOT/sys.argv[1]
    report(folder,folder/'report')
