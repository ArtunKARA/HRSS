"""Validate additional scores and build the combined comparison."""
from networks import *
out=HERE/'results'
out.mkdir(parents=True,exist_ok=True)
df=pd.concat([pd.read_csv(HERE/'networks'/f'{mode}_{i}.csv') for mode in MODES for i in range(5)])
assert len(df)==70
for mode in MODES:
    a=read(mode)
    for fold,(tr,va,te) in enumerate(partitions(a,False)):
        data=np.load(HERE/'networks'/f'{mode}_{fold}.npz')
        for key,idx in zip(('train','val','test'),(tr,va,te)):
            np.testing.assert_array_equal(data[key],idx)
        block=df[(df['mode']==mode)&(df.fold==fold)]
        assert set(block.model)==set(FAMILIES)
        for r in block.itertuples():
            v,s=np.split(data[r.model],[len(va)])
            stat=metrics(a['y'][te],s,cutoff(a['y'][va],v),a['e'][te])
            p,rec,_=m.precision_recall_curve(a['y'][te],s)
            stat['auprc_trapezoid']=m.auc(rec,p)
            for k,val in stat.items():
                np.testing.assert_allclose(val,getattr(r,k),atol=1e-9)
allrows=pd.concat([pd.read_csv(HERE/'benchmark/folds.csv'),df],ignore_index=True)
assert len(allrows)==260 and not allrows.duplicated(['model','mode','fold']).any()
allrows.to_csv(out/'model_folds.csv',index=False)
summary=allrows.groupby(['mode','model'])[['accuracy','precision','recall','f1','fpr','auc','ap',
    'auprc_trapezoid','train_seconds','test_seconds']].mean()
summary['f1_sd']=allrows.groupby(['mode','model']).f1.std()
summary['ap_sd']=allrows.groupby(['mode','model']).ap.std()
summary['concurrent_folds']=[5 if n in FAMILIES else 1 for mode,n in summary.index]
summary.to_csv(out/'model_comparison.csv')
print(summary.reset_index().sort_values('ap',ascending=False).groupby('mode').head(3)[['mode','model','ap','f1']])
