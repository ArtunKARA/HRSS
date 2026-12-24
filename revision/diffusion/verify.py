"""Recheck saved outputs and evaluate a secondary validation-only FPR budget."""
from common import *
from sklearn.metrics import confusion_matrix
from compare import GEN,generated
from tempfile import TemporaryDirectory
from measure import measure

def audit():
    saved=pd.read_csv(HERE/'results/folds.csv',float_precision='round_trip').set_index(['mode','fold','model','method'])
    rows=[]
    for m,i,a,tr,va,te in cases():
        np.testing.assert_array_equal(np.sort(np.r_[tr,va,te]),np.arange(len(a['y'])))
        x=a['x'][tr]
        for name in GEN:
            d=generated(name,m,i,tr)
            z=d['samples']
            np.testing.assert_equal(d['lo'],x.min(0))
            np.testing.assert_equal(d['hi'],x.max(0))
            assert np.isfinite(d['loss']).all() and (z>=d['lo']).all() and (z<=d['hi']).all() and (z==z.round()).all()
            need=len(tr)-2*a['y'][tr].sum()
            if name=='DiffusionTS':
                ix=tr[d['window_starts'][:,None]+np.arange(16)]
                assert (np.diff(ix)==1).all() and (a['g'][ix]==a['g'][ix[:,:1]]).all() and a['y'][ix].all()
                assert z.shape==((need+15)//16,16,18)
            else:
                assert z.shape==(need,18)
        for folder in ['tables','sequence']:
            data=np.load(HERE/folder/f'{m}_{i}.npz')
            for key in sorted(set(data.files)-{'train','val','test'}):
                model,method=key.split('_')
                v,t=np.split(data[key],[len(va)])
                old=saved.loc[m,i,model,method]
                h=cutoff(a['y'][va],v)
                np.testing.assert_allclose(old.threshold,h)
                np.testing.assert_equal(confusion_matrix(a['y'][te],t>=h).ravel(),old[['tn','fp','fn','tp']].values)
                neg=np.sort(v[a['y'][va]==0])
                # Exclude tied scores at the boundary, including for float32 predictions.
                limit=neg[-1-(len(neg)-1)//100]
                vf=(neg>limit).mean()
                assert vf<.01
                tn,fp,fn,tp=confusion_matrix(a['y'][te],t>limit).ravel()
                rows.append([m,i,model,method,float(limit),vf,tn,fp,fn,tp,fp/(tn+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn)])
    r=pd.DataFrame(rows,columns='mode fold model method strict_gt val_fpr tn fp fn tp fpr recall f1'.split())
    assert len(rows)==310
    with TemporaryDirectory() as tmp:
        out=Path(tmp)/'results'
        measure(out)
        for p in out.glob('*.csv'):
            assert p.read_bytes()==(HERE/'results'/p.name).read_bytes()
    return r

if __name__=='__main__':
    r=audit()
    file=HERE/'results/budget.csv'
    if file.exists():
        pd.testing.assert_frame_equal(pd.read_csv(file),r)
    else:
        r.to_csv(file,index=False,mode='x')
    print('Verified 310 fits. Test FPR below 1%',sum(r.fpr<.01))
    s=r.groupby(['mode','model','method']).agg(worst=('fpr','max'),recall=('recall','mean'),f1=('f1','mean'))
    print(s[s.worst<.01])
