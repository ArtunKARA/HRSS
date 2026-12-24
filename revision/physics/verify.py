"""Read-only verification. Supply cpu or cuda."""
from report import *
from tempfile import TemporaryDirectory
from sklearn.metrics import confusion_matrix
from contextlib import redirect_stdout
import io
def audit(folder):
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        dest=Path(tmp)/'audit'
        report(folder,dest)
        for p in dest.glob('*.csv'):
            assert p.read_bytes()==(folder/'report'/p.name).read_bytes(),p.name
    r=pd.read_csv(folder/'report/folds.csv').set_index(['mode','fold','method','arm','model'])
    guard=pd.read_csv(folder/'report/cascade.csv').set_index(['mode','fold','method','arm','shift'])
    for m,i,a,tr,va,te in cases():
        np.testing.assert_equal(np.sort(np.r_[tr,va,te]),np.arange(len(a['y'])))
        filename=f'{m}_{i}.npz'
        y=a['y']; x=a['x'][tr]
        old=np.load(HERE.parent/'dual/te'/f'{m}_group{i}.npz')['guard0.8']
        q=te[:-1][np.diff(a['g'][te])==0]
        for name in ('DGOT','TabQuantile'):
            d=np.load(folder/(name+'_eval')/filename)
            for budget in ('short','long'):
                src=folder if budget=='long' else (HERE if folder.name=='cpu' else folder/'short')
                gen=np.load(src/name/filename)
                assert int(gen['seed'])==1200+i+100*MODES.index(m)
                raw=gen['samples']
                assert (raw>=x.min(0)).all() and (raw<=x.max(0)).all() and (raw==raw.round()).all()
                expected=project(x[y[tr]==1],raw,np.maximum(x.std(0),1))
                np.testing.assert_equal(expected,d['samples_'+budget+'_linked'])
                for arm in ('raw','linked'):
                    key=budget+'_'+arm
                    scores=[]
                    for model in ('LGB','RF','XGB'):
                        s=d[model+'_'+key]
                        scores.append(s.astype(float))
                        v,t=np.split(s,[len(va)])
                        h=cutoff(y[va],v)
                        row=r.loc[m,i,name,key,model]
                        np.testing.assert_allclose(h,row.threshold)
                        np.testing.assert_equal(confusion_matrix(y[te],t>=h).ravel(),row[['tn','fp','fn','tp']].values)
                    v,t=np.split(np.mean(scores,axis=0),[len(va)])
                    h=max(v[y[va]==0])
                    p=(old|(t>h))[np.isin(te,q)]
                    for shift in (0,1):
                        row=guard.loc[m,i,name,key,shift]
                        np.testing.assert_allclose(h,row.threshold)
                        tn,fp,fn,tp=confusion_matrix(y[q+shift],p).ravel()
                        np.testing.assert_equal([tp,fp,tp+fn,tn+fp],row[['tp','fp','pos','neg']].values.tolist())
    print(folder.name,'OK 10 folds, 40 projections, 240 classifier and 160 cascade checks, full report replay')
if __name__=='__main__':
    audit(ROOT/sys.argv[1])
