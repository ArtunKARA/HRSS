from train import ROOT
from common import *
from compare import RandomForestClassifier,XGBClassifier,LGBMClassifier
from scipy.spatial import cKDTree
from experiment import metrics
blocks=[slice(j,j+3) for j in range(0,12,3)]+[slice(12,18)]

def project(pos,z,std):
    near=cKDTree(pos/std).query(z/std,k=32)[1]
    result=np.empty_like(z)
    for b in blocks:
        distance=np.square((pos[near,b]-z[:,None,b])/std[b]).sum(2)
        pick=near[np.arange(len(z)),distance.argmin(1)]
        result[:,b]=pos[pick,b]
    return result

def unsupported(pos,z):
    valid=set(map(tuple,pos))
    return np.mean([tuple(row) not in valid for row in z])

def quality(pos,z):
    def corr(x):
        u=(x-x.mean(0))/np.maximum(x.std(0),1e-8)
        return u.T@u/len(x)
    pairs=np.mean([unsupported(pos[:,j:j+2],z[:,j:j+2]) for j in range(1,18,3)])
    miss=max(unsupported(pos[:,b],z[:,b]) for b in blocks)
    return [pairs,miss,unsupported(pos[:,12:],z[:,12:]),1-unsupported(pos,z),np.abs(corr(pos)-corr(z)).mean(),len(np.unique(z,axis=0))/len(z)]

def fit(x,y,z,target):
    X=np.vstack([x,z]); Y=np.r_[y,np.ones(len(z),int)]
    assert 2*Y.sum()==len(Y)
    for model,alg in [('RF',RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=2)),
                      ('XGB',XGBClassifier(n_estimators=100,random_state=42,n_jobs=2)),
                      ('LGB',LGBMClassifier(n_estimators=100,random_state=42,n_jobs=2,verbosity=-1))]:
        wrap=pd.DataFrame if model=='LGB' else np.asarray
        yield model,alg.fit(wrap(X),Y).predict_proba(wrap(target))[:,1]

def run(folder,name):
    out=folder/(name+'_eval')
    out.mkdir(exist_ok=True)
    for m,i,a,tr,va,te in cases():
        filename=f'{m}_{i}.npz'
        path=out/filename
        if path.exists(): continue
        x=a['x'][tr];y=a['y'][tr];pos=x[y==1]
        prev=np.load(HERE/'tables'/filename)
        for key,ix in zip(['train','val','test'],[tr,va,te]):
            np.testing.assert_equal(prev[key],ix)
        records=dict(train=tr,val=va,test=te)
        for budget,source in [('short',HERE if folder.name=='cpu' else folder/'short'),('long',folder)]:
            item=source/name/filename
            while not item.exists():time.sleep(3)
            time.sleep(.3)
            d=np.load(item)
            np.testing.assert_equal(tr,d['train'])
            if budget=='long':assert str(d['sha'])==a['sha']
            raw=d['samples']
            assert len(raw)==len(y)-2*y.sum()
            for arm,z in [('raw',raw),('linked',project(pos,raw,np.maximum(x.std(0),1)))]:
                key=budget+'_'+arm
                q=quality(pos,z)
                if arm=='linked':
                    assert max(q[:3])==0
                    records['samples_'+key]=z
                records['quality_'+key]=q
                if key=='short_raw' and folder.name=='cpu':
                    for model in ('RF','XGB','LGB'):records[model+'_'+key]=prev[model+'_'+name]
                else:
                    for model,score in fit(x,y,z,a['x'][np.r_[va,te]]):records[model+'_'+key]=score
        with path.open('xb') as f:np.savez_compressed(f,**records)
        print(name,m,i,flush=True)
if __name__=='__main__':
    run(ROOT/sys.argv[1],sys.argv[2])
