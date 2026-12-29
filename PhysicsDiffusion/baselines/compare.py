from common import *
from experiment import augment
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from temporal import windows

GEN={'DGOT':'DGOT','TabDDPM':'TabDDPM_run','DiffusionTS':'DiffusionTS','TabQuantile':'TabQuantile'}

def generated(name,m,i,tr):
    d=np.load(HERE/GEN[name]/f'{m}_{i}.npz')
    np.testing.assert_array_equal(d['train'],tr)
    return d

def tabular(m,i,a,tr):
    x=a['x'][tr];y=a['y'][tr]
    need=len(y)-2*sum(y)
    yield 'none',x,y
    rng=np.random.default_rng(42)
    idx=rng.choice(np.flatnonzero(y),need)
    yield 'over',np.vstack([x,x[idx]]),np.r_[y,y[idx]]
    for name in ('under','blocks','smote'):
        z,b,_=augment(x,y,a['e'][tr],name)
        yield name,z.round(),b
    for name in GEN:
        z=generated(name,m,i,tr)['samples'].reshape(-1,18)[:need]
        assert len(z)==need and np.array_equal(z,z.round())
        yield name,np.vstack([x,z]),np.r_[y,np.ones(need,int)]

def tables(m,i,a,tr,va,te):
    pred={}
    for name,x,y in tabular(m,i,a,tr):
        if name not in ('none','under'):assert sum(y)*2==len(y)
        for model,learner in [
            ('RF',RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=3)),
            ('XGB',XGBClassifier(n_estimators=100,random_state=42,n_jobs=2)),
            ('LGB',LGBMClassifier(n_estimators=100,random_state=42,n_jobs=2,verbosity=-1))]:
            data=pd.DataFrame if model=='LGB' else np.asarray
            learner.fit(data(x),y)
            pred[model+'_'+name]=learner.predict_proba(data(a['x'][np.r_[va,te]]))[:,1]
    return pred

def sequential(m,i,a,tr,va,te):
    pred={}
    y=a['y'][tr]
    norm=StandardScaler().fit(a['x'][tr])
    real=windows(a,tr,norm)
    later=torch.cat([windows(a,va,norm),windows(a,te,norm)])
    d=generated('DiffusionTS',m,i,tr)
    extra=d['samples']
    size=len(extra)
    idx=d['window_starts'][:,None]+np.arange(16)
    assert y[idx].all() and (a['g'][tr[idx]]==a['g'][tr[idx[:,0:1]]]).all()
    pos=a['x'][tr[idx]]
    rng=np.random.default_rng(42)
    base=rng.integers(len(pos),size=size)
    nearest=NearestNeighbors(n_neighbors=5).fit(pos.reshape(len(pos),-1)).kneighbors(return_distance=False)
    other=nearest[base,rng.integers(5,size=size)]
    smote=np.rint(pos[base]+rng.random((size,1,1))*(pos[other]-pos[base]))
    for name,z in [('none',None),('over',pos[base]),('smote',smote),('DiffusionTS',extra)]:
        torch.manual_seed(42)
        x=real
        target=torch.tensor(y,dtype=torch.float32)
        if z is not None:
            w=torch.tensor(norm.transform(z.reshape(-1,18)).reshape(z.shape),dtype=torch.float32)
            x=torch.cat([real,w])
            target=torch.cat([target,torch.ones(size)])
        net=torch.nn.LSTM(18,32,batch_first=True)
        head=torch.nn.Linear(32,1)
        opt=torch.optim.Adam([*net.parameters(),*head.parameters()],lr=.003)
        def logits(b):
            return head(net(b)[0][:,-1]).flatten()
        for _ in range(15):
            for batch in torch.randperm(len(x)).split(256):
                opt.zero_grad()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits(x[batch]),target[batch])
                loss.backward()
                opt.step()
        with torch.no_grad():
            pred['LSTM_'+name]=torch.cat([logits(b).sigmoid() for b in later.split(512)]).numpy()
    return pred

if __name__=='__main__':
    method={'tables':tables,'sequence':sequential}[sys.argv[1]]
    out=HERE/sys.argv[1]
    out.mkdir(exist_ok=False)
    for m,i,a,tr,va,te in cases():
        pred=method(m,i,a,tr,va,te)
        np.savez_compressed(out/f'{m}_{i}.npz',train=tr,val=va,test=te,**pred)
        print(m,i,flush=True)
