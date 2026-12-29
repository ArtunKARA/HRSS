"""Re-run on archived cycle-disjoint indices only. No legacy balanced input."""
import sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0,str(HERE))
from experiment import read,partitions,metrics,augment,cutoff,MODES,np,pd,m,SEED
from temporal import windows,nn,torch,StandardScaler
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.neighbors import KNeighborsClassifier,LocalOutlierFactor
from sklearn.linear_model import LogisticRegression
from sklearn.svm import OneClassSVM,SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPRegressor
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from time import perf_counter as clock

torch.set_num_threads(2)
NAMES='RF RF_over RF_under RF_blocks RF_smote RF_weight LR DT KNN NB SVM XGB LGB Cat IF OCSVM LOF AE LSTM'.split()


def prepare(a,tr,name):
    x,y=a['x'][tr],a['y'][tr]
    if name=='RF_over':
        extra=np.random.default_rng(SEED).choice(np.flatnonzero(y),len(y)-2*y.sum(),replace=True)
        idx=np.r_[np.arange(len(y)),extra]
        return x[idx],y[idx],dict(added=len(extra))
    if name in ['RF_smote','RF_blocks','RF_under']:
        return augment(x,y,a['e'][tr],name[3:])
    if name in ('IF','OCSVM','LOF','AE'):
        return x[y==0],y[y==0],{}
    return x,y,{}


def fit(a,tr,name,x,y):
    if name=='LSTM':
        torch.manual_seed(SEED)
        norm=StandardScaler().fit(x)
        u=windows(a,tr,norm)
        assert u.shape==(len(tr),16,18)
        target=torch.tensor(y,dtype=torch.float32)
        net=nn.LSTM(18,32,batch_first=True)
        head=nn.Linear(32,1)
        opt=torch.optim.Adam([*net.parameters(),*head.parameters()],lr=.003)
        logits=lambda b:head(net(b)[0][:,-1]).flatten()
        for _ in range(15):
            for i in torch.randperm(len(u)).split(256):
                opt.zero_grad()
                nn.functional.binary_cross_entropy_with_logits(logits(u[i]),target[i]).backward()
                opt.step()
        net.eval()
        @torch.no_grad()
        def score(ix):
            return torch.cat([logits(b).sigmoid() for b in windows(a,ix,norm).split(512)]).numpy()
        return score
    models=dict(LR=LogisticRegression(max_iter=2000),DT=DecisionTreeClassifier(random_state=42),
        KNN=KNeighborsClassifier(),NB=GaussianNB(),SVM=SVC(cache_size=512),
        XGB=XGBClassifier(n_estimators=100,random_state=42,n_jobs=2),
        LGB=LGBMClassifier(n_estimators=100,random_state=42,n_jobs=2,verbosity=-1),
        Cat=CatBoostClassifier(iterations=100,random_seed=42,thread_count=2,verbose=False,allow_writing_files=False),
        IF=IsolationForest(random_state=42),OCSVM=OneClassSVM(nu=.05),
        LOF=LocalOutlierFactor(novelty=True),AE=MLPRegressor(hidden_layer_sizes=(16,4,16),
            random_state=42,max_iter=1000,early_stopping=True))
    model=models.get(name,RandomForestClassifier(n_estimators=100,n_jobs=3,random_state=42,
        class_weight='balanced' if name=='RF_weight' else None))
    if name in ('IF','OCSVM','LOF','AE','LR','SVM','KNN'):
        transform=StandardScaler().fit(x).transform
    else:
        transform=pd.DataFrame if name=='LGB' else np.asarray
    u=transform(x)
    if name in ('IF','OCSVM','LOF'):
        model.fit(u)
    else:
        model.fit(u,u if name=='AE' else y)
    def score(ix):
        v=transform(a['x'][ix])
        if name=='AE':
            return ((model.predict(v)-v)**2).mean(1)
        if name in ('IF','OCSVM','LOF'):
            return -model.score_samples(v)
        return model.decision_function(v) if name=='SVM' else model.predict_proba(v)[:,1]
    return score


def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a=read(mode)
        for fold,(tr,va,te) in enumerate(partitions(a,False)):
            sets=[set(a['g'][ix]) for ix in (tr,va,te)]
            assert all(not t&v for i,t in enumerate(sets) for v in sets[i+1:])
            old_path=HERE/'results'/f'{mode}_group_{fold}.npz'
            trace=dict(train=tr,val=va,test=te)
            if old_path.exists():
                old=np.load(old_path)
                for k,v in trace.items():
                    np.testing.assert_array_equal(v,old[k])
            for name in NAMES:
                start=clock()
                x,y,info=prepare(a,tr,name)
                predict=fit(a,tr,name,x,y)
                train_sec=clock()-start
                val=predict(va)
                threshold=cutoff(a['y'][va],val)
                start=clock()
                score=predict(te)
                test_sec=clock()-start
                trace[name]=np.r_[val,score]
                assert np.isfinite(trace[name]).all()
                stats=metrics(a['y'][te],score,threshold,a['e'][te])
                pr,rec,_=m.precision_recall_curve(a['y'][te],score)
                rows.append(dict(mode=mode,fold=fold,model=name,fit0=sum(y==0),fit1=sum(y==1),
                    train_seconds=train_sec,test_seconds=test_sec,n_test=len(te),auprc_trapezoid=m.auc(rec,pr),**stats,**info))
            np.savez_compressed(out/f'{mode}_{fold}.npz',**trace)
            pd.DataFrame(rows).to_csv(out/'folds.csv',index=False)
            print(mode,fold,flush=True)
    pd.DataFrame(rows).groupby(['mode','model'])[['accuracy','precision','recall','f1','fpr','auc','ap',
        'auprc_trapezoid','train_seconds','test_seconds']].mean().to_csv(out/'means.csv')


if __name__=='__main__':
    run(HERE/'benchmark')
