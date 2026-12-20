"""All features use only training references and the observed prefix of the current run."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"phase"))
from run import np,pd,read,normal,MODES,features,cutoff,metrics,CatBoostClassifier,partitions
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import torch
from torch import nn


def plan(a):
    g=a["g"]
    size=g.max()+1
    for j in (4,3,2):
        cuts=[int(size*k/5) for k in [j-1,j,j+1]]
        yield f"block{j}",np.where(g<cuts[0])[0],np.where((g>=cuts[0])&(g<cuts[1]))[0],np.where((g>=cuts[1])&(g<cuts[2]))[0]
    for f,parts in enumerate(partitions(a,False)):
        yield f"group{f}",*parts


def aligned(x,t,med,width,support):
    # Match a current observation against previously learned normal phases only.
    x=x.round()
    j=np.floor(t/.05).astype(int)
    grid=np.clip(j[:,None]+np.arange(-24,25),0,len(med)-1)
    residual=np.abs(x[:,None]-med[grid])/width[grid]
    cost=np.minimum(np.log1p(residual),3).mean(2)+.006*np.abs(grid-j[:,None])
    best=cost.argmin(1)
    z=residual[np.arange(len(j)),best]
    # Nearest observed value on each channel, ignoring the clock.
    gaps=[]
    for v,values in zip(x.T,support):
        k=np.searchsorted(values,v).clip(1,len(values)-1)
        gaps.append(np.minimum(abs(v-values[k]),abs(v-values[k-1])))
    gap=np.column_stack(gaps)
    parts=[z,gap]
    for a in [z,gap]:
        for family in range(3):
            q=np.sort(a[:,family::3],axis=1)
            parts.extend([q[:,-1:],q[:,-2:-1],(q[:,-1:]+1)/(q[:,-2:-1]+1)])
    # Offset magnitude is deliberately omitted to allow natural speed variation.
    p=np.hstack(parts)
    return np.hstack([p,pd.DataFrame(p).rolling(8,min_periods=1).mean().values])


def design(a,n,tr,cache=None):
    groups=np.unique(a["g"][tr])
    if cache is None:
        cache={}
    motion,base=features(a,n,groups,cache=cache)
    extra=[]
    for i in np.unique(a["g"]):
        mask=a["g"]==i
        ref=n["x"][np.isin(n["g"],groups[groups!=i])]
        values=[np.unique(v) for v in ref.T]
        med,width=cache.get(i,cache[-1])
        extra.append(aligned(a["x"][mask],a["t"][mask],med,width,values))
    return motion,base,np.vstack(extra)


def gru(X,y,g,tr,ix):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    z=StandardScaler().fit(X[tr]).transform(X).clip(-6,6)
    z=torch.tensor(z,dtype=torch.float32)
    net=nn.GRU(z.shape[1],48,batch_first=True)
    head=nn.Linear(48,1)
    opt=torch.optim.Adam([*net.parameters(),*head.parameters()],lr=.003)
    ids=np.unique(g[tr])
    rng=np.random.default_rng(42)
    for epoch in range(18):
        for batch in np.array_split(rng.permutation(ids),max(1,len(ids)//8)):
            seq=[np.where(g==i)[0] for i in batch]
            inputs=nn.utils.rnn.pad_sequence([z[k] for k in seq],batch_first=True)
            out=head(net(inputs)[0]).squeeze(-1)
            logits=torch.cat([out[i,:len(k)] for i,k in enumerate(seq)])
            loss=nn.functional.binary_cross_entropy_with_logits(logits,torch.Tensor(y[np.concatenate(seq)]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        scores=np.zeros(len(y))
        for i in np.unique(g[ix]):
            k=np.where(g==i)[0]
            scores[k]=head(net(z[k][None])[0]).sigmoid().flatten().numpy()
    return scores[ix]


def train(X,y,g,tr,ix,kind):
    if kind=="GRU":
        return gru(X,y,g,tr,ix)
    model={"RF":RandomForestClassifier(n_estimators=100,n_jobs=4,random_state=42,min_samples_leaf=2),
           "LightGBM":LGBMClassifier(n_estimators=150,learning_rate=.06,n_jobs=3,random_state=42,verbosity=-1),
           "XGB":XGBClassifier(n_estimators=150,max_depth=6,learning_rate=.06,n_jobs=3,random_state=42),
           "Cat":CatBoostClassifier(iterations=150,depth=6,learning_rate=.06,random_seed=42,
                                    thread_count=3,verbose=False,allow_writing_files=False)}[kind]
    if kind=="LightGBM":
        X=pd.DataFrame(X)
        return model.fit(X.iloc[tr],y[tr]).predict_proba(X.iloc[ix])[:,1]
    return model.fit(X[tr],y[tr]).predict_proba(X[ix])[:,1]


def run(out,which):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g,y=a["g"],a["y"]
        for name,tr,va,te in plan(a):
            if not name.startswith(which):
                continue
            print(mode,name,flush=True)
            assert not set(g[tr])&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            motion,base,extra=design(a,n,tr)
            fixed=np.hstack([motion,base])
            X=np.hstack([fixed,extra])
            ix=np.r_[va,te]
            trace=dict(train=tr,val=va,test=te)
            for kind in ["baseline","aligned","Cat","LightGBM","XGB","RF","GRU","mean"]:
                if kind=="mean":
                    s=np.mean([trace[k] for k in ["Cat","LightGBM","XGB","RF","GRU"]],axis=0)
                elif kind in ("baseline","aligned"):
                    s=train(fixed if kind=="baseline" else np.hstack([motion,extra]),y,g,tr,ix,"Cat")
                else:
                    s=train(X,y,g,tr,ix,kind)
                trace[kind]=s
                th=cutoff(y[va],s[:len(va)])
                rows.append(dict(mode=mode,split=name,model=kind,
                                 **metrics(y[te],s[len(va):],th,a["e"][te])))
            np.savez_compressed(out/f"{mode}_{name}.npz",**trace)
            pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
