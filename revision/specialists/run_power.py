"""Training-only sensor perturbations; archived causal scores as fixed backbones."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"shift"))
from bench import read,normal,MODES,plan,cutoff,metrics,np,pd
from lightgbm import LGBMClassifier

ROOT=Path(__file__).resolve().parents[1]
DRIVES=6


def matrix(x,g,digital=True):
    # n rows x 6 drives x 3 signals
    x=x.reshape(-1,DRIVES,3).round()
    i=np.arange(len(x))
    start=np.maximum.accumulate(i*np.r_[True,g[1:]!=g[:-1]])
    def lag(z,k):
        return z[np.maximum(i-k,start)]
    w,p,v=x.transpose(2,0,1)
    ratio=p/np.maximum(abs(v),1)
    dp=p-lag(p,1)
    dv=v-lag(v,1)
    changed=(x!=lag(x,1)).any(2)
    drive=np.broadcast_to(np.arange(6),p.shape)
    cols=[drive,w,p,v,ratio,abs(p),dp,dv,w-lag(w,1),changed.sum(1)[:,None]+np.zeros_like(p)]
    signals=[p,v,ratio,abs(dp),abs(dv),abs(w-lag(w,1)),changed.astype(float)]
    if digital:
        # Quantization diagnostics on integer-rounded measurements only.
        signals.extend([abs(ratio-ratio.round()),p%2])
    if digital=="extended":
        # Empirical integer encoding hypothesis. No reference twin or fractional flag.
        rem=[]
        for step in range(6):
            r=(p+step*32768)/np.maximum(1,v)
            rem.append(np.abs(r-r.round()))
        error=np.min(rem,axis=0)
        valid=(v>0)&(p>0)
        signals.extend([error,(error>1e-7)&valid,(p%4==0).astype(float)])
        for z in [(error>1e-7)&valid,abs(ratio-ratio.round())>1e-7]:
            for k in (3,7):
                # Count inconsistencies only on distinct drive observations.
                hit=(z&changed).astype(float).cumsum(0)
                cnt=changed.cumsum(0)
                cols.append((hit-lag(hit,k))/np.maximum(1,cnt-lag(cnt,k)))
    for z in signals:
        total=z.cumsum(axis=0)
        for k in [5,16]:
            left=np.maximum(i+1-k,start)
            avg=(total-np.where((left>0)[:,None],total[left-1],0))/(i+1-left)[:,None]
            cols.extend([avg,z-avg])
    for k in (4,12):
        cols.extend([w-lag(w,k),p-lag(p,k),v-lag(v,k)])
    return np.stack(cols,axis=2)


def synthetic(n,groups,channel,digital):
    rng=np.random.default_rng(2027+channel)
    mask=np.isin(n["g"],groups)
    x=n["x"][mask].reshape(-1,6,3).astype(float)
    g=n["g"][mask]
    base=matrix(x,g,digital)
    xx,yy=[],[]
    for rep in range(3):
        z=x.copy()
        for j in np.unique(g):
            ix=np.flatnonzero(g==j)
            for drive in range(6):
                signal=x[ix,drive,channel]
                active=np.flatnonzero(abs(signal)>0)
                if len(active)==0:
                    continue
                center=rng.choice(active)
                length=rng.integers(10,66)
                take=ix[max(0,center-length//2):center+length//2]
                sign=rng.choice([-1,1])
                strength=sign*rng.uniform(.1,.45)
                if rep==2:
                    z[take,drive,channel]+=np.quantile(abs(signal),.9)*strength
                else:
                    z[take,drive,channel]*=1+strength
        z=z.round()
        diff=z[:,:,channel]!=x[:,:,channel]
        # Include matched unmodified observations at the exact same locations.
        xx.extend([base[diff],matrix(z,g,digital)[diff]])
        yy.extend([np.zeros(diff.sum()),np.ones(diff.sum())])
    return np.vstack(xx),np.concatenate(yy)


def specialist(n,groups,a,ix,channel,digital):
    X,y=synthetic(n,groups,channel,digital)
    model=LGBMClassifier(n_estimators=100,num_leaves=20,learning_rate=.08,min_child_samples=60,
                         n_jobs=3,random_state=42,verbosity=-1)
    model.fit(X,y)
    def score(rows):
        z=matrix(a["x"][rows],a["g"][rows],digital)
        return model.booster_.predict(z.reshape(-1,z.shape[2]),num_threads=3).reshape(-1,6)
    return score(ix)


def backbone(mode,name,tr,va,te,kind):
    folder=("power_group" if name.startswith("group") else "power") if kind=="LightGBM" else (
            "group" if name.startswith("group") else "ordered")
    with np.load(ROOT/"shift"/folder/f"{mode}_{name}.npz") as d:
        for k,idx in zip(["train","val","test"],[tr,va,te]):
            np.testing.assert_array_equal(d[k],idx)
        return d[kind]


def run(out,which):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            if not name.startswith(which):
                continue
            print(mode,name,flush=True)
            groups=np.unique(a["g"][tr])
            assert not np.isin(a["g"][np.r_[va,te]],groups).any()
            assert not set(a["g"][va])&set(a["g"][te])
            ref=set(map(tuple,n["x"][np.isin(n["g"],groups)]))
            assert not any(tuple(r) in ref for r in a["x"][np.r_[va,te]])
            y=a["y"][va]
            b=backbone(mode,name,tr,va,te,"LightGBM")
            motion=backbone(mode,name,tr,va,te,"baseline")
            trace=dict(train=tr,val=va,test=te,base=b,motion=motion)
            methods={"base":b,"motion":motion}
            for key,ch,digital in [("power",1,True),("continuous",1,False),("position",0,False),("voltage",2,False)]:
                raw=specialist(n,groups,a,np.r_[va,te],ch,digital)
                trace[key+"_drive"]=raw
                # Adaptive per-drive limit estimated on negative validation samples only.
                limit=np.quantile(raw[:len(va)][y==0],.998,axis=0)
                score=raw.max(1)
                methods[key]=score
                methods[key+"_adaptive"]=(raw/np.maximum(limit,1e-6)).max(1)
            for key in ["power","continuous","power_adaptive","continuous_adaptive"]:
                methods["plus_"+key]=np.maximum(b/cutoff(y,b[:len(va)]),methods[key] if key.endswith("adaptive") else methods[key]/.95)
            methods["all"]=np.maximum.reduce([methods["plus_power_adaptive"],methods["position_adaptive"],
                                               methods["voltage_adaptive"],motion/cutoff(y,motion[:len(va)])])
            for key,s in methods.items():
                trace[key]=s
                th=1. if key=="all" or key.startswith("plus_") or key.endswith("_adaptive") else cutoff(y,s[:len(va)])
                rows.append(dict(mode=mode,split=name,model=key,
                                 **metrics(a["y"][te],s[len(va):],th,a["e"][te])))
            np.savez_compressed(out/f"{mode}_{name}.npz",**trace)
            pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
