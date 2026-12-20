"""Prospective features only. Run from repo root with a fresh output path."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import MODES, read, partitions, metrics, cutoff, np, pd, hashlib, json
from catboost import CatBoostClassifier


def normal(mode):
    path = Path(f"Data/HRSS_normal_{mode}.csv")
    d = pd.read_csv(path)
    assert (d.Labels==0).all() and np.isfinite(d.values).all()
    return dict(x=d.iloc[:,2:].values, t=d.Timestamp.values,
                g=d.Timestamp.diff().lt(0).cumsum().values,
                sha=hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest())


def causal(x,t):
    # Position / power / voltage triples. Never use final run length.
    x = x.round()
    i = np.arange(len(t))
    delta = x-x[np.maximum(i-1,0)]
    changed = delta!=0
    def age(mask):
        return t[:,None]-t[np.maximum.accumulate(mask*i[:,None],axis=0)]
    cols = [x,t[:,None],age(changed),age(changed.any(1,keepdims=True)),
            age(changed[:,::3].any(1,keepdims=True)), x[:,-6:-3]-x[:,-3:]]
    for lag in (1,5,16,48):
        prev = np.maximum(i-lag,0)
        d = x-x[prev]
        cols += [d, np.abs(d[:,::3]).sum(1,keepdims=True)]
        total = np.cumsum(changed.sum(1))
        cols.append((total-total[prev])[:,None])
    return np.hstack(cols)


def phase_grid(n, train_groups):
    # A past-only lookup for each reference run on a 50 ms grid.
    grid = np.arange(501)*.05
    refs = []
    for group in train_groups:
        k = n["g"]==group
        times = n["t"][k]
        refs.append(n["x"][k][np.searchsorted(times,grid,side="right")-1])
    return np.array(refs)


def features(a, n, groups, target=False, cache=None):
    refs = phase_grid(n, groups)
    def stats(r):
        q = np.percentile(r,[10,50,90],axis=0)
        return q[1], np.maximum(q[2]-q[0],1.)
    if cache is None:
        cache = {}
    if -1 not in cache:
        cache[-1] = stats(refs)
    common = cache[-1]
    base, phase = [], []
    for group in np.unique(a["g"]):
        mask = a["g"]==group
        x,t = a["x"][mask],a["t"][mask]
        base.append(causal(x,t))
        # Exclude the matching normal twin even for training examples.
        if not target and group in groups and group not in cache:
            cache[group] = stats(refs[groups!=group])
        med,scale = common if target else cache.get(group,common)
        j = np.minimum(np.floor(t/.05).astype(int),len(med)-1)
        diff = x.round()-med[j]
        z = np.abs(diff)/scale[j]
        pools = np.column_stack([z.max(1),z.mean(1),np.log1p(z).sum(1),
                                 (z>1).sum(1),np.abs(diff[:,::3]).sum(1)])
        phase.append(np.hstack([diff,z,pools,pd.DataFrame(pools).rolling(12,min_periods=1).mean().values]))
    return np.vstack(base),np.vstack(phase)


def splits(a, other):
    for f,(tr,va,te) in enumerate(partitions(a,False)):
        yield "group",f,tr,va,te,a
        if f==0:
            yield "transfer",0,np.sort(np.r_[tr,te]),va,np.arange(len(other["g"])),other
    g=a["g"]
    size=g.max()+1
    yield "ordered",0,np.where(g<int(.6*size))[0],np.where((g>=int(.6*size))&(g<int(.8*size)))[0],np.where(g>=int(.8*size))[0],a


def run(out):
    out.mkdir(exist_ok=False)
    rows, sources = [], {}
    for mode in MODES:
        a,n = read(mode),normal(mode)
        other = read(MODES[1-MODES.index(mode)])
        assert np.array_equal(np.unique(a["g"]),np.unique(n["g"]))
        mapping = {tuple(x):g for x,g in zip(n["x"],n["g"])}
        pairs = [(mapping[tuple(x)],g) for x,g in zip(a["x"],a["g"]) if tuple(x) in mapping]
        assert all(i==j for i,j in pairs)
        sources[mode] = dict(normal=n["sha"],anomalous=a["lf"],matched=len(pairs))
        for kind,f,tr,va,te,b in splits(a,other):
            name=f"{mode}_{kind}_{f}"
            print(name,flush=True)
            groups=np.unique(a["g"][tr])
            assert not np.isin(a["g"][va],groups).any()
            if a is b:
                assert not np.isin(a["g"][te],np.union1d(groups,a["g"][va])).any()
            ref=set(map(tuple,n["x"][np.isin(n["g"],groups)]))
            assert not any(tuple(r) in ref for r in np.vstack([a["x"][va],b["x"][te]]))
            base,p=features(a,n,groups)
            bt,pt=(base,p) if a is b else features(b,n,groups,True)
            trace=dict(train=tr,val=va,test=te,reference_groups=groups)
            for model,X,T in [
                ("raw",a["x"],b["x"]),("clock",a["t"][:,None],b["t"][:,None]),
                ("motion",base,bt),("phase",p,pt),
                ("full",np.hstack([base,p]),np.hstack([bt,pt]))]:
                clf=CatBoostClassifier(iterations=150,depth=6,learning_rate=.06,random_seed=42,
                                       thread_count=4,verbose=False,allow_writing_files=False)
                clf.fit(X[tr],a["y"][tr])
                v=clf.predict_proba(X[va])[:,1]
                s=clf.predict_proba(T[te])[:,1]
                th=cutoff(a["y"][va],v)
                trace[model]=np.r_[v,s]
                rows.append(dict(mode=mode,protocol=kind,fold=f,model=model,
                                 **metrics(b["y"][te],s,th,b["e"][te])))
            np.savez_compressed(out/f"{name}.npz",**trace)
            pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    (out/"sources.json").write_text(json.dumps(sources,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
