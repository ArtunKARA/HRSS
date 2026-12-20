"""Train with explicit recovery negatives after each injected fault."""
from joint import np,normal,plan,read,MODES,Path,sys,prior
from rail import cache_ref,drive_features,predict,LGBMClassifier


def fit(n,groups,seed=811,gains=3):
    rng=np.random.default_rng(seed)
    refs,training=np.array_split(rng.permutation(groups),2)
    ref=cache_ref(n["x"][np.isin(n["g"],refs)])
    mask=np.isin(n["g"],training)
    x=n["x"][mask].astype(float)
    g=n["g"][mask]
    models=[]
    for drives in [range(4),range(4,6)]:
        xx,yy=[],[]
        for j in drives:
            clean=drive_features(x,g,j,ref)
            xx.append(clean)
            yy.append(np.zeros(len(x)))
            for repeat in range(4):
                z=x.copy()
                for i in training:
                    ix=np.flatnonzero(g==i)
                    p=x[ix,3*j+1]
                    active=np.flatnonzero(p!=0)
                    if not len(active):
                        continue
                    mid=rng.choice(active)
                    half=rng.integers(4,32)
                    take=ix[max(0,mid-half):mid+half]
                    perturb=rng.choice([-1,1])*rng.uniform(.08,.48)
                    if repeat<gains:
                        z[take,3*j+1]*=1+perturb
                    else:
                        z[take,3*j+1]+=np.quantile(abs(p),.9)*perturb
                z=z.round()
                diff=x[:,3*j+1]!=z[:,3*j+1]
                recovery=np.logical_or.reduce([prior(diff,g,k) for k in range(1,13)])&~diff
                take=diff|recovery
                xx.extend([drive_features(z,g,j,ref)[take],clean[diff]])
                yy.extend([diff[take].astype(float),np.zeros(diff.sum())])
        m=LGBMClassifier(n_estimators=120,num_leaves=18,learning_rate=.07,min_child_samples=55,
                         random_state=811,n_jobs=3,verbosity=-1)
        models.append(m.fit(np.vstack(xx),np.concatenate(yy)).booster_)
    return ref,models,refs,training


def run(out,kind):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in plan(a):
            if kind and not name.startswith(kind):
                continue
            print(mode,name,flush=True)
            groups=np.unique(g[tr])
            assert not np.isin(g[np.r_[va,te]],groups).any() and not set(g[va])&set(g[te])
            ref,models,r,h=fit(n,groups)
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            ix=np.r_[va,te]
            X=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]])
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            scores=predict(X,ids,ref,models)
            np.testing.assert_allclose(scores[:48],predict(X[:48],ids[:48],ref,models))
            np.savez_compressed(out/f"{mode}_{name}.npz",train=tr,val=va,test=te,ref=r,training=h,
                                clean=clean,cal=cal,scores=scores)


if __name__=="__main__":
    run(Path(sys.argv[1]),"")
