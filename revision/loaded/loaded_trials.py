"""Extra fixed-rule challenge. Choose refreshes by current power before adding noise."""
from load_model import *
from drives import project

SEED=375811


def loaded_series(n,chunk,ref,seed):
    rng=np.random.default_rng(seed)
    grid=grids(ref)[0]
    scale=np.maximum(1,np.ptp(np.percentile(ref,[1,99],axis=0),axis=0))
    cases=[]
    for i in chunk:
        x=n['x'][n['g']==i].astype(int)
        changes=np.flatnonzero(np.r_[False,(x[1:]!=x[:-1]).any(1)])
        for j in [2,5]:
            allowed=changes[(changes>=12)&(changes<len(x)-35)&(x[changes,j-1]>=1000)]
            starts=rng.choice(allowed,size=min(6,len(allowed)),replace=False)
            for start in starts:
                z=x.copy()
                window=slice(start,start+32)
                idx=np.maximum.accumulate(np.arange(32)*np.isin(np.arange(start,start+32),changes))
                noise=np.rint(rng.normal(size=32)[idx]*scale[j]*.03)
                z[window,j]=project(x[window,j]+noise,grid)
                cases.append((z,i,j,start))
    return np.vstack([z for z,*_ in cases]),np.concatenate([np.full(len(z),k) for k,(z,*_) in enumerate(cases)]),cases


def build_target(folder):
    import new_trials as legacy
    # Reuse the previous scoring pipeline, changing only the perturbation generator.
    original=legacy.score_runs.series
    try:
        legacy.score_runs.series=loaded_series
        legacy.run(folder,SEED)
    finally:
        legacy.score_runs.series=original
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        groups=np.unique(a['g'][tr])
        ref=n['x'][np.isin(n['g'],groups)]
        models=fit_models(n,groups)
        point=pair.train(n,groups)
        burst=sequence.train_sequence(n,groups)
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
            x,g,cases=loaded_series(n,chunk,ref,SEED+part)
            q=score_loaded(x,g,models)
            np.savez_compressed(folder/f'{m}_target_{part}.npz',q=q,
                  s=pair.score(x,g,point),b=pair.score(x,g,burst))


if __name__=='__main__':
    build_target(OUT/sys.argv[1])
