import numpy as np
from scipy.spatial import cKDTree

def phase(x,t):
    return np.column_stack([x[:,::3].round(),100*t])

def reference(x,t):
    return cKDTree(phase(x,t))

def lag(v,g):
    return np.r_[0,v[:-1]]*np.r_[False,g[1:]==g[:-1]]

def policies(tree,x,t,g,high,score,motion,cutoff):
    reset=np.r_[True,g[1:]!=g[:-1]]
    i=np.arange(len(x))
    changed=reset|np.r_[False,(np.diff(x.round(),axis=0)!=0).any(1)]
    age=t-t[np.maximum.accumulate(i*changed)]
    stalled=np.maximum.accumulate(np.where(age>.45,i,-1))>=np.maximum.accumulate(i*reset)
    moving=motion&((tree.query(phase(x,t))[0]>cutoff)|stalled)
    power=score>=1
    prev=lag(score,g)
    other=high&~power&~motion
    yield 'high',high
    yield 'motion',high&(~motion|moving|power)
    for r in (0,.6,.8):
        strong=power&(score>=r*prev)
        for n in (1,2,3):
            ok=other.copy()
            for _ in range(n-1):
                ok &= lag(ok,g).astype(bool)
            yield f'r{r}n{n}',high&(moving|strong|ok)
    # Fixed variants. Preserve very strong power evidence and permit sustained recovery.
    seen=lag(high,g).astype(bool)
    confirmed=seen&lag(seen,g).astype(bool)
    for ratio in (.7,.8):
        stable=(score>=ratio*prev)|(score>=1.5)
        keep=high&(moving|(power&stable)|(other&confirmed))
        yield f'guard{ratio}',keep
        for floor in (.75,.9):
            sustained=(score>=floor)&(prev>=floor)&(lag(prev,g)>=floor)
            yield f'guard{ratio}_{floor}',keep|(sustained&stable)
