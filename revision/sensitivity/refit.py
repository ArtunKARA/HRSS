"""Matched refits with equal rows. All labels stay in their own partition."""
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'checklist'))
import benchmark as b
import numpy as np
MODELS=('RF','LGB','LSTM')


def paired(a,ix):
    g=a['g']
    valid=np.r_[g[1:]==g[:-1],False]
    k=ix[valid[ix]]
    assert np.isin(k+1,ix).all() and np.array_equal(g[k+1],g[k])
    return k


def run(mode):
    a=b.read(mode)
    raw=a['y'].copy()
    for i,parts in enumerate(b.partitions(a,False)):
        groups=[set(a['g'][ix]) for ix in parts]
        assert all(not s&t for j,s in enumerate(groups) for t in groups[j+1:])
        tr,va,te=[paired(a,ix) for ix in parts]
        data=dict(train=tr,val=va,test=te)
        for name in MODELS:
            for d in (0,1):
                # fit() uses y only on tr. Never provide the true held-out labels.
                target=np.full_like(raw,-1)
                target[tr]=raw[tr+d]
                fit=b.fit(dict(a,y=target),tr,name,a['x'][tr],target[tr])
                val=fit(va)
                score=fit(te)
                data[name+str(d)]=np.r_[val,score]
        np.testing.assert_array_equal(raw,a['y'])
        np.savez_compressed(BASE/'paired'/f'{mode}_{i}.npz',**data)
        print(mode,i,flush=True)


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    (BASE/'paired').mkdir(exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,b.MODES))
