"""Refit historical state and refresh models from integer normal training cycles."""
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/'sync'))
import states as st,aligned,guarded,stable,monitor
import numpy as np
import pandas as pd

def data(mode):
    a,n=st.read(mode),st.normal(mode)
    for u in (a,n):
        u['x']=np.rint(u['x']).astype(np.int64)
    return a,n

def prepare(a,n,key):
    d=np.load(ROOT/'lattice/integer_replay'/key)
    tr,va,te,c=(d[k] for k in ('tr','va','te','clean'))
    g=a['g']
    groups=np.unique(g[tr])
    assert not set(groups)&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
    np.testing.assert_array_equal(c,np.flatnonzero(np.isin(n['g'],g[te])))
    ix=np.r_[va,te]
    x=np.vstack([a['x'][ix],n['x'][c]])
    h=np.r_[g[ix],n['g'][c]+len(g)]
    return d,groups,x,h

def run(out):
    out.mkdir(exist_ok=False)
    for mode in ('optimized','standard'):
        a,n=data(mode)
        for path in sorted((ROOT/'lattice/integer_replay').glob(mode+'_*.npz'),key=lambda p:('block4' not in p.name,'group1' not in p.name,p.name)):
            d,groups,x,g=prepare(a,n,path.name)
            keep=np.isin(n['g'],groups)
            normal={k:n[k][keep] for k in ('x','g','t')}
            scores={}
            for name,fit,predict in [('state',st.fit,st.score),('refresh',aligned.fit_aligned,aligned.infer)]:
                model=fit(normal,groups)
                scores[name]=predict(x,g,*model)
                for mask in (slice(None,len(d['va'])+113),g==g[-1]):
                    np.testing.assert_allclose(scores[name][mask],predict(x[mask],g[mask],*model),atol=1e-10)
            np.savez_compressed(out/path.name,tr=d['tr'],va=d['va'],te=d['te'],**scores)
            print(path.name,flush=True)

if __name__=='__main__':
    run(OUT/'models')
