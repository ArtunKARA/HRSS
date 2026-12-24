"""Generate features on ten previous and two new partitions. No test labels scored."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'fusion'))
from train import np,data,st,aligned
from combine import reference,decide,lag
import fresh as f
from sklearn.model_selection import GroupKFold

def fit(m,i,seed,folder):
    a,n=data(m)
    g=a['g']
    folds=[k for _,k in GroupKFold(5,shuffle=True,random_state=seed).split(g,groups=g)]
    te,va=folds[i],folds[(i+1)%5]
    tr=np.flatnonzero(~np.isin(g,g[np.r_[va,te]]))
    groups=np.unique(g[tr])
    assert not set(groups)&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
    train=np.isin(n['g'],groups)
    norm={k:n[k][train] for k in ('x','t','g')}
    cutoff=100*f.tolerance(norm['x'],norm['t'],norm['g'])
    tree=f.cKDTree(f.phase(norm['x'],norm['t']))
    cal=np.flatnonzero(np.isin(n['g'],g[va]))
    clean=np.flatnonzero(np.isin(n['g'],g[te]))
    j=np.r_[va,te]
    c=np.r_[cal,clean]
    x=np.vstack([a['x'][j],n['x'][c]])
    t=np.r_[a['t'][j],n['t'][c]]
    h=np.r_[g[j],n['g'][c]+len(g)]
    scores=[]
    for fn,args in [(f.original,()),(f.fit,())]+[(f.fit,(s,2)) for s in f.SEEDS]:
        support,models,r,b=fn(norm,groups,*args)
        np.testing.assert_array_equal(np.sort(np.r_[r,b]),groups)
        scores.append(f.predict(x,h,support,models))
    bag=f.combine(scores[2:],h).max(1)
    raw=(f.combine(scores[:2],h).max(1)+bag)/2
    power=f.confidence(raw,bag,h)
    limit=max(-np.log(.04),f.limits(power[:len(va)],a['y'][va]==0,power[len(j):len(j)+len(cal)],.004))
    dist,stall=f.detect(tree,x,t,h)
    motion=lag((np.minimum(dist,lag(dist,h))>cutoff)|stall,h)
    state=st.score(x,h,*st.fit(norm,groups))
    refresh=aligned.infer(x,h,*aligned.fit_aligned(norm,groups))
    keep=np.r_[np.arange(len(j)),np.arange(len(j)+len(cal),len(h))]
    tag='extra' if seed==923181 else 'new'
    np.savez_compressed(folder/f'{m}_{tag}{i}.npz',tr=tr,va=va,te=te,clean=clean,cutoff=cutoff,
                        limit=limit,power=power[keep],motion=motion[keep],state=state[keep],refresh=refresh[keep])
    print(m,tag,i,flush=True)

if __name__=='__main__':
    folder=HERE/'scores'
    folder.mkdir(exist_ok=False)
    for i in range(5):
        for m in ('optimized','standard'):
            fit(m,i,923181,folder)
    for m in ('optimized','standard'):
        fit(m,0,318710,folder)
