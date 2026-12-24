import numpy as np
from functools import lru_cache

@lru_cache(maxsize=16)
def table(step,size):
    q=(np.arange(size)*step//1000000).astype(int)
    v=q[:400]
    p=(q[:,None]*v)%32768
    return np.unique((p*1024+v).ravel())

def error(p,v,step,size):
    tab=table(step,size)
    key=p*1024+v
    i=tab.searchsorted(key)
    gap=np.minimum(abs(key-tab[np.maximum(i-1,0)]),abs(tab[np.minimum(i,len(tab)-1)]-key))
    return np.where((p<0)|(p>=32768),1024,gap)/np.maximum(64,v)

def fit(train):
    assert train.dtype.kind=='i'
    p,v=train[:,13::3],train[:,14::3]
    size=4096 if v.max()>350 else 2048
    pairs,counts=np.unique(np.c_[p.ravel(),v.ravel()],axis=0,return_counts=True)
    def loss(step):
        r=error(*pairs.T,step,size)
        return counts@np.minimum(.25,r)
    step=min(range(1643096,1643105),key=loss)
    return step,size

def lag(x,g):
    y=np.zeros_like(x)
    i=np.flatnonzero(g[1:]==g[:-1])+1
    y[i]=x[i-1]
    return y

def rail(x,g,model):
    assert x.dtype.kind=='i'
    result={}
    for j in (13,16):
        p,v=x[:,j],x[:,j+1]
        k=np.r_[True,(g[1:]!=g[:-1])|(np.diff(p)!=0)|(np.diff(v)!=0)]
        h=g[k]
        z=error(p[k],v[k],*model)
        old=lag(z,h)
        older=lag(old,h)
        idx=np.cumsum(k)-1
        hard=(p[k]>=32768)|(p[k]<0)
        for cut in (.10,.15,.20):
            strong=(z>cut)|hard
            recent=(old>cut)|(older>cut)
            confirmed=(old>cut)&(older>cut)
            for name,a in {
                'single':strong,
                'pair':strong|((z>.02)&recent),
                'carry':strong|recent,
                'strict':hard|((z>cut)&(old>.08))|confirmed,
                'burst':strong|((z>.02)&recent&((old>.08)|(older>.08))),
                'phase':hard|((v[k]>=40)&(strong|recent))}.items():
                result.setdefault(name+str(cut),[]).append(a[idx])
    return {k:np.column_stack(v) for k,v in result.items()}

def bases(x,t,g,power,motion,ref,limit,dual):
    from scipy.spatial import cKDTree
    def phase(x,t):
        return np.c_[x[:,::3],t*100]
    dist=cKDTree(phase(*ref)).query(phase(x,t))[0]
    i=np.arange(len(x))
    reset=np.r_[True,np.diff(g)!=0]
    change=reset|np.r_[False,(np.diff(x,axis=0)!=0).any(1)]
    stall=t-t[np.maximum.accumulate(i*change)]>.45
    stalled=np.maximum.accumulate(np.where(stall,i,-1))>=np.maximum.accumulate(i*reset)
    live=motion&((dist>limit)|stalled)
    strong=power>=1
    guard=strong&((power>=.8*lag(power,g))|(power>=1.5))
    return dict(joint=live|strong,unfiltered=motion|strong,guard=live|guard,
                power=strong,dual=dual)

