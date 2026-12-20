"""Sequential residual evidence for loaded BLO/BHL drives only."""
from load_model import *


def evidence_loaded(x,g,q,s,b):
    k=events(x,g)
    assert len(q)==sum(k)
    h=g[k]
    w,p,v=x[k,:6:3],x[k,1:6:3],x[k,2:6:3]
    dw=abs(w-prior(w,h))
    prob,mu,gap,exact=q.transpose(2,0,1).astype(float)
    # Separate drive updates from identical states on unrelated sensor refreshes.
    moving=(p>=1000)&(dw>2)&(dw<170)&(v>=6)&(abs(p-prior(p,h))>0)
    fast=(mu>=75)
    suspicious=(gap>=2+fast.astype(int))
    extreme=(gap>=3+fast.astype(int))
    def logit(u):
        return np.log(np.clip(u,.001,.999)/np.clip(1-u,.001,.999)).clip(-4,5)
    ll=logit(prob)
    pair_score=(logit(s[k])+logit(b[k]))*.5
    # Penalize ambiguous product matches and downweight transitions at speed changes.
    a=ll+.30*pair_score+.85*suspicious+extreme-.7*exact
    a-=1.1*(abs(v-prior(v,h))>11)
    a=np.where(moving,a,-3)
    # Truncated one-sided CUSUM, one contribution per new refresh.
    u=np.clip(a-1.1,-3,4)
    accum=u.copy()
    for lag in range(1,5):
        accum=u+.75*np.maximum(0,prior(accum,h))
    last=prior(accum,h)
    z=a+.8*last.clip(0,6)
    confirmed=(last>1)|(extreme&(prob>.95))
    pulse=(prior(suspicious&moving,h)|prior(suspicious&moving,h,2))
    scores=np.stack([ll,a,z,np.where(confirmed,z,-99),np.where(pulse|extreme,z,-99)],axis=2)
    valid=moving&(gap>0)&(prob>.35)
    scores[~valid]=-99
    return scores,accum,prob,moving,gap


def unpack(m,name,x,g):
    key=f'{m}_{name}'
    data=np.load(OUT/'scores'/(key+'.npz'))
    s,b=learned(key)
    return evidence_loaded(x,g,data['q'],s,b)


def dev(m):
    a,n=read(m),normal(m)
    name,tr,va,te=next(plan(a))
    x,g,_,_,c=load_fold(m,a,n,name,tr,va,te)
    q=np.load(OUT/'scores'/f'{m}_{name}.npz')['q']
    x,g=x[-c:],g[-c:]
    s,b=[z[-c:] for z in learned(f'{m}_{name}')]
    clean=evidence_loaded(x,g,q[-sum(events(x,g)):],s,b)[0]
    sets=[]
    for part,(y,h,cases) in enumerate(generate(m,a,n,tr,va,34218,4)):
        key=f'{m}_dev_{part}'
        s,b=learned(key)
        d=np.load(OUT/'scores'/(key+'.npz'))
        z=evidence_loaded(y,h,d['q'],s,b)[0]
        before=np.vstack([n['x'][n['g']==i] for zz,i,jj,start in cases])
        mask=(before[:,2:6:3]!=y[:,2:6:3])&(y[:,1:6:3]>=1000)
        sets.append((z[np.cumsum(events(y,h))-1],mask))
    return clean,sets


if __name__=='__main__':
    for m in MODES:
        clean,sets=dev(m)
        for j in [0,1]:
            data=np.vstack([z[mask[:,j],j] for z,mask in sets])
            print(m,j,'clean max',clean[:,j].max(0).round(2))
            for frac in [1,.999,.998,.995]:
                lim=np.quantile(clean[:,j],frac,axis=0).clip(0)
                print(frac,lim.round(2),np.mean(data>lim,0).round(3))
