"""Empirical product grid and conditional likelihood from training normals only."""
from new_windows import *
from detector import evidence_loaded,thresholds,infer


def grid_fit(x):
    p=x[:,1:12:3].ravel()
    v=x[:,2:12:3].ravel()
    k=(p>1000)&(v>18)&(v<70)&(p%np.maximum(v,1)==0)
    a=p[k]//v[k]
    # Search the common quantization step on the training observations.
    values,counts=np.unique(a[(a>=40)&(a<=850)],return_counts=True)
    steps=np.arange(12000,12501)/10000
    est=np.floor(np.ceil(values[None,:]/steps[:,None])*steps[:,None])
    step=steps[np.argmax(((est==values)*counts).sum(1))]
    return step,np.floor(np.arange(1024)*step).astype(int)


def residual(w,p,v,h,grid):
    ix=np.searchsorted(grid,v)
    step=np.arange(-7,8)
    possible=grid[(ix[:,None]+step).clip(1,len(grid)-1)]
    raw=p[:,None,None]+32768*np.arange(3)
    amp=raw/possible[:,:,None]
    support=np.zeros(grid.max()+1,bool)
    support[grid]=True
    valid=(amp==amp.round())&(amp>=30)&(amp<=850)&support[amp.astype(int).clip(0,grid.max())]
    signed=step[np.where(valid.any(-1),abs(step),20).argmin(1)]
    gap=np.where(valid.any((1,2)),abs(signed),8)
    dw=abs(w-prior(w,h))
    moving=(p>=1000)&(dw>4)&(dw<=160)&(v>=6)&(p!=prior(p,h))
    band=np.where((dw>110)|(v>75),2,np.where(abs(v-prior(v,h))>13,1,0))
    return gap.clip(0,4),moving,band


def fit_reference(x,g):
    step,grid=grid_fit(x)
    scale=np.ptp(np.percentile(x,[1,99],axis=0),axis=0)
    k=events(x,g)
    x,g=x[k],g[k]
    rng=np.random.default_rng(633)
    out=[]
    for j in (0,1):
        w,p,v=x[:,3*j:3*j+3].T
        tables=[]
        for r in range(13):
            u=v.copy()
            if r:
                raw=v+np.rint(rng.normal(size=len(v))*scale[j*3+2]*rng.uniform(.023,.037))
                u=project(raw,grid)
            d,ok,band=residual(w,p,u,g,grid)
            # Estimate burst likelihood, including unchanged samples inside a burst.
            tables.append(np.bincount((5*band+d)[ok],minlength=15).reshape(3,5))
        before=tables[0]+.45
        after=np.mean(tables[1:],axis=0)+.45
        out.append(np.log((after/after.sum(1,keepdims=True))/(before/before.sum(1,keepdims=True))))
    return step,grid,np.array(out)


def observations(x,g,q,s,b,ref):
    step,grid,table=ref
    z,_,prob,_,_=evidence_loaded(x,g,q,s,b)
    k=events(x,g)
    h=g[k]
    parts=[]
    for j in [0,1]:
        w,p,v=x[k,3*j:3*j+3].T
        d,ok,band=residual(w,p,v,h,grid)
        ll=table[j,band,d]
        offset=abs(v-q[:,j,1])
        # The learned probability is correlated with the grid error, so cap its weight.
        vote=np.log(prob[:,j]/(1-prob[:,j])).clip(-3,4)
        score=ll+.35*vote-.65*(band==1)-.55*(offset<.8)
        score=np.where(ok,score,-2.)
        run=score.copy()
        for lag in range(5):
            run=score+.8*np.maximum(0,prior(run,h)-.4)
        parts.append(np.column_stack([d,ok,band,score,run]))
    return np.stack(parts,axis=1),prob,z


def mute(x,g,previous,delay):
    delta=x-prior(x,g)
    multi=(delta!=0).sum(1)>1
    single=(delta!=0).sum(1)==1
    isolated=recent(single,g,15)
    onset=previous&~recent(prior(previous,g),g,6)&multi&~isolated
    return previous&~recent(onset,g,delay) if delay else previous.copy()


def decision(x,g,obs,previous,cfg):
    limit,span,delay,reset,guard=cfg
    data,prob,z=obs
    d,ok,band,ll,run=data.transpose(2,0,1)
    k=events(x,g)
    h=g[k]
    idx=np.cumsum(k)-1
    delta=x-prior(x,g)
    single=(delta!=0).sum(1)==1
    quiet=~recent(single,g,16)
    # Distinct updates accumulate support. Repeated measurements cannot trigger anew.
    trigger=(run>=limit)&(ok>0)&(d>0)&(prob>.35)&quiet[k,None]
    # The two-grid ambiguity is larger at high speed. Seek independent support.
    dv=abs(delta[k,2:6:3])
    valid=(ok>0)&(dv<=12)
    strong=(d>=3+(band==2))&(prob>.70)&valid
    warning=(d>=2)&(prob>.66)&valid
    earlier=np.logical_or.reduce([prior(warning,h,t) for t in range(1,5)])
    weak=(prob>.8)&(d>0)&valid
    prevweak=prior(weak,h)|prior(weak,h,2)
    if guard==1:
        trigger&=strong|(warning&prevweak)|(earlier&weak)
    if guard==2:
        trigger&=strong|(earlier&warning)
    if guard==3:
        trigger&=strong|(warning&prevweak)|(earlier&weak)|(warning&(z[:,:,2]>5.6))
    if guard>=4:
        # The two score models and recent refreshes must support a borderline step.
        pair=(warning&prevweak)|(earlier&weak)
        trigger&=strong|pair|(warning&(z[:,:,2]>(4.0 if guard==4 else 4.9))&(dv>0))
    start=trigger&~recent(prior(previous,g)&prior(previous,g,2),g,8)[k,None]
    active=start.copy()
    for lag in range(1,span+1):
        active|=prior(start,h,lag)&(ok>0)&((d>0)|(prob>.7))&(prob>.18)
    if guard>=4:
        for lag in range(1,span+1):
            active|=prior(start,h,lag)&(ok>0)&(prob>.15)&(run>0)
    extra=active.any(1)[idx]&quiet
    keep=mute(x,g,previous,delay)
    if reset:
        # When the voltage alone returns to a plausible value, cancel stale evidence.
        voltage=delta[:,2:6:3]!=0
        restored=((d[idx]<=1)&(x[:,1:6:3]>=1000)&voltage).any(1)
        low=(x[:,1:6:3]<120)&(x[:,2:6:3]<=1)
        restored|=(low&voltage).any(1)
        stop=single&restored&prior(quiet,g)&recent(prior(previous|extra,g),g,9)
        renew=(single&~stop)|(abs(delta[:,1::3])>2000).any(1)
        i=np.arange(len(g))
        last=lambda cond:np.maximum.accumulate(np.where(cond,i,-1))
        keep&=~recent(stop,g,10)|(last(renew)>last(stop))
    return keep|extra
