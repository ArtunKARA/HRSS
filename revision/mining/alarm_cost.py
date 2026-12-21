"""Evaluate cost sensitivity at fixed cutoffs, then calibrated operating points."""
from draw_mining import *

LABELS=('plain','cost','mine','both','drive','speed')
# source model, threshold, history length, confirmation level, calibration weight
CHOICES={label:(i,2.6,4,0,0.) for i,label in enumerate(LABELS)}
CHOICES.update({
    'hybrid':(6,1.,6,5,0.),
    'pulse':(6,2.4,5,6,.6),
    'screen':(6,2.7,5,7,.9),
    'narrow':(6,3.2,5,8,1.),
    'sensitive_nn':(5,.55,7,0,0.),
    'pooled':(6,2.,5,0,0.),
    'temporal':(6,2.7,5,1,.55),
    'calibrated':(6,2.9,5,1,1.),
    'double':(6,3.2,5,2,.85),
    'specialist':(5,3.2,5,2,1.),
    'strict':(6,3.7,3,3,1.),
    'short':(6,3.2,1,2,.85),
    'agreement':(6,4.,3,4,1.),
})


def signals(x,g,obs,pred):
    k=events(x,g)
    h=g[k]
    w,p,v=x[k,:6:3],x[k,1:6:3],x[k,2:6:3]
    gap,valid,band,ll,run=obs[0].transpose(2,0,1)
    motion=abs(w-prior(w,h))
    dv=abs(v-prior(v,h))
    live=(valid>0)&(p>=1000)&(motion>=6)&(motion<=160)
    stable=live&(dv<=12)
    fast=motion>110
    logits=pred[:,:,:,:,1]*.65+pred[:,:,:,:,2]*.35
    combined=logits[[1,2,3,5]].mean(0)
    mean=combined.mean(2).clip(-6,8)
    history=np.where(stable,mean-.65,-5.)
    accum=history.copy()
    for lag in range(1,5):
        accum=np.where(stable,history+.68*np.maximum(0,prior(accum,h)),-5.)
    posterior=mean+.55*prior(accum,h).clip(0,5)
    scores=np.concatenate([logits.mean(-1),posterior[None]],0)
    common=(gap>0)&stable
    weak=common&(mean>.2)
    suspect=(gap>=2)&stable&(mean>.7)
    early=np.logical_or.reduce([prior(suspect,h,i) for i in range(1,5)])
    recent_vote=prior(weak,h)|prior(weak,h,2)
    strong=(gap>=3+fast.astype(int))&stable&(mean>1.5)
    pair=strong|(suspect&recent_vote)|(weak&early)
    trusted=(combined.min(2)>.5)&(obs[1]>.5)&(dv>0)
    return h,np.cumsum(k)-1,live,common,fast,gap,mean,scores,pair,trusted,accum,strong


def thresholds(x,g,obs,pred):
    _,_,_,eligible,fast,_,_,scores,*_=signals(x,g,obs,pred)
    return np.stack([np.where(eligible&(fast==state),scores,-99).max(1) for state in [False,True]])


def decide_all(x,g,obs,pred,base,cal):
    safe=decision(x,g,obs,base,SETTINGS['sustained'])
    sensitive=decision(x,g,obs,base,SETTINGS['high_recall'])
    result={'sustained':safe,'sensitive':sensitive}
    h,row,live,eligible,fast,gap,mean,scores,pair,trusted,accum,strong=signals(x,g,obs,pred)
    single=((x-prior(x,g))!=0).sum(1)==1
    quiet=~recent(single,g,16)
    allowed=eligible&quiet[events(x,g),None]&~recent(prior(base,g)&prior(base,g,2),g,8)[events(x,g),None]
    for label,(src,floor,span,level,weight) in CHOICES.items():
        limit=np.where(fast,cal[1,src],cal[0,src])
        cut=np.maximum(floor,limit) if weight==1 else floor+weight*np.maximum(0,limit-floor)
        start=allowed&(scores[src]>cut)
        evidence=scores[src] if src<6 else mean
        hold=live&(evidence>-.9)&((gap>0)|(evidence>1.))
        if level:
            start&=trusted|pair
            hold&=(accum>0)|(evidence>.35)
        if level>=2:
            start&=pair|(trusted&(mean>4.75)&(gap>=2)&~fast)
        if level>=3:
            start&=pair&trusted
        if level>=4:
            start&=strong& (obs[1]>.85)
        if level>=5:
            # Distinguish isolated peaks from a repeated voltage mismatch.
            eligible_now=allowed&trusted
            independent=eligible_now&(scores[3]>1.5)&(scores[5]>1.5)
            repeated=prior(independent,h)|prior(independent,h,2)
            if level==5:
                start=allowed&((mean>.45)|(gap>=2))
                hold=live&((gap>0)|(mean>-.2))&(mean>-2.5)
            else:
                start=eligible_now&(scores[src]>cut)
                if level==7:
                    start&=pair|(~fast&independent&(gap>=2)&(mean>4.))
                if level==8:
                    start&=pair&(independent|strong)
                hold=live&(mean>-.7)&((gap>0)|(mean>1.))
                hold&=repeated|independent|(mean>1.)
        active=start.copy()
        for lag in range(1,span+1):
            active|=prior(start,h,lag)&hold
        result[label]=(sensitive if level==5 else safe)|(active.any(1)[row]&quiet)
    return result


def prepare_cost(m,a,n,name,tr,va,te):
    x,g,c,q,s,b,cut=prepare(m,a,n,name,tr,va,te)
    ref=training(a,n,tr)
    data=np.load(WORK/'scores'/f'{m}_{name}.npz')
    for f,idx in zip(('tr','va','te'),(tr,va,te)):
        np.testing.assert_array_equal(data[f],idx)
    p=data['pred']
    nc=sum(events(x[-c:],g[-c:]))
    calobs=observations(x[-c:],g[-c:],q[-nc:],s[-c:],b[-c:],ref)
    cal=thresholds(x[-c:],g[-c:],calobs,p[:,-nc:])
    return x,g,c,q,s,b,cut,ref,p,cal,calobs,nc


def validation(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        x,g,c,q,s,b,cut,ref,p,cal,calobs,nc=prepare_cost(m,a,n,name,tr,va,te)
        clean=decide_all(x[-c:],g[-c:],calobs,p[:,-nc:],np.zeros(c,bool),cal)
        l=len(va)
        count=sum(events(x[:l],g[:l]))
        obs=observations(x[:l],g[:l],q[:count],s[:l],b[:l],ref)
        base=original(x[:l],g[:l],q[:count],s[:l],b[:l],fold(m,a,n,name,tr,va,te,CFG)[:l],cut)
        val=decide_all(x[:l],g[:l],obs,p[:,:count],base,cal)
        y=a['y'][va].astype(bool)
        raw=n['x'][np.isin(n['g'],a['g'][tr])]
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][va]),4)):
            u,h,cases=loaded_series(n,chunk,raw,41994+part)
            d=np.load(DIR/'val_cache'/f'{m}_{part}.npz')
            obs=observations(u,h,d['q'],d['s'],d['b'],ref)
            pred=np.load(WORK/'scores'/f'{m}_val_{part}.npz')['pred']
            flags=decide_all(u,h,obs,pred,np.zeros(len(h),bool),cal)
            before=np.vstack([n['x'][n['g']==i] for z,i,j,start in cases])
            mask=(before[:,2:6:3]!=u[:,2:6:3])&(u[:,1:6:3]>=1000)
            for k,flag in flags.items():
                for j in (0,1):
                    rows.append([m,k,['BLO','BHL'][j],sum(val[k]&~y),sum(clean[k]),c,sum(mask[:,j]),sum(flag&mask[:,j])])
    d=pd.DataFrame(rows,columns=['mode','point','drive','fp','extra_clean','normal','n','hits'])
    t=d.groupby(['mode','point','drive','fp','extra_clean','normal'])[['n','hits']].sum()
    t['recall']=t.hits/t.n
    t.to_csv(out/'validation.csv')
    print(t.recall.unstack('drive').round(4))


if __name__=='__main__':
    validation(WORK/sys.argv[1])
