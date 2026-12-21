"""Past-only evidence from both neural models. Test labels never enter these functions."""
from replay_data import *


def components(x,g,obs,pred,base):
    e=events(x,g)
    h=g[e]
    row=np.cumsum(e)-1
    raw,prob,prior_score=obs
    gap,valid,band,ll,acc=raw.transpose(2,0,1)
    w,p,v=x[e,:6:3],x[e,1:6:3],x[e,2:6:3]
    delta=x-prior(x,g)
    single=(delta!=0).sum(1)==1
    ok=~recent(single,g,16)
    step=abs(w-prior(w,h))
    dv=abs(v-prior(v,h))
    live=(p>=1000)&(step>5)&(step<165)&(v>5)&(valid>0)
    steady=live&(dv<=12)
    fast=(band==2)
    # Neural log odds of changed sample and sustained intervention.
    logits=pred[:,:,:,1]*.65+pred[:,:,:,2]*.35
    score=logits.mean(2)
    residue=abs(v-pred[:,:,:,0].mean(2))
    odds=np.log(prob.clip(.001,.999)/(1-prob.clip(.001,.999)))
    # One-sided, finite-history CUSUM. Reset inactive channels at each refresh.
    new=np.where(steady,(score.clip(-3,4)+.25*odds.clip(-3,3)-1.05).clip(-4,4),-5)
    cusum=new.copy()
    for lag in range(4):
        cusum=np.where(steady,new+.72*np.maximum(0,cusum),-5)
    likelihood=score+.28*odds.clip(-3,3)+.45*(residue>=2)-.55*fast
    joint=likelihood+.55*prior(cusum,h).clip(0,5)
    # A simultaneous alarm must not be sustained by evidence from isolated updates.
    gate=ok[e,None]&~recent(prior(base,g)&prior(base,g,2),g,8)[e,None]
    candidate=steady&gate&(gap>0)
    suspected=(gap>=2)&(score>1.2)&steady
    past=np.logical_or.reduce([prior(suspected,h,t) for t in range(1,5)])
    support=steady&(score>.55)&(gap>0)
    repeat=(prior(support,h)|prior(support,h,2))&suspected
    independent=(gap>=3+fast.astype(int))&(score>2)&steady
    confirmed=independent|repeat|(past&support)
    evidence=np.stack([logits[:,:,0],logits[:,:,1],score,likelihood,joint],axis=2)
    return h,row,ok,candidate,confirmed,evidence,prob,gap,live,cusum,dv,step,fast


# column, minimum onset threshold, fraction of gap to peak clean-validation
# score, memory, corroboration, retain previous conservative detector
OPTIONS={
    'tcn':(0,3.6,1.,4,0,False),
    'gru':(1,3.6,1.,4,0,False),
    'joint':(2,3.6,1.,4,0,False),
    'residual':(3,4.2,1.,4,0,False),
    'cusum':(4,4.2,1.,4,0,False),
    'exploratory':(4,1.1,0.,7,3,True),
    'memory':(4,4.55,1.,6,4,True),
    'selective':(4,4.8,1.,4,5,True),
    'conservative':(4,5.3,1.,3,6,True),
    'relaxed':(4,2.,0.,6,0,True),
    'responsive':(4,3.5,.4,5,0,True),
    'calibrated':(4,4.4,1.,5,0,True),
    'confirmed':(4,3.0,1.,5,1,True),
    'short':(4,4.2,1.,2,0,True),
    'agreement':(4,4.5,1.,4,2,True),
}


def limits(parts):
    h,row,ok,candidate,confirmed,evidence,prob,gap,live,cusum,dv,step,fast=parts
    valid=candidate[:,:,None]
    # The current operating range is determined only from observed readings.
    return np.stack([np.max(np.where(valid&((fast==r)[:,:,None]),evidence,-99),axis=0) for r in (0,1)])


def combine(x,g,obs,pred,base,cal):
    prior_safe=decision(x,g,obs,base,SETTINGS['sustained'])
    sensitive=decision(x,g,obs,base,SETTINGS['high_recall'])
    core=decision(x,g,obs,base,SETTINGS['delay_only'])
    out={'sustained':prior_safe,'sensitive':sensitive}
    h,row,ok,candidate,confirmed,evidence,prob,gap,live,cusum,dv,step,fast=components(x,g,obs,pred,base)
    for name,(column,floor,ratio,memory,kind,retain) in OPTIONS.items():
        cut=np.where(fast,cal[1,:,column],cal[0,:,column])
        threshold=floor+ratio*np.maximum(0,cut-floor)
        threshold=np.maximum(threshold,cut) if ratio==1 else threshold
        start=candidate&(evidence[:,:,column]>threshold)
        if kind in (1,2):
            start&=confirmed
        if kind==2:
            start&=(evidence[:,:,0]>2)&(evidence[:,:,1]>2)&(prob>.75)
        hold=live&((gap>0)|(prob>.73))&(evidence[:,:,min(column,2)]>-.55)
        if kind==3:
            start|=candidate&(gap>=2)&(evidence[:,:,2]>.9)
            hold=live&((gap>0)|(prob>.45)|(evidence[:,:,2]>.25))
        if kind>=4:
            # Both networks must see a credible discrepancy when motion is stable.
            agree=np.minimum(evidence[:,:,0],evidence[:,:,1])
            upper=(agree>1.7)&(prob>.55)&(dv>0)&(gap>=2)
            mild=(agree>.5)&(gap>0)&(prob>.4)
            recent_mild=prior(mild,h)|prior(mild,h,2)
            start&=upper|((agree>1.35)&confirmed)
            if kind>=5:
                start&=(gap>=3+fast.astype(int))|recent_mild
            if kind==6:
                start&=confirmed&(agree>2.4)&(dv<10)&(prob>.78)
            # Avoid holding on identical product-compatible samples.
            hold=live&((gap>0)|(prob>.65))&((evidence[:,:,2]>.1)|(cusum>1.5))
        alarm=start.copy()
        for t in range(1,memory+1):
            alarm|=prior(start,h,t)&hold
        extra=alarm.any(1)[row]&ok
        out[name]=(prior_safe if retain else core)|extra
    return out


def prepare_fold(m,a,n,name,tr,va,te):
    x,g,c,q,s,b,cut=prepare(m,a,n,name,tr,va,te)
    ref=training(a,n,tr)
    folder='pilot' if name=='block4' else 'folds'
    data=np.load(DIR/folder/f'{m}_{name}.npz')
    for f,index in [('tr',tr),('va',va),('te',te)]:
        np.testing.assert_array_equal(data[f],index)
    p=data['pred']
    nc=sum(events(x[-c:],g[-c:]))
    calobs=observations(x[-c:],g[-c:],q[-nc:],s[-c:],b[-c:],ref)
    cal=limits(components(x[-c:],g[-c:],calobs,p[-nc:],np.zeros(c,bool)))
    return x[:-c],g[:-c],q[:-nc],s[:-c],b[:-c],cut,ref,p[:-nc],cal


def validate(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        x,g,q,s,b,cut,ref,p,cal=prepare_fold(m,a,n,name,tr,va,te)
        sl=slice(0,len(va))
        x,g,s,b=x[sl],g[sl],s[sl],b[sl]
        q,p=q[:sum(events(x,g))],p[:sum(events(x,g))]
        base=original(x,g,q,s,b,fold(m,a,n,name,tr,va,te,CFG)[sl],cut)
        val=combine(x,g,observations(x,g,q,s,b,ref),p,base,cal)
        y=a['y'][va].astype(bool)
        for part,(u,h,cases) in enumerate(generate(m,a,n,tr,va,34218,4)):
            key=f'{m}_dev_{part}.npz'
            pred=np.load(DIR/'pilot'/key)['pred']
            ob=observations(u,h,np.load(OUT/'scores'/key)['q'],*learned(key[:-4]),ref)
            flags=combine(u,h,ob,pred,np.zeros(len(h),bool),cal)
            before=np.vstack([n['x'][n['g']==i] for z,i,j,start in cases])
            mask=(before[:,2:6:3]!=u[:,2:6:3])&(u[:,1:6:3]>=1000)
            for point,flag in flags.items():
                for j in (0,1):
                    rows.append([m,point,['BLO','BHL'][j],sum(val[point]&~y),sum(val[point]&y),sum(~y),sum(mask[:,j]),sum(flag&mask[:,j])])
    d=pd.DataFrame(rows,columns=['mode','point','drive','fp','tp','neg','n','hits'])
    t=d.groupby(['mode','point','drive','fp','tp','neg'])[['n','hits']].sum()
    t['recall']=t.hits/t.n
    t.to_csv(out/'validation.csv')
    print(t.recall.unstack('drive').round(4))


if __name__=='__main__':
    validate(DIR/sys.argv[1])
