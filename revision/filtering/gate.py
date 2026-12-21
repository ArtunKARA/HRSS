"""Confirm sensitive voltage alarms with a second model and past refresh evidence."""
from secondary import *
SENSITIVE=SETTINGS['high_recall']
PREV=SETTINGS['sustained']
# Enter probability, extra threshold on fast or transitioning drives,
# lifetime in refreshes, required support for ambiguous onsets, validation adjustment.
OPTIONS={
    'bridge':(.966,.022,6,5,.8),
    'burst':(.974,.016,6,6,.9),
    'brief':(.94,.04,5,7,.5),
    'open':(.78,.08,6,0,0.),
    'phase':(.92,.05,5,0,0.),
    'short':(.92,.05,1,0,0.),
    'dual':(.96,.025,4,1,0.),
    'adaptive':(.952,.03,5,1,.75),
    'guarded':(.975,.015,4,2,.8),
    'paired':(.97,.02,4,3,1.),
    'persistent':(.98,.01,2,4,1.),
}


def context(x,g,obs,old,sc):
    data,prob,z=obs
    d,ok,band,ll,run=data.transpose(2,0,1)
    k=events(x,g)
    h=g[k]
    idx=np.cumsum(k)-1
    delta=x-prior(x,g)
    single=(delta!=0).sum(1)==1
    quiet=~recent(single,g,16)
    start=(run>=2)&(ok>0)&(d>0)&(prob>.35)&quiet[k,None]
    start&=~recent(prior(old,g)&prior(old,g,2),g,8)[k,None]
    # Score the current update after accounting for the two previous ones.
    stable=(band==0)&(abs(delta[k,2:6:3])<=12)
    fresh=(ok>0)&(abs(delta[k,2:6:3])<=12)
    hint=fresh&(sc>.64)&(prob>.58)&(d>0)
    history=prior(hint,h)|prior(hint,h,2)
    rare=(d>=3+(band==2))&fresh&(prob>.65)
    mismatch=(d>=2)&fresh&(prob>.65)
    recent_bad=np.logical_or.reduce([prior(mismatch,h,t) for t in range(1,5)])
    confirmed=rare|(history&mismatch)|(recent_bad&hint)
    return h,idx,start,stable,history,confirmed,rare,mismatch,recent_bad,hint,quiet


def calibrate_limits(x,g,obs,sc):
    h,idx,start,stable,*_=context(x,g,obs,np.zeros(len(g),bool),sc)
    peaks=np.zeros((2,2))
    for j in (0,1):
        for band in (0,1):
            valid=start[:,j]&(stable[:,j]==bool(band))
            peaks[j,band]=np.max(sc[valid,j],initial=0)
    return peaks


def filtered(x,g,obs,old,sc,limits):
    assert np.isfinite(sc).all()
    data,prob,z=obs
    d,ok,band,ll,run=data.transpose(2,0,1)
    h,idx,start,stable,history,confirmed,rare,mismatch,recent_bad,hint,quiet=context(x,g,obs,old,sc)
    sensitive=decision(x,g,obs,old,SENSITIVE)
    baseline=decision(x,g,obs,old,SETTINGS['delay_only'])
    # Share the sensitive rule's recovery state. A veto cannot add an alarm.
    keep=baseline&sensitive
    result={'previous':sensitive,'sustained':decision(x,g,obs,old,PREV)}
    floor=np.where(stable,limits[:,1],limits[:,0])
    for label,(cut,shift,span,level,adjust) in OPTIONS.items():
        bound=cut+shift*(~stable)
        bound+=adjust*np.maximum(0,floor-bound)
        strong=(sc>bound)&(prob>.60)
        if level==0:
            accept=strong|confirmed
        elif level==1:
            accept=(strong&((band==0)|history|rare))|(confirmed&(sc>.58))
        elif level==2:
            accept=(strong&stable&(z[:,:,2]>4.6))|(confirmed&(sc>.72))
        elif level==3:
            accept=(strong&history)|(confirmed&(sc>.75))
        elif level>=5:
            # Secondary votes near a single step need corroboration from the same drive.
            prior_vote=(prior(sc,h)>.70)|(prior(sc,h,2)>.77)
            accept=(confirmed&(sc>.64))|(strong&stable&((z[:,:,2]>4.75)|prior_vote))
            if level==7:
                accept|=strong&stable
        else:
            accept=rare&(sc>.85)|(mismatch&recent_bad&(sc>.8))
        enter=start&accept
        active=enter.copy()
        # Weak one-step disagreements require recent evidence on the same drive.
        usable=(ok>0)&((d>0)|(prob>.7))&(prob>.18)
        for lag in range(1,span+1):
            support=prior(enter,h,lag)&usable
            if level:
                support&=(sc>.24)&((run>0)|recent_bad|history)
            if level>=5:
                ongoing=(mismatch|hint|(sc>.55)|(prob>.64))
                if level==6:
                    ongoing&=(z[:,:,2]>1.2)|(prob>.78)|((d>0)&(sc>.6))
                support=prior(enter,h,lag)&(ok>0)&ongoing
                if level==7:
                    support&=prior(confirmed,h,lag)|confirmed|recent_bad&(sc>.69)
            active|=support
        pred=keep|(sensitive&active.any(1)[idx]&quiet)
        assert not np.any(pred&~sensitive)
        result[label]=pred
    result["consensus"]=result["sustained"]&sensitive
    return result


def read_scores(m,name,tr,va,te):
    f=np.load(ROOT_F/'scores'/f'{m}_{name}.npz')
    for key,indices in [('tr',tr),('va',va),('te',te)]:
        np.testing.assert_array_equal(f[key],indices)
    return f['score']


def develop(path):
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        x,g,c,q,s,b,cut=prepare(m,a,n,name,tr,va,te)
        ref=training(a,n,tr)
        score=read_scores(m,name,tr,va,te)
        nv=sum(events(x[:len(va)],g[:len(va)]))
        nc=sum(events(x[-c:],g[-c:]))
        clean=observations(x[-c:],g[-c:],q[-nc:],s[-c:],b[-c:],ref)
        limits=calibrate_limits(x[-c:],g[-c:],clean,score[-nc:])
        extra=filtered(x[-c:],g[-c:],clean,np.zeros(c,bool),score[-nc:],limits)
        base=fold(m,a,n,name,tr,va,te,CFG)[:len(va)]
        sl=slice(0,len(va))
        prev=original(x[sl],g[sl],q[:nv],s[sl],b[sl],base,cut)
        obs=observations(x[sl],g[sl],q[:nv],s[sl],b[sl],ref)
        flags=filtered(x[sl],g[sl],obs,prev,score[:nv],limits)
        y=a['y'][va].astype(bool)
        for part,(u,h,cases) in enumerate(generate(m,a,n,tr,va,34218,4)):
            key=f'{m}_dev_{part}.npz'
            sc=np.load(ROOT_F/'scores'/key)['score']
            obs=observations(u,h,np.load(OUT/'scores'/key)['q'],*learned(key[:-4]),ref)
            pred=filtered(u,h,obs,np.zeros(len(h),bool),sc,limits)
            before=np.vstack([n['x'][n['g']==i] for z,i,j,start in cases])
            mask=(before[:,2:6:3]!=u[:,2:6:3])&(u[:,1:6:3]>=1000)
            for label,f in pred.items():
                for j in (0,1):
                    rows.append([m,label,['BLO','BHL'][j],sum(flags[label]&~y),sum(extra[label]),sum(mask[:,j]),sum(f&mask[:,j])])
    df=pd.DataFrame(rows,columns=['mode','rule','drive','fp','control','total','hits'])
    z=df.groupby(['mode','rule','drive','fp','control'])[['total','hits']].sum()
    z['recall']=z.hits/z.total
    print(z.recall.unstack("drive").round(4))
    z.to_csv(path,mode='x')


if __name__=='__main__':
    develop(ROOT_F/sys.argv[1])
