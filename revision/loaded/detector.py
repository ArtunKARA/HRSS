"""Fixed operating points, chosen before running the paired final evaluation."""
from policy_loaded import *

# name -> score, floor, adapt to normal validation maxima, memory, early reset
POINTS={
    'sample':(0,3.5,False,0,False),
    'sensitive':(2,3.5,False,5,True),
    'balanced':(2,4.5,False,4,True),
    'bounded':(2,5.25,True,4,True),
    'strict':(3,6.5,True,3,True),
    'conservative':(3,8.,True,2,True),
    'no_reset':(2,5.25,True,4,False),
}
PRIMARY='bounded'


def thresholds(cal,setting):
    col,floor,adapt,_,_=POINTS[setting]
    peak=np.max(cal[:,:,col],axis=0)
    return np.maximum(peak,floor) if adapt else np.full(2,floor)


def infer(x,g,features,base,cut,setting):
    scores,cum,prob,moving,gap=features
    col,_,_,memory,reset=POINTS[setting]
    e=events(x,g)
    h=g[e]
    idx=np.cumsum(e)-1
    delta=x-prior(x,g)
    single=(delta!=0).sum(1)==1
    quiet=~recent(single,g,18)
    w,p,v=x[e,:6:3],x[e,1:6:3],x[e,2:6:3]
    dv=abs(v-prior(v,h))
    motion=abs(w-prior(w,h))
    stable=(motion>=8)&(motion<=155)&(dv<=12)
    start=(scores[:,:,col]>cut)&stable&quiet[e,None]
    # A power or position incident must not become a chain of voltage alarms.
    start&=~recent(prior(base,g)&prior(prior(base,g),g),g,10)[e,None]
    on=start.copy()
    for lag in range(1,memory+1):
        on|=prior(start,h,lag)&moving&(prob>.22)&((gap>0)|(prob>.65))
    extra=on.any(1)[idx]&quiet
    keep=base.copy()
    if reset:
        # An isolated return to an exact plausible product ends a synchronous burst.
        voltage_change=delta[:,2:6:3]!=0
        back=((gap[idx]==0)&(prob[idx]<.3)&voltage_change&(x[:,1:6:3]>=1000)).any(1)
        clear=single&back&prior(quiet,g)&recent(prior(extra|base,g),g,6)
        renewed=(single&~clear)|(abs(delta[:,1::3])>2000).any(1)
        i=np.arange(len(g))
        last=lambda condition: np.maximum.accumulate(np.where(condition,i,-1))
        keep&=~recent(clear,g,8)|(last(renewed)>last(clear))
    return keep|extra


def validation_report(path):
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        x,g,_,_,c=load_fold(m,a,n,name,tr,va,te)
        key=f'{m}_{name}'
        y,h=x[-c:],g[-c:]
        q=np.load(OUT/'scores'/(key+'.npz'))['q']
        ref=evidence_loaded(y,h,q[-sum(events(y,h)):],*(z[-c:] for z in learned(key)))
        cuts={k:thresholds(ref[0],k) for k in POINTS}
        clean={k:infer(y,h,ref,np.zeros(len(h),bool),cuts[k],k).mean() for k in POINTS}
        for part,(y,h,cases) in enumerate(generate(m,a,n,tr,va,34218,4)):
            key=f'{m}_dev_{part}'
            q=np.load(OUT/'scores'/(key+'.npz'))['q']
            z=evidence_loaded(y,h,q,*learned(key))
            before=np.vstack([n['x'][n['g']==i] for zz,i,jj,start in cases])
            for k in POINTS:
                pred=infer(y,h,z,np.zeros(len(h),bool),cuts[k],k)
                for j in [0,1]:
                    mask=(before[:,3*j+2]!=y[:,3*j+2])&(y[:,3*j+1]>=1000)
                    rows.append([m,k,['BLO','BHL'][j],cuts[k][j],clean[k],mask.sum(),sum(pred&mask)])
    df=pd.DataFrame(rows,columns=['mode','point','drive','cut','clean_fpr','n','hits'])
    b=df.groupby(['mode','point','drive','cut','clean_fpr'])[['n','hits']].sum()
    b['recall']=b.hits/b.n
    b.to_csv(path,mode='x')
    print(b.reset_index().pivot_table(index=['mode','point','clean_fpr'],columns='drive',values='recall').round(4))


if __name__=='__main__':
    validation_report(OUT/'development.csv')
