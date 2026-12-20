"""Compare design options on validation cycles only."""
from previous import *
SETTINGS={
    'elevated':(2.,6,1,True,4),
    'moderate':(2.,6,1,True,5),
    'no_delay':(3.5,5,0,True,3),
    'delay_only':(999,0,1,False,0),
    'high_recall':(2.,6,1,True,0),
    'sustained':(3.5,5,1,True,1),
    'corroborated':(3.,5,1,True,2),
    'parallel':(3.5,5,1,True,3),
    'limited':(4.5,3,1,True,2),
    'fast_reset':(3.,5,2,True,2),
    'no_reset':(3.5,5,1,False,3),
}


def training(a,n,tr):
    mask=np.isin(n['g'],a['g'][tr])
    return fit_reference(n['x'][mask].astype(int),n['g'][mask])


def reference(m,name,va,x,g,previous,c,ref):
    key=f'{m}_{name}'
    s,b=learned(key)
    q=np.load(OUT/'scores'/(key+'.npz'))['q']
    k=events(x,g)
    obs=observations(x[:len(va)],g[:len(va)],q[:sum(k[:len(va)])],s[:len(va)],b[:len(va)],ref)
    clean=observations(x[-c:],g[-c:],q[-sum(k[-c:]):],s[-c:],b[-c:],ref)
    return obs,clean


def validate(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        x,g,_,_,c=load_fold(m,a,n,name,tr,va,te)
        ref=training(a,n,tr)
        x,g,c,q,s,b,cut=prepare(m,a,n,name,tr,va,te)
        l=len(va)
        previous=original(x[:l],g[:l],q[:sum(events(x[:l],g[:l]))],s[:l],b[:l],fold(m,a,n,name,tr,va,te,CFG)[:l],cut)
        obs,clean=reference(m,name,va,x,g,previous,c,ref)
        y=a['y'][va].astype(bool)
        dev=[]
        for part,(u,h,cases) in enumerate(generate(m,a,n,tr,va,34218,4)):
            key=f'{m}_dev_{part}'
            q=np.load(OUT/'scores'/(key+'.npz'))['q']
            t=observations(u,h,q,*learned(key),ref)
            before=np.vstack([n['x'][n['g']==i] for z,i,j,start in cases])
            mask=(before[:,2:6:3]!=u[:,2:6:3])&(u[:,1:6:3]>=1000)
            dev.append((u,h,t,mask))
        for point,cfg in SETTINGS.items():
            v=decision(x[:len(va)],g[:len(va)],obs,previous,cfg)
            w=decision(x[-c:],g[-c:],clean,np.zeros(c,bool),cfg)
            total=np.zeros(2,int)
            hits=total.copy()
            for u,h,t,mask in dev:
                alarms=decision(u,h,t,np.zeros(len(h),bool),cfg)
                total+=mask.sum(0)
                hits+=(mask&alarms[:,None]).sum(0)
            rows.append(dict(mode=m,point=point,prev_fp=sum(previous&~y),fp=sum(v&~y),
                lost_tp=sum(previous&~v&y),clean_extra=sum(w),clean_n=c,
                BLO=hits[0]/total[0],BHL=hits[1]/total[1]))
    d=pd.DataFrame(rows)
    print(d.round(4).to_string(index=False))
    d.to_csv(out/'validation.csv',index=False)


if __name__=='__main__':
    validate(HOME/sys.argv[1])
