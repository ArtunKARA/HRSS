from generate import np,lag,decide,reference
from train import monitor
from scipy.spatial import cKDTree

def recent(v,g,n):
    i=np.arange(len(g))
    start=np.maximum.accumulate(i*np.r_[True,g[1:]!=g[:-1]])
    last=np.maximum.accumulate(np.where(v,i,-1))
    return (last>=start)&(i-last<n)

def watch(x,g,p,train):
    delta=x-lag(x,g)
    isolated=(delta!=0).sum(1)==1
    i=np.arange(len(g))
    start=np.maximum.accumulate(i*np.r_[True,g[1:]!=g[:-1]])
    alarms=np.zeros((len(g),3),bool)
    for j in (13,16):
        power=x[:,j]
        old=lag(power,g)
        step=isolated&(power!=old)&(i>start)
        large=abs(power-old)>.10*np.maximum(old,1)
        moving=x[:,j+1]>40
        updated=lag(delta[:,j]!=0,g)
        high=power>np.quantile(train[:,j],.95)
        launch=step&large&(updated|(moving&high))
        last=np.maximum.accumulate(np.where(launch,i,-1))
        follow=(last>=start)&(i>last)&(i-last<=32)
        cancel=np.maximum.accumulate(np.where(step&~launch,i,-1))
        active=follow&(cancel<last)
        seen=recent(moving&active,g,5)
        return_low=seen&~moving
        evidence=recent(p>=.5,g,4)
        alarms[:,0]|=active&(moving|evidence|return_low)
        alarms[:,1]|=active&(moving|evidence)
        alarms[:,2]|=active&((moving&(p>=.15))|evidence)
    return alarms.T

def apply(x,t,g,power,motion,state,refresh,ref,limit,cut,standard):
    assert x.dtype.kind=='i'
    base=decide(x,t,g,power,motion,state,refresh,ref,limit,cut,standard)
    ratio=power/limit
    train=ref[0][0]
    delta=x-lag(x,g)
    single=(delta!=0).sum(1)==1
    pos=single&(delta[:,::3]!=0).any(1)
    sensor,_=monitor.alerts(x,g,power,limit)
    dist=cKDTree(train[:,::3]).query(x[:,::3])[0]
    history=recent(pos,g,40)&~recent(pos,g,6)
    isolated=history&motion&(ratio<1)&~sensor
    wa,wb,wc=watch(x,g,ratio,train)
    strong=base['power']
    raw=base['one']
    out={'fusion':base['fusion'],'one':raw}
    for name,flag in [('early',raw|sensor),('once',raw),('two',base['fusion']|sensor)]:
        for mode,suppress in [('time',isolated&(dist<=cut)),('reset',isolated),('all',motion&(dist<=cut)&(ratio<1)&~sensor)]:
            core=flag&~suppress
            for arm,add in [('watch',wa),('fast',wb),('weak',wc),('off',False)]:
                out[f'{name}_{mode}_{arm}']=core|add
    return out

