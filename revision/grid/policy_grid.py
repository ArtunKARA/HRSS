from drives import *
from joint_metrics import report

BASE=ROOT/"grid"


def load_fold(mode,a,n,name,tr,va,te):
    key=f"{mode}_{name}.npz"
    d=np.load(BASE/"evidence"/key)
    for k,idx in zip(("tr","va","te"),(tr,va,te)):
        np.testing.assert_array_equal(d[k],idx)
    g=a["g"]
    assert not set(g[tr])&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
    clean,cal=d["clean"],d["cal"]
    np.testing.assert_array_equal(clean,np.flatnonzero(np.isin(n["g"],g[te])))
    np.testing.assert_array_equal(cal,np.flatnonzero(np.isin(n["g"],g[va])))
    ix=np.r_[va,te]
    x=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]]).round().astype(int)
    ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
    ev=events(x,ids)
    prev=np.load(ROOT/"sync/stable"/key)["p"]
    return x,ids,d["s"][np.cumsum(ev)-1],prev,len(cal)


def validation(mode):
    a,n=read(mode),normal(mode)
    name,tr,va,te=next(plan(a))
    x,g,s,old,count=load_fold(mode,a,n,name,tr,va,te)
    ref=n["x"][np.isin(n["g"],a["g"][tr])]
    X,ids,cases=series(n,np.unique(a["g"][va]),ref,7123,2)
    q=np.load(BASE/"evidence"/f"{mode}_val.npz")["s"]
    diff=X!=np.vstack([n["x"][n["g"]==i] for z,i,j,start in cases])
    return x[-count:],g[-count:],s[-count:],X,ids,q,diff


def evidence(x,g,s):
    k=events(x,g)
    x,g=x[k],g[k]
    prob=s[k].astype(float).clip(1e-6,1-1e-6)
    logits=np.log(prob/(1-prob)).mean(-1).clip(-2,8)
    w,p,v=x[:,::3],x[:,1::3],x[:,2::3]
    dw=w-prior(w,g)
    # Identical drive states are not independent confirmations.
    flat=(dw==0)&(p==prior(p,g))&(v==prior(v,g))
    weak=(p==0)&(v<=1)
    logits[:,1]=np.where(weak,np.minimum(logits[:,1],.3),logits[:,1])
    logits[:,0]=np.where(dw==0,np.minimum(logits[:,0],0),logits[:,0])
    logits=np.where(flat[:,None,:],np.minimum(logits,0),logits)
    z=logits.copy()
    for i in range(1,len(g)):
        if g[i]==g[i-1]:
            z[i]+=np.maximum(0,np.minimum(10,z[i-1])*.93)
    return z[np.cumsum(k)-1]


def rules(x,g,s,prev,cal):
    z=evidence(x,g,s)
    # Calibration only uses disjoint normal validation cycles.
    floors=np.array([[9]*6,[4.5]*4+[6]*2])
    cut=np.maximum(np.max(z[-cal:],axis=0),floors)
    return policy(x[:-cal],g[:-cal],z[:-cal],prev,cut),cut


def policy(x,g,z,prev,cut):
    i=np.arange(len(g))
    start=np.maximum.accumulate(i*np.r_[True,g[1:]!=g[:-1]])
    def recent(cond,width):
        last=np.maximum.accumulate(np.where(cond,i,-1))
        return (last>=start)&(i-last<width)
    delta=x-prior(x,g)
    single=(delta!=0).sum(1)==1
    # Keep the previous detector in charge after an alarm or asynchronous update.
    ok=~recent(single,18)&~recent(prior(prev,g),24)
    w=x[:,::3]
    step=delta[:,::3]
    k=events(x,g)
    shifts=(step[k]!=0)&(w[k]!=0)&(prior(w,g)[k]!=0)
    shifts[:,4:]&=(abs(w[k,4]-w[k,5])>8)[:,None]
    # Encoder jitter needs a reversal or a mismatch against the other rail.
    sw=step[k]
    moves=(sw*prior(sw,g[k])<0)&(abs(sw)<150)
    moves[:,4:]=True
    moves[:,:4]|=(abs(sw[:,:4])<100)&(x[k,1:12:3]==prior(x[k,1:12:3],g[k]))
    turning=sw*prior(sw,g[k])<0
    moves|=turning&(abs(sw)<140)&(abs(prior(sw,g[k]))<140)
    onset=(z[k,0]>cut[0])&shifts&moves
    keep=np.logical_or.reduce([prior(onset,g[k],j) for j in range(1,3)])
    pos=(onset|(keep&(z[k,0]>6))).any(1)[np.cumsum(k)-1]
    w,p,v=x[k,::3],x[k,1::3],x[k,2::3]
    dv=abs(v-prior(v,g[k]))
    dp=p-prior(p,g[k])
    # Synchronous confirmation requires a fresh voltage reading outside startup and rundown.
    stable=(dv>0)&(dv<=np.array([12]*4+[50]*2))&(w!=0)
    idle=(p==0)&(prior(p,g[k])==0)&(sw==0)&(v>=2)
    rail=np.arange(6)>=4
    stable|=(rail&(dv>0)&(dv<50))
    strong=((z[k,1]>cut[1])&rail&stable)|(idle&(z[k,1]>3))
    # A conveyor in steady motion should not alternate between inconsistent voltages.
    small=abs(sw)<150
    coherent=(dv<=12)&(prior(dv,g[k])<=12)&(v>=5)&(prior(v,g[k])>=5)
    strong|=(z[k,1]>cut[1])&small&coherent&~rail
    strong&=ok[k,None]
    support=np.logical_or.reduce([prior(strong,g[k],j) for j in range(1,5)])
    volt=(strong|(support&(z[k,1]>2))).any(1)[np.cumsum(k)-1]
    sustained=sum(prior(prev.astype(int),g,j) for j in range(1,13))>=6
    return np.column_stack([pos&~sustained&~recent(single,18),volt&~recent(single,12)])
