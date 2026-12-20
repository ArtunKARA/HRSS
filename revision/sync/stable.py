"""Conservative voltage support estimate from training normals only."""
from states import *
from joint_metrics import report
from sync_bench import BASE
from guarded import detect


def grids(x):
    out=[]
    for sl in (slice(2,12,3),slice(14,18,3)):
        steps=np.arange(1.1,2,.00001)
        for v in np.unique(x[:,sl]):
            steps=steps[np.floor(np.ceil(v/steps)*steps)==v]
        possible=steps[steps>steps.max()*.995]
        out.append(np.unique(np.floor(possible[:,None]*np.arange(1024))))
    return out


def plus(x,g,second,prev,ref):
    x=x.round()
    delta=abs(x-prior(x,g))
    iso=(delta>0).sum(1)==1
    def recent(mask,n):
        i=np.arange(len(g))
        start=np.maximum.accumulate(i*np.r_[True,g[1:]!=g[:-1]])
        last=np.maximum.accumulate(np.where(mask,i,-1))
        return (last>=start)&(i-last<n)
    allowed=~recent(iso&recent(prior(iso,g),5),32)
    p,v=second.T
    bad=np.zeros(len(g),bool)
    for sl,values in zip((slice(2,12,3),slice(14,18,3)),ref):
        bad|=(~np.isin(x[:,sl],values)).any(1)
    i=np.arange(len(g))
    onset=bad&~iso&~recent(prior(prev,g),6)
    last_bad=np.maximum.accumulate(np.where(onset,i,-1))
    reset=np.maximum.accumulate(np.where((v<.2)|iso,i,-1))
    voltage=recent(onset,24)&(last_bad>reset)&~recent(iso,8)
    # A conveyor changing direction without a corresponding drive update,
    # or a diverging pair of rails, supplies independent position evidence.
    w=x[:,0:12:3]
    step=w-prior(w,g)
    static=(delta[:,1:12:3]==0)&(delta[:,2:12:3]==0)
    jitter=((w!=0)&(prior(w,g)!=0)&static&(abs(step)>=3)&(abs(step)<100)&(x[:,1:12:3]==0)).any(1)
    reverse=((step<-5)&(step>-100)&(w!=0)&(prior(w,g)!=0)&static).any(1)
    apart=(abs(x[:,12]-x[:,15])>10)&((delta[:,12]>0)^(delta[:,15]>0))
    unusual=(jitter|reverse|apart)&recent(p<.5,12)&(p>.99)&~iso&~recent(prior(prev,g),6)
    pos=recent(unusual,18)&(p>.8)
    return (voltage|prior(pos,g))&allowed


def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    stress=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            key=f"{mode}_{name}.npz"
            folder="refresh_tail" if name=="block4" else "refresh"
            z=np.load(BASE/folder/key)
            for k,idx in zip(("tr","va","te"),(tr,va,te)):
                np.testing.assert_array_equal(z[k],idx)
            ref=grids(n["x"][np.isin(n["g"],g[tr])])
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            ix=np.r_[va,te]
            x=np.vstack([a["x"][ix],n["x"][clean]])
            ids=np.r_[g[ix],n["g"][clean]+len(g)]
            prev=np.load(BASE/"guarded"/key)["p"]
            p=prev|plus(x,ids,z["s"][:len(x)],prev,ref)
            np.savez_compressed(out/key,p=p)
            _,t,c=np.split(p,[len(va),len(ix)])
            for i in np.unique(g[te]):
                k=g[te]==i
                y=a["y"][te][k]
                ctrl=c[n["g"][clean]==i]
                rows.append(dict(mode=mode,split=name,group=i,tp=sum(y&t[k]),pos=sum(y),
                                 fp=sum((y==0)&t[k]),neg=sum(y==0),clean_fp=sum(ctrl),clean_n=len(ctrl)))
            if name!="block4":
                continue
            for grid in ["secondary","replay"]:
                cases=pd.read_csv(BASE/grid/"cases.csv").query("mode==@mode").itertuples()
                for part in range(4):
                    file=f"{mode}_{part}.npz"
                    d=np.load(BASE/grid/file)
                    x,ids=d["x"],d["g"]
                    if grid=="secondary":
                        prev,s=d["p"],d["s"]
                    else:
                        old=d["previous"]
                        pos,volt=detect(x,ids,np.load(BASE/"final_tail"/file)["s"],old)
                        prev=pos|volt|old
                        s=np.load(BASE/"refresh_tail"/file)["s"]
                    flags=prev|plus(x,ids,s,prev,ref)
                    for off in np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]]):
                        r=next(cases)
                        w=slice(off+r.start,off+r.start+r.duration)
                        delta=x[w,r.channel]!=n["x"][n["g"]==r.group][r.start:r.start+r.duration,r.channel]
                        assert delta.sum()==r.changed
                        stress.append(dict(mode=mode,group=r.group,channel=r.channel,kind=r.kind,
                                           family=r.family,amp=r.amp,changed=r.changed,
                                           hits=sum(flags[w]&delta),baseline=sum(prev[w]&delta)))
    df=pd.DataFrame(rows)
    df.to_csv(out/"cases.csv",index=False)
    report(df,out)
    d=pd.DataFrame(stress)
    d.to_csv(out/"stress.csv",index=False)
    b=d.groupby(["mode","family","kind","amp"])[["hits","changed","baseline"]].sum()
    b["recall"]=b.hits/b.changed
    b.to_csv(out/"stress_summary.csv")
    print(b.recall.unstack().round(3))


if __name__=="__main__":
    run(Path(sys.argv[1]))
