from states import *
from replay import trials

BASE=ROOT/"sync"


def replay(mode):
    a,n=read(mode),normal(mode)
    _,tr,va,te=next(plan(a))
    groups=np.unique(a["g"][tr])
    ref=np.isin(n["g"],groups)
    scale=np.maximum(1,np.ptp(np.percentile(n["x"][ref],[1,99],axis=0),axis=0))
    rng=np.random.default_rng(2937+len(groups))
    for part,chunk in enumerate(np.array_split(np.unique(a["g"][te]),4)):
        key=f"{mode}_{part}.npz"
        d=np.load(BASE/"replay"/key)
        x=d["x"]
        old=d["previous"]
        s=np.load(BASE/"final_tail"/key)["s"]
        off=0
        for (i,j,start,length,amp,kind),z,t in trials(n,chunk,scale,rng):
            np.testing.assert_array_equal(x[off:off+len(t)],z)
            u=slice(start,start+length)
            w=slice(off+start,off+start+length)
            delta=z[u,j]!=n["x"][n["g"]==i][u,j]
            yield dict(mode=mode,group=i,channel=j,start=start,family="position" if j%3==0 else "voltage",
                       amp=amp,kind=kind,changed=sum(delta),before=sum(old[w]&delta)),s[w][delta],old[w][delta]
            off+=len(t)
        assert off==len(s)==len(x)


def run():
    rows=[]
    for mode in MODES:
        for item,s,old in replay(mode):
            for limit in [.9,.95,.98,.99,.995,.999,.9999]:
                item[str(limit)]=sum((s.max(1)>=limit)|old)
            rows.append(item)
    df=pd.DataFrame(rows)
    b=df.groupby(["mode","family","kind","amp"]).sum(numeric_only=True)
    print(b.iloc[:,4:].div(b.changed,axis=0).round(3).to_string())


if __name__=="__main__":
    run()
