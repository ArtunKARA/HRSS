from sync_bench import BASE,replay
from states import *
from joint_metrics import report


def detect(x,g,s,prev):
    x=x.round()
    delta=abs(x-prior(x,g))
    single=(delta>0).sum(1)==1
    p,v=s.T
    def recent(mask,n):
        i=np.arange(len(g))
        start=np.maximum.accumulate(i*np.r_[True,g[1:]!=g[:-1]])
        last=np.maximum.accumulate(np.where(mask,i,-1))
        return (last>=start)&(i-last<n)
    ready=~recent(prior(prev,g),12)
    wp=ready&single&(delta[:,::3].max(1)>=10)&(p>.6)
    wv=ready&single&((delta[:,2:12:3].max(1)>0)|(delta[:,14::3].max(1)>=2))&(v>.8)
    pos=recent(wp,40)&(p>.35)
    volt=((v>.98)&ready)|(recent(wv,40)&(v>.12))
    # Repeated isolated changes belong to the existing asynchronous detector.
    isolated=single&((delta[:,::3].max(1)>0)|(delta[:,2::3].max(1)>0))
    burst=isolated&recent(prior(isolated,g),5)
    allowed=~recent(burst,40)
    # Repeated encoder steps without electrical changes on the same drive.
    static=(delta[:,1::3]==0)&(delta[:,2::3]==0)&(delta[:,::3]>=3)
    again=static&np.logical_or.reduce([prior(static,g,k) for k in range(1,8)])
    drift=recent(again[:,:4].any(1)&(p>.93),16)&(p>.5)
    rail=abs(x[:,12]-x[:,15])>10
    stalled=static[:,:4]&(x[:,1:12:3]==0)&(x[:,::3][:,:4]!=0)&(prior(x,g)[:,::3][:,:4]!=0)
    physical=(rail&prior(rail,g,2))|recent(stalled.any(1)&ready,24)
    return prior(pos|drift|(physical&(p>.85)),g)&allowed,volt&allowed


def stress(out):
    rows=[]
    for mode in MODES:
        records=iter(replay(mode))
        a,n=read(mode),normal(mode)
        for part in range(4):
            key=f"{mode}_{part}.npz"
            d=np.load(BASE/"replay"/key)
            x,ids=d["x"],d["g"]
            s=np.load(BASE/"final_tail"/key)["s"]
            pos,volt=detect(x,ids,s,d["previous"])
            starts=np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]])
            for off in starts:
                item,_,old=next(records)
                i,j,k=[item[f] for f in ("group","channel","start")]
                w=slice(off+k,off+k+32)
                delta=x[w,j]!=n["x"][n["g"]==i][k:k+32,j]
                item["hits"]=sum((pos[w]|volt[w])[delta]|old)
                rows.append(item)
    df=pd.DataFrame(rows)
    df.to_csv(out/"stress.csv",index=False)
    b=df.groupby(["mode","family","kind","amp"])[["changed","before","hits"]].sum()
    b["recall"]=b.hits/b.changed
    b["previous"]=b.before/b.changed
    b.to_csv(out/"stress_summary.csv")
    print(b.recall.unstack().round(3))


def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            key=f"{mode}_{name}.npz"
            z=np.load(BASE/("final_tail" if name=="block4" else "scores")/key)
            for k,idx in zip(("tr","va","te"),(tr,va,te)):
                np.testing.assert_array_equal(z[k],idx)
            clean=z["clean"]
            ix=np.r_[va,te]
            x=np.vstack([a["x"][ix],n["x"][clean]])
            ids=np.r_[g[ix],n["g"][clean]+len(g)]
            prev=np.load(ROOT/"position"/("repeat" if name.startswith("fresh") else "confirmed")/key)["p"]
            pos,volt=detect(x,ids,z["s"][:len(x)],prev)
            p=prev|pos|volt
            np.savez_compressed(out/key,pos=pos,volt=volt,p=p)
            v,t,c=np.split(p,[len(va),len(ix)])
            for i in np.unique(g[te]):
                k=g[te]==i
                y=a["y"][te][k]
                ctrl=c[n["g"][clean]==i]
                rows.append(dict(mode=mode,split=name,group=i,tp=sum(y&t[k]),pos=sum(y),
                                 fp=sum((y==0)&t[k]),neg=sum(y==0),clean_fp=sum(ctrl),clean_n=len(ctrl)))
    df=pd.DataFrame(rows)
    df.to_csv(out/"cases.csv",index=False)
    report(df,out)
    stress(out)


if __name__=="__main__":
    run(Path(sys.argv[1]))
