"""Causal asynchronous sensor updates on top of the frozen joint baseline."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"joint"))
from fresh import fresh
from bag import np,pd,read,normal,prior,splits,ROOT,MODES
from joint_metrics import report


def alerts(x,g,e,limit):
    x=x.round()
    change=x!=prior(x,g)
    single=(change.sum(1)==1)[:,None]&change
    reset=np.r_[True,g[1:]!=g[:-1]]
    # Credit a sample only after observing the change. Allow an intervening
    # synchronous refresh if the suspect channel keeps changing.
    transient=single|(prior(single,g)&change)
    transient=prior(transient,g)&change
    transient[reset]=False
    sensor=transient[:,::3].any(1)|transient[:,2::3].any(1)
    # Watch for independent power transitions. Require further model evidence
    # and do not restart the watch while a warning is already active.
    onset=single[:,1::3].any(1)&(prior(e,g)<limit/2)
    watch=np.logical_or.reduce([prior(onset,g,k) for k in range(1,13)])
    # Two moderate scores within the watch confirm a shift even if
    # individual readings briefly weaken. Stop when a new cycle starts.
    support=watch&(e>=limit/2)
    votes=sum(prior(support.astype(int),g,k) for k in range(6))
    carry=watch&((e>=limit/2)|(votes>=2))
    return sensor,carry


def run(out,parts):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        for name,tr,va,te in parts(a):
            key=f"{mode}_{name}.npz"
            directory="fresh" if name.startswith("fresh") else "budget"
            z=np.load(ROOT/"joint"/directory/key)
            for k,idx in zip(("tr","va","te"),(tr,va,te)):
                np.testing.assert_array_equal(z[k],idx)
            assert not set(g[tr])&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            clean=z["clean"]
            np.testing.assert_array_equal(clean,np.flatnonzero(np.isin(n["g"],g[te])))
            ix=np.r_[va,te]
            ids=np.r_[g[ix],n["g"][clean]+len(g)]
            x=np.vstack([a["x"][ix],n["x"][clean]])
            e=z["power"][:len(ids)]
            baseline=(e>=z["limit"])|z["motion"][:len(ids)]
            sensor,carry=alerts(x,ids,e,z["limit"])
            p=baseline|sensor|carry
            np.savez_compressed(out/key,baseline=baseline,sensor=sensor,carry=carry,p=p)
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


if __name__=="__main__":
    run(Path(sys.argv[1]),fresh if "--fresh" in sys.argv else splits)
