"""Independent perturbations of held-out normal cycles, with matched controls."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"position"))
from monitor import alerts
import states
from aligned import infer,fit_aligned
from stable import grids,plus
from guarded import detect as extra
from budget import *
from rail import fit as original,plan


def trials(n,groups,scale,rng,support):
    for group in groups:
        x=n["x"][n["g"]==group].astype(float)
        t=n["t"][n["g"]==group]
        for j in range(18):
            if j%3==1:
                continue
            if j%3!=2:
                continue
            start=rng.integers(12,len(t)-44)
            duration=32
            take=slice(start,start+duration)
            changes=np.any(x[take]!=x[start-1:start+duration-1],axis=1)
            innovations=rng.normal(size=duration)
            index=np.maximum.accumulate(np.arange(duration)*changes)
            direction=rng.choice([-1,1])
            for amplitude in (.03,):
                for kind in ("aligned","aligned_grid"):
                    begin=start if kind=="random_start" else start+np.flatnonzero(changes)[0]
                    w=slice(begin,begin+duration)
                    refresh=np.any(x[w]!=x[begin-1:begin+duration-1],axis=1)
                    idx=np.maximum.accumulate(np.arange(duration)*refresh)
                    z=x.copy()
                    z[w,j]+=np.round(innovations[idx]*amplitude*scale[j])
                    if kind=="aligned_grid":
                        values=support[int(j>=12)]
                        v=z[w,j]
                        z[w,j]=values[np.argmin(abs(values[:,None]-v),axis=0)]
                    yield (group,j,begin,duration,amplitude,kind),z,t


def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        name,tr,va,te=next(plan(a))
        groups=np.unique(a["g"][tr])
        ref=np.isin(n["g"],groups)
        test=np.unique(a["g"][te])
        assert not set(groups)&set(test)
        tau=tolerance(n["x"][ref],n["t"][ref],n["g"][ref])
        tree=cKDTree(phase(n["x"][ref],n["t"][ref]))
        scale=np.maximum(1,np.ptp(np.percentile(n["x"][ref],[1,99],axis=0),axis=0))
        models=[original(n,groups),fit(n,groups)]+[fit(n,groups,s,2) for s in SEEDS]
        second=fit_aligned(n,groups)
        support=grids(n["x"][ref])
        specialist=fit_aligned(n,groups,support)
        experts=states.fit(n,groups)
        cached=np.load(ROOT/"joint/budget"/f"{mode}_block4.npz")
        limit=cached["limit"].item()
        clean=cached["clean"]
        controls=(cached["motion"]|(cached["power"]>=limit))[len(va)+len(te):][:len(clean)]
        base=np.load(ROOT/"position/confirmed"/f"{mode}_block4.npz")["p"][len(va)+len(te):]
        def vscore(x,g):
            return infer(x,g,*specialist)[:,0]
        cal=np.flatnonzero(np.isin(n["g"],a["g"][va]))
        vscore_val=vscore(a["x"][va],a["g"][va])
        limit_grid=max(.99,limits(vscore_val,a["y"][va]==0,vscore(n["x"][cal],n["g"][cal]),.001))
        hand=np.load(ROOT/"sync/stable"/f"{mode}_block4.npz")["p"][len(va):]
        upgraded=hand[:len(te)]|(vscore(a["x"][te],a["g"][te])>=limit_grid)
        y=a["y"][te]
        print(mode,"cutoff",limit_grid,"tail FPR",upgraded[y==0].mean(),flush=True)
        np.savez_compressed(out/f"{mode}.npz",te=te,alarm=upgraded,threshold=limit_grid)
        rng=np.random.default_rng(855329+len(groups))
        clean_upgrade=hand[len(te):]|(vscore(n["x"][clean],n["g"][clean])>=limit_grid)
        for part,chunk in enumerate(np.array_split(test,4)):
            cases=list(trials(n,chunk,scale,rng,support))
            x=np.vstack([z for _,z,t in cases])
            ids=np.concatenate([np.full(len(t),i) for i,(_,z,t) in enumerate(cases)])
            times=np.concatenate([t for _,z,t in cases])
            scores=[predict(x,ids,support,m) for support,m,_,_ in models]
            bag=combine(scores[2:],ids).max(1)
            e=confidence((combine(scores[:2],ids).max(1)+bag)/2,bag,ids)
            dist,stall=detect(tree,x,times,ids)
            motion=prior((np.minimum(dist,prior(dist,ids))>100*tau)|stall,ids)
            motion[np.r_[True,ids[1:]!=ids[:-1]]]=False
            old=motion|(e>=limit)
            sensor,carry=alerts(x,ids,e,limit)
            p=old|sensor|carry
            pos,volt=extra(x,ids,states.score(x,ids,*experts),p)
            first=p|pos|volt
            result=first|plus(x,ids,infer(x,ids,*second),first,support)
            clean_pred=np.load(ROOT/"sync/stable"/f"{mode}_block4.npz")["p"][len(va)+len(te):]
            new=result|(vscore(x,ids)>=limit_grid)
            offset=0
            for (group,j,start,length,amp,kind),z,t in cases:
                k=n["g"][clean]==group
                # Check no changes before intervention.
                np.testing.assert_array_equal(p[offset:offset+start],base[k][:start])
                np.testing.assert_array_equal(old[offset:offset+start],controls[k][:start])
                w=slice(offset+start,offset+start+length)
                u=slice(start,start+length)
                np.testing.assert_array_equal(result[offset:offset+start],clean_pred[k][:start])
                np.testing.assert_array_equal(new[offset:offset+start],clean_upgrade[k][:start])
                delta=z[u,j]!=n["x"][clean[k],j][u]
                rows.append(dict(mode=mode,group=group,channel=j,kind=kind,amp=amp,start=start,
                                 family="position" if j%3==0 else "voltage",duration=length,
                                 changed=sum(delta),hits=sum(new[w]&delta),before=sum(result[w]&delta),
                                 control=sum(clean_upgrade[k][u]&delta)))
                offset+=len(z)
    df=pd.DataFrame(rows)
    df.to_csv(out/"cases.csv",index=False)
    b=df.groupby(["mode","family","kind","amp"])[["changed","hits","before","control"]].sum()
    b["recall"]=b.hits/b.changed
    b["old_recall"]=b.before/b.changed
    b["control_rate"]=b.control/b.changed
    b.to_csv(out/"summary.csv")
    print(b[["recall","old_recall","control_rate"]].round(3))


if __name__=="__main__":
    run(Path(sys.argv[1]))
