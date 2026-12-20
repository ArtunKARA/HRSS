"""Cache unscored, fixed-seed final-segment interventions and original baseline."""
import score_runs
from monitor import alerts
import states
from aligned import infer,fit_aligned
from stable import grids,plus
from guarded import detect as extra
from budget import *
from rail import fit as original,plan


def run(out,seed):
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
        experts=states.fit(n,groups)
        cached=np.load(ROOT/"joint/budget"/f"{mode}_block4.npz")
        limit=cached["limit"].item()
        clean=cached["clean"]
        controls=(cached["motion"]|(cached["power"]>=limit))[len(va)+len(te):][:len(clean)]
        base=np.load(ROOT/"position/confirmed"/f"{mode}_block4.npz")["p"][len(va)+len(te):]
        pair=score_runs.train(n,groups)
        for part,chunk in enumerate(np.array_split(test,4)):
            x,ids,cases=score_runs.series(n,chunk,n["x"][ref],seed+part)
            times=np.concatenate([n["t"][n["g"]==i] for z,i,j,start in cases])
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
            data=score_runs.predict(x,ids,pair)
            off=0
            for z,i,j,start in cases:
                k=n["g"][clean]==i
                np.testing.assert_array_equal(result[off:off+start],clean_pred[k][:start])
                off+=len(z)
            np.savez_compressed(out/f"{mode}_{part}.npz",s=data.astype('float32'),old=result)
            print(mode,part,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))
