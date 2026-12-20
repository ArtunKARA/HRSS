"""Choose a causal power rule on separate normal validation runs. Lock it before test scoring."""
from pilot import read,normal,plan,metrics,MODES,np,pd,ROOT,Path,sys,prior,fit,score


def changes(n,groups,seed):
    rng=np.random.default_rng(seed)
    xs,gs,events=[],[],[]
    for duration in (8,24,48):
        for gain in (.6,.75,.85,1.15,1.25,1.4):
            for j,i in enumerate(groups):
                x=n["x"][n["g"]==i].astype(float)
                drive=(j+seed+int(gain*100)+duration)%6
                power=x[:,3*drive+1]
                # Select active windows for the simulator only.
                starts=np.where(np.convolve((power!=0).astype(int),np.ones(duration),"valid")>=duration*.75)[0]
                if not len(starts):
                    continue
                begin=rng.choice(starts)
                ix=np.arange(begin,begin+duration)
                power[ix]=np.rint(power[ix]*gain)
                gs.append(np.full(len(x),len(events)))
                events.append((i,drive,gain,duration,begin,len(x)))
                xs.append(x)
    return np.vstack(xs),np.concatenate(gs),events


def transforms(z,g):
    # All filters stop at the current observation.
    past=prior(z,g)
    yield "instant",z
    yield "previous",past
    yield "confirm",np.minimum(z,past)
    yield "smooth",(z+2*past+prior(z,g,2))/4
    yield "median",np.median(np.stack([z,past,prior(z,g,2)]),axis=0)


def quantile(z,rate):
    return np.nextafter(np.quantile(z,1-rate,method="higher"),np.inf)


def simulate(n,groups,reg,models,seed):
    x,g,events=changes(n,groups,seed)
    # Compute in whole-run batches to keep peak memory bounded.
    chunks=np.array_split(np.arange(len(events)),20)
    z=np.vstack([score(x[np.isin(g,k)],g[np.isin(g,k)],reg,models)[1] for k in chunks if len(k)])
    offset=0
    ix=[]
    for i,d,gain,duration,begin,size in events:
        ix.append(offset+begin+np.arange(duration))
        offset+=size
    return g,events,np.concatenate(ix),z


def main(root,out):
    out.mkdir(exist_ok=False)
    rows,selection,experiments=[],[],[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            print(mode,name,flush=True)
            key=f"{mode}_{name}.npz"
            part="group" if name.startswith("group") else "ordered"
            raw=np.load(root/part/key)
            base=np.load(root/"clean"/key)["scores"]
            g=a["g"]
            reg,models,r,h=fit(n,np.unique(g[tr]))
            clean=raw["clean"]
            idx=np.r_[va,te]
            ids=np.r_[g[idx],n["g"][clean]+len(g)]
            z=raw["full"]
            val=score(a["x"][va],g[va],reg,models)[1]
            np.testing.assert_allclose(val,z[:len(va)])
            neg=a["y"][va]==0
            base_limit=quantile(base[:len(va)][neg],.0025)
            val_groups=np.unique(g[va])
            cal=np.flatnonzero(np.isin(n["g"],val_groups))
            clean_val=score(n["x"][cal],n["g"][cal],reg,models)[1]
            sg,ev,ix,s=simulate(n,val_groups,reg,models,119)
            choices=[]
            for (kind,x),(_,v),(_,c) in zip(transforms(s,sg),transforms(val,g[va]),transforms(clean_val,n["g"][cal])):
                level=quantile(v.max(1)[neg],.01)
                fpr=(c.max(1)>=level).mean()
                # Reward recognition on the injected drive. Penalize false flags on clean validation.
                drives=np.array([d for _,d,_,length,_,_ in ev for _ in range(length)])
                recall=(x[ix,drives]>=level).mean()
                objective=recall-4*fpr
                choices.append((objective,kind,level))
                selection.append(dict(mode=mode,split=name,rule=kind,level=level,clean_fpr=fpr,
                                      simulated_recall=recall,objective=objective))
            _,chosen,limit=max(choices)
            scaled=dict(transforms(z,ids))[chosen].max(1)/limit
            combined=np.maximum(base/base_limit,scaled)
            v,t,c=np.split(combined,[len(va),len(idx)])
            assert (v[neg]>=1).mean()<=.012501
            rows.append(dict(mode=mode,split=name,rule=chosen,base_limit=base_limit,limit=limit,
                             clean_fp=sum(c>=1),clean_n=len(c),**metrics(a["y"][te],t,1,a["e"][te])))
            np.savez_compressed(out/key,combined=combined)
            if name=="block4":
                # Separate held-out stress test. Never select using these results.
                tg,test_events,ix,scores=simulate(n,np.unique(g[te]),reg,models,503)
                alarms=dict(transforms(scores,tg))[chosen]>=limit
                offset=0
                for i,d,gain,length,begin,size in test_events:
                    hit=np.flatnonzero(alarms[offset+begin:offset+begin+length,d])
                    experiments.append(dict(mode=mode,group=i,drive=d,gain=gain,duration=length,
                                            tp=len(hit),delay=hit[0] if len(hit) else None))
                    offset+=size
            pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)
            pd.DataFrame(selection).to_csv(out/"selection.csv",index=False)
            pd.DataFrame(experiments).to_csv(out/"stress.csv",index=False)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
