"""Matched stress test: same clean run, time and drive under every gain, no fitting on controls."""
from pilot import read,normal,plan,MODES,fit,score,np,pd,Path,sys
from stress_power import transforms


def run(root,out):
    rows=[]
    rules=pd.read_csv(root/"validation/scores.csv")
    for mode in MODES:
        a,n=read(mode),normal(mode)
        name,tr,va,te=next(plan(a))
        reg,models,_,_=fit(n,np.unique(a["g"][tr]))
        rule=rules.query("mode==@mode and split=='block4'").iloc[0]
        rng=np.random.default_rng(943)
        for length in (8,24,48):
            windows=[]
            for group in np.unique(a["g"][te]):
                x=n["x"][n["g"]==group].astype(float)
                for drive in range(6):
                    v=x[:,3*drive+1]
                    starts=np.where(np.convolve((np.abs(v)>0).astype(int),np.ones(length),"valid")==length)[0]
                    if len(starts):
                        windows.append((group,drive,x,rng.choice(starts)))
            for gain in (.60,.75,.85,1.,1.15,1.25,1.40):
                # Inputs are sensor histories. No event boundaries are passed as features.
                z=[]; ids=[]
                for j,(_,drive,x,start) in enumerate(windows):
                    u=x.copy()
                    u[start:start+length,drive*3+1]*=gain
                    z.append(u.round())
                    ids.append(np.full(len(u),j))
                g=np.concatenate(ids)
                s=score(np.vstack(z),g,reg,models)[1]
                flags=dict(transforms(s,g))[rule.rule]>=rule.limit
                offset=0
                for group,drive,x,start in windows:
                    hit=np.flatnonzero(flags[offset+start:offset+start+length,drive])
                    rows.append(dict(mode=mode,group=group,drive=drive,start=start,duration=length,
                                     gain=gain,alarms=len(hit),delay=hit[0] if len(hit) else None))
                    offset+=len(x)
    frame=pd.DataFrame(rows)
    assert (frame.groupby(["mode","group","drive","start","duration"]).gain.nunique()==7).all()
    frame.to_csv(out,index=False,mode="x")
    print(frame.groupby(["mode","gain"]).agg({"duration":"sum","alarms":"sum"}))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
