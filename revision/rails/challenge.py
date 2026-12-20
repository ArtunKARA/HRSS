"""Supplementary paired perturbations on the same held-out runs, not new acquisitions."""
from rail import fit,drive_features,np,pd,read,normal,plan,MODES,Path,sys
from gated import evidence


def run(root):
    rows=[]
    table=pd.read_csv(root/"locked/limits.csv")
    for mode in MODES:
        a,n=read(mode),normal(mode)
        name,tr,va,te=next(plan(a))
        threshold=table.query("mode==@mode and split=='block4'").threshold.item()
        ref,models,_,_=fit(n,np.unique(a["g"][tr]))
        rng=np.random.default_rng(13491)
        for j in range(6):
            sequences,ids,settings=[],[],[]
            for i in np.unique(a["g"][te]):
                x=n["x"][n["g"]==i].astype(float)
                for length in [12,20,36]:
                    p=x[:,3*j+1]
                    starts=np.flatnonzero(np.convolve((p!=0).astype(int),np.ones(length),"valid")==length)
                    if not len(starts):
                        continue
                    begin=rng.choice(starts)
                    for gain in [.65,.78,.88,1.,1.12,1.22,1.35]:
                        z=x.copy()
                        z[begin:begin+length,3*j+1]*=gain
                        ids.append(np.full(len(z),len(settings)))
                        sequences.append(z.round())
                        settings.append((i,begin,length,gain))
            g=np.concatenate(ids)
            prob=models[int(j>=4)].predict(drive_features(np.vstack(sequences),g,j,ref),num_threads=3)
            pred=dict(evidence(prob,g))["accum"]>=threshold
            offset=0
            for (i,start,duration,gain),x in zip(settings,sequences):
                hit=np.flatnonzero(pred[offset+start:offset+start+duration])
                rows.append(dict(mode=mode,group=i,drive=j,start=start,duration=duration,
                                 gain=gain,alarms=len(hit),delay=hit[0] if len(hit) else None))
                offset+=len(x)
    pd.DataFrame(rows).to_csv(root/"locked/challenge.csv",index=False,mode="x")


if __name__=="__main__":
    run(Path(sys.argv[1]))
