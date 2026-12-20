"""Reuse the previous windows exactly, changing one drive per clean replica."""
from rail import fit,drive_features,np,pd,read,normal,plan,MODES,ROOT,Path,sys
from policy import smooth


def run(root,out,extended=False):
    old=pd.read_csv(ROOT/"regression/verified/matched.csv")
    limits=pd.read_csv(root/"policies/limits.csv")
    if extended:
        from gated import evidence
        limits=pd.read_csv(root/"gated/limits.csv")
    records=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        name,tr,va,te=next(plan(a))
        groups=np.unique(a["g"][tr])
        ref,models,r,h=fit(n,groups)
        raw=np.load(root/"ordered"/f"{mode}_{name}.npz")
        np.testing.assert_array_equal(raw["ref"],r)
        np.testing.assert_array_equal(raw["training"],h)
        table=limits.query("mode==@mode and split=='block4'")
        for j in range(6):
            print(mode,j,flush=True)
            unit=old.query("mode==@mode and drive==@j").reset_index(drop=True)
            xx,gg=[],[]
            for i,row in enumerate(unit.itertuples()):
                assert row.group not in groups and row.group in a["g"][te]
                x=n["x"][n["g"]==row.group].astype(float)
                take=slice(row.start,row.start+row.duration)
                assert np.all(x[take,3*j+1]!=0)
                x[take,3*j+1]*=row.gain
                xx.append(x.round())
                gg.append(np.full(len(x),i))
            g=np.concatenate(gg)
            X=drive_features(np.vstack(xx),g,j,ref)
            prob=models[int(j>=4)].predict(X,num_threads=3)
            policies={k:smooth(prob,g,k) for k in ["raw","lag","ema","history"]}
            if extended:
                policies=dict(evidence(prob,g))
            offset=0
            for row,x in zip(unit.itertuples(),xx):
                item=row._asdict()
                del item["Index"]
                take=slice(offset+row.start,offset+row.start+row.duration)
                if row.gain==1:
                    clean=raw["scores"][len(va)+len(te):][:len(raw["clean"])]
                    expected=clean[n["g"][raw["clean"]]==row.group,j]
                    np.testing.assert_allclose(prob[offset:offset+len(x)],expected)
                for policy in table.itertuples():
                    key=policy.policy
                    hits=np.flatnonzero(policies[key[:-1]][take]>=policy.threshold)
                    item[key]=len(hits)
                    item[key+"_delay"]=hits[0] if len(hits) else None
                records.append(item)
                offset+=len(x)
    frame=pd.DataFrame(records)
    assert len(frame)==len(old)
    frame.to_csv(out,index=False,mode="x")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),"--gated" in sys.argv)
