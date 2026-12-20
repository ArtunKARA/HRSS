"""Offline subgroup analysis. Paired reference metadata only enters after predictions."""
from run_power import read,normal,plan,MODES,metrics,cutoff,np,pd,Path,sys,backbone,matrix
from check_shift import paired


def previous(z,g):
    return np.where(np.r_[True,g[1:]!=g[:-1]],0,np.r_[0,z[:-1]])


def evaluate(root,out):
    meta=pd.read_csv(root/"provenance.csv")
    detail=[]
    intervals=[]
    cases=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g,y=a["g"],a["y"]
        power_ids=meta.query("mode==@mode and kind=='power'").group
        collected=[]
        for name,tr,va,te in plan(a):
            part="group" if name.startswith("group") else "ordered"
            z=np.load(root/part/f"{mode}_{name}.npz")
            for key,ix in zip(["train","val","test"],[tr,va,te]):
                np.testing.assert_array_equal(z[key],ix)
            assert not set(g[tr])&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            ref=set(map(tuple,n["x"][np.isin(n["g"],g[tr])]))
            assert not any(tuple(r) in ref for r in a["x"][np.r_[va,te]])
            idx=np.r_[va,te]
            # Predictions are made by cycle, with no future or inter-cycle window.
            for digital in [True,False]:
                prefix=matrix(a["x"][idx[:30]],g[idx[:30]],digital)
                np.testing.assert_allclose(prefix,matrix(a["x"][idx],g[idx],digital)[:30])
            np.testing.assert_array_equal(z["base"],backbone(mode,name,tr,va,te,"LightGBM"))
            scores=pd.read_csv(root/part/"scores.csv")
            sub=scores.query("mode==@mode and split==@name")
            assert len(sub)==15
            for row in sub.to_dict("records"):
                key=row["model"]
                val,s=np.split(z[key],[len(va)])
                th=1 if key.startswith("plus_") or key.endswith("_adaptive") or key=="all" else cutoff(y[va],val)
                for k,v in metrics(y[te],s,th,a["e"][te]).items():
                    np.testing.assert_allclose(row[k],v,atol=1e-8)
            base=z["base"]/cutoff(y[va],z["base"][:len(va)])
            raw=z["power_drive"]
            limit=np.quantile(raw[:len(va)][y[va]==0],.998,axis=0)
            adaptive=(raw/np.maximum(limit,1e-6)).max(1)
            np.testing.assert_allclose(adaptive,z["power_adaptive"])
            prev=previous(z["power"],g[idx])
            models={"base":base,"fixed":z["plus_power"],"adaptive":z["plus_power_adaptive"],
                    "without_quantization":z["plus_continuous"],"all":z["all"],
                    "lag":np.maximum(base,prev/.95),
                    "lag_adaptive":np.maximum(base,previous(adaptive,g[idx]))}
            # Within each drive, a first exceedance must be strong; a repeat can be weaker.
            persistent=np.minimum(prev,previous(prev,g[idx]))
            models["persistent"]=np.maximum(base,np.maximum(prev/.985,persistent/.90))
            np.testing.assert_allclose(models["fixed"],np.maximum(base,raw.max(1)/.95))
            test_power=np.isin(g[te],power_ids)
            flags={}
            for key,both in models.items():
                s=both[len(va):]
                p=s>=1
                flags[key]=p
                result=metrics(y[te],s,1,a["e"][te])
                k=test_power
                hits=sum(np.any(p[(g[te]==i)&(y[te]==1)]) for i in np.unique(g[te][k]))
                detail.append(dict(mode=mode,split=name,model=key,**result,
                                   power_tp=int(sum(p[k]&y[te][k])),power_pos=int(sum(y[te][k])),
                                   power_fp=int(sum(p[k]&(y[te][k]==0))),power_hits=hits,
                                   power_runs=len(np.unique(g[te][k]))))
                if name=="block4":
                    for i in np.unique(g[te][k]):
                        mask=g[te]==i
                        cases.append(dict(mode=mode,model=key,group=i,positive=sum(y[te][mask]),
                                          tp=sum(p[mask]&y[te][mask]),fp=sum(p[mask]&(y[te][mask]==0))))
            if part=="group":
                collected.append((te,flags))
            if name=="block4":
                for key in ["fixed","adaptive","lag","persistent"]:
                    intervals.append(dict(mode=mode,split=name,model=key,
                                          **paired(y[te],flags["base"],flags[key],g[te])))
        ix=np.concatenate([i for i,_ in collected])
        np.testing.assert_array_equal(np.sort(ix),np.arange(len(g)))
        for key in ["fixed","adaptive","lag","persistent"]:
            b,p=[np.concatenate([s[k] for _,s in collected]) for k in ["base",key]]
            intervals.append(dict(mode=mode,split="group",model=key,**paired(y[ix],b,p,g[ix])))
    d=pd.DataFrame(detail)
    d["protocol"]=d.split.str.replace("group[0-4]","group",regex=True)
    summary=d.groupby(["mode","protocol","model"]).agg(
        f1=("f1","mean"),ap=("ap","mean"),fpr=("fpr","mean"),fp=("fp","sum"),
        power_tp=("power_tp","sum"),power_pos=("power_pos","sum"),power_fp=("power_fp","sum"),
        hits=("power_hits","sum"),runs=("power_runs","sum"))
    summary["power_recall"]=summary.power_tp/summary.power_pos
    summary["power_f1"]=2*summary.power_tp/(summary.power_tp+summary.power_pos+summary.power_fp)
    out.mkdir(exist_ok=False)
    summary.to_csv(out/"summary.csv")
    d.to_csv(out/"folds.csv",index=False)
    pd.DataFrame(intervals).to_csv(out/"paired.csv",index=False)
    pd.DataFrame(cases).to_csv(out/"power_runs.csv",index=False)
    print("Verified 240 model evaluations. Recomputed 128 policy evaluations.")


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
