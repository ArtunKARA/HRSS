"""Recalculate fold metrics and count only labels on isolated-power runs for recall."""
from pilot import read,normal,plan,metrics,MODES,np,pd,ROOT,Path,sys
from stress_power import transforms,quantile
from compare import policies


def check(root,out):
    cases,summary,intervals=[],[],[]
    meta=pd.read_csv(ROOT/"specialists/provenance.csv")
    original=pd.read_csv(ROOT/"specialists/extended/scores.csv")
    old_budget=pd.read_csv(ROOT/"specialists/calibration/budget.csv")
    candidates=pd.read_csv(root/"validation/selection.csv")
    validation=pd.read_csv(root/"validation/scores.csv")
    fixed=pd.read_csv(root/"results/scores.csv")
    assert len(validation)==16 and len(fixed)==160 and len(candidates)==80
    for mode in MODES:
        a,n=read(mode),normal(mode)
        y,g=a["y"],a["g"]
        power=meta.query("mode==@mode and kind=='power'").set_index("group")
        seen=[]
        for name,tr,va,te in plan(a):
            key=f"{mode}_{name}.npz"
            part="group" if name.startswith("group") else "ordered"
            if part=="group":
                seen.extend(te)
            raw=np.load(root/part/key)
            base=np.load(root/"clean"/key)["scores"]
            normal_ix=raw["clean"]
            idx=np.r_[va,te]
            ids=np.r_[g[idx],n["g"][normal_ix]+len(g)]
            clean_groups=n["g"][normal_ix]
            assert set(clean_groups)==set(g[te])
            assert not np.isin(g[tr],g[idx]).any() and not np.isin(g[te],g[va]).any()
            assert not set(raw["regression"])&set(raw["specialist"])
            selected=validation.query("mode==@mode and split==@name").iloc[0]
            choice=candidates.query("mode==@mode and split==@name").sort_values("objective",ascending=False).iloc[0]
            assert choice.rule==selected.rule
            vneg=y[va]==0
            t=quantile(base[:len(va)][vneg],.0025)
            f=dict(transforms(raw["full"],ids))[choice.rule].max(1)
            h=quantile(f[:len(va)][vneg],.01)
            np.testing.assert_allclose([t,h],[selected.base_limit,selected.limit])
            old=np.load(ROOT/"specialists/extended"/key)["scores"]
            methods=dict(policies(base,old,raw["plain"],raw["full"],
                                  np.vstack([a["x"][idx],n["x"][normal_ix]]),ids,y[va]))
            methods["selected"]=np.maximum(base/t,f/h)
            saved=np.load(root/"results"/key)
            for method,s in methods.items():
                if method=="selected":
                    row=selected
                    target=np.load(root/"validation"/key)["combined"]
                else:
                    row=fixed.query("mode==@mode and split==@name and policy==@method").iloc[0]
                    target=saved[method]
                np.testing.assert_allclose(s,target,atol=1e-10)
                v,z,c=np.split(s,[len(va),len(idx)])
                flags=z>=1
                for k,val in metrics(y[te],z,1,a["e"][te]).items():
                    np.testing.assert_allclose(row[k],val,atol=1e-9)
                assert sum(c>=1)==row.clean_fp
                if method in ["old_fixed","old_split"]:
                    df=original if method=="old_fixed" else old_budget
                    model="fixed" if method=="old_fixed" else "split_budget"
                    historic=df.query("mode==@mode and split==@name and model==@model").iloc[0]
                    np.testing.assert_allclose(historic.f1,row.f1)
                    assert historic.fp==row.fp
                for i in np.unique(g[te]):
                    mask=g[te]==i
                    is_power=i in power.index
                    truth=y[te][mask]==1
                    pred=flags[mask]
                    cases.append(dict(mode=mode,split=name,policy=method,group=i,
                                     drive=power.loc[i,"channels"].split("_")[2] if is_power else "-",
                                     positive=sum(truth),tp=sum(truth&pred),fp=sum(~truth&pred),
                                     clean_fp=sum((c>=1)&(clean_groups==i))))
        np.testing.assert_array_equal(sorted(seen),np.arange(len(y)))
    df=pd.DataFrame(cases)
    df["protocol"]=df.split.str.replace("group[0-4]","group",regex=True)
    for (mode,protocol,policy),r in df.groupby(["mode","protocol","policy"]):
        p=r[r.drive!="-"]
        total=p.positive.sum()
        recall=p.tp.sum()/total if total else np.nan
        summary.append(dict(mode=mode,protocol=protocol,policy=policy,power_tp=p.tp.sum(),power_total=total,
                            recall=recall,runs_hit=(p.tp>0).sum(),runs=len(p),fp=r.fp.sum(),
                            clean_fp=r.clean_fp.sum(),clean_runs=(r.clean_fp>0).sum(),
                            pooled_f1=2*r.tp.sum()/(r.positive.sum()+r.tp.sum()+r.fp.sum())))
        if total and policy in ["selected","new_split","confirmed","old_split","old_fixed","strict"]:
            boot=np.random.default_rng(42).integers(len(p),size=(5000,len(p)))
            rate=p.tp.values[boot].sum(1)/p.positive.values[boot].sum(1)
            lo,hi=np.quantile(rate,[.025,.975])
            intervals.append(dict(mode=mode,protocol=protocol,policy=policy,recall=recall,lo=lo,hi=hi))
    out.mkdir(exist_ok=False)
    df.to_csv(out/"cases.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    pd.DataFrame(intervals).to_csv(out/"intervals.csv",index=False)
    print("Verified 176 policy evaluations and replayed both previous policies.")


if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
