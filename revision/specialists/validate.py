"""Validate extended scores and compare policies at the same validation false-positive budget."""
from run_power import read,normal,MODES,plan,np,pd,sys,Path,metrics,cutoff,matrix
from check_shift import paired


def verify(root,dest):
    table=pd.read_csv(root/"extended/scores.csv")
    assert len(table)==32
    meta=pd.read_csv(root/"provenance.csv")
    rows=[]
    ci=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        ids=meta.query("mode==@mode and kind=='power'").group
        for name,tr,va,te in plan(a):
            part="group" if name.startswith("group") else "ordered"
            old=np.load(root/part/f"{mode}_{name}.npz")
            data=np.load(root/"extended"/f"{mode}_{name}.npz")
            np.testing.assert_array_equal(data["clean"],np.flatnonzero(np.isin(n["g"],a["g"][te])))
            np.testing.assert_allclose(matrix(a["x"][te[:30]],a["g"][te[:30]],"extended"),
                                       matrix(a["x"][te],a["g"][te],"extended")[:30])
            val,score,ctrl=np.split(data["scores"],[len(va),len(va)+len(te)])
            assert len(ctrl)==len(data["clean"])
            neg=a["y"][va]==0
            y=a["y"][te]
            g=a["g"][te]
            k=np.isin(g,ids)
            lim=np.quantile(val[neg],.998,axis=0)
            np.testing.assert_allclose(data["limits"],lim)
            base=old["base"]/cutoff(a["y"][va],old["base"][:len(va)])
            specialist=np.vstack([val,score])
            for model,t in [("fixed",np.full(6,.95)),("adaptive",lim)]:
                combined=np.maximum(base,(specialist/t).max(1))
                s=combined[len(va):]
                rec=table.query("mode==@mode and split==@name and model==@model").iloc[0]
                for key,v in metrics(y,s,1,a["e"][te]).items():
                    np.testing.assert_allclose(rec[key],v,atol=1e-9)
                assert rec.power_tp==sum(y[k]&(s[k]>=1))
                assert rec.power_fp==sum((y[k]==0)&(s[k]>=1))
                assert rec.clean_specialist_fp==sum((ctrl/t).max(1)>=1)
                if name=="block4":
                    ci.append(dict(mode=mode,model=model,**paired(y,base[len(va):]>=1,s>=1,g)))
            allocation=[]
            for channel in [old["base"],specialist.max(1)]:
                limit=np.nextafter(np.quantile(channel[:len(va)][neg],.99,method="higher"),np.inf)
                allocation.append(channel/limit)
            for model,z in [("base",old["base"]),("combined",np.maximum(base,specialist.max(1)/.95)),
                            ("split_budget",np.maximum(*allocation))]:
                v,s=np.split(z,[len(va)])
                th=np.nextafter(np.quantile(v[neg],.98,method="higher"),np.inf)
                if model=="split_budget":
                    th=1.
                assert (v[neg]>=th).mean()<=.020001
                rows.append(dict(mode=mode,split=name,model=model,power_tp=sum(y[k]&(s[k]>=th)),
                                 power_pos=sum(y[k]),**metrics(y,s,th,a["e"][te])))
    pd.DataFrame(rows).to_csv(dest/"budget.csv",index=False,mode="x")
    pd.DataFrame(ci).to_csv(dest/"extended_ci.csv",index=False,mode="x")
    print("32 extended evaluations verified, 48 equal-budget comparisons")


if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
