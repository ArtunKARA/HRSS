"""Exploratory representation check. Also test the specialist alone on unseen normal runs."""
from run_power import read,normal,MODES,plan,np,pd,sys,Path,cutoff,metrics,specialist
from check_shift import paired


def run(root,out):
    out.mkdir(exist_ok=False)
    rows=[]
    meta=pd.read_csv(root/"provenance.csv")
    for mode in MODES:
        a,n=read(mode),normal(mode)
        ids=meta.query("mode==@mode and kind=='power'").group
        for name,tr,va,te in plan(a):
            print(mode,name,flush=True)
            key="group" if name.startswith("group") else "ordered"
            data=np.load(root/key/f"{mode}_{name}.npz")
            for ix,k in zip([tr,va,te],["train","val","test"]):
                np.testing.assert_array_equal(ix,data[k])
            g=a["g"]
            groups=np.unique(g[tr])
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            assert not set(groups)&set(n["g"][clean])
            # New ids at each boundary; no history flows across val, test or normal controls.
            merged=dict(x=np.vstack([a["x"][va],a["x"][te],n["x"][clean]]),
                        g=np.r_[g[va],g[te],n["g"][clean]+len(g)])
            scores=specialist(n,groups,merged,np.arange(len(merged["g"])),1,"extended")
            val,s,ctrl=np.split(scores,[len(va),len(va)+len(te)])
            limit=np.quantile(val[a["y"][va]==0],.998,axis=0)
            base=data["base"][len(va):]/cutoff(a["y"][va],data["base"][:len(va)])
            k=np.isin(g[te],ids)
            y=a["y"][te]
            for method,t in [("fixed",np.full(6,.95)),("adaptive",limit)]:
                z=np.maximum(base,(s/t).max(1))
                p=z>=1
                flags=(ctrl/t).max(1)>=1
                rows.append(dict(mode=mode,split=name,model=method,
                                 clean_specialist_fp=int(flags.sum()),clean_n=len(clean),
                                 power_tp=int(sum(y[k]&p[k])),power_pos=int(y[k].sum()),
                                 power_fp=int(sum((y[k]==0)&p[k])),
                                 **metrics(y,z,1,a["e"][te])))
                if name=="block4":
                    print(method,paired(y,base>=1,p,g[te]),flush=True)
            np.savez_compressed(out/f"{mode}_{name}.npz",scores=scores,clean=clean,limits=limit)
            pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
