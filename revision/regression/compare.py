from pilot import read,normal,plan,metrics,cutoff,MODES,np,pd,ROOT,Path,sys,prior
from sklearn.metrics import mean_absolute_error


def policies(base,old,plain,full,x,g,labels):
    n=len(labels)
    neg=labels==0
    def limit(s,rate):
        return np.nextafter(np.quantile(s[:n][neg],1-rate,method="higher"),np.inf)
    b=base/cutoff(labels,base[:n])
    # Phase proxy: displacement within the last four samples.
    w=x[:,::3].round()
    moving=w!=prior(w,g,4)
    gated=np.zeros_like(full)
    for j in range(6):
        for state in [False,True]:
            ix=moving[:,j]==state
            cal=ix[:n]&neg
            if cal.sum()<300:
                cal=neg
            t=np.nextafter(np.quantile(full[:n,j][cal],1-.01/6,method="higher"),np.inf)
            gated[ix,j]=full[ix,j]/t
    yield "old_fixed",np.maximum(b,old.max(1)/.95)
    yield "new_fixed",np.maximum(b,full.max(1)/.95)
    for name,det in [("old",old),("regression",plain),("new",full)]:
        d=det.max(1)
        yield name+"_split",np.maximum(base/limit(base,.01),d/limit(d,.01))
    yield "phase",np.maximum(base/limit(base,.01),gated.max(1))
    # Each branch has an equal 0.5% validation allowance.
    d=full.max(1)
    yield "strict",np.maximum(base/limit(base,.005),d/limit(d,.005))
    # The previous observation is available now. Reset at every run boundary.
    delayed=prior(d,g)
    delayed[np.r_[True,g[1:]!=g[:-1]]]=0
    # Exploratory confirmation rule. Use two successive samples of the same drive.
    consecutive=np.minimum(full,prior(full,g)).max(1)
    conservative=base/limit(base,.0025)
    yield "confirmed",np.maximum(conservative,consecutive/limit(consecutive,.01))
    yield "priority",np.maximum(conservative,d/limit(d,.01))
    yield "lag",np.maximum(base/limit(base,.01),delayed/limit(delayed,.01))


def run(root,out):
    meta=pd.read_csv(ROOT/"specialists/provenance.csv")
    rows,units,regression=[],[],[]
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        power=meta.query("mode==@mode and kind=='power'").group
        y=a["y"]
        for name,tr,va,te in plan(a):
            part="group" if name.startswith("group") else "ordered"
            key=f"{mode}_{name}.npz"
            data=np.load(root/part/key)
            old=np.load(ROOT/"specialists/extended"/key)
            saved=np.load(ROOT/"specialists"/part/key)
            ctl=np.load(root/"clean"/key)
            clean=ctl["clean"]
            for k,v in zip(["train","val","test"],[tr,va,te]):
                np.testing.assert_array_equal(data[k],v)
                np.testing.assert_array_equal(saved[k],v)
            for z in (data,old):
                np.testing.assert_array_equal(z["clean"],clean)
            np.testing.assert_array_equal(np.sort(np.r_[data["regression"],data["specialist"]]),np.unique(a["g"][tr]))
            ix=np.r_[va,te]
            x=np.vstack([a["x"][ix],n["x"][clean]])
            g=np.r_[a["g"][ix],n["g"][clean]+len(a["g"])]
            test_g=a["g"][te]
            mask=np.isin(test_g,power)
            pred=data["pred"][-len(clean):]
            for j,drive in enumerate(["BLO","BHL","BHR","BRU","HR","HL"]):
                truth=n["x"][clean,j*3+1]
                ref=n["x"][np.isin(n["g"],data["regression"]),j*3+1]
                regression.append(dict(mode=mode,split=name,drive=drive,n=len(clean),
                  mae=mean_absolute_error(truth,pred[:,j]),median_mae=np.abs(truth-np.median(ref)).mean()))
            trace={}
            for policy,s in policies(ctl["scores"],old["scores"],data["plain"],data["full"],x,g,y[va]):
                v,t,c=np.split(s,[len(va),len(ix)])
                trace[policy]=s
                p=t>=1
                clean_flag=c>=1
                fpr=(v[y[va]==0]>=1).mean()
                if policy.endswith("_split") or policy=="lag":
                    assert fpr<=.020001
                if policy=="strict":
                    assert fpr<=.010001
                for i in np.unique(test_g[mask]):
                    k=test_g==i
                    units.append(dict(mode=mode,split=name,policy=policy,group=i,pos=sum(y[te][k]),
                                      tp=sum(y[te][k]&p[k]),fp=sum((y[te][k]==0)&p[k])))
                rows.append(dict(mode=mode,split=name,policy=policy,validation_fpr=fpr,
                        power_tp=sum(p[mask]&y[te][mask]),power_pos=sum(y[te][mask]),
                        power_fp=sum(p[mask]&(y[te][mask]==0)),clean_fp=clean_flag.sum(),clean_n=len(clean),
                        clean_alarm_runs=len(np.unique(n["g"][clean][clean_flag])),
                        **metrics(y[te],t,1,a["e"][te])))
            np.savez_compressed(out/key,**trace)
    d=pd.DataFrame(rows)
    d.to_csv(out/"scores.csv",index=False)
    pd.DataFrame(units).to_csv(out/"runs.csv",index=False)
    pd.DataFrame(regression).to_csv(out/"regression.csv",index=False)
    d["protocol"]=d.split.str.replace("group[0-4]","group",regex=True)
    totals=["fp","tn","power_tp","power_pos","power_fp","clean_fp","clean_n","clean_alarm_runs"]
    z=d.groupby(["mode","protocol","policy"]).agg({**dict.fromkeys(totals,"sum"),"f1":"mean","ap":"mean"})
    z["power_recall"]=z.power_tp/z.power_pos
    z["power_f1"]=2*z.power_tp/(z.power_pos+z.power_tp+z.power_fp)
    z["fpr"]=z.fp/(z.fp+z.tn)
    z.to_csv(out/"summary.csv")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
