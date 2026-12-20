"""Thresholds are fitted without opening paired audit metadata or using test labels."""
from rail import np,pd,read,normal,plan,MODES,ROOT,Path,sys,prior


def smooth(scores,g,kind):
    last=prior(scores,g)
    if kind=="raw":
        return scores
    if kind=="lag":
        return last
    if kind=="ema":
        return .5*scores+.3*last+.2*prior(scores,g,2)
    if kind=="history":
        # Allow accumulation within the same drive, never across a run boundary.
        return np.maximum(scores,(scores+last+prior(scores,g,2)+prior(scores,g,3))/4)
    raise ValueError(kind)


def upper(samples,rate):
    return np.nextafter(np.quantile(samples,1-rate,method="higher"),np.inf)


def limits(val,negative,cal,rate):
    return max(upper(val[negative],rate),upper(cal,rate))


def run(root,out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            folder="group" if name.startswith("group") else "ordered"
            key=f"{mode}_{name}.npz"
            d=np.load(root/folder/key)
            old=np.load(ROOT/"regression"/folder/key)
            main=np.load(ROOT/"regression/clean"/key)
            for data in (d,old):
                for k,ix in zip(["train","val","test"],[tr,va,te]):
                    np.testing.assert_array_equal(data[k],ix)
            clean,cal=d["clean"],d["cal"]
            np.testing.assert_array_equal(main["clean"],clean)
            np.testing.assert_array_equal(old["clean"],clean)
            score=d["scores"]
            g=np.r_[a["g"][np.r_[va,te]],n["g"][clean]+len(a["g"]),n["g"][cal]+2*len(a["g"])]
            neg=a["y"][va]==0
            base=main["scores"]
            tbase=upper(base[:len(va)][neg],.0015)
            trace={}
            for kind in ("raw","lag","ema","history"):
                z=smooth(score,g,kind)
                for rate in [.003,.006,.009]:
                    cap=limits(z[:len(va)].max(1),neg,z[-len(cal):].max(1),rate)
                    label=kind+str(round(1000*rate))
                    ratio=z[:-len(cal)].max(1)/cap
                    trace[label]=ratio
                    if rate<.009:
                        trace[label+"_joint"]=np.maximum(ratio,base/tbase)
                    rows.append(dict(mode=mode,split=name,policy=label,threshold=cap,base=tbase))
            # Matched operating budget and an ablation using the old specialist.
            alt=old["full"].max(1)
            trace["prior_budget"]=np.maximum(alt/upper(alt[:len(va)][neg],.006),base/tbase)
            trace["previous"]=np.load(ROOT/"regression/validation"/key)["combined"]
            np.savez_compressed(out/key,**trace)
    pd.DataFrame(rows).to_csv(out/"limits.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
