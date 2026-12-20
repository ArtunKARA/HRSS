"""Sequential evidence rules. Fit cutoffs only on calibration data."""
from rail import np,pd,read,normal,plan,MODES,ROOT,Path,sys,prior
from policy import upper,limits
from measure import measure,summarize


def evidence(z,g):
    # Normalize to preserve score ordering at the high end.
    log=-np.log(np.maximum(1-z,1e-8))
    p=prior(log,g)
    avg=(log+p+prior(log,g,2)+prior(log,g,3))/4
    yield "blend",np.maximum(log,.6*log+.65*avg)
    # A confident recent sample lowers the evidence required to keep a warning active.
    recent=np.maximum.reduce([prior(log,g,j) for j in range(1,6)])
    yield "hold",np.maximum(log,np.minimum(recent,log*2.5))
    yield "accum",.6*log+.25*p+.15*prior(log,g,2)+.2*np.minimum(log,recent)


def general(base,g):
    # Entry requires consecutive strong predictions. Continue while the score remains high.
    onset=np.minimum(base,prior(base,g))
    active=np.zeros(len(g),dtype=bool)
    for i in range(len(g)):
        continuing=i>0 and g[i]==g[i-1] and active[i-1] and base[i]>=.65
        active[i]=onset[i]>=.99 or continuing
    return active


def run(root,out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            part="group" if name.startswith("group") else "ordered"
            key=f"{mode}_{name}.npz"
            d=np.load(root/part/key)
            clean,cal=d["clean"],d["cal"]
            g=np.r_[a["g"][np.r_[va,te]],n["g"][clean]+len(a["g"]),n["g"][cal]+2*len(a["g"])]
            neg=a["y"][va]==0
            base=np.load(ROOT/"regression/clean"/key)["scores"]
            active=general(base,g[:len(base)])
            trace={}
            for kind,z in evidence(d["scores"],g):
                for rate in [.006,.008]:
                    level=limits(z[:len(va)].max(1),neg,z[-len(cal):].max(1),rate)
                    label=kind+str(round(rate*1000))
                    ratio=z[:len(base)].max(1)/level
                    trace[label]=np.maximum(ratio,active.astype(float))
                    rows.append(dict(mode=mode,split=name,policy=label,threshold=level))
            # Compare with a high threshold on the general model, without persistence.
            for kind in ["history6","history9","ema6"]:
                power=np.load(root/"policies"/key)[kind]
                trace[kind+"_gate"]=np.maximum(power,active.astype(float))
                trace[kind+"_high"]=np.maximum(power,base/.99)
            np.savez_compressed(out/key,**trace)
    pd.DataFrame(rows).to_csv(out/"limits.csv",index=False)
    cases=measure(root,out.name)
    cases.to_csv(out/"cases.csv",index=False)
    summarize(cases).to_csv(out/"summary.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
