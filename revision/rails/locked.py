"""Exploratory policy frozen before the second stress grid. No test-label inputs."""
from rail import np,pd,read,normal,plan,MODES,ROOT,Path,sys,prior
from gated import evidence
from policy import limits
from measure import measure,summarize


def evidence_limit(val,neg,cal):
    return max(-np.log(.04),limits(val.max(1),neg,cal.max(1),.008))


def predict(power,base,g,threshold):
    accum=dict(evidence(power,g))["accum"]
    assert len(base)==len(g)
    # No prolonged alarm state after an isolated high backbone score.
    return np.maximum(accum.max(1)/threshold,base/.99)


def run(root,out):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            key=f"{mode}_{name}.npz"
            d=np.load(root/("group" if name.startswith("group") else "ordered")/key)
            base=np.load(ROOT/"regression/clean"/key)["scores"]
            val,test,ctrl,cal=np.split(d["scores"],np.cumsum([len(va),len(te),len(d["clean"])]))
            v=dict(evidence(val,a["g"][va]))["accum"]
            c=dict(evidence(cal,n["g"][d["cal"]]))["accum"]
            threshold=evidence_limit(v,a["y"][va]==0,c)
            ids=np.r_[a["g"][np.r_[va,te]],n["g"][d["clean"]]+len(a["g"])]
            s=predict(np.vstack([val,test,ctrl]),base,ids,threshold)
            np.savez_compressed(out/key,locked=s)
            rows.append(dict(mode=mode,split=name,threshold=threshold,
                             val_fpr=(s[:len(va)][a["y"][va]==0]>=1).mean()))
    pd.DataFrame(rows).to_csv(out/"limits.csv",index=False)
    cases=measure(root,out.name)
    cases.to_csv(out/"cases.csv",index=False)
    summarize(cases).to_csv(out/"summary.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
