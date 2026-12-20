"""Verify previous decisions, causal behavior and attribution on all saved folds."""
from monitor import *


def run(out):
    results=[]
    rng=np.random.default_rng(207)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        meta=pd.read_csv(ROOT/"specialists/provenance.csv")
        power=meta.query("mode==@mode and kind=='power'").group
        for folder,base,partition in [("confirmed","budget",splits),("repeat","fresh",fresh)]:
            root=ROOT/"position"/folder
            table=pd.read_csv(root/"by_fold.csv").query("mode==@mode").set_index("split")
            for name,tr,va,te in partition(a):
                key=f"{mode}_{name}.npz"
                z=np.load(ROOT/"joint"/base/key)
                r=np.load(root/key)
                clean=z["clean"]
                ix=np.r_[va,te]
                ids=np.r_[a["g"][ix],n["g"][clean]+len(a["g"])]
                x=np.vstack([a["x"][ix],n["x"][clean]])
                e=z["power"][:len(ids)]
                expected=np.column_stack([r["sensor"],r["carry"]])
                for idx in [slice(1),slice(len(va)+17),slice(-2),ids==ids[len(va)],ids==ids[-1]]:
                    np.testing.assert_array_equal(expected[idx],np.column_stack(alerts(x[idx],ids[idx],e[idx],z["limit"])))
                np.testing.assert_array_equal(expected,np.column_stack(alerts(x,ids,e,z["limit"])))
                baseline=z["motion"][:len(ids)]|(e>=z["limit"])
                np.testing.assert_array_equal(r["p"],baseline|expected.any(1))
                y=a["y"][te]
                p=r["p"][len(va):len(ix)]
                row=table.loc[name]
                assert sum(p&y)==row.tp and sum(p&(y==0))==row.fp
                assert sum(r["p"][len(ix):])==row.clean_fp
                assert 100*row.fp<sum(y==0) and 100*row.clean_fp<len(clean)
                if name!="block4":
                    continue
                assert row.f1>.85 and row.power>.8
                mask=np.isin(a["g"][te],power)
                assert sum(mask&p&y)==row.power_tp
                settings={"old":baseline,"sensor":baseline|expected[:,0],
                          "watch":baseline|expected[:,1],"full":r["p"]}
                for label,flags in settings.items():
                    q=flags[len(va):len(ix)]
                    tp=sum(y&q)
                    results.append(dict(mode=mode,rule=label,tp=tp,fp=sum(q&(y==0)),
                                        f1=2*tp/(sum(y)+sum(q)),power=sum(mask&q&y)/sum(mask&y)))
            print(mode,folder,len(table),"verified")
        d=pd.read_csv(ROOT/"position/confirmed/cases.csv").query("mode==@mode and split=='block4'")
        b=d[["tp","pos","fp","neg"]].to_numpy()
        tp,pos,fp,neg=b[rng.integers(len(b),size=(5000,len(b)))].sum(1).T
        print(mode,"tail F1 bootstrap",np.quantile(2*tp/(tp+pos+fp),[.025,.975]))
    df=pd.DataFrame(results)
    print(df)
    df.to_csv(out,index=False,mode="x")


if __name__=="__main__":
    run(Path(sys.argv[1]))
