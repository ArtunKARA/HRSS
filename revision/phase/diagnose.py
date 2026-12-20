"""Post-hoc recording-format audit. Never use the fractional flag in the primary model."""
from run import MODES,normal,read,np,pd,sys,Path,splits,metrics


def audit(root):
    rows=[]
    for mode in MODES:
        n,a=normal(mode),read(mode)
        assert np.equal(n["x"],n["x"].round()).all()
        other=read(MODES[1-MODES.index(mode)])
        frac=(a["x"]!=a["x"].round()).any(axis=1)
        for kind,f,tr,va,te,_ in splits(a,other):
            if kind=="transfer":
                continue
            z=np.load(root/f"results/{mode}_{kind}_{f}.npz")
            full=z["full"][len(va):]
            d=pd.read_csv(root/"results/metrics.csv")
            th=d.query("mode==@mode and protocol==@kind and fold==@f and model=='full'").threshold.item()
            for part,ix in [("train",tr),("validation",va),("test",te)]:
                y=a["y"][ix]
                p=frac[ix]
                row=dict(mode=mode,protocol=kind,fold=f,part=part,positive=y.sum(),rows=len(ix),
                         fractional=p.sum(),fractional_positive=y[p].sum(),
                         fraction_only_f1=metrics(y,p.astype(float),.5,a["e"][ix])["f1"])
                if part=="test":
                    for flag in [True,False]:
                        mask=(p==flag)&(y==1)
                        row["detected_"+str(flag)]=((full>=th)&mask).sum()
                rows.append(row)
    return pd.DataFrame(rows)


if __name__=="__main__":
    df=audit(Path(sys.argv[1]))
    print(df.query("protocol=='ordered'").to_string(index=False))
    df.to_csv(Path(sys.argv[1])/"format.csv",index=False,mode="x")
