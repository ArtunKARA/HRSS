"""Audit saved predictions and estimate paired uncertainty conditional on fitted folds."""
from run import read,normal,MODES,features,np,pd,Path,sys,cutoff,metrics,splits
from stress import select
from augment import impossible


def check(row,y,score,th,e):
    for k,v in metrics(y,score,th,e).items():
        np.testing.assert_allclose(row[k],v,atol=1e-8)


def counts(y,s,g,th,k):
    pred=pd.Series(s>=th).groupby(g).rolling(k,min_periods=k).min().fillna(0).to_numpy().astype(bool)
    return np.array([[sum(pred[g==i] & (y[g==i]==1)),sum(pred[g==i] & (y[g==i]==0)),
                      sum(~pred[g==i] & (y[g==i]==1))] for i in np.unique(g)])


def f1(c):
    return 2*c[...,0]/np.maximum(c.sum(axis=-1)+c[...,0],1)


def audit(root):
    d=pd.read_csv(root/"results/metrics.csv")
    c=pd.read_csv(root/"controls/stress.csv")
    aug=pd.read_csv(root/"augmentation/augmentation.csv")
    assert (len(d),len(c),len(aug))==(70,40,108)
    for mode in MODES:
        a=read(mode)
        n=normal(mode)
        other=read(MODES[1-MODES.index(mode)])
        # Prefix invariance and immunity to edits in held-out normal twins.
        groups=np.arange(10)
        ix=np.flatnonzero(a["g"]==12)
        ref=np.hstack(features(select(a,ix),n,groups))
        n2=select(n,np.arange(len(n["g"])))
        n2["x"][n2["g"]==12]=9999
        np.testing.assert_array_equal(ref[:30],np.hstack(features(select(a,ix[:30]),n2,groups)))
        assert not impossible(ref).any()
        seen=[]
        pairs=[]
        control=[]
        for kind,f,tr,va,te,b in splits(a,other):
            z=np.load(root/f"results/{mode}_{kind}_{f}.npz")
            for key,indices in zip(["train","val","test","reference_groups"],[tr,va,te,np.unique(a["g"][tr])]):
                np.testing.assert_array_equal(z[key],indices)
            assert not set(a["g"][tr])&set(a["g"][va])
            if kind!="transfer":
                assert not set(a["g"][np.r_[tr,va]])&set(b["g"][te])
            y,e,g=b["y"][te],b["e"][te],b["g"][te]
            sub=d.query("mode==@mode and protocol==@kind and fold==@f")
            assert len(sub)==5
            records=[]
            for r in sub.to_dict("records"):
                s=z[r["model"]]
                th=cutoff(a["y"][va],s[:len(va)])
                check(r,y,s[len(va):],th,e)
                if r["model"] in ["raw","full"]:
                    records.append(counts(y,s[len(va):],g,th,1))
                if r["model"]=="full":
                    records.append(counts(y,s[len(va):],g,th,5))
            if kind=="transfer":
                continue
            az=np.load(root/f"augmentation/{mode}_{kind}_{f}.npz")
            for k,v in zip(["train","val","test"],[tr,va,te]):
                np.testing.assert_array_equal(az[k],v)
            runs=aug.query("mode==@mode and protocol==@kind and fold==@f")
            assert len(runs)==9
            for r in runs.to_dict("records"):
                key=r["model"]
                check(r,y,az[key+r["clock"]],cutoff(a["y"][va],az[key+"_val"]),e)
            if kind!="group":
                continue
            seen.extend(te)
            pairs.append(np.stack(records,axis=1))
            cs=np.load(root/f"controls/{mode}_{f}.npz")
            np.testing.assert_array_equal(cs["test"],te)
            np.testing.assert_array_equal(cs["ref"],np.unique(a["g"][tr]))
            for r in c.query("target==@mode and fold==@f").to_dict("records"):
                if r["scenario"]=="clean":
                    cg=n["g"][cs["clean_ix"]]
                    assert set(cg)==set(g)
                    hits=[counts(np.zeros(len(cg)),cs["clean"],cg,r["threshold"],k)[:,1] for k in [1,5]]
                    assert hits[0].sum()==r["fp"]
                    control.append(np.stack(hits,axis=1))
                else:
                    check(r,y,cs[r["scenario"].replace("offset","")],r["threshold"],e)
        np.testing.assert_array_equal(sorted(seen),np.arange(len(a["y"])))
        p=np.concatenate(pairs)
        boot=np.random.default_rng(42).integers(len(p),size=(5000,len(p)))
        scores=f1(p[boot].sum(axis=1))
        print(mode,"pooled F1 raw/full/persistent",f1(p.sum(axis=0)),
              "paired delta CI",np.percentile(scores[:,1]-scores[:,0],[2.5,97.5]),
              "clean cycles flagged single/persistent",(np.concatenate(control)>0).sum(0))
    print("Verified 218 evaluations")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
