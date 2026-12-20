from bench import read,normal,MODES,plan,np,pd,sys,Path,cutoff
from check_shift import recount,paired
from power import consistency

root=Path(sys.argv[1])
df=pd.read_csv(root/"power/scores.csv")
assert len(df)==18
rows=[]
for mode in MODES:
    a,n=read(mode),normal(mode)
    for name,tr,va,te in plan(a):
        if not name.startswith("block"):
            continue
        data=np.load(root/"power"/f"{mode}_{name}.npz")
        old=np.load(root/"ordered"/f"{mode}_{name}.npz")
        for key,v in zip(["train","val","test"],[tr,va,te]):
            np.testing.assert_array_equal(data[key],v)
        ref=n["x"][np.isin(n["g"],a["g"][tr])]
        first=a["x"][te[:40]]
        np.testing.assert_allclose(consistency(first,ref)[:20],consistency(first[:20],ref))
        sub=df.query("mode==@mode and split==@name")
        assert len(sub)==3
        for row in sub.to_dict("records"):
            k=row["model"]
            v,s=np.split(data[k],[len(va)])
            th=cutoff(a["y"][va],v)
            recount(row,a["y"][te],a["e"][te],s,th)
            u,p=np.split(old["baseline"],[len(va)])
            rows.append(dict(mode=mode,split=name,model=k,**paired(a["y"][te],p>=cutoff(a["y"][va],u),
                                                                  s>=th,a["g"][te])))
pd.DataFrame(rows).to_csv(root/"report/power_effect.csv",index=False,mode="x")
print("Verified 18 additional power evaluations")
