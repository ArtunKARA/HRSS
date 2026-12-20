"""Post-hoc analysis only. No parameters are fitted here."""
from policy_grid import *


def diagnose(out):
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        ref=n["x"][np.isin(n["g"],a["g"][tr])]
        cut=np.load(out/f"{m}_{name}.npz")["limits"]
        for part,chunk in enumerate(np.array_split(np.unique(a["g"][te]),4)):
            x,g,cases=series(n,chunk,ref,690301+part)
            data=np.load(BASE/"replication"/f"{m}_{part}.npz")
            z=evidence(x,g,data["s"])
            old=data["old"]
            pred=old|policy(x,g,z,old,cut).any(1)
            offset=0
            for sample,i,j,start in cases:
                win=slice(offset+start,offset+start+32)
                offset+=len(sample)
                if j%3!=2:
                    continue
                diff=np.abs(x[win,j]-n["x"][n["g"]==i,j][start:start+32])
                miss=(diff>0)&~pred[win]
                d=j//3
                rows.append([m,["BLO","BHL","BHR","BRU","HR","HL"][d],
                             sum(diff>0),sum(miss),sum(miss&(diff==1)),
                             sum(miss&(z[win,1,d]<=cut[1,d]))])
    r=pd.DataFrame(rows,columns=["mode","drive","changed","miss","unit_miss","at_or_below_main_cut"])
    b=r.groupby(["mode","drive"]).sum()
    t=pd.read_csv(out/"replication/devices.csv")
    t=t[t.family=="voltage"].set_index(["mode","drive"]).sort_index()
    np.testing.assert_array_equal(b.miss,t.changed-t.hits)
    b.to_csv(out/"replication/misses.csv",mode="x")
    print(b.groupby(level=0).sum())


if __name__=="__main__":
    diagnose(Path(sys.argv[1]))
