"""Paired annotations are joined only after inference."""
from rail import np,pd,read,normal,plan,MODES,ROOT,Path,sys


def measure(root,folder):
    meta=pd.read_csv(ROOT/"specialists/provenance.csv")
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        drives=meta.query("mode==@mode and kind=='power'").set_index("group").channels
        for name,tr,va,te in plan(a):
            d=np.load(root/folder/f"{mode}_{name}.npz")
            for policy,s in d.items():
                _,t,c=np.split(s,[len(va),len(va)+len(te)])
                clean=n["g"][np.isin(n["g"],np.unique(a["g"][te]))]
                assert len(clean)==len(c)
                for i in np.unique(a["g"][te]):
                    k=a["g"][te]==i
                    y=a["y"][te][k]
                    p=t[k]>=1
                    rows.append(dict(mode=mode,split=name,policy=policy,group=i,
                        drive=drives[i].split("_")[2] if i in drives.index else "-",
                        pos=sum(y),neg=len(y)-sum(y),tp=sum(p&y),fp=sum(p&(y==0)),
                        clean_fp=sum(c[clean==i]>=1),clean_n=sum(clean==i)))
    return pd.DataFrame(rows)


def summarize(df):
    df["protocol"]=df.split.str.replace("group[0-4]","group",regex=True)
    rows=[]
    for (mode,key,model),x in df.groupby(["mode","protocol","policy"]):
        rec=dict(mode=mode,protocol=key,policy=model,fp=x.fp.sum(),neg=x.neg.sum(),
                 clean_fp=x.clean_fp.sum(),clean_n=x.clean_n.sum(),clean_runs=sum(x.clean_fp>0),
                 fpr=x.fp.sum()/x.neg.sum(),clean_fpr=x.clean_fp.sum()/x.clean_n.sum(),
                 f1=2*x.tp.sum()/(x.tp.sum()+x.pos.sum()+x.fp.sum()))
        for label,sub in [("power",x[x.drive!="-"]),("rails",x[x.drive.isin(["HR","HL"])]),
                          ("HR",x[x.drive=="HR"]),("HL",x[x.drive=="HL"])]:
            pos=sub.pos.sum()
            rec[label+"_tp"]=sub.tp.sum()
            rec[label+"_pos"]=pos
            rec[label]=sub.tp.sum()/pos if pos else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


if __name__=="__main__":
    root=Path(sys.argv[1])
    df=measure(root,sys.argv[2])
    out=root/sys.argv[2]
    df.to_csv(out/"cases.csv",index=False,mode="x")
    summarize(df).to_csv(out/"summary.csv",index=False,mode="x")
