"""Read-only validation and post-hoc comparisons. No paired test references enter bench.py."""
from bench import read,normal,MODES,metrics,cutoff,plan,np,pd,Path,sys,design
from speed import probe


def recount(row,y,e,s,threshold):
    for k,v in metrics(y,s,threshold,e).items():
        np.testing.assert_allclose(row[k],v,atol=1e-9)


def paired(y,p,q,groups):
    # Fixed out-of-fold predictions, paired cluster resampling.
    def parts(flag):
        return np.array([[sum(flag[groups==g]&y[groups==g]),sum(flag[groups==g]),sum(y[groups==g])]
                         for g in np.unique(groups)])
    def f1(c):
        return 2*c[...,0]/np.maximum(c[...,1]+c[...,2],1)
    z=np.stack([parts(p),parts(q)],axis=1)
    draw=np.random.default_rng(42).integers(len(z),size=(5000,len(z)))
    scores=f1(z[draw].sum(1))
    delta=scores[:,1]-scores[:,0]
    lo,hi=np.quantile(delta,[.025,.975])
    first,second=f1(z.sum(0))
    return dict(baseline=first,expanded=second,delta=second-first,low=lo,high=hi)


def audit(root,out):
    d=pd.concat([pd.read_csv(root/k/"scores.csv") for k in ["ordered","group"]])
    stress=pd.read_csv(root/"speed/scores.csv")
    assert len(d)==128 and len(stress)==180
    names=pd.read_csv("Data/HRSS_anomalous_standard.csv",nrows=0).columns[2:]
    from balance import weights
    bal=pd.read_csv(root/"balance/scores.csv")
    assert len(bal)==12
    rows,ci=[],[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g,y=a["g"],a["y"]
        oof=[]
        for name,tr,va,te in plan(a):
            family="ordered" if name.startswith("block") else "group"
            z=np.load(root/family/f"{mode}_{name}.npz")
            for k,v in zip(["train","val","test"],[tr,va,te]):
                np.testing.assert_array_equal(z[k],v)
            assert not set(g[tr])&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            if family=="ordered":
                assert max(tr)<min(va) and max(va)<min(te)
            ref=set(map(tuple,n["x"][np.isin(n["g"],g[tr])]))
            assert not any(tuple(x) in ref for x in a["x"][np.r_[va,te]])
            sub=d.query("mode==@mode and split==@name")
            assert len(sub)==8
            flags={}
            for row in sub.to_dict("records"):
                k=row["model"]
                v,s=np.split(z[k],[len(va)])
                th=cutoff(y[va],v)
                recount(row,y[te],a["e"][te],s,th)
                flags[k]=s>=th
            if family=="group":
                oof.append((te,flags))
            for k in ["Cat","RF","LightGBM","mean"]:
                ci.append(dict(mode=mode,split=name,model=k,**paired(y[te],flags["baseline"],flags[k],g[te])))
            if family=="ordered":
                bz=np.load(root/"balance"/f"{mode}_{name}.npz")
                np.testing.assert_allclose(weights(a,n,tr),bz["weights"])
                for row in bal.query("mode==@mode and split==@name").to_dict("records"):
                    k=row["model"]
                    v,s=np.split(bz[k],[len(va)])
                    th=cutoff(y[va],v)
                    recount(row,y[te],a["e"][te],s,th)
                    flags["weighted_"+k]=s>=th
                    ci.append(dict(mode=mode,split=name,model="weighted_"+k,
                              **paired(y[te],flags["baseline"],flags["weighted_"+k],g[te])))
            if name in ("block2","block3"):
                continue
            old="ordered_0" if family=="ordered" else "group_"+name[-1]
            before=np.load(root.parent/"phase/results"/f"{mode}_{old}.npz")
            np.testing.assert_allclose(before["full"],z["baseline"],atol=1e-8)
            speed=np.load(root/"speed"/f"{mode}_{name}.npz")
            for key,v in zip(["train","val","test"],[tr,va,te]):
                np.testing.assert_array_equal(speed[key],v)
            assert set(n["g"][speed["clean"]])==set(g[te])
            for key,method in [("fixed","baseline"),("adaptive","Cat")]:
                np.testing.assert_allclose(np.r_[speed[key+"_val"],speed[key+"_nominal"]],z[method],atol=1e-8)
            for row in stress.query("mode==@mode and split==@name").to_dict("records"):
                k=row["model"]
                th=cutoff(y[va],speed[k+"_val"])
                s=speed[k+"_"+row["case"]]
                if row["case"]=="normal":
                    assert sum(s>=th)==row["fp"] and sum(s<th)==row["tn"]
                else:
                    recount(row,y[te],a["e"][te],s,th)
            if name!="block4":
                continue
            # Alter normal twins and remove the future, then repeat a prefix.
            cache={}
            full=np.hstack(design(a,n,tr,cache))
            idx=te[:30]
            n["x"][n["g"]==g[idx[0]]]+=999
            prefix=probe(a["x"][idx],a["t"][idx],g[idx],n,np.unique(g[tr]),cache)
            np.testing.assert_allclose(prefix,full[idx])
            n=normal(mode)
            for part,ix in [("train",tr),("validation",va),("tail",te)]:
                for i in np.unique(g[ix]):
                    sel=g==i
                    twin=n["g"]==i
                    x=a["x"][sel]
                    same=len(x)==sum(twin)
                    channels=np.where((x!=n["x"][twin]).any(0))[0] if same else []
                    typ=("length" if not same else ["identical","single","multi"][min(len(channels),2)])
                    row=dict(mode=mode,part=part,group=i,kind=typ,rows=len(x),positive=y[sel].sum(),
                             same_time=same and np.array_equal(a["t"][sel],n["t"][twin]),
                             normal_rows=int(sum(twin)),channels="|".join(names[channels]),
                             fractional_positive=((x!=x.round()).any(1)&(y[sel]==1)).sum())
                    if part=="tail":
                        for k,p in flags.items():
                            pred=p[g[te]==i]
                            row[k+"_tp"]=sum(pred&y[sel])
                            row[k+"_fp"]=sum(pred&(y[sel]==0))
                    rows.append(row)
        all_ix=np.concatenate([ix for ix,_ in oof])
        np.testing.assert_array_equal(np.sort(all_ix),np.arange(len(g)))
        for k in ["Cat","RF","LightGBM","mean"]:
            p,q=[np.concatenate([flags[m] for _,flags in oof]) for m in ["baseline",k]]
            ci.append(dict(mode=mode,split="pooled",model=k,**paired(y[all_ix],p,q,g[all_ix])))
    out.mkdir(exist_ok=False)
    pd.DataFrame(rows).to_csv(out/"cycles.csv",index=False)
    pd.DataFrame(ci).to_csv(out/"paired.csv",index=False)
    d["protocol"]=d.split.str.replace("group[0-4]","group",regex=True)
    stress["protocol"]=stress.split.str.replace("group[0-4]","group",regex=True)
    for frame,keys,file in [(d,["mode","protocol","model"],"models"),(stress,["mode","protocol","case","model"],"clock")]:
        summary=frame.groupby(keys).agg(n=("f1","size"),f1=("f1","mean"),sd=("f1","std"),
          ap=("ap","mean"),recall=("recall","mean"),precision=("precision","mean"),fpr=("fpr","mean"))
        summary.to_csv(out/(file+".csv"))
    print("Verified 128 model, 12 balance and 180 stress evaluations")


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
