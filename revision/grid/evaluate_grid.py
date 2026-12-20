from policy_grid import *
from joint_metrics import report


def evaluate(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            x,g,s,old,c=load_fold(m,a,n,name,tr,va,te)
            extra,limit=rules(x,g,s,old,c)
            pred=old|extra.any(1)
            np.savez_compressed(out/f"{m}_{name}.npz",limits=limit,extra=extra,p=pred)
            clean=n["g"][np.isin(n["g"],a["g"][te])]
            _,t,ctrl=np.split(pred,[len(va),len(va)+len(te)])
            for i in np.unique(a["g"][te]):
                k=a["g"][te]==i
                y=a["y"][te][k]
                q=ctrl[clean==i]
                rows.append(dict(mode=m,split=name,group=i,tp=sum(y&t[k]),pos=sum(y),
                                 fp=sum((y==0)&t[k]),neg=sum(y==0),clean_fp=sum(q),clean_n=len(q)))
    d=pd.DataFrame(rows)
    d.to_csv(out/"cases.csv",index=False)
    report(d,out)


def stress(out,trial="blind",seed=43317):
    results=out/trial
    results.mkdir(exist_ok=False)
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        test=np.unique(a["g"][te])
        ref=n["x"][np.isin(n["g"],a["g"][tr])]
        d=np.load(out/f"{m}_block4.npz")
        limit=d["limits"]
        ctrl=d["p"][len(va)+len(te):]
        clean_g=n["g"][np.isin(n["g"],test)]
        for part,chunk in enumerate(np.array_split(test,4)):
            x,g,cases=series(n,chunk,ref,seed+part)
            file=np.load(BASE/trial/f"{m}_{part}.npz")
            old=file["old"]
            extra=policy(x,g,evidence(x,g,file["s"]),old,limit)
            pred=extra.any(1)|old
            off=0
            for z,i,j,start in cases:
                before=ctrl[clean_g==i]
                np.testing.assert_array_equal(pred[off:off+start],before[:start])
                w=slice(off+start,off+start+32)
                u=slice(start,start+32)
                mask=z[u,j]!=n["x"][n["g"]==i][u,j]
                rows.append(dict(mode=m,group=i,channel=j,family="voltage" if j%3 else "position",
                                 drive=["BLO","BHL","BHR","BRU","HR","HL"][j//3],
                                 start=start,changed=sum(mask),prior_hits=sum(old[w]&mask),
                                 hits=sum(pred[w]&mask),detected=int(any(pred[w]&mask)),old_detected=int(any(old[w]&mask)),
                                 prior_post=sum(old[off:off+len(z)][start+32:start+44]),
                                 control=sum(before[u]&mask),
                                 post=sum(pred[off:off+len(z)][start+32:start+44]),
                                 post_n=len(pred[off:off+len(z)][start+32:start+44])))
                off+=len(z)
            assert off==len(pred)
    d=pd.DataFrame(rows)
    d.to_csv(results/"trials.csv",mode="x",index=False)
    for keys,key in [(["mode","family"],"stress"),(["mode","family","drive"],"devices")]:
        b=d.groupby(keys)[["changed","hits","prior_hits","control","post","post_n"]].sum()
        b["recall"]=b.hits/b.changed
        b["previous"]=b.prior_hits/b.changed
        b["control_rate"]=b.control/b.changed
        b["after_rate"]=b.post/b.post_n
        b.to_csv(results/(key+".csv"),mode="x")
        if key=="stress":
            print(b.to_string())


if __name__=="__main__":
    out=Path(sys.argv[1])
    if "--stress" in sys.argv:
        stress(out,*((sys.argv[3],int(sys.argv[4])) if len(sys.argv)>3 else ()))
    else:
        evaluate(out)
