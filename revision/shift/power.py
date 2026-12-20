"""Exploratory per-drive power/voltage consistency using rounded values only."""
from bench import np,pd,read,normal,MODES,plan,design,train,cutoff,metrics,Path,sys


def consistency(x,ref):
    cols=[]
    for i in range(1,18,3):
        p,v=x[:,i:i+2].round().T
        # Empirical typical power and spread at each observed voltage.
        table=pd.DataFrame(ref[:,i:i+2],columns=["p","v"]).groupby("v").p.quantile([.1,.5,.9]).unstack()
        expected=table.reindex(v,method="nearest").values
        dist=np.abs(p-expected[:,1])/np.maximum(5,expected[:,2]-expected[:,0])
        ratio=p/np.maximum(1,v)
        residual=abs(ratio-ratio.round())
        cols.append(np.column_stack([dist,residual,ratio,(p!=0)&(v==0)]))
    q=np.stack(cols,1)
    z=np.hstack([*cols,q.max(1),q[:,:4].max(1)])
    return np.hstack([z,pd.DataFrame(z).rolling(12,min_periods=1).mean().values])


def run(out,which):
    out.mkdir(exist_ok=False)
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in plan(a):
            if not name.startswith(which):
                continue
            print(mode,name,flush=True)
            extra=[]
            groups=np.unique(a["g"][tr])
            for i in np.unique(a["g"]):
                ref=n["x"][np.isin(n["g"],groups[groups!=i])]
                extra.append(consistency(a["x"][a["g"]==i],ref))
            X=np.hstack([*design(a,n,tr),np.vstack(extra)])
            trace=dict(train=tr,val=va,test=te)
            for k in (["LightGBM"] if which=="group" else ["Cat","RF","LightGBM"]):
                s=train(X,a["y"],a["g"],tr,np.r_[va,te],k)
                trace[k]=s
                th=cutoff(a["y"][va],s[:len(va)])
                rows.append(dict(mode=mode,split=name,model=k,
                                 **metrics(a["y"][te],s[len(va):],th,a["e"][te])))
            np.savez_compressed(out/f"{mode}_{name}.npz",**trace)
            pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "block")
