"""Offline paired file audit only. Outputs are never model features or training targets."""
from run_power import read,normal,MODES,np,pd,Path,sys


def diagnose(mode):
    a,n=read(mode),normal(mode)
    columns=pd.read_csv(f"Data/HRSS_normal_{mode}.csv",nrows=0).columns[2:]
    assert np.array_equal(np.unique(a["g"]),np.unique(n["g"]))
    for i in np.unique(a["g"]):
        k=a["g"]==i
        l=n["g"]==i
        x,r=a["x"][k],n["x"][l]
        y=a["y"][k]
        m=min(len(x),len(r))
        diff=x[:m]!=r[:m]
        changed=diff.any(1)
        ids=np.flatnonzero(changed)
        labels=np.flatnonzero(y)
        mismatch=lambda u,v:int((u!=v).sum())
        row=dict(mode=mode,group=i,rows=len(x),reference=len(r),positive=int(y.sum()),
                 time_match=np.array_equal(a["t"][k],n["t"][l]),
                 first_difference=ids[0] if len(ids) else None,
                 first_label=labels[0] if len(labels) else None,
                 onset_delta=labels[0]-ids[0] if len(labels) and len(ids) else None)
        if len(x)!=len(r):
            long,short=(x,r) if len(x)>len(r) else (r,x)
            gap=len(long)-len(short)
            # Verify whether a single contiguous deletion exactly reconstructs the shorter signal.
            pre=np.r_[True,np.logical_and.accumulate((long[:m]==short).all(1))]
            suf=np.r_[np.logical_and.accumulate((long[gap:]==short).all(1)[::-1])[::-1],True]
            starts=np.flatnonzero(pre&suf)
            kind="longer" if len(x)>len(r) else "shorter"
            row.update(kind=kind,exact_edit=bool(len(starts)),length_difference=len(x)-len(r),
                       constant_edit=any((long[j:j+gap]==long[j]).all() for j in starts))
        else:
            cols=np.flatnonzero(diff.any(0))
            row.update(kind="identical" if not len(cols) else "multi" if len(cols)>1 else columns[cols[0]].split("_")[-1],
                       channels="|".join(columns[cols]),changed=int(changed.sum()),
                       mismatch=mismatch(y,changed),lag_mismatch=mismatch(y,np.r_[False,changed[:-1]]))
            if len(cols)==1:
                j=cols[0]
                u,v=r[changed,j],x[changed,j]
                gain=(v@u)/(u@u) if u@u else np.nan
                off=np.mean(v-u)
                fits_gain=np.allclose(u*gain,v,atol=1e-6,rtol=1e-9)
                fits_offset=np.allclose(u+off,v,atol=1e-6,rtol=1e-9)
                row.update(pattern="ambiguous" if fits_gain and fits_offset else "gain" if fits_gain else "offset" if fits_offset else "other",
                           gain=gain if fits_gain else None,offset=off if fits_offset else None)
        yield row


if __name__=="__main__":
    d=pd.DataFrame(row for mode in MODES for row in diagnose(mode))
    d.to_csv(Path(sys.argv[1]),index=False,mode="x")
    for mode in MODES:
        f=d[d["mode"]==mode]
        print(mode,f.onset_delta.value_counts().to_dict())
        print(f.groupby("kind")[["positive","mismatch","lag_mismatch","exact_edit","constant_edit"]].sum().to_string())
        print(f.query("kind=='power'")[["group","pattern","gain","offset","mismatch","lag_mismatch"]].round(3).to_string(index=False))
