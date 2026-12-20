"""Independent count and split checks for the frozen policy. No estimator fitting."""
from rail import read,normal,plan,MODES,ROOT,np,pd,Path,sys
from sklearn.metrics import confusion_matrix


def causal(scores):
    # Input consists of a single run. Recompute each score from a bounded history.
    l=-np.log(np.maximum(1-scores,1e-8))
    x=np.pad(l,((5,0),(0,0)),mode="edge")
    past=np.lib.stride_tricks.sliding_window_view(x,6,axis=0)
    return (.6*l+.25*past[:,:,-2]+.15*past[:,:,-3]
            +.2*np.minimum(l,past[:,:,:5].max(2)))


def transform(s,g):
    return np.vstack([causal(s[g==i]) for i in np.unique(g)])


def audit(root,out):
    meta=pd.read_csv(ROOT/"specialists/provenance.csv")
    old=pd.read_csv(ROOT/"regression/verified/cases.csv")
    saved=pd.read_csv(root/"locked/summary.csv")
    runs,folds,ci=[],[],[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        old_mode=old[(old["mode"]==mode)&(old.policy=="selected")]
        railmeta=meta[(meta["mode"]==mode)&(meta.kind=="power")].set_index("group")
        seen=[]
        for name,tr,va,te in plan(a):
            family="group" if name.startswith("group") else "ordered"
            key=f"{mode}_{name}.npz"
            raw=np.load(root/family/key)
            main=np.load(ROOT/"regression/clean"/key)
            r,h=raw["ref"],raw["training"]
            assert not set(r)&set(h)
            np.testing.assert_array_equal(np.sort(np.r_[r,h]),np.unique(g[tr]))
            assert not np.isin(g[tr],g[np.r_[va,te]]).any() and not set(g[va])&set(g[te])
            refs=set(map(tuple,n["x"][np.isin(n["g"],g[tr])]))
            assert not any(tuple(x) in refs for x in a["x"][np.r_[va,te]])
            for k,ix in zip(["train","val","test","clean","cal"],[tr,va,te,
                  np.flatnonzero(np.isin(n["g"],g[te])),np.flatnonzero(np.isin(n["g"],g[va]))]):
                np.testing.assert_array_equal(raw[k],ix)
            np.testing.assert_array_equal(raw["clean"],main["clean"])
            if family=="group":
                seen.extend(te)
            else:
                assert tr.max()<va.min() and va.max()<te.min()
            parts=np.split(raw["scores"],np.cumsum([len(va),len(te),len(raw["clean"])]))
            v,t,c,cal=[transform(x,ids) for x,ids in zip(parts,[g[va],g[te],n["g"][raw["clean"]],n["g"][raw["cal"]]])]
            def limit(z):
                scores=np.sort(z.max(1))
                return np.nextafter(scores[int(np.ceil(.992*(len(z)-1)))],np.inf)
            th=max(-np.log(.04),limit(v[a["y"][va]==0]),limit(cal))
            scores=np.maximum(np.vstack([v,t,c]).max(1)/th,main["scores"]/.99)
            np.testing.assert_allclose(scores,np.load(root/"locked"/key)["locked"],rtol=1e-12)
            p=scores[len(va):len(va)+len(te)]>=1
            control=scores[len(va)+len(te):]>=1
            tn,fp,fn,tp=confusion_matrix(a["y"][te],p,labels=[0,1]).ravel()
            folds.append(dict(mode=mode,split=name,tn=tn,fp=fp,fn=fn,tp=tp,fpr=fp/(fp+tn),
                              clean_fp=control.sum(),clean_n=len(control),clean_fpr=control.mean(),
                              f1=2*tp/(2*tp+fp+fn),threshold=th))
            for i in np.unique(g[te]):
                oldrow=old_mode[(old_mode.split==name)&(old_mode.group==i)].iloc[0]
                k=(g[te]==i)&(a["y"][te]==1)
                j=None if i not in railmeta.index else "BLO BHL BHR BRU HR HL".split().index(railmeta.loc[i,"channels"].split("_")[2])
                runs.append(dict(mode=mode,split=name,group=i,drive=oldrow.drive,pos=k.sum(),
                                  old_tp=oldrow.tp,tp=p[k].sum(),
                                  direct_tp=np.nan if j is None else (t[k,j]>=th).sum()))
        np.testing.assert_array_equal(sorted(seen),np.arange(len(g)))
    runs=pd.DataFrame(runs)
    folds=pd.DataFrame(folds)
    for d in [runs,folds]:
        d["protocol"]=d.split.str.replace("group[0-4]","group",regex=True)
    for row in saved.itertuples():
        z=folds[(folds["mode"]==row.mode)&(folds.protocol==row.protocol)]
        assert z.fp.sum()==row.fp and z.clean_fp.sum()==row.clean_fp
        np.testing.assert_allclose(2*z.tp.sum()/(2*z.tp.sum()+z.fp.sum()+z.fn.sum()),row.f1)
        sub=runs[(runs["mode"]==row.mode)&(runs.protocol==row.protocol)]
        for label,part in [("power",sub[sub.drive!="-"]),("rails",sub[sub.drive.isin(["HR","HL"])]),
                           ("HR",sub[sub.drive=="HR"]),("HL",sub[sub.drive=="HL"])]:
            assert part.tp.sum()==getattr(row,label+"_tp")
            if not len(part):
                continue
            ix=np.random.default_rng(42).integers(len(part),size=(5000,len(part)))
            den=part.pos.values[ix].sum(1)
            score=part.tp.values[ix].sum(1)/den
            delta=score-part.old_tp.values[ix].sum(1)/den
            lo,hi=np.quantile(score,[.025,.975])
            dlo,dhi=np.quantile(delta,[.025,.975])
            ci.append(dict(mode=row.mode,protocol=row.protocol,channel=label,n=len(part),
                           tp=part.tp.sum(),direct_tp=part.direct_tp.sum(),old_tp=part.old_tp.sum(),
                           positive=part.pos.sum(),recall=part.tp.sum()/part.pos.sum(),
                           lo=lo,hi=hi,delta_low=dlo,delta_high=dhi))
    tables=[]
    for src,field in [("gated/matched.csv","accum8"),("locked/challenge.csv","alarms")]:
        df=pd.read_csv(root/src)
        assert (df.groupby(["mode","group","drive","start","duration"]).gain.nunique()==7).all()
        for mode in MODES:
            threshold=pd.read_csv(root/"locked/limits.csv").query("mode==@mode and split=='block4'").threshold.item()
            if field=="accum8":
                oldth=pd.read_csv(root/"gated/limits.csv").query("mode==@mode and split=='block4' and policy=='accum8'").threshold.item()
                assert oldth==threshold
            for label,channels in [("all",range(6)),("HR",[4]),("HL",[5]),("rails",[4,5])]:
                d=df[(df["mode"]==mode)&df.drive.isin(channels)]
                for gain in ["changed",*sorted(d.gain.unique())]:
                    trial=d[d.gain!=1] if gain=="changed" else d[d.gain==gain]
                    tables.append(dict(source=src,mode=mode,channel=label,gain=gain,n=len(trial),
                        hits=trial[field].sum(),total=trial.duration.sum(),rate=trial[field].sum()/trial.duration.sum()))
    out.mkdir(exist_ok=False)
    for key,table in [("folds",folds),("runs",runs),("intervals",pd.DataFrame(ci)),("stress",pd.DataFrame(tables))]:
        table.to_csv(out/(key+".csv"),index=False)
    print("All 16 splits, alarm scores, pooled metrics and paired grids checked.")


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
