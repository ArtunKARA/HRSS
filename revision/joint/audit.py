"""Replay both historical grids, and audit a second grouped partition."""
from joint import *
from rail import fit,drive_features,predict
from recovery import fit as recover
from sklearn.model_selection import GroupKFold


def replay(out):
    records=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        name,tr,va,te=next(plan(a))
        groups=np.unique(a["g"][tr])
        ref,m,r,h=fit(n,groups)
        _,m2,r2,h2=recover(n,groups)
        np.testing.assert_array_equal(r,r2)
        np.testing.assert_array_equal(h,h2)
        limit=pd.read_csv(out/"limits.csv").query("mode==@mode and split=='block4'").threshold.item()
        for grid,file in enumerate(["regression/verified/matched.csv","rails/locked/challenge.csv"],1):
            for j,df in pd.read_csv(ROOT/file).query("mode==@mode").groupby("drive"):
                seq,ids=[],[]
                for k,row in enumerate(df.itertuples()):
                    assert row.group in a["g"][te] and row.group not in groups
                    x=n["x"][n["g"]==row.group].astype(float)
                    take=slice(row.start,row.start+row.duration)
                    assert np.all(x[take,3*j+1]!=0)
                    x[take,3*j+1]*=row.gain
                    seq.append(x.round())
                    ids.append(np.full(len(x),k))
                g=np.concatenate(ids)
                X=drive_features(np.vstack(seq),g,j,ref)
                p,q=[mm[int(j>=4)].predict(X,num_threads=3) for mm in (m,m2)]
                hit=dict(evidence(1-np.sqrt((1-p)*(1-q)),g))["accum"]>=limit
                offset=0
                for row,x in zip(df.itertuples(),seq):
                    start=offset+row.start
                    records.append(dict(mode=mode,grid=grid,group=row.group,drive=j,gain=row.gain,
                                        start=row.start,duration=row.duration,hits=sum(hit[start:start+row.duration])))
                    offset+=len(x)
    pd.DataFrame(records).to_csv(out/"stress.csv",index=False,mode="x")


def repeat(out):
    rows=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        g=a["g"]
        folds=[te for _,te in GroupKFold(5,shuffle=True,random_state=20261220).split(g,groups=g)]
        for i,te in enumerate(folds):
            va=folds[(i+1)%5]
            groups=np.setdiff1d(np.unique(g),g[np.r_[va,te]])
            assert not set(g[va])&set(g[te])
            ref=np.isin(n["g"],groups)
            tree=cKDTree(phase(n["x"][ref],n["t"][ref]))
            ix=np.r_[va,te]
            clean=np.flatnonzero(np.isin(n["g"],g[te]))
            cal=np.flatnonzero(np.isin(n["g"],g[va]))
            ids=np.r_[g[ix],n["g"][clean]+len(g),n["g"][cal]+2*len(g)]
            x=np.vstack([a["x"][ix],n["x"][clean],n["x"][cal]])
            t=np.r_[a["t"][ix],n["t"][clean],n["t"][cal]]
            scores=[]
            for fn in (fit,recover):
                support,models,*_=fn(n,groups)
                scores.append(predict(x,ids,support,models))
            z=1-np.sqrt((1-scores[0])*(1-scores[1]))
            e=dict(evidence(z,ids))["accum"].max(1)
            limit=evidence_limit(e[:len(va),None],a["y"][va]==0,e[-len(cal):,None])
            dist,stall=detect(tree,x,t,ids)
            motion=prior((np.minimum(dist,prior(dist,ids))>35)|stall,ids)
            motion[np.r_[True,ids[1:]!=ids[:-1]]]=False
            p=motion|(e>=limit)
            pred=p[len(va):len(ix)]
            y=a["y"][te]
            meta=pd.read_csv(ROOT/"specialists/provenance.csv")
            power=np.isin(g[te],meta.query("mode==@mode and kind=='power'").group)&(y==1)
            rows.append(dict(mode=mode,fold=i,threshold=limit,fp=sum(pred&(y==0)),neg=sum(y==0),
                             tp=sum(pred&y),pos=sum(y),power_tp=sum(pred&power),power_pos=sum(power),
                             clean_fp=sum(p[len(ix):-len(cal)]),clean_n=len(clean)))
    pd.DataFrame(rows).to_csv(out/"repeat.csv",index=False,mode="x")


if __name__=="__main__":
    folder=Path(sys.argv[1])
    replay(folder)
    repeat(folder)
