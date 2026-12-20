"""Replay the two historical power grids using direct affected-drive alarms."""
from joint import *
from rail import fit,drive_features,predict
from recovery import fit as recover
from budget import confidence
from bag import SEEDS,combine


def replay(out,variant):
    if variant not in ("blend","budget","bagged"):
        raise ValueError(variant)
    out.mkdir(exist_ok=True)
    records=[]
    for mode in MODES:
        a,n=read(mode),normal(mode)
        name,tr,va,te=next(plan(a))
        groups=np.unique(a["g"][tr])
        models=[recover(n,groups,seed,2) for seed in SEEDS]
        if variant in ("blend","budget"):
            models.extend([fit(n,groups),recover(n,groups)])
        saved=np.load(ROOT/"joint"/variant/f"{mode}_block4.npz")
        limit=saved["limit"].item()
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
                scores=[]
                for support,mm,_,_ in models:
                    X=drive_features(np.vstack(seq),g,j,support)
                    scores.append(mm[int(j>=4)].predict(X,num_threads=3))
                e=combine(scores[:3],g)
                if variant in ("blend","budget"):
                    e=(e+combine(scores[3:],g))/2
                if variant=="budget":
                    e=confidence(e,combine(scores[:3],g),g)
                hit=e>=limit
                offset=0
                for row,x in zip(df.itertuples(),seq):
                    start=offset+row.start
                    records.append(dict(mode=mode,grid=grid,group=row.group,drive=j,gain=row.gain,
                                        start=row.start,duration=row.duration,hits=sum(hit[start:start+row.duration])))
                    offset+=len(x)
    pd.DataFrame(records).to_csv(out/"stress.csv",index=False,mode="x")


if __name__=="__main__":
    replay(Path(sys.argv[1]),sys.argv[2])
