"""Matched RF family comparator, calibrated against a validation FPR budget."""
from states import *
from sklearn.ensemble import RandomForestClassifier
from policy import upper


def run(out):
    rows=[]
    for mode in MODES:
        a=read(mode)
        x,y=a["x"].round(),a["y"]
        for name,tr,va,te in plan(a):
            if name in ("block2","block3"):
                continue
            clf=RandomForestClassifier(n_estimators=150,random_state=42,n_jobs=4)
            clf.fit(x[tr],y[tr])
            val=clf.predict_proba(x[va])[:,1]
            cutoff=upper(val[y[va]==0],.01)
            prob=clf.predict_proba(x[te])[:,1]
            for rule,threshold in [("default",.5),("val_1pct",cutoff)]:
                p=prob>=threshold
                rows.append(dict(mode=mode,split=name,rule=rule,threshold=threshold,
                                 tp=sum(p&y[te]),fp=sum(p&(y[te]==0)),pos=sum(y[te]),neg=sum(y[te]==0)))
    d=pd.DataFrame(rows)
    d.to_csv(out,index=False,mode="x")
    b=d.groupby(["mode",d.split.str[:5],"rule"])[["tp","fp","pos","neg"]].sum()
    print(b.assign(f1=2*b.tp/(b.tp+b.pos+b.fp),fpr=b.fp/b.neg))


if __name__=="__main__":
    run(Path(sys.argv[1]))
