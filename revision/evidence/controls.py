"""Independent pairing checks, augmentation audit and replay of archived threshold sweep."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import sys,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'specialists')]
from labels import groups
from experiment import read,partitions,augment,np,pd,MODES


def pairing(mode):
    a,n=[groups(ROOT/'Data'/f'HRSS_{kind}_{mode}.csv') for kind in ['anomalous','normal']]
    for i,v in enumerate(a):
        if any(x[2]==y[2] for x,y in zip(v,n[i])):
            continue
        time=[j for j,w in enumerate(n) if len(w)>=len(v) and all(x[0]==y[0] for x,y in zip(v,w))]
        deletions=[]
        for j,w in enumerate(n):
            if len(w)<=len(v):
                continue
            gap=len(w)-len(v)
            first=next((k for k,x in enumerate(v) if x[2]!=w[k][2]),len(v))
            if all(v[k][2]==w[k+gap][2] for k in range(first,len(v))):
                deletions.append(j)
        yield [mode,i,len(v),len(set(r[2] for r in v)),str(time),str(deletions)]


def augmentation(mode):
    a=read(mode)
    for fold,(tr,va,te) in enumerate(partitions(a,False)):
        assert not set(a['g'][tr])&set(a['g'][np.r_[va,te]])
        x,y=a['x'][tr],a['y'][tr]
        for method in ('blocks','smote'):
            u,_,stats=augment(x,y,a['e'][tr],method)
            new=u[len(y):]
            unseen=np.zeros(len(new),bool)
            no_pair=unseen.copy()
            for j in range(6):
                start=3*j+1
                pv=x[:,start:start+2]
                support=set(map(tuple,pv))
                vals=new[:,start:start+2]
                unseen|=~np.isin(vals[:,0],pv[:,0])|~np.isin(vals[:,1],pv[:,1])
                no_pair|=np.array([tuple(r) not in support for r in vals])
            if method=='blocks':
                assert not unseen.any() and not no_pair.any()
            yield [mode,fold,method,len(new),sum(unseen),sum(no_pair),
                stats.get('cross_segment'),stats['unseen_power_mask']]


def sweep():
    file=ROOT/'ModelandPerformanceAnalysis/results/bv_suite/bv_bigdata_suite_results.json'
    t=pd.DataFrame(json.loads(file.read_text())['threshold_sweep'])
    assert len(t)==36
    b=t[(t.anomaly_threshold==.8)&(t.normal_threshold==.2)].iloc[0]
    t['eligible']=(t.anomaly_threshold==.8)&(t.effective_recall_with_review>=b.effective_recall_with_review-.10)&(
        t.fpr_on_auto_alert<=b.fpr_on_auto_alert+.01)&(t.precision_on_auto_alert>=b.precision_on_auto_alert-.01)
    candidates=t[t.eligible].sort_values(['review_load_ratio','effective_recall_with_review','fpr_on_auto_alert',
        'precision_on_auto_alert','normal_threshold'],ascending=[True,False,True,False,True])
    assert candidates.review_load_ratio.is_unique and candidates.iloc[0].normal_threshold==.4 and candidates.iloc[0].is_recommended
    return t[['normal_threshold','anomaly_threshold','review_load_ratio','effective_recall_with_review',
              'precision_on_auto_alert','fpr_on_auto_alert','eligible','is_recommended']]


def run(out):
    out.mkdir(exist_ok=False)
    p=pd.DataFrame([r for m in MODES for r in pairing(m)],columns='mode cycle n unique_sensor_rows timestamp_prefix_matches single_deletion_matches'.split())
    print(p.to_string(index=False))
    p.to_csv(out/'pairing.csv',index=False)
    d=pd.DataFrame([r for m in MODES for r in augmentation(m)],columns='mode fold method generated new_value new_pair cross_interval unseen_active_mask'.split())
    d.to_csv(out/'augmentation.csv',index=False)
    print(d.groupby(['mode','method'])[['generated','new_value','new_pair']].sum())
    t=sweep()
    print(t[t.eligible].to_string(index=False))
    t.to_csv(out/'thresholds.csv',index=False)


if __name__=='__main__':
    run(HERE/sys.argv[1])
