"""Cycle-level paired resampling, conditional on the fitted models."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
def run(out):
    out.mkdir(exist_ok=False)
    d=pd.read_csv(OUT/'scores/cycles.csv')
    rows=[]
    for m in ('standard','optimized'):
        for split in ('group','block4'):
            for lab in ('original','earlier'):
                a=d[(d['mode']==m)&(d.label==lab)&d.split.str.startswith(split)]
                def matrix(rule):
                    t=a[a.rule==rule].sort_values('cycle')
                    assert t.cycle.is_unique
                    return t[['tp','pos','fp']].to_numpy()
                ref=matrix('fusion')
                def f1(s):
                    tp,pos,fp=s.sum(axis=-2).T
                    return 2*tp/np.maximum(tp+pos+fp,1)
                ix=np.random.default_rng(923182).integers(len(ref),size=(5000,len(ref)))
                for rule in ('power','async_only','state'):
                    x=matrix(rule)
                    np.testing.assert_array_equal(ref[:,1],x[:,1])
                    delta=f1(ref[ix])-f1(x[ix])
                    rows.append([m,split,lab,len(ref),rule,f1(x),f1(ref),f1(ref)-f1(x),*np.quantile(delta,[.025,.975])])
    z=pd.DataFrame(rows,columns='mode split label cycles reference before after delta low high'.split())
    z.to_csv(out/'bootstrap.csv',index=False)
    print(z.query("mode=='optimized' and split=='block4'").round(5).to_string(index=False))
    r=pd.read_csv(OUT/'scores/folds.csv').query("rule=='fusion'").copy()
    r['spare_fp']=(r.neg-1)//100-r.fp
    assert (r.spare_fp>=0).all() and (100*r.clean_fp<r.clean_n).all()
    r.to_csv(out/'fusion.csv',index=False)
    print(r.groupby('label').spare_fp.agg(['min',lambda x:sum(x==0)]))
    t=d[(d['mode']=='optimized')&(d.split=='block4')].groupby(['label','rule','kind'])[['tp','pos','fp','neg']].sum()
    t.to_csv(out/'breakdown.csv')
if __name__=='__main__':
    run(OUT/'evidence')
