from pathlib import Path
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent
def run(out):
    out.mkdir(exist_ok=False)
    r=pd.concat([pd.read_csv(OUT/z/'folds.csv') for z in ('confirmation','extra')])
    assert len(r)==56*14*3
    a=r[r.rule=='rail'].copy()
    assert not a.duplicated(['mode','split','label']).any()
    for m in ('optimized','standard'):
        df=pd.read_csv(f'Data/HRSS_anomalous_{m}.csv')
        g=df.Timestamp.diff().lt(0).cumsum().values
        kinds=pd.read_csv(OUT.parent/'specialists/provenance.csv')
        groups=kinds[(kinds['mode']==m)&(kinds.kind=='power')].group
        for s,b in a[a['mode']==m].groupby('split'):
            z=np.load(OUT/('extra' if s.startswith('extra') else 'confirmation')/f'{m}_{s}.npz')
            k=z['index']
            for row in b.itertuples():
                ok=np.ones(len(k),bool) if row.label=='full' else np.r_[np.diff(g[k])==0,False]
                j=k[ok]
                y=df.Labels.values[j+int(row.label=='earlier')]==1
                power=y&np.isin(g[j],groups)
                p=z['rail'][ok]
                assert (sum(y&p),sum(y),sum(power&p),sum(power),sum(p&~y),sum(~y))==(row.tp,row.pos,row.hit,row.power,row.fp,row.neg)
    assert (a.fp*100<a.neg).all() and (a.clean_fp*100<a.clean_n).all()
    assert (a.query("mode=='optimized' and split=='block4'").f1>.85).all()
    assert (a.query("mode=='optimized' and split in ['group1','block4']").recall>.8).all()
    a['spare_fp']=(a.neg-1)//100-a.fp
    a.to_csv(out/'all56.csv',index=False)
    print(a.loc[a.groupby('label').fpr.idxmax()].to_string(index=False))
    print('clean',max(a.clean_fp/a.clean_n))
    print(a.query("mode=='standard' and split=='block3'"))
    summary=r.groupby(['rule','label']).agg(max_fpr=('fpr','max'),fail=('fpr',lambda x:sum(x>=.01)),pass_power=('recall',lambda x:sum(x>.8)),eligible=('recall','count'))
    for split in ['group1','block4']:
        s=r[(r['mode']=='optimized')&(r.split==split)].set_index(['rule','label'])
        summary[split+'_f1']=s.f1
        summary[split+'_power']=s.recall
    summary.to_csv(out/'comparison.csv')
    print(summary.loc['rail'])
    b=a[a.split.str.startswith(('group','extra'))].copy()
    b['family']=b.split.str[:-1]
    q=b.groupby(['mode','family','label'])[['tp','pos','fp','neg','hit','power']].sum()
    q['f1']=2*q.tp/(q.tp+q.pos+q.fp)
    q['recall']=q.hit/q.power
    q.to_csv(out/'groups.csv')
    print(q.round(4))
if __name__=='__main__':
    run(OUT/'report')
