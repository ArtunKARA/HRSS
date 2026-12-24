from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def audit(out):
    out.mkdir(exist_ok=False)
    for row in pd.read_csv(HERE/'locked.csv').itertuples():
        path=HERE/row.Path.replace(chr(92),'/').split('/')[-1]
        assert hashlib.sha256(path.read_bytes()).hexdigest().upper()==row.Hash
    rule=(HERE/'frozen.txt').read_text(encoding='utf-8-sig').strip()
    dev=pd.read_csv(HERE/'dev/folds.csv')
    r=pd.concat([dev[dev.rule==rule],pd.read_csv(HERE/'validation/folds.csv')],ignore_index=True)
    assert len(r)==174 and not r.duplicated(['mode','split','label']).any()
    assert (100*r.fp<r.neg).all() and (100*r.clean_fp<r.clean_n).all()
    prior=pd.read_csv(ROOT/'fusion/report/all56.csv')
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    detail=[]
    for m in ('standard','optimized'):
        df=pd.read_csv(f'Data/HRSS_anomalous_{m}.csv')
        g=df.Timestamp.diff().lt(0).cumsum().to_numpy()
        kind=meta[meta['mode']==m].set_index('group').kind
        previous=[]
        for name,u in r[r['mode']==m].groupby('split',sort=False):
            path=('validation' if name=='new0' else 'dev')+'/'+m+'_'+name+'.npz'
            z=np.load(HERE/path)
            k=z['index']
            assert not any(np.array_equal(k,v) for v in previous)
            previous.append(k)
            i=list(z['keys']).index(rule)
            pred=z['flags'][i]
            control=z['controls'][i]
            for row in u.itertuples():
                mask=np.ones(len(k),bool) if row.label=='full' else np.r_[g[k][1:]==g[k][:-1],False]
                j=k[mask]
                target=j+int(row.label=='earlier')
                np.testing.assert_array_equal(g[j],g[target])
                assert np.isin(target,k).all()
                y=df.Labels.to_numpy()[target]==1
                p=pred[mask]
                power=y&(kind[g[j]].values=='power')
                assert (sum(y&p),sum(y),sum(~y&p),sum(~y),sum(power&p),sum(power),sum(control),len(control))==(
                    row.tp,row.pos,row.fp,row.neg,row.hit,row.power,row.clean_fp,row.clean_n)
                if (m,name) in [('standard','block3'),('optimized','block4'),('optimized','group1')]:
                    assert row.recall>.8
                    if name=='block4':assert row.f1>.9
                    for cycle in np.unique(g[j]):
                        a=g[j]==cycle
                        detail.append([m,name,row.label,cycle,kind[cycle],sum(a&p&y),sum(a&y),sum(a&p&~y),sum(a&~y)])
    r['spare_fp']=(r.neg-1)//100-r.fp
    r.to_csv(out/'all58.csv',index=False)
    pd.DataFrame(detail,columns='mode split label cycle kind tp pos fp neg'.split()).to_csv(out/'cycles.csv',index=False)
    q=r[r.split.str.startswith('group')].groupby(['mode','label'])[['tp','pos','fp','neg','hit','power']].sum()
    q['f1']=2*q.tp/(q.tp+q.pos+q.fp)
    q['recall']=q.hit/q.power
    print(q.round(5))
    q.to_csv(out/'group.csv')
    print(r.groupby('label').agg(worst=('fpr','max'),pass_power=('recall',lambda x:sum(x>.8)),eligible=('recall','count')))
    t=r.merge(prior,on=['mode','split','label'],suffixes=('','_prev'),validate='one_to_one')
    assert len(t)==168
    t['delta_f1']=t.f1-t.f1_prev
    t['delta_power']=t.recall-t.recall_prev
    t.to_csv(out/'comparison.csv',index=False)
    print('Verified 174 counts, max clean',max(r.clean_fp/r.clean_n))
if __name__=='__main__':
    audit(HERE/'audit')
