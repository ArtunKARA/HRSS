from pathlib import Path
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent

def audit(out):
    out.mkdir(exist_ok=False)
    r=pd.read_csv(OUT/'scores/folds.csv')
    old=pd.read_csv(ROOT/'lattice/verified/folds.csv')
    counts='tp pos fp neg hit power clean_fp clean_n'.split()
    keys=['mode','split','label']
    def frame(a):
        return a.set_index(keys)[counts].sort_index()
    pd.testing.assert_frame_equal(frame(old),frame(r[r.rule=='power']))
    assert len(old)==138
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    checks=[]
    for m in ['standard','optimized']:
        df=pd.read_csv(f'Data/HRSS_anomalous_{m}.csv')
        g=df.Timestamp.diff().lt(0).cumsum().values
        power=meta[(meta['mode']==m)&(meta.kind=='power')].group.values
        for path in (OUT/'models').glob(m+'_*.npz'):
            model=np.load(path)
            name=path.stem.split('_')[1]
            split=r[(r['mode']==m)&(r.split==name)]
            for q,folders in [('state',('scores','final_tail')),('refresh',('refresh','refresh_tail'))]:
                before=np.load(ROOT/'sync'/folders[int(name=='block4')]/path.name)
                diff=abs(before['s'][:len(model[q])]-model[q]).max()
                checks.append([m,name,q,diff])
            z=np.load(OUT/'scores'/path.name)
            k=z['index']
            np.testing.assert_array_equal(k,model['te'])
            for row in split.itertuples():
                ix=np.ones(len(k),bool) if row.label=='full' else np.r_[g[k][1:]==g[k][:-1],False]
                p=z[row.rule][ix]
                j=k[ix]
                y=df.Labels.values[j+int(row.label=='earlier')]==1
                h=y&np.isin(g[j],power)
                ctrl=z['clean_'+row.rule]
                assert [sum(y&p),sum(y),sum(p&~y),sum(~y),sum(h&p),sum(h),sum(ctrl),len(ctrl)]==[getattr(row,s) for s in counts]
    c=pd.DataFrame(checks,columns='mode split component max_diff'.split())
    assert len(c)==92
    c.to_csv(out/'scores.csv',index=False)
    print(c.groupby('component').max_diff.max())
    t=pd.concat([pd.read_csv(p) for p in (OUT/'challenge').glob('*.csv')])
    b=t.groupby(['rule','kind'])[['hits','changed','matched','fp','neg']].sum()
    b['recall']=b.hits/b.changed
    b['unchanged_alarm']=b.fp/b.neg
    b.to_csv(out/'stress.csv')
    print(b.loc['fusion'].round(4))
    print('Verified',len(r),'rows')

if __name__=='__main__':
    audit(OUT/'audit')
