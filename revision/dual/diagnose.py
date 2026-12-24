from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def inputs(mode):
    df=pd.read_csv(f'Data/HRSS_anomalous_{mode}.csv')
    g=df.Timestamp.diff().lt(0).cumsum().to_numpy()
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    kind=meta[meta['mode']==mode].set_index('group').kind
    return df.iloc[:,2:].to_numpy(),g,df.Labels.to_numpy(bool),kind[g].to_numpy()

def load(path):
    d=np.load(ROOT/'joint'/('fresh' if '_fresh' in path.name else 'budget')/path.name)
    return d,np.load(path)['flag'].astype(bool)

def paired(g,k):
    ok=np.r_[g[k][1:]==g[k][:-1],False]
    assert np.array_equal(k[ok]+1,k[np.flatnonzero(ok)+1])
    return ok

if __name__=='__main__':
    x,g,y,kind=inputs('optimized')
    records=[]; rows=[]
    for path in sorted((HERE/'flags').glob('optimized*.npz')):
        d,p=load(path)
        te=d['te']; ok=paired(g,te)
        j=len(d['va'])+np.flatnonzero(ok)
        k=te[ok]; a=y[k]; b=y[k+1]; h=p[j]
        fp=sum(h&~b)
        if fp*100<sum(~b): continue
        name=path.stem.split('_')[1]
        rows.append([name,sum(~a),sum(h&~a),sum(h&~a&b),sum(h&a&~b),sum(~b),fp,fp-(sum(~b)-1)//100])
        for i,t in zip(j[h&(~a|~b)],k[h&(~a|~b)]):
            source=('P' if d['power'][i]>=d['limit'] else '')+('M' if d['motion'][i] else '') or 'other'
            records.append([name,t,g[t],kind[t],'end' if y[t] else 'start' if y[t+1] else 'both',source])
    df=pd.DataFrame(rows,columns='split neg0 fp0 removed added neg1 fp1 excess'.split())
    print(df.to_string(index=False))
    r=pd.DataFrame(records,columns='split index cycle kind reason overlap'.split())
    print(r.groupby(['reason','kind','overlap']).size())
    print(r.groupby(['reason','cycle','kind']).size().nlargest(12))
    assert len(df)==8
    df.to_csv(HERE/'eight.csv',index=False,mode='x')
    r.to_csv(HERE/'alarms.csv',index=False,mode='x')
