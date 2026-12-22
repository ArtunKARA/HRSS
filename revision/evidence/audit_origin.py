"""Forensic use only. Never import these pairs, scores or labels into model fitting."""
from pathlib import Path
from decimal import Decimal
from collections import Counter
from hashlib import sha256
import sys,csv,json,zipfile
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'specialists'))
from labels import groups


def run(out,archives):
    out.mkdir(exist_ok=False)
    files=[]; runs=[]; details=[]; signals=[]
    base=pd.read_csv(HERE.parent/'specialists/provenance.csv')
    for mode in ('standard','optimized'):
        data=[]
        for kind in ('normal','anomalous'):
            f=ROOT/'Data'/f'HRSS_{kind}_{mode}.csv'
            blob=f.read_bytes().replace(b'\r\n',b'\n')
            names=blob.decode('utf-8-sig').splitlines()[0].split(',')[2:]
            for i,archive in enumerate(archives):
                with zipfile.ZipFile(archive) as z:
                    source=z.read(f.name).replace(b'\r\n',b'\n')
                assert blob==source
                files.append([mode,kind,i,sha256(source).hexdigest(),len(source.splitlines())-1])
            data.append(groups(f))
        normal,observed=data
        assert len(normal)==len(observed)
        for i,(ref,obs) in enumerate(zip(normal,observed)):
            assert not any(r[1] for r in ref)
            # Competing normal runs ranked by number of identical aligned 18-vectors, without labels.
            scores=[sum(a[2]==b[2] for a,b in zip(obs,n)) for n in normal]
            alt=max(scores[:i]+scores[i+1:])
            y=np.array([a[1] for a in obs],int)
            diff=np.array([k>=len(ref) or a[2]!=ref[k][2] for k,a in enumerate(obs)],int)
            other=normal[(i+1)%len(normal)]
            placebo=np.array([k>=len(other) or a[2]!=other[k][2] for k,a in enumerate(obs)],int)
            errors=lambda d:sum(y!=np.r_[0,d[:-1]])
            assert errors(diff)==0
            row=base[(base['mode']==mode)&(base.group==i)].iloc[0]
            assert len(y)==row.rows and sum(y)==row.positive
            starts=np.flatnonzero(np.diff(np.r_[0,y])==1)
            ends=np.flatnonzero(np.diff(np.r_[y,0])==-1)
            runs.append([mode,i,len(ref),len(y),sum(y),len(starts),row.kind,scores[i],alt,
                         int(scores[i]>alt),sum(y!=diff),errors(diff),errors(placebo),diff[-1]])
            for j,(s,e) in enumerate(zip(starts,ends)):
                assert s>=1
                details.append([mode,i,j,s,e,e-s+1,obs[s][0],obs[e][0],obs[e][0]-obs[s][0],
                    s-1,e-1,row.kind,row.channels,len(obs)-len(ref)])
            if len(obs)!=len(ref) or any(a[0]!=b[0] for a,b in zip(obs,ref)):
                continue
            for c,name in enumerate(names):
                pairs=[(a[2][c],b[2][c]) for a,b in zip(ref,obs) if a[2][c]!=b[2][c]]
                if not pairs:
                    continue
                delta=[b-a for a,b in pairs]
                factors=[b/a for a,b in pairs if a]
                # Evaluate only on unequal observations. Require distinct normal levels for identification.
                unique=len(set(a for a,b in pairs))
                offset=max(delta)-min(delta)<Decimal('1e-7')
                gain=len(factors)==len(pairs) and max(factors)-min(factors)<Decimal('1e-7')
                label='ambiguous' if unique<2 else 'offset' if offset else 'gain' if gain else 'other'
                signals.append([mode,i,name,len(pairs),unique,label,delta[0] if label=='offset' else '',
                    factors[0] if label=='gain' else '',min(delta),max(delta),max(map(abs,delta))])
    def save(name,rows,cols):
        d=pd.DataFrame(rows,columns=cols.split())
        d.to_csv(out/(name+'.csv'),index=False)
        return d
    save('source',files,'mode kind request_index normalized_sha256 rows')
    d=save('cycles',runs,'mode cycle ref_n n positive intervals kind exact_vectors best_other_vectors unique_best current_errors lag_errors rotated_errors last_difference')
    t=save('intervals',details,'mode cycle interval first last rows t_start t_end span diff_first diff_last kind channels length_delta')
    c=save('signals',signals,'mode cycle channel changed distinct_reference pattern offset gain min_delta max_delta max_abs_delta')
    assert len(t)==221 and t.rows.sum()==d.positive.sum()
    t.groupby(['mode','kind']).agg(intervals=('rows','size'),positive=('rows','sum'),min_rows=('rows','min'),max_rows=('rows','max')).to_csv(out/'types.csv')
    print(d.groupby('mode')[['n','positive','intervals','unique_best','current_errors','lag_errors','rotated_errors','last_difference']].sum().to_string())
    print(c.groupby(['mode','pattern']).size())
    print(d[d.unique_best==0][['mode','cycle','kind','exact_vectors','best_other_vectors']].head())


if __name__=='__main__':
    assert len(sys.argv)==4
    run(HERE/sys.argv[1],sys.argv[2:])
