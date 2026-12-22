"""Replay the previously frozen high alarm system without modifying its inputs."""
import sys
from pathlib import Path
OUT=Path(__file__).resolve().parent/'high'
sys.path.insert(0,str(OUT.parents[1]/'sequential'))
import evaluate_seq as e
import numpy as np
import pandas as pd


if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    previous=pd.read_csv(OUT.parents[1]/'sequential/results/new/split.csv')
    for m in e.MODES:
        a,n=e.read(m),e.normal(m)
        for name,tr,va,te in [*e.splits(a),*e.fresh(a)]:
            x,g,c,q,s,b,cut,ref,sc,bounds,obs,nc=e.prepare_cost(m,a,n,name,tr,va,te)
            z,cal,_=e.calibrate(m,name,tr,va,te,x,g,c,sc,nc,obs)
            base=e.fold(m,a,n,name,tr,va,te,e.CFG)
            pred=e.compare(x[:-c],g[:-c],q[:-nc],s[:-c],b[:-c],base,cut,ref,sc[:,:-nc],bounds,z[:-nc],cal)['high']
            flag=pred[len(va):len(va)+len(te)]
            y=a['y'][te].astype(bool)
            row=previous[(previous['mode']==m)&(previous.split==name)&(previous.point=='high')].iloc[0]
            assert (sum(flag&y),sum(flag&~y),sum(y),sum(~y))==(row.tp,row.fp,row.pos,row.neg)
            np.savez_compressed(OUT/f'{m}_{name}.npz',test=te,flag=flag)
        print(m,'verified')
