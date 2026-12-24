from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'sequential'))
import evaluate_seq as e
import numpy as np

def run(out):
    out.mkdir(exist_ok=False)
    for m in e.MODES:
        a,n=e.read(m),e.normal(m)
        for name,tr,va,te in [*e.splits(a),*e.fresh(a)]:
            key=f'{m}_{name}.npz'
            d=np.load(ROOT/'joint'/('fresh' if name.startswith('fresh') else 'budget')/key)
            groups=[]
            for k,ix in zip(('tr','va','te'),(tr,va,te)):
                np.testing.assert_array_equal(ix,d[k])
                assert not set(a['g'][ix]).intersection(groups)
                groups.extend(np.unique(a['g'][ix]))
            x,g,c,q,s,b,cut,ref,sc,bounds,obs,nc=e.prepare_cost(m,a,n,name,tr,va,te)
            z,cal,_=e.calibrate(m,name,tr,va,te,x,g,c,sc,nc,obs)
            base=e.fold(m,a,n,name,tr,va,te,e.CFG)
            pred=e.compare(x[:-c],g[:-c],q[:-nc],s[:-c],b[:-c],base,cut,ref,sc[:,:-nc],bounds,z[:-nc],cal)['high']
            old=np.load(ROOT/'sensitivity/high'/key)
            np.testing.assert_array_equal(te,old['test'])
            np.testing.assert_array_equal(pred[len(va):len(va)+len(te)],old['flag'])
            assert len(pred)==len(va)+len(te)+len(d['clean'])
            np.savez_compressed(out/key,flag=pred)
            print(key,flush=True)

if __name__=='__main__':
    run(HERE/'flags')
