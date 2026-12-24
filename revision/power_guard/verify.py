from run import OUT,HERE,np,pd,run
from tempfile import TemporaryDirectory
from pathlib import Path
import hashlib

def verify():
    folder=OUT/'evaluation'
    with TemporaryDirectory() as temp:
        copy=Path(temp)/'evaluation'
        run(copy)
        for f in folder.iterdir():
            if f.suffix=='.npz':
                for key,v in np.load(f).items():
                    np.testing.assert_array_equal(v,np.load(copy/f.name)[key])
            else:
                assert f.read_bytes()==(copy/f.name).read_bytes()
    d=pd.read_csv(folder/'folds.csv').query("rule=='grid'")
    assert len(d)==138 and (100*d.fp<d.neg).all() and (100*d.clean_fp<d.clean_n).all()
    for m in ['optimized','standard']:
        df=pd.read_csv(f'Data/HRSS_anomalous_{m}.csv')
        g=df.Timestamp.diff().lt(0).cumsum().to_numpy()
        meta=pd.read_csv(HERE.parent/'specialists/provenance.csv')
        power=meta[(meta['mode']==m)&(meta.kind=='power')].group.to_numpy()
        for path in folder.glob(m+'_*.npz'):
            z=np.load(path)
            k=z['index']
            np.testing.assert_array_equal(k,np.load(HERE/'te'/path.name)['index'])
            p=df.filter(regex='_power$').values[k]
            assert p.shape[1]==6
            anomaly=(p%1!=0).any(axis=1)
            np.testing.assert_array_equal(z['grid'],z['rounded']|anomaly)
            split=path.stem.split('_')[1]
            for r in d[(d['mode']==m)&(d.split==split)].itertuples():
                mask=np.ones(len(k),bool) if r.label=='full' else np.r_[np.diff(g[k])==0,False]
                y=df.Labels.values[k[mask]+int(r.label=='earlier')]==1
                pred=z['grid'][mask]
                gate=y&np.isin(g[k[mask]],power)
                assert (sum(pred&~y),sum(~y),sum(pred&gate),sum(gate),sum(pred&y))==(r.fp,r.neg,r.hit,r.power,r.tp)
                if m=='optimized' and split in ('group1','block4'):
                    assert 5*r.hit>4*r.power
    print('Verified 138 grid rows, 46 replay archives and all summary tables.')

if __name__=='__main__':
    verify()
