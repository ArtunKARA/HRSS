"""Paired uncertainty, cache identity and deterministic replay."""
from benchmark_filter import *
from tempfile import mkdtemp
from contextlib import redirect_stdout
import io


def audit(path):
    out=ROOT_F/'results'
    folds=pd.read_csv(out/'new/split.csv')
    target=folds[folds.point=='paired'].set_index(['mode','split'])
    prior=folds[folds.point=='previous'].set_index(['mode','split'])
    assert len(target)==46 and max(target.fpr.max(),target.control_fpr.max())<.01
    assert (target.fp<=prior.fp).all()
    assert (target.power_tp<=prior.power_tp).all()
    print("Power hits lost by split", (prior.power_tp-target.power_tp).loc[prior.power_tp!=target.power_tp].to_dict())
    print(target.groupby(level=0)[['fpr','control_fpr']].max())
    print(target.nsmallest(1,'power')[['power_tp','power_pos']])
    aggregate=pd.read_csv(out/'new/protocol.csv')
    assert aggregate[(aggregate.point=='paired')&aggregate.protocol.isin(['group','block4'])].power.min()>.80
    rows=[]
    for series_name in ('old','new'):
        t=pd.read_csv(out/series_name/'trials.csv')
        assert (t.groupby('point').size()==540).all()
        assert (t.groupby(['mode','drive','group','start']).high.nunique()==1).all()
        rng=np.random.default_rng(5781)
        boot=[]
        for (m,j),r in t.groupby(['mode','drive']):
            a=r.groupby(['group','point'])[['high','caught']].sum().unstack()
            # Share resampling indices between drives within a mode.
            if j=='BHL':
                idx=rng.integers(len(a),size=(5000,len(a)))
                ids=a.index
            else:
                assert ids.equals(a.index)
            blocks=a[[('high','previous'),('caught','previous'),('caught','sustained'),('caught','paired')]].values
            boot.append(blocks[idx].sum(1))
            rows.append(interval(series_name,m,j,boot[-1]))
        rows.append(interval(series_name,'all','all',sum(boot)))
    z=pd.DataFrame(rows,columns=['series','mode','drive','low','high','vs_sensitive_lo','vs_sensitive_hi','vs_sustained_lo','vs_sustained_hi'])
    z.to_csv(path,index=False,mode='x')
    print(z.round(4).to_string(index=False))


def interval(series_name,m,j,b):
    total,ref,old,new=b.T
    assert min(total)>0
    return [series_name,m,j,*np.quantile(new/total,[.025,.975]),*np.quantile((new-ref)/total,[.025,.975]),
            *np.quantile((new-old)/total,[.025,.975])]


def check_replay():
    folder=Path(mkdtemp(dir=ROOT_F,prefix='replay-'))
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        ref=training(a,n,tr)
        model=train_filter(n,np.unique(a['g'][tr]),ref)
        raw=n['x'][np.isin(n['g'],a['g'][tr])]
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
            x,g,cases=loaded_series(n,chunk,raw,SEED_F+part)
            sc=np.load(ROOT_F/'scores'/f'{m}_new_{part}.npz')['score']
            np.testing.assert_allclose(sc,predict_filter(x,g,ref,model))
            for mask in [np.arange(len(g))<421,g==g[-1]]:
                np.testing.assert_allclose(sc[mask[events(x,g)]],predict_filter(x[mask],g[mask],ref,model))
    with redirect_stdout(io.StringIO()):
        develop(folder/'selection.csv')
        run(folder/'results')
        audit(folder/'intervals.csv')
    for f in folder.rglob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(ROOT_F/f.relative_to(folder)),check_exact=True)
    print('Replay and final-block secondary refit passed.')


if __name__=='__main__':
    if '--replay' in sys.argv:
        check_replay()
    else:
        audit(ROOT_F/'intervals.csv')
