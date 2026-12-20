"""Independent table and model checks. Never modify archived results."""
from benchmark import *
from tempfile import mkdtemp
import contextlib
import io


def refit():
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        model=fit_models(n,np.unique(a['g'][tr]))
        for part,(x,g,cases) in enumerate(generate(m,a,n,tr,te,NEW,1)):
            q=np.load(OUT/'scores'/f'{m}_new_{part}.npz')['q']
            np.testing.assert_allclose(q,score_loaded(x,g,model))
            for mask in [np.arange(len(x))<127,g==g[-1]]:
                np.testing.assert_allclose(q[mask[events(x,g)]],score_loaded(x[mask],g[mask],model))
            # The single-target regression design has no access to the voltage being predicted.
            for j in (0,1):
                edited=x.copy()
                edited[:,3*j+2]+=7
                np.testing.assert_array_equal(design(x,g,j),design(edited,g,j))


def verify():
    work=Path(mkdtemp(dir=OUT,prefix='check-'))
    with contextlib.redirect_stdout(io.StringIO()):
        validation_report(work/'development.csv')
    pd.testing.assert_frame_equal(pd.read_csv(OUT/'development.csv'),pd.read_csv(work/'development.csv'),check_exact=True)
    for label,target in [('results',False),('challenge',True)]:
        with contextlib.redirect_stdout(io.StringIO()):
            assess(work/label,target)
        for path in (OUT/label).glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(work/label/path.name),check_exact=True)
        tab=pd.read_csv(OUT/label/'split.csv')
        s=tab[tab.point=='strict'].reset_index(drop=True)
        b=tab[tab.point=='previous'].reset_index(drop=True)
        assert len(s)==46 and s.fpr.max()<.01 and s.control_fpr.max()<.01
        assert (s.power_tp==b.power_tp).all() and (s.power_pos==b.power_pos).all()
        u=pd.read_csv(OUT/label/'protocol.csv')
        assert (u[(u.point=='strict')&(u.protocol=='group')].power>.8).all()
        d=pd.read_csv(OUT/label/'trials.csv')
        d=d[(d.family=='voltage')&d.drive.isin(['BLO','BHL'])]
        assert (d.high<=d.changed).all() and (d.caught<=d.high).all()
        assert (d.groupby(['mode','group','drive','start']).high.nunique()==1).all()
        print(label,'verified, maximum FPR',s.fpr.max(),'worst control',s.control_fpr.max())
    print('All checks passed.')


if __name__=='__main__':
    if '--refit' in sys.argv:
        refit()
    verify()
