"""Reproduce frozen results in a new directory without overwriting prior files."""
from evaluate import *
from tempfile import mkdtemp
from pair_audit import audit
import hashlib


def check_model(m):
    import sequence
    a,n=read(m),normal(m)
    name,tr,va,te=next(plan(a))
    groups=np.unique(a['g'][tr])
    for d,trainer in [('scores',train),('burst',sequence.train_sequence)]:
        model=trainer(n,groups)
        for part,(x,g,cases) in enumerate(trials(m,n,a,tr,va,te,'hold')):
            s=np.load(HERE/d/f'{m}_hold_{part}.npz')['s']
            np.testing.assert_allclose(score(x,g,model),s)
            np.testing.assert_allclose(score(x[:381],g[:381],model),s[:381])
            mask=g==g[-1]
            np.testing.assert_allclose(score(x[mask],g[mask],model),s[mask])


if __name__=='__main__':
    out=Path(mkdtemp(prefix='replay-',dir=HERE))
    print(out,flush=True)
    manifest=json.loads((HERE/'verification'/'manifest.json').read_text())
    for f,h in manifest.items():
        data=(HERE/f).read_bytes()
        if f.endswith('.py'):
            data=data.replace(b'\r\n',b'\n')
        assert hashlib.sha256(data).hexdigest()==h,f
    if '--refit' in sys.argv:
        for mode in MODES:
            check_model(mode)
    for label,kind in [('renew','replication'),('final','hold')]:
        run(out/label,[.75,.8,10],kind)
        for f in (HERE/label).glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(out/label/f.name),check_exact=True)
    audit(out/'verification')
    print('All replay checks passed.')
