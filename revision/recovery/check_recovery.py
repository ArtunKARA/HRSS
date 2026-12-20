"""Cycle bootstrap, attribution and reproducibility checks."""
from run_recovery import *
from tempfile import mkdtemp
import contextlib, io


def audit(out):
    out.mkdir(exist_ok=False)
    result=HOME/'results'
    t=pd.read_csv(result/'trials.csv')
    f=pd.read_csv(result/'split.csv')
    s=f[f.point=='sustained']
    assert len(s)==46 and max(s.fpr.max(),s.control_fpr.max())<.01
    print(s.loc[s.fpr.idxmax(),['mode','split','fp','neg','fpr']])
    print(s[s.power_pos>0].sort_values('power').head(2)[['mode','split','power_tp','power_pos']])
    print(s.groupby('mode').agg({'fpr':'max','control_fpr':'max'}))
    b=pd.read_csv(result/'protocol.csv')
    v=b[(b.point=='sustained')&b.protocol.isin(['group','block4'])]
    assert len(v)==4 and (v.power>.8).all()
    assert (t.caught<=t.high).all() and (t.unit_hits<=t.unit).all()
    assert (t.groupby('point').size()==540).all()
    assert (t.groupby(['mode','group','start','drive']).high.nunique()==1).all()
    rng=np.random.default_rng(662)
    rows=[]
    for (m,drive),r in t.groupby(['mode','drive']):
        x=r.groupby(['group','point'])[['high','caught']].sum().unstack()
        idx=rng.integers(len(x),size=(5000,len(x)))
        denom=x.high.previous.values[idx].sum(1)
        assert min(denom)>0
        baseline=x.caught.previous.values[idx].sum(1)/denom
        for point in SETTINGS:
            recall=x.caught[point].values[idx].sum(1)/denom
            rows.append([m,drive,point,len(x),*np.quantile(recall,[.025,.975]),
                        *np.quantile(recall-baseline,[.025,.975])])
    z=pd.DataFrame(rows,columns=['mode','drive','point','cycles','lo','hi','gain_lo','gain_hi'])
    z.to_csv(out/'intervals.csv',index=False)
    print(z[z.point=='sustained'].round(4))
    c=pd.read_csv(result/'cases.csv')
    c=c[c.split.str.startswith('group')]
    paired=c.pivot(index=['mode','group'],columns='point',values='fp')
    gain=paired.previous-paired.sustained
    print('improved, equal, worse',sum(gain>0),sum(gain==0),sum(gain<0))
    paired.to_csv(out/'group_fp.csv')
    source=pd.read_csv(result/'sources.csv')
    print(source[source.split.str.startswith('group')].groupby('mode')[['prev_fp','power_overlap']].sum())


def replay():
    out=Path(mkdtemp(dir=HOME,prefix='verify-'))
    with contextlib.redirect_stdout(io.StringIO()):
        validate(out/'selection')
        run(out/'results')
    for sub in ['selection','results']:
        for f in (HOME/sub).glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(out/sub/f.name),check_exact=True)
    audit(out/'audit')
    print('All checks passed.')


if __name__=='__main__':
    if '--replay' in sys.argv:
        replay()
    else:
        audit(HOME/'audit')
