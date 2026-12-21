from evaluate_h import *
from tempfile import mkdtemp
from contextlib import redirect_stdout
import io


def audit(out):
    out.mkdir(exist_ok=False)
    root=HIER_DIR/'results'
    for name in ['cases.csv','old/trials.csv','new/trials.csv','new/split.csv']:
        now=pd.read_csv(root/name)
        past=pd.read_csv(DEST/'results'/name)
        for label in ['hybrid','strict','cycle5','joint']:
            pd.testing.assert_frame_equal(now[now.point==label].reset_index(drop=True),
                                          past[past.point==label].reset_index(drop=True),check_exact=True)
    d=pd.read_csv(root/'new/split.csv')
    assert d.groupby('point').size().eq(46).all()
    d['excess']=(d.fp-(d.neg-1)//100).clip(lower=0)
    d['fail']=(d.fpr>=.01)|(d.control_fpr>=.01)
    d['low_power']=d.power<=.80
    d.groupby('point').agg(failed=('fail','sum'),worst_control=('control_fpr','max'),
        power_defined=('power','count'),low_power=('low_power','sum')).to_csv(out/'constraints.csv')
    d[d.low_power|d.fail].to_csv(out/'exceptions.csv',index=False)
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    cases=pd.read_csv(root/'cases.csv').merge(meta,on=['mode','group'],validate='many_to_one')
    power=cases.query("kind=='power' and point=='voted'").copy()
    power['miss']=power.pos-power.tp
    cols=['mode','split','group','channels','pattern','offset','gain','pos','tp','miss','mismatch','lag_mismatch']
    power[cols].to_csv(out/'power.csv',index=False)
    print(power.query("mode=='optimized' and split=='group1'")[cols].to_string(index=False))
    for m in MODES:
        a=read(m)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            sets=[set(a['g'][ix]) for ix in (tr,va,te)]
            assert all(not i&j for k,i in enumerate(sets) for j in sets[k+1:])
    rows=[]
    for label in ['old','new']:
        t=pd.read_csv(root/label/'trials.csv')
        assert t.groupby('point').size().eq(540).all()
        assert t.groupby(['mode','group','drive','start']).high.nunique().eq(1).all()
        assert (t.caught<=t.high).all()
        rng=np.random.default_rng(9261)
        for pt,baseline_name in [('pair_only','joint'),('voted','joint'),('hier','global'),('hier','no_hold'),('trust_only','joint')]:
            sums=[]
            for m in MODES:
                for j in ('BLO','BHL'):
                    u=t[(t['mode']==m)&(t.drive==j)]
                    v=u.groupby(['group','point'])[['high','caught','matched']].sum().unstack()
                    if j=='BLO':
                        ids=v.index
                        draw=rng.integers(len(v),size=(5000,len(v)))
                    else:
                        assert ids.equals(v.index)
                    b=v[[('high',pt),('caught',pt),('caught',baseline_name),('matched',pt),('matched',baseline_name)]]
                    values=b.to_numpy()[draw].sum(1)
                    sums.append(values)
                    rows.append(interval(label,pt,baseline_name,m,j,values))
            rows.append(interval(label,pt,baseline_name,'all','all',sum(sums)))
    intervals=pd.DataFrame(rows,columns=['series','point','ref','mode','drive','low','high','gain_low','gain_high','net_low','net_high'])
    intervals.to_csv(out/'intervals.csv',index=False)
    print(intervals.query("series=='new' and mode=='all'").round(4).to_string(index=False))


def interval(label,pt,base,m,j,b):
    total,hits,prev,ctrl,prior_ctrl=b.T
    q=lambda x:np.quantile(x/total,[.025,.975])
    return [label,pt,base,m,j,*q(hits),*q(hits-prev),*q(hits-prev-ctrl+prior_ctrl)]



def replay():
    path=Path(mkdtemp(dir=HIER_DIR,prefix='verify-'))
    with redirect_stdout(io.StringIO()):
        validation(path/'dev3')
        run(path/'results')
    for f in path.rglob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(HIER_DIR/f.relative_to(path)),check_exact=True)
    print('Reproduced validation and replay.')


if __name__=='__main__':
    if '--replay' in sys.argv:
        replay()
    else:
        audit(HIER_DIR/'audit')
