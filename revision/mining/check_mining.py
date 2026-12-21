"""Re-fit the final temporal models and verify paired replay and uncertainty."""
from benchmark_cost import *
from tempfile import mkdtemp
from contextlib import redirect_stdout
import io


def audit(out):
    out.mkdir(exist_ok=False)
    root=WORK/'results'
    z=pd.read_csv(root/'new/split.csv')
    s=z.query("point=='strict'").set_index(['mode','split'])
    baseline=z.query("point=='sustained'").set_index(['mode','split'])
    assert len(s)==46 and s.fpr.max()<.01 and s.control_fpr.max()<.01
    assert (s.power_tp==baseline.power_tp).all()
    print('Additional false positives vs sustained', (s.fp-baseline.fp).sum(),(s.clean_fp-baseline.clean_fp).sum())
    print(s.groupby(level=0)[['fpr','control_fpr']].max())
    print(s.nsmallest(1,'power')[['power_tp','power_pos']])
    p=pd.read_csv(root/'new/protocol.csv')
    assert p[(p.point=='strict')&p.protocol.isin(['group','block4'])].power.min()>.80
    groups=[]
    for path in (WORK/'scores').glob('*.csv'):
        m,name=path.stem.split('_')
        file=np.load(path.with_suffix('.npz'))
        a=read(m)
        tr,va,te=[set(a['g'][file[k]]) for k in ['tr','va','te']]
        assert not (tr&va or va&te or tr&te)
        table=pd.read_csv(path)
        assert (table.positive_logit<=table.mined).all() and (table.mined<=table.normal).all()
        groups.append(table.assign(mode=m,split=name))
    assert len(groups)==46
    d=pd.concat(groups)
    d.to_csv(out/'mined.csv',index=False)
    print(d[d.split=='block4'].groupby(['mode','network'])[['normal','positive_logit','mined']].sum())
    rows=[]
    for label in ['old','new']:
        t=pd.read_csv(root/label/'trials.csv')
        assert t.groupby('point').size().eq(540).all()
        assert t.groupby(['mode','group','drive','start']).high.nunique().eq(1).all()
        assert (t.caught<=t.high).all()
        rng=np.random.default_rng(9261)
        for pt,baseline_name in [('strict','sustained'),('both','plain'),('mine','plain'),('cost','plain'),('speed','drive')]:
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


def refit():
    from train_cost import fit,torch,score
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        groups=np.unique(a['g'][tr])
        ref=training(a,n,tr)
        models,counts=fit(n,groups,ref,m)
        saved=torch.load(WORK/'scores'/f'{m}.pt',map_location='cpu',weights_only=True)
        for bank,states in zip(models,saved):
            for arm,net in bank.items():
                for key,w in net.state_dict().items():
                    torch.testing.assert_close(w,states[arm][key],atol=1e-6,rtol=1e-5)
        raw=n['x'][np.isin(n['g'],groups)]
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
            x,g,cases=loaded_series(n,chunk,raw,NEW_SEED+part)
            f=np.load(WORK/'scores'/f'{m}_new_{part}.npz')['pred']
            for mask in [np.arange(len(x))<275,g==g[-1],np.ones(len(g),bool)]:
                np.testing.assert_allclose(f[:,mask[events(x,g)]],score(x[mask],g[mask],ref,models),atol=.0002)
        print(m,'verified',flush=True)


def replay():
    path=Path(mkdtemp(dir=WORK,prefix='verify-'))
    with redirect_stdout(io.StringIO()):
        validation(path/'selection')
        run(path/'results')
        audit(path/'audit')
    for f in path.rglob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(WORK/f.relative_to(path)),check_exact=True)
    print('Reproduced all tables.')


if __name__=='__main__':
    if '--replay' in sys.argv:
        replay()
    elif '--refit' in sys.argv:
        refit()
    else:
        audit(WORK/'audit')
