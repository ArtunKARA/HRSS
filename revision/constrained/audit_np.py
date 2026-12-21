from evaluate_np import *
from tempfile import mkdtemp
from contextlib import redirect_stdout
import io


def audit(out):
    out.mkdir(exist_ok=False)
    root=DEST/'results'
    z=pd.read_csv(root/'new/split.csv')
    for label in ['strict','hybrid']:
        prior_data=pd.read_csv(WORK/'results/new/split.csv')
        pd.testing.assert_frame_equal(z[z.point==label].reset_index(drop=True),
                                      prior_data[prior_data.point==label].reset_index(drop=True))
    assert np.isinf(rank_cut(np.arange(98),.01)) and rank_cut(np.arange(99),.01)==98
    rows=[]
    for path in (DEST/'scores').glob('*.csv'):
        m,name=path.stem.split('_')
        a=read(m)
        f=np.load(path.with_suffix('.npz'))
        tr,va,te=[set(a['g'][f[k]]) for k in ['tr','va','te']]
        assert not (tr&va or tr&te or va&te)
        log=pd.read_csv(path)
        assert log.epoch.nunique()==16
        assert log.query("model=='np'").next_hard.max()==0
        rows.append(log[log.epoch==15].assign(mode=m,split=name))
    assert len(rows)==46
    pd.concat(rows).sort_values(['mode','split','model','stratum']).to_csv(out/'training.csv',index=False)
    print(z.groupby('point').apply(lambda t: ((t.fpr>=.01)|(t.control_fpr>=.01)).sum()).to_string())
    rows=[]
    for label in ['old','new']:
        t=pd.read_csv(root/label/'trials.csv')
        assert t.groupby('point').size().eq(540).all()
        assert t.groupby(['mode','group','drive','start']).high.nunique().eq(1).all()
        assert (t.caught<=t.high).all()
        rng=np.random.default_rng(9261)
        for pt,baseline_name in [('joint','strict'),('cycle5','strict'),('cycle5','hybrid'),('np','bce'),('physics','iterative')]:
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
    from fit_np import train,torch,score_np
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        groups=np.unique(a['g'][tr])
        ref=training(a,n,tr)
        models,_=train(n,groups,ref)
        saved=torch.load(DEST/'scores'/f'{m}.pt',map_location='cpu',weights_only=True)
        for net,state in zip(models,saved):
            for key,w in net.state_dict().items():
                torch.testing.assert_close(w,state[key],atol=1e-6,rtol=1e-5)
        raw=n['x'][np.isin(n['g'],groups)]
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
            x,g,cases=loaded_series(n,chunk,raw,SEED_NP+part)
            f=np.load(DEST/'scores'/f'{m}_new_{part}.npz')['z']
            for mask in [np.arange(len(x))<275,g==g[-1],np.ones(len(g),bool)]:
                np.testing.assert_allclose(f[mask[events(x,g)]],score_np(x[mask],g[mask],ref,models),atol=.0002)
        print(m,'verified',flush=True)


def replay():
    path=Path(mkdtemp(dir=DEST,prefix='verify-'))
    with redirect_stdout(io.StringIO()):
        validation(path/'dev')
        run(path/'results')
        audit(path/'audit')
    for f in path.rglob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(DEST/f.relative_to(path)),check_exact=True)
    print('Reproduced all tables.')


if __name__=='__main__':
    if '--replay' in sys.argv:
        replay()
    elif '--refit' in sys.argv:
        refit()
    else:
        audit(DEST/'audit')
