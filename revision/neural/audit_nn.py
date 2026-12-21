"""Check groups, re-fit final-block models and pair replicate uncertainty by cycle."""
from benchmark_nn import *
from drive_nets import torch,score,fit_temporal,inputs,ARCHS
from target_dev import measure
from tempfile import mkdtemp
from contextlib import redirect_stdout
import io


def audit(out):
    out.mkdir(exist_ok=False)
    d=DIR/'results'
    tab=pd.read_csv(d/'new/split.csv')
    strict=tab[tab.point=='conservative'].set_index(['mode','split'])
    safe=tab[tab.point=='sustained'].set_index(['mode','split'])
    assert len(strict)==46 and max(strict.fpr.max(),strict.control_fpr.max())<.01
    assert (strict.power_tp==safe.power_tp).all()
    print(strict.groupby(level=0)[['fpr','control_fpr']].max())
    print(strict.nsmallest(1,'power')[['power_tp','power_pos']])
    print('Added recorded FP', (strict.fp-safe.fp).loc[lambda a:a!=0].to_dict())
    print('Added clean FP', (strict.clean_fp-safe.clean_fp).loc[lambda a:a!=0].to_dict())
    prot=pd.read_csv(d/'new/protocol.csv')
    for protocol in ('group','block4'):
        assert prot[(prot.point=='conservative')&(prot.protocol==protocol)].power.min()>.8
    rows=[]
    for label in ['old','new']:
        t=pd.read_csv(d/label/'trials.csv')
        assert t.groupby('point').size().eq(540).all()
        assert t.groupby(['mode','group','drive','start']).high.nunique().eq(1).all()
        assert (t.caught<=t.high).all()
        rng=np.random.default_rng(6572)
        for pt in OPTIONS:
            sums=[]
            for mode in MODES:
                for drive in ['BLO','BHL']:
                    u=t[(t['mode']==mode)&(t.drive==drive)]
                    v=u.groupby(['group','point'])[['high','caught','matched']].sum().unstack()
                    if drive=='BLO':
                        ids=v.index
                        draw=rng.integers(len(v),size=(5000,len(v)))
                    else:
                        assert ids.equals(v.index)
                    a=v[[('high',pt),('caught',pt),('caught','sustained'),('matched',pt),('matched','sustained')]]
                    z=a.to_numpy()[draw].sum(axis=1)
                    sums.append(z)
                    rows.append(ci(label,pt,mode,drive,z))
            rows.append(ci(label,pt,'all','all',sum(sums)))
    result=pd.DataFrame(rows,columns=['series','point','mode','drive','low','upper','gain_low','gain_upper','net_low','net_upper'])
    result.to_csv(out/'intervals.csv',index=False)
    print(result[(result.point=='conservative')&(result.series=='new')].round(4).to_string(index=False))


def ci(label,pt,mode,drive,z):
    total,hits,prev,ctrl,prior_ctrl=z.T
    q=lambda x:np.quantile(x/total,[.025,.975])
    return [label,pt,mode,drive,*q(hits),*q(hits-prev),*q(hits-prev-ctrl+prior_ctrl)]


def refit():
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        groups=np.unique(a['g'][tr])
        ref=training(a,n,tr)
        models=fit_temporal(n,groups,ref)
        states=torch.load(DIR/'pilot'/f'{m}.pt',map_location='cpu',weights_only=True)
        for model,state in zip(models,states):
            for key,val in model.state_dict().items():
                torch.testing.assert_close(val,state[key],rtol=1e-5,atol=1e-6)
        raw=n['x'][np.isin(n['g'],groups)]
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
            x,g,_=loaded_series(n,chunk,raw,NEURAL_SEED+part)
            expected=np.load(DIR/'pilot'/f'{m}_new_{part}.npz')['pred']
            for mask in [np.arange(len(g))<397,g==g[-1],np.ones(len(g),bool)]:
                np.testing.assert_allclose(score(x[mask],g[mask],ref,models),
                        expected[mask[events(x,g)]],atol=1e-4)
            y=x[:397].copy()
            y[:,2:6:3]+=7
            for j in [0,1]:
                for z,w in zip(inputs(y,g[:397],j,ref[1]),inputs(x[:397],g[:397],j,ref[1])):
                    np.testing.assert_array_equal(z,w)
        print(m,'model checks passed',flush=True)


def replay():
    path=Path(mkdtemp(dir=DIR,prefix='verify-'))
    refit()
    with redirect_stdout(io.StringIO()):
        validate(path/'validation')
        measure(DIR/'val_cache',path/'loaded_validation.csv')
        run(path/'results')
        audit(path/'audit')
    for f in path.rglob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(DIR/f.relative_to(path)),check_exact=True)
    print('All replay checks passed.')


if __name__=='__main__':
    if '--replay' in sys.argv:
        replay()
    else:
        audit(DIR/'audit')
