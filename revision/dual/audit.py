from diagnose import *
from run import evaluate
from tempfile import TemporaryDirectory

def audit(out):
    r=pd.read_csv(HERE/'te/folds.csv')
    old=pd.read_csv(ROOT/'sensitivity/results/folds.csv').query("model=='high'")
    base=r[r.rule=='high']
    for row in old.itertuples():
        label='original' if row.stage=='fixed0' else 'earlier'
        s=base[(base['mode']==row.mode)&(base.split==row.split)&(base.label==label)].iloc[0]
        assert (s.tp,s.fp,s.pos,s.neg)==(row.tp,row.fp,row.tp+row.fn,row.fp+row.tn)
    assert len(old)==92
    historical=pd.read_csv(ROOT/'sequential/results/new/split.csv').query("point=='high'")
    cols='mode split tp pos fp neg clean_fp clean_n'.split()
    def ordered(d):
        return d[cols].sort_values(cols[:2]).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(historical),ordered(base[base.label=='full']))
    summary=[]
    for rule,frame in r.groupby('rule'):
        for mix in (False,True):
            d=pd.concat([base[base['mode']=='standard'],frame[frame['mode']=='optimized']]) if mix else frame
            key=('mixed_' if mix else '')+rule
            if key=='mixed_guard0.8':
                d.to_csv(out/'mixed.csv',index=False)
            for (m,l),a in d.groupby(['mode','label']):
                assert len(a)==23
                b=a[a.split.str.startswith('group')].sum(numeric_only=True)
                last=a[a.split=='block4'].iloc[0]
                summary.append([key,m,l,max(a.fpr),sum(a.fp*100>=a.neg),max(a.clean_fp/a.clean_n),
                                b.hit,b.power,b.hit/b.power,2*b.tp/(b.pos+b.tp+b.fp),last.recall_power,
                                sum(a.hit*5>a.power*4),sum(a.power>0)])
    z=pd.DataFrame(summary,columns='policy mode label max_fpr violations clean_max hit power recall f1 last_recall passing eligible'.split())
    z.to_csv(out/'comparison.csv',index=False)
    print(z[z.policy=='mixed_guard0.8'].round(5).to_string(index=False))
    eight=pd.read_csv(HERE/'eight.csv')
    alarms=pd.read_csv(HERE/'alarms.csv')
    x,g,y,kind=inputs('optimized')
    rows=[]
    for t in eight.itertuples():
        d=np.load(HERE/'te'/f'optimized_{t.split}.npz')
        k=d['index']; mask=paired(g,k)
        p=d['guard0.8']; h=d['high']
        assert not np.any(p&~h)
        end=mask&y[k]&~np.roll(y[k],-1)
        both=mask&~y[k]&~np.roll(y[k],-1)
        loss=mask&h&~p
        assert sum(h&end)==t.added and sum(h&both)==t.fp1-t.added
        assert set(k[h&end])==set(alarms[(alarms.split==t.split)&(alarms.reason=='end')]['index'])
        rows.append([t.split,t.fp0,t.removed,t.added,t.fp1,sum(loss&end),sum(loss&both),sum(p&(end|both)),t.neg1,
                     sum(loss&np.roll(y[k],-1)),sum(loss&y[k])])
    f=pd.DataFrame(rows,columns='split old0 starts ends old1 suppressed_end suppressed_common new1 neg1 lost_tp1 lost_tp0'.split())
    f.to_csv(out/'impact.csv',index=False)
    print(f.to_string(index=False)); print(f.sum(numeric_only=True))

if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        for stage in ('va','te'):
            out=Path(tmp)/stage
            evaluate(stage,out)
            assert (out/'folds.csv').read_bytes()==(HERE/stage/'folds.csv').read_bytes()
            for path in out.glob('*.npz'):
                old=np.load(HERE/stage/path.name)
                for key,v in np.load(path).items():
                    np.testing.assert_array_equal(v,old[key])
    out=HERE/'summary'
    out.mkdir(exist_ok=False)
    audit(out)
