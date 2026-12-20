"""Read-only checks with paired cycle resampling for the frozen replay."""
from evaluate import *
import hashlib


def audit(out):
    out.mkdir(exist_ok=False)
    final=HERE/'final'
    folds=pd.read_csv(final/'by_fold.csv')
    assert len(folds)==46 and folds[['mode','split']].duplicated().sum()==0
    assert max(folds.fpr.max(),folds.clean_fpr.max())<.01
    for f in ['by_fold.csv','pooled.csv','cases.csv']:
        assert (final/f).read_bytes()==(HERE/'renew'/f).read_bytes()
    std=pd.read_csv(BASE/'steady'/'by_fold.csv')
    assert (std[['mode','split','power_pos','power_tp']]==folds[['mode','split','power_pos','power_tp']]).all().all()
    for m in MODES:
        a,n=read(m),normal(m)
        assert set(a['g'])==set(n['g'])
        used=set()
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            if name.startswith('group'):
                used.update(a['g'][te])
            assert not set(a['g'][tr])&set(a['g'][np.r_[va,te]])
            assert not set(a['g'][va])&set(a['g'][te])
        assert used==set(n['g'])
    variants=[]
    for path in HERE.glob('archive*.json'):
        for name,source in json.loads(path.read_text(encoding='utf-8-sig')).items():
            compile(source,name,'exec')
            f=pd.read_csv(HERE/name/'by_fold.csv')
            t=pd.read_csv(HERE/name/'devices.csv')
            u=t[(t.family=='voltage')&t.drive.isin(['BLO','BHL'])]
            variants.append(dict(name=name,fail=sum(f.fpr>=.01),clean_fail=sum(f.clean_fpr>=.01),
                max_fpr=f.fpr.max(),recall=u.hits.sum()/u.changed.sum(),
                after=u.post.sum()/u.post_n.sum(),**{r.mode+'_'+r.drive:r.recall for r in u.itertuples()}))
    pd.DataFrame(variants).sort_values('name').to_csv(out/'development.csv',index=False)
    d=pd.read_csv(final/'trials.csv')
    d=d[(d.family=='voltage')&d.drive.isin(['BLO','BHL'])]
    rng=np.random.default_rng(601)
    rows=[]
    for (mode,drive),z in d.groupby(['mode','drive']):
        assert z.group.is_unique
        sample=z[['changed','hits','previous']].to_numpy()
        count,hits,old=sample[rng.integers(len(z),size=(5000,len(z)))].sum(1).T
        lo,hi=np.quantile(hits/count,[.025,.975])
        dl,dh=np.quantile((hits-old)/count,[.025,.975])
        rows.append(dict(mode=mode,drive=drive,cycles=len(z),lo=lo,hi=hi,delta_lo=dl,delta_hi=dh,
                         windows_hit=sum(z.hits>0),eligible=sum(z.changed>0)))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    pd.DataFrame(rows).to_csv(out/'intervals.csv',index=False)
    print(d[['changed','hits','previous','unit','unit_hit','idle','idle_hit','low','low_hit','post','prior_post','post_n']].sum())
    print(folds.loc[folds.fpr.idxmax(),['mode','split','fp','neg']])
    paths=[*HERE.glob('*.py'),*HERE.glob('hold/*.npz'),*HERE.glob('scores/*.npz'),*HERE.glob('burst/*.npz')]
    hashes={f.relative_to(HERE).as_posix():hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n') if f.suffix=='.py' else f.read_bytes()).hexdigest() for f in sorted(paths)}
    (out/'manifest.json').write_text(json.dumps(hashes,indent=2)+'\n')


if __name__=='__main__':
    audit(Path(sys.argv[1]))
