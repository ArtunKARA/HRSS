from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'dual'))
from diagnose import inputs,load,paired,HERE,np,pd

def prior(a,g):
    b=np.zeros_like(a)
    i=np.flatnonzero(g[1:]==g[:-1])+1
    b[i]=a[i-1]
    return b

def grid(p,g,allowed):
    now=(np.abs(p-np.rint(p))>1e-7)&allowed
    prev=prior(now,g)
    return dict(grid=now,confirm=now&prev,bridge=now|(prev&prior(prev,g)),delay=prev)

def decisions(p,g,allowed,base,score):
    out={name:base|v.any(1) for name,v in grid(p,g,allowed).items()}
    out['rounded']=base|grid(p.round(),g,allowed)['grid'].any(1)
    strong=score>=.5
    twice=strong&prior(strong,g)
    out['persistent']=base|(twice&prior(twice,g))
    return out

def stress(p,g,allowed,m):
    rng=np.random.default_rng(810317)
    for group in np.unique(g):
        clean=p[g==group]
        if len(clean)<24: continue
        for j in range(6):
            start=rng.integers(len(clean)-23)
            gain=rng.uniform(*[(.65,.9),(1.1,1.35)][rng.integers(2)])
            w=slice(start,start+24)
            raw=clean.astype(float)
            raw[w,j]*=gain
            for tag,q in [('raw',raw),('round',raw.round()),('clean',clean)]:
                changed=q[:,j]!=clean[:,j]
                for rule,pred in grid(q,np.zeros(len(q)),allowed).items():
                    v=pred[:,j]
                    assert not v[:start].any()
                    yield [m,group,j,start,gain,tag,rule,changed.sum(),sum(changed&v),sum(~changed&v),sum(~changed)]

def run(out):
    out.mkdir(exist_ok=False)
    previous=pd.read_csv(HERE/'summary/mixed.csv')
    records=[];cycles=[];trials=[]
    for m in ['standard','optimized']:
        x,g,y,kind=inputs(m)
        normal=pd.read_csv(f'Data/HRSS_normal_{m}.csv')
        ng=normal.Timestamp.diff().lt(0).cumsum().to_numpy()
        npower=normal.iloc[:,3::3].to_numpy()
        assert npower.shape[1]==6
        for path in sorted((HERE/'flags').glob(m+'_*.npz')):
            name=path.stem.split('_')[1]
            d,_=load(path)
            tr,va,k=d['tr'],d['va'],d['te']
            assert not set(g[tr])&set(g[np.r_[va,k]]) and not set(g[va])&set(g[k])
            train=npower[np.isin(ng,g[tr])]
            allowed=(np.abs(train-train.round())<=1e-7).all(0)
            assert allowed.all()
            old=np.load(HERE/'te'/path.name)
            np.testing.assert_array_equal(k,old['index'])
            base=old['high' if m=='standard' else 'guard0.8']
            args=x[k,1::3],g[k],allowed,base,d['power'][len(va):len(va)+len(k)]/d['limit']
            preds=decisions(*args)
            np.testing.assert_array_equal(preds['rounded'],base)
            for ix in [slice(None,len(k)//2),g[k]==g[k[-1]]]:
                for key,v in decisions(*(a if i==2 else a[ix] for i,a in enumerate(args))).items():
                    np.testing.assert_array_equal(v,preds[key][ix])
            np.savez_compressed(out/path.name,index=k,**preds)
            c=d['clean']
            np.testing.assert_array_equal(c,np.flatnonzero(np.isin(ng,g[k])))
            assert np.all(npower[c]==npower[c].round())
            if name=='block4':
                trials.extend(stress(npower[c],ng[c],allowed,m))
            mask=paired(g,k)
            for lab in ['original','earlier','full']:
                use=mask if lab!='full' else np.ones(len(k),bool)
                idx=k[use]
                truth=y[idx+int(lab=='earlier')]
                power=truth&(kind[idx]=='power')
                ref=previous[(previous['mode']==m)&(previous.split==name)&(previous.label==lab)].iloc[0]
                assert (sum(base[use]&truth),sum(base[use]&~truth),sum(base[use]&power),sum(power))==(ref.tp,ref.fp,ref.hit,ref.power)
                for rule,v in preds.items():
                    p=v[use]
                    # Integer clean controls leave all grid rules unchanged.
                    clean=ref.clean_fp if rule!='persistent' else np.nan
                    records.append([m,name,lab,rule,sum(p&truth),sum(truth),sum(p&~truth),sum(~truth),sum(p&power),sum(power),clean,len(c)])
                    if name in ('group1','block4'):
                        for i in np.unique(g[idx][power]):
                            a=power&(g[idx]==i)
                            cycles.append([m,name,lab,rule,i,sum(a&p),sum(a)])
    r=pd.DataFrame(records,columns='mode split label rule tp pos fp neg hit power clean_fp clean_n'.split())
    r['fpr']=r.fp/r.neg
    r['recall']=r.hit/r.power
    r['f1']=2*r.tp/(r.tp+r.pos+r.fp)
    r.to_csv(out/'folds.csv',index=False)
    pd.DataFrame(cycles,columns='mode split label rule cycle hit power'.split()).to_csv(out/'cycles.csv',index=False)
    t=pd.DataFrame(trials,columns='mode cycle drive start gain tag rule changed hits extra unchanged'.split())
    t.to_csv(out/'stress.csv',index=False)
    print(t.groupby(['tag','rule'])[['changed','hits','extra','unchanged']].sum())
    summary=[]
    for (key,l),a in r.groupby(['rule','label']):
        assert len(a)==46
        b=a[a['mode']=='optimized'].set_index('split')
        summary.append([key,l,a.fpr.max(),sum(a.fp*100>=a.neg),b.loc['group1','hit'],b.loc['block4','hit'],sum(a.hit*5>a.power*4),sum(a.power>0)])
    s=pd.DataFrame(summary,columns='rule label worst violations group1 block4 passing eligible'.split())
    print(s.to_string(index=False))
    s.to_csv(out/'summary.csv',index=False)
    b=r[r.split.str.startswith('group')].groupby(['mode','rule','label'])[['tp','pos','fp','neg','hit','power']].sum()
    b['f1']=2*b.tp/(b.tp+b.pos+b.fp)
    b['recall']=b.hit/b.power
    b.to_csv(out/'groups.csv')

if __name__=='__main__':
    run(OUT/'evaluation')

