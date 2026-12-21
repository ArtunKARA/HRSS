"""Post hoc phase decomposition only. No threshold selection."""
from evaluate_seq import *
from fit_seq import fit,predict


def analyse(m,a,n,tr,te,ref,cut,bounds,label,cal,models):
    folder,seed=(WORK,NEW_SEED) if label=="old" else (DEST,SEED_NP)
    limits=np.load(BASE/'steady'/f'{m}_block4.npz')['limits']
    raw=n['x'][np.isin(n['g'],a['g'][tr])]
    grid=grids(raw)[0].astype(int)
    for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
        x,g,cases=loaded_series(n,chunk,raw,seed+part)
        data=np.load(folder/'windows'/f'{m}_target_{part}.npz')
        d=np.load(folder/'windows'/f'{m}_{part}.npz')
        old=d['old']
        first=old|policy(x,g,evidence(x,g,d['s']),old,limits).any(1)
        s,b=data['s'],data['b']
        base=decide(x,g,s,b,first,CFG,grid)
        sc=np.load(WORK/'scores'/f'{m}_new_{part}.npz' if label=='old' else DEST/'transfer'/f'{m}_{part}.npz')['pred']
        z=np.load(DEST/'scores'/f'{m}_{label}_{part}.npz')['z']
        z=merge_seq(f'{m}_{label}_{part}.npz',z)
        np.testing.assert_array_equal(z[:,:,12:],predict(x,g,grid,models))
        predictions=compare(x,g,data['q'],s,b,base,cut,ref,sc,bounds,z,cal)
        event_index=np.cumsum(events(x,g))-1
        off=0
        for sample,i,j,start in cases:
            w=slice(off+start,off+start+32)
            after=slice(off+start+32,min(off+start+44,off+len(sample)))
            u=slice(start,start+32)
            diff=abs(sample[u,j]-n['x'][n['g']==i,j][u])
            assert sample[start,j-1]>=1000
            high=(diff>0)&(sample[u,j-1]>=1000)
            phase=z[event_index[w],(j-2)//3,17]
            for k in range(3):
                mask=high&(phase==k)
                yield [label,m,('BLO' if j==2 else 'BHL'),k,sum(mask),
                       *[sum(predictions[key][w]&mask) for key in ('strictest','high','check','cusum','sprt')]]
            off+=len(sample)
        assert off==len(g)


def run_report(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        x,g,c,q,s,b,cut,ref,sc,bounds,obs,nc=prepare_cost(m,a,n,name,tr,va,te)
        z,cal,_=calibrate(m,name,tr,va,te,x,g,c,sc,nc,obs)
        groups=np.unique(a['g'][tr])
        grid=grids(n['x'][np.isin(n['g'],groups)])[0].astype(int)
        models=fit(n,groups,grid)
        np.testing.assert_array_equal(z[:,:,12:],predict(x,g,grid,models))
        for label in ('old','new'):
            rows.extend(analyse(m,a,n,tr,te,ref,cut,bounds,label,cal,models))
    d=pd.DataFrame(rows,columns=['series','mode','drive','phase','n','strictest','high','check','cusum','sprt'])
    for label in ('old','new'):
        pooled=pd.read_csv(SEQ_ROOT/'results'/label/'pooled.csv').set_index('point')
        v=d[d.series==label]
        for point in ('strictest','high','check','cusum','sprt'):
            assert v[point].sum()==pooled.loc[point,'caught']
            assert v.n.sum()==pooled.loc[point,'high']
    d.groupby(['series','mode','drive','phase']).sum().to_csv(out/'phase.csv')
    print(d.groupby(['series','phase'])[['n','strictest','high','check','cusum','sprt']].sum())


if __name__=='__main__':
    run_report(SEQ_ROOT/'diagnosis')
