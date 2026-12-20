"""Offline error analysis on loaded intervention samples after rule freeze."""
from benchmark import *


def explain(path):
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        grid=grids(n['x'][np.isin(n['g'],a['g'][tr])])[0].astype(int)
        limits=np.load(BASE/'steady'/f'{m}_block4.npz')['limits']
        cuts=pd.read_csv(OUT/'challenge/cuts.csv')
        cut=cuts[(cuts['mode']==m)&(cuts.split==name)&(cuts.point=='strict')][['BLO','BHL']].values[0]
        ref=n['x'][np.isin(n['g'],a['g'][tr])]
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
            x,g,cases=loaded_series(n,chunk,ref,SEED+part)
            data=np.load(OUT/'target'/f'{m}_target_{part}.npz')
            d=np.load(OUT/'target'/f'{m}_{part}.npz')
            old=d['old']
            init=old|policy(x,g,evidence(x,g,d['s']),old,limits).any(1)
            s,b=data['s'],data['b']
            base=decide(x,g,s,b,init,CFG,grid)
            feat=evidence_loaded(x,g,data['q'],s,b)
            out=infer(x,g,feat,base,cut,'strict')
            event=np.cumsum(events(x,g))-1
            off=0
            for z,i,j,start in cases:
                sl=slice(off+start,off+start+32)
                clean=n['x'][n['g']==i,j][start:start+32]
                diff=abs(clean-x[sl,j])
                use=(diff>0)&(x[sl,j-1]>=1000)
                q=data['q'][event[sl],j//3]
                err=abs(q[:,1]-clean)
                for label,mask in [('unit',diff==1),('larger',diff>1)]:
                    u=use&mask
                    missed=u&~out[sl]
                    rows.append([m,['BLO','BHL'][j//3],label,sum(u),sum(missed),
                         sum(missed&(q[:,2]<=1)),sum(missed&(q[:,0]<.5)),err[u].sum()])
                off+=len(z)
    d=pd.DataFrame(rows,columns=['mode','drive','size','n','miss','miss_near','miss_low_score','error_sum'])
    t=d.groupby(['mode','drive','size']).sum()
    t['mae']=t.error_sum/t.n
    assert t.n.sum()==8523 and t.miss.sum()==8523-3481
    t.to_csv(path,mode='x')
    print(t.groupby(level=2).sum().iloc[:,:5])


if __name__=='__main__':
    explain(OUT/'diagnostics.csv')
