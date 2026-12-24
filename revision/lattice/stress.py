"""Fresh synthetic draws. Evaluate the full integer guard and incremental gain."""
import evaluate as e
from evaluate import np,pd,OUT,ROOT
import cusum
from model import lag
import sys
sys.modules.pop('policy',None)
sys.path.remove(str(ROOT/'dual'))
from rebuild import f

def run(out):
    rows=[]
    for m in ('standard','optimized'):
        x,t,g,_=e.read(m,'anomalous')
        nx,nt,ng,_=e.read(m,'normal')
        n=f.normal(m)
        d=np.load(ROOT/'joint/budget'/f'{m}_block4.npz')
        groups=np.unique(g[d['tr']])
        train=np.isin(ng,groups)
        model=cusum.fit(np.c_[nx[train],ng[train]])
        rng=np.random.default_rng(290431)
        samples=[];clocks=[];ids=[];cases=[]
        for cycle in np.unique(ng[d['clean']]):
            sample=nx[ng==cycle]
            if len(sample)<32:continue
            for j in (13,16):
                start=rng.integers(4,len(sample)-24)
                w=slice(start,start+24)
                gain=rng.choice([-1,1])*rng.uniform(.1,.4)
                p=sample[w,j]
                for name,q in [('clean',p),('gain',p*(1+gain)),('offset',p+gain*16000),('ramp',p*(1+gain*np.linspace(0,1,len(p))))]:
                    z=sample.copy()
                    z[w,j]=np.rint(q).clip(0,32767)
                    mask=z[:,j]!=sample[:,j]
                    ids.append(np.full(len(z),len(samples)))
                    samples.append(z)
                    clocks.append(nt[ng==cycle])
                    cases.append((cycle,j,start,gain,name,mask))
        X,T,G=np.vstack(samples),np.concatenate(clocks),np.concatenate(ids)
        scores=[]
        for fn,args in [(f.original,()),(f.fit,())]+[(f.fit,(s,2)) for s in f.SEEDS]:
            support,models,r,h=fn(n,groups,*args)
            np.testing.assert_array_equal(np.sort(np.r_[r,h]),groups)
            scores.append(f.predict(X,G,support,models))
        bag=f.combine(scores[2:],G).max(1)
        raw=(f.combine(scores[:2],G).max(1)+bag)/2
        power=f.confidence(raw,bag,G)/d['limit']
        tree=f.cKDTree(f.phase(nx[train],nt[train]))
        dist,stall=f.detect(tree,X,T,G)
        motion=lag((np.minimum(dist,lag(dist,G))>d['cutoff'])|stall,G)
        guard=(motion&((dist>d['cutoff'])|stall))|((power>=1)&((power>=.8*lag(power,G))|(power>=1.5)))
        extra=cusum.rail(X,G,model)['cusum'].any(1)
        for i,(cycle,j,start,gain,kind,changed) in enumerate(cases):
            for rule,alarm in [('base',guard),('guard_cusum',guard|extra)]:
                p=alarm[G==i]
                reference=alarm[G==(i-i%4)]
                np.testing.assert_array_equal(p[:start],reference[:start])
                rows.append([m,cycle,j,start,gain,kind,rule,sum(changed),sum(p&changed),sum(reference&changed),
                             sum(p&~changed),sum(~changed)])
    r=pd.DataFrame(rows,columns='mode cycle drive start gain kind rule changed hits matched extra unchanged'.split())
    r.to_csv(out,index=False,mode='x')
    b=r.groupby(['kind','rule'])[['changed','hits','matched','extra','unchanged']].sum()
    print(b)

if __name__=='__main__':
    run(OUT/'stress_full.csv')

