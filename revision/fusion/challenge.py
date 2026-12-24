from combine import decide,reference,lag
from train import st,aligned,OUT,ROOT,np,pd,data
import fresh as f

def trials(m):
    a,n=data(m)
    d=np.load(ROOT/'lattice/integer_replay'/f'{m}_block4.npz')
    groups=np.unique(a['g'][d['tr']])
    mask=np.isin(n['g'],groups)
    normal={k:n[k][mask] for k in ('x','g','t')}
    ref=reference(normal['x'],normal['t'],normal['g'])
    scale=np.ptp(np.percentile(normal['x'],[1,99],axis=0),axis=0)
    rng=np.random.default_rng(923179)
    samples=[];clocks=[];ids=[];cases=[]
    for cycle in np.unique(n['g'][d['clean']]):
        assert cycle not in groups
        x=n['x'][n['g']==cycle]
        if len(x)<40:continue
        for j in range(6):
            start=rng.integers(4,len(x)-32)
            w=slice(start,start+32)
            updates=np.cumsum(np.r_[True,(np.diff(x[w],axis=0)!=0).any(1)])-1
            clean_id=len(samples)
            for name,col in [('clean',1),('power',1),('position',0),('position_sync',0),
                             ('voltage',2),('voltage_sync',2)]:
                z=x.copy()
                channel=3*j+col
                if name=='power':
                    gain=1+rng.choice([-1,1])*rng.uniform(.1,.4)
                    z[w,channel]=np.rint(gain*z[w,channel]).clip(0,32767)
                elif name!='clean':
                    eps=rng.normal(size=32)[updates] if name.endswith('sync') else rng.choice([-1,1])
                    z[w,channel]+=np.rint(eps*.03*scale[channel]).astype(int)
                changed=z[:,channel]!=x[:,channel]
                cases.append((cycle,j,start,name,clean_id,changed))
                samples.append(z)
                ids.append(np.full(len(x),len(ids)))
                clocks.append(n['t'][n['g']==cycle])
    X,G,T=np.vstack(samples),np.concatenate(ids),np.concatenate(clocks)
    state=st.score(X,G,*st.fit(normal,groups))
    refresh=aligned.infer(X,G,*aligned.fit_aligned(normal,groups))
    scores=[]
    for fn,args in [(f.original,()),(f.fit,())]+[(f.fit,(s,2)) for s in f.SEEDS]:
        support,models,r,h=fn(normal,groups,*args)
        np.testing.assert_array_equal(np.sort(np.r_[r,h]),groups)
        scores.append(f.predict(X,G,support,models))
    bag=f.combine(scores[2:],G).max(1)
    raw=(f.combine(scores[:2],G).max(1)+bag)/2
    power=f.confidence(raw,bag,G)
    tree=f.cKDTree(f.phase(normal['x'],normal['t']))
    dist,stall=f.detect(tree,X,T,G)
    motion=lag((np.minimum(dist,lag(dist,G))>d['cutoff'])|stall,G)
    alarms=decide(X,T,G,power,motion,state,refresh,ref,d['limit'],d['cutoff'],m=='standard')
    cuts=np.cumsum([len(z) for z in samples])[:-1]
    for rule,alarm in alarms.items():
        flags=np.split(alarm,cuts)
        for i,(cycle,j,start,name,base,changed) in enumerate(cases):
            p=flags[i];ctrl=flags[base]
            np.testing.assert_array_equal(p[:start],ctrl[:start])
            yield [m,cycle,j,start,name,rule,sum(changed),sum(p&changed),sum(ctrl&changed),sum(p&~changed),sum(~changed)]

if __name__=='__main__':
    out=OUT/'challenge'
    out.mkdir(exist_ok=False)
    for mode in ('optimized','standard'):
        t=pd.DataFrame(trials(mode),columns='mode cycle drive start kind rule changed hits matched fp neg'.split())
        t.to_csv(out/(mode+'.csv'),index=False)
        print(mode,t[t.rule=='fusion'].groupby('kind')[['hits','changed','matched','fp','neg']].sum(),flush=True)
