from common_np import *
import math
ALPHA=(.01,.05,.1,.2)


def rank_cut(v,alpha):
    k=math.ceil((len(v)+1)*(1-alpha))
    return np.sort(v)[k-1] if k<=len(v) else np.inf


def evidence_np(info,z):
    h,row,live,eligible,fast,gap,mean,scores,pair,trusted,accum,strong=info
    assert z.shape==(len(h),2,4)
    mix=z[:,:,1:].mean(-1)+.45*mean+.25*accum.clip(0,5)
    return mix


def load_np(m,name,tr,va,te,x,g,c,p,nc,obs):
    data=np.load(DEST/'scores'/f'{m}_{name}.npz')
    for k,idx in zip(('tr','va','te'),(tr,va,te)):
        np.testing.assert_array_equal(data[k],idx)
    z=data['z']
    assert len(z)==p.shape[1]
    info=signals(x[-c:],g[-c:],obs,p[:,-nc:])
    h,_,live,eligible,fast,*_=info
    mix=evidence_np(info,z[-nc:])
    limits=np.empty((len(ALPHA),2,2))
    stats=[]
    for j in range(2):
        for state in range(2):
            mask=eligible[:,j]&(fast[:,j]==state)
            vals=np.array([mix[mask&(h==i),j].max() for i in np.unique(h[mask])])
            for k,alpha in enumerate(ALPHA):
                cut=rank_cut(vals,alpha)
                limits[k,state,j]=cut
                stats.append(dict(mode=m,split=name,drive=('BLO','BHL')[j],fast=state,
                                  n=len(vals),alpha=alpha,threshold=cut))
    return z,limits,stats


def rules(x,g,obs,sc,base,bounds,z,limits):
    old=decide_all(x,g,obs,sc,base,bounds)
    result={k:old[k] for k in ('strict','hybrid')}
    info=signals(x,g,obs,sc)
    h,row,live,eligible,fast,gap,mean,scores,pair,trusted,accum,strong=info
    mix=evidence_np(info,z)
    quiet=~recent(((x-prior(x,g))!=0).sum(1)==1,g,16)
    ok=eligible&quiet[events(x,g),None]
    def add(label,start,hold,span):
        start=start&ok
        active=start.copy()
        for lag in range(1,span+1):
            active|=prior(start,h,lag)&hold&live
        result[label]=old['strict']|(active.any(1)[row]&quiet)
    support=(gap>0)|(mean>1.)
    for j,label in enumerate(('bce','np','iterative','physics')):
        add(label,z[:,:,j]>0,support&(z[:,:,j]>-1),3)
    for k,alpha in enumerate(ALPHA):
        cut=np.where(fast,limits[k,1],limits[k,0])
        add('cycle'+str(round(100*alpha)),mix>cut,support&(mix>0),3)
    add('joint',(mix>3)&trusted&pair,support&(mix>1),3)
    add('confirm',(mix>4)&trusted&pair&(z[:,:,3]>0),support&(mix>2)&trusted,2)
    add('broad',(mix>-.5)|(mean>.45)|(gap>=2),((gap>0)|(mean>-.2))&(mean>-2.5),6)
    return result


def validation(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        x,g,c,q,s,b,cut,ref,p,cal,calobs,nc=prepare_cost(m,a,n,name,tr,va,te)
        z,limits,stats=load_np(m,name,tr,va,te,x,g,c,p,nc,calobs)
        clean=rules(x[-c:],g[-c:],calobs,p[:,-nc:],np.zeros(c,bool),cal,z[-nc:],limits)
        l=len(va)
        count=sum(events(x[:l],g[:l]))
        obs=observations(x[:l],g[:l],q[:count],s[:l],b[:l],ref)
        base=original(x[:l],g[:l],q[:count],s[:l],b[:l],fold(m,a,n,name,tr,va,te,CFG)[:l],cut)
        val=rules(x[:l],g[:l],obs,p[:,:count],base,cal,z[:count],limits)
        y=a['y'][va].astype(bool)
        raw=n['x'][np.isin(n['g'],a['g'][tr])]
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][va]),4)):
            u,h,cases=loaded_series(n,chunk,raw,41994+part)
            d=np.load(DIR/'val_cache'/f'{m}_{part}.npz')
            obs=observations(u,h,d['q'],d['s'],d['b'],ref)
            pred=np.load(WORK/'scores'/f'{m}_val_{part}.npz')['pred']
            zz=np.load(DEST/"scores"/f"{m}_val_{part}.npz")["z"]
            flags=rules(u,h,obs,pred,np.zeros(len(h),bool),cal,zz,limits)
            before=np.vstack([n['x'][n['g']==i] for z,i,j,start in cases])
            mask=(before[:,2:6:3]!=u[:,2:6:3])&(u[:,1:6:3]>=1000)
            for k,flag in flags.items():
                for j in (0,1):
                    rows.append([m,k,['BLO','BHL'][j],sum(val[k]&~y),sum(clean[k]),c,sum(mask[:,j]),sum(flag&mask[:,j])])
    d=pd.DataFrame(rows,columns=['mode','point','drive','fp','extra_clean','normal','n','hits'])
    t=d.groupby(['mode','point','drive','fp','extra_clean','normal'])[['n','hits']].sum()
    t['recall']=t.hits/t.n
    t.to_csv(out/'validation.csv')
    print(t.recall.unstack('drive').round(4))


if __name__=='__main__':
    validation(DEST/sys.argv[1])


