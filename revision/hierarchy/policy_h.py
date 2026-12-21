from context_h import *
import policy_np as previous


def stack(path,z):
    t=np.load(HIER_DIR/'scores'/path)['z']
    return np.concatenate([z,t.astype(z.dtype)],axis=2)


def raw(z):
    onset,sequence=z[:,:,4],z[:,:,5]
    return .35*onset+.65*sequence


def calibrate(m,name,tr,va,te,x,g,c,p,nc,obs):
    z,legacy,_=load_np(m,name,tr,va,te,x,g,c,p,nc,obs)
    path=f'{m}_{name}.npz'
    data=np.load(HIER_DIR/'scores'/path)
    for key,idx in zip(('tr','va','te'),(tr,va,te)):
        np.testing.assert_array_equal(data[key],idx)
    z=stack(path,z)
    s=raw(z[-nc:])
    fast=signals(x[-c:],g[-c:],obs,p[:,-nc:])[4]
    mask=z[-nc:,:,4]>-29
    quant=lambda v:np.quantile(v,.995,method='higher') if len(v) else 0.
    root=quant(s[mask])
    cut=np.zeros((2,2))
    stats=[]
    for j in range(2):
        drive=s[:,j][mask[:,j]]
        parent=(len(drive)*quant(drive)+250*root)/(len(drive)+250)
        for state in range(2):
            v=s[:,j][mask[:,j]&(fast[:,j]==state)]
            cut[state,j]=(len(v)*quant(v)+150*parent)/(len(v)+150)
            stats.append(dict(mode=m,split=name,drive=('BLO','BHL')[j],fast=state,n=len(v),
                              local=quant(v),root=root,parent=parent,threshold=cut[state,j]))
    return z,(legacy,cut,root),stats


def decisions(x,g,obs,sc,base,bounds,z,limits):
    legacy,cut,root=limits
    old=previous.rules(x,g,obs,sc,base,bounds,z[:,:,:4],legacy)
    out={k:old[k] for k in ('hybrid','strict','joint','cycle5')}
    info=signals(x,g,obs,sc)
    h,row,live,eligible,fast,gap,mean,scores,pair,trusted,accum,strong=info
    mix=evidence_np(info,z[:,:,:4])
    quiet=~recent(((x-prior(x,g))!=0).sum(1)==1,g,16)
    valid=quiet[events(x,g),None]
    def add(label,start,hold,span):
        start=start&valid
        active=start.copy()
        for lag in range(1,span+1):
            active|=prior(start,h,lag)&hold
        out[label]=old['strict']|(active.any(1)[row]&quiet)
    support=live&((gap>0)|(mean>1.))&(mix>1)
    for label,gate in [('trust_only',trusted),('pair_only',pair),('ungated',True),('both',trusted&pair)]:
        add(label,eligible&(mix>3)&gate,support,3)
    np.testing.assert_array_equal(out.pop('both'),old['joint'])
    s=raw(z)
    onset,seq=z[:,:,4],z[:,:,5]
    threshold=np.where(fast,cut[1],cut[0])
    active=onset>-29
    hold=active&(seq>0)&(onset>-2.5)
    for label,t in [('global',root),('hier',threshold),('tight',threshold+1),
                    ('loose',threshold-1),('max',threshold+2),('wide',threshold-2)]:
        add(label,active&(s>t),hold,5)
    add('instant',active&(onset>threshold),hold,5)
    add('sequence',active&(seq>threshold),hold,5)
    add('no_hold',active&(s>threshold),hold,0)
    add('corroborated',active&(s>threshold)&(pair|trusted),hold,5)
    add('persistent',active&(s>threshold)&(prior(seq,h)>1),hold,5)
    add('dual',active&(s>threshold)&(onset>1)&(seq>2)&(pair|trusted),hold&(seq>1),4)
    add('sensitive',active&(s>0),active&(seq>-.5),6)
    gate=(s>threshold)&active&(onset>1)&(seq>2)
    for label,ok in [('repeat',pair),('agreement',trusted&pair),('voted',trusted&(mean>3)),
                     ('verified',trusted&(mean>3)&(gap>=2)&(seq>3))]:
        add(label,gate&ok,hold&(seq>1),4)
        out[label]|=old['joint']
    return out


def validation(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        x,g,c,q,s,b,cut,ref,p,cal,calobs,nc=prepare_cost(m,a,n,name,tr,va,te)
        z,limits,stats=calibrate(m,name,tr,va,te,x,g,c,p,nc,calobs)
        clean=decisions(x[-c:],g[-c:],calobs,p[:,-nc:],np.zeros(c,bool),cal,z[-nc:],limits)
        l=len(va)
        count=sum(events(x[:l],g[:l]))
        obs=observations(x[:l],g[:l],q[:count],s[:l],b[:l],ref)
        base=original(x[:l],g[:l],q[:count],s[:l],b[:l],fold(m,a,n,name,tr,va,te,CFG)[:l],cut)
        val=decisions(x[:l],g[:l],obs,p[:,:count],base,cal,z[:count],limits)
        y=a['y'][va].astype(bool)
        raw=n['x'][np.isin(n['g'],a['g'][tr])]
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][va]),4)):
            u,h,cases=loaded_series(n,chunk,raw,41994+part)
            d=np.load(DIR/'val_cache'/f'{m}_{part}.npz')
            obs=observations(u,h,d['q'],d['s'],d['b'],ref)
            pred=np.load(WORK/'scores'/f'{m}_val_{part}.npz')['pred']
            zz=np.load(DEST/"scores"/f"{m}_val_{part}.npz")["z"]
            zz=stack(f'{m}_val_{part}.npz',zz)
            flags=decisions(u,h,obs,pred,np.zeros(len(h),bool),cal,zz,limits)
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
    validation(HIER_DIR/sys.argv[1])
