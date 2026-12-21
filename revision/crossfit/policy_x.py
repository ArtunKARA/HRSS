from context_x import *
import policy_h as old_h


def merge_x(path,z):
    return np.concatenate((stack(path,z),np.load(XDIR/'full'/path)['z']),axis=2)


def calibrate(m,name,tr,va,te,x,g,c,p,nc,obs):
    z,legacy,_=old_h.calibrate(m,name,tr,va,te,x,g,c,p,nc,obs)
    data=np.load(XDIR/'full'/f'{m}_{name}.npz')
    for key,idx in zip(('tr','va','te'),(tr,va,te)):
        np.testing.assert_array_equal(data[key],idx)
    z=np.concatenate((z,data['z']),axis=2)
    clean=z[-nc:,:,6:]
    live=x[-c:][events(x[-c:],g[-c:]),1:6:3]>=1000
    stats=[]
    lim=[]
    for j in range(2):
        v=clean[live[:,j],j]
        a,b=np.quantile(v[:,2:4],.995,axis=0,method='higher')
        r=np.quantile(clean[:,j,4],.999,method='higher')
        stats.append(dict(mode=m,split=name,drive=('BLO','BHL')[j],n=len(v),
            forecast_mae=v[:,0].mean(),product_mae=v[:,1].mean(),plain=a,mined=b,rail=r))
        lim.append([a,b,r,np.quantile(v[:,5],.995,method='higher')])
    return z,(legacy,np.array(lim)),stats


def decisions(x,g,obs,sc,base,bounds,z,limits):
    legacy,thresholds=limits
    prev=old_h.decisions(x,g,obs,sc,base,bounds,z[:,:,:6],legacy)
    out={pt:prev[pt] for pt in ['hybrid','joint','pair_only','voted']}
    info=signals(x,g,obs,sc)
    h,row,live,eligible,fast,gap,mean,scores,pair,trusted,accum,strong=info
    k=events(x,g)
    on=x[k,1:6:3]>=1000
    err,product,plain,mined,rail,baseline=z[:,:,6:].transpose(2,0,1)
    a,b,r,t0=thresholds.T
    quiet=~recent(((x-prior(x,g))!=0).sum(1)==1,g,16)
    def add(key,start,hold,span=4):
        gate=start&on&quiet[k,None]
        hits=gate.copy()
        for i in range(1,span+1):
            hits|=prior(gate,h,i)&on&hold
        out[key]=prev['pair_only']|(hits.any(1)[row]&quiet)
    hold=(mined>0)&(err>.4)
    add('residual',live&(err>4),err>2,1)
    add('no_reg',baseline>t0,baseline>0)
    add('plain',plain>a,plain>0)
    add('mined',mined>b,mined>0)
    add('sensitive',mined>.6,mined>-.4)
    add('loose',mined>b-.7,hold)
    add('joint_score',(mined>b)&(err>1.5),hold)
    add('support',(mined>b)&trusted,hold)
    add('pass',(mined>b)&(trusted|pair)&(mean>2),hold)
    add('selective',(mined>b)&trusted&(mean>3)&(err>1),hold,3)
    # Require independent confirmation of every voted addition.
    for key,t in [('filter',0),('guard',1),('strict_filter',2),('strictest',3)]:
        approve=on&(mined>t)&(err>.5)
        out[key]=prev['joint']|(prev['voted']&approve.any(1)[row])
    for key,t in [('current',0),('sustained',.35),('rail_safe',.75)]:
        active=rail>np.maximum(1.8,r+t)
        confirmed=active&(prior(rail,h)>1.25)
        hit=confirmed|(prior(confirmed,h)&(rail>1))
        out[key]=prev['pair_only']|hit.any(1)[row]
    for name,t in [('plain_filter',plain),('raw_filter',baseline),('hard_filter',mined)]:
        approve=(on&(t>1)).any(1)[row]
        out[name]=prev['pair_only']|(prev['voted']&approve)
    out['wide']=prev['pair_only']|((on&(mined>-.25)).any(1)[row]&quiet)
    out['combined']=out['guard']|out['rail_safe']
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
            zz=merge_x(f'{m}_val_{part}.npz',zz)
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
    validation(XDIR/sys.argv[1])
