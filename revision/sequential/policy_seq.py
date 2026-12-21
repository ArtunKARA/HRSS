from context_seq import *
import policy_x as old_x


def merge_seq(path,z):
    return np.concatenate([merge_x(path,z),np.load(SEQ_ROOT/'scores'/path)['z']],axis=2)


def sequential(x,g,z):
    k=events(x,g)
    h=g[k]
    on=x[k,1:6:3]>=1000
    ll=z[:,:,15:17].clip(-3,3)
    start=np.flatnonzero(np.r_[True,h[1:]!=h[:-1]])
    length=np.diff(np.r_[start,len(h)])
    cus=np.zeros_like(ll)
    spr=np.zeros_like(ll)
    for t in range(length.max()):
        ix=start[length>t]+t
        old=cus[ix-1] if t else 0.
        cus[ix]=np.where(on[ix,:,None],np.maximum(0,old+ll[ix]-.15),0)
        if t:
            prev=spr[ix-1]
            partial=np.where((prev<=-2.3)|(prev>=4.5),0.,prev)
        else:
            partial=0.
        spr[ix]=np.where(on[ix,:,None],partial+ll[ix],0.)
    return cus,spr


def calibrate(m,name,tr,va,te,x,g,c,p,nc,obs):
    z,old,_=old_x.calibrate(m,name,tr,va,te,x,g,c,p,nc,obs)
    data=np.load(SEQ_ROOT/'scores'/f'{m}_{name}.npz')
    for key,idx in zip(('tr','va','te'),(tr,va,te)):
        np.testing.assert_array_equal(data[key],idx)
    z=np.concatenate([z,data['z']],axis=2)
    clean=z[-nc:]
    cus,spr=sequential(x[-c:],g[-c:],clean)
    u=x[-c:][events(x[-c:],g[-c:])]
    stats=[]
    lim=[]
    for j in range(2):
        live=u[:,3*j+1]>=1000
        v=u[:,3*j+2]
        lo,med,hi=clean[:,j,12:15].T
        assert np.all((lo<=med)&(med<=hi))
        a,b=np.maximum(3.,np.quantile(cus[live,j],.995,axis=0,method='higher'))
        r=np.quantile(clean[:,j,18],.999,method='higher')
        for phase in range(3):
            mask=live&(clean[:,j,17]==phase)
            stats.append(dict(mode=m,split=name,drive=('BLO','BHL')[j],phase=phase,n=sum(mask),
                covered=sum(mask&(v>=lo)&(v<=hi)),width=sum((hi-lo)[mask]),
                abs_error=sum(abs(v-med)[mask]),global_cut=a,phase_cut=b,rail_cut=r))
        lim.append([a,b,r])
    return z,(old,np.array(lim)),stats


def decisions(x,g,obs,sc,base,bounds,z,limits):
    old,lim=limits
    prev=old_x.decisions(x,g,obs,sc,base,bounds,z[:,:,:12],old)
    out={k:prev[k] for k in ['hybrid','strictest','hard_filter','rail_safe','pair_only']}
    k=events(x,g)
    h,row,live,eligible,fast,gap,mean,scores,pair,trusted,accum,strong=signals(x,g,obs,sc)
    quiet=~recent(((x-prior(x,g))!=0).sum(1)==1,g,16)
    on=x[k,1:6:3]>=1000
    a,b,r=lim.T
    cus,spr=sequential(x,g,z)
    pool,local=cus.transpose(2,0,1)
    sp=spr[:,:,1]
    ll=z[:,:,16]
    mined=z[:,:,9]
    lo,med,hi=z[:,:,12:15].transpose(2,0,1)
    v=x[k,2:6:3]
    outside=(v<lo)|(v>hi)
    def add(name,gate,hold,span=3):
        gate=gate&on&quiet[k,None]
        flag=gate.copy()
        for i in range(1,span+1):
            flag|=prior(gate,h,i)&hold&on
        out[name]=prev['strictest']|(flag.any(1)[row]&quiet)
    hold=(ll>-.5)&(mined>0)
    add('interval',outside,hold,0)
    add('single',ll>2.5,hold)
    add('global',pool>a,hold)
    add('phase',local>b,hold)
    add('cusum',local>=4.5,hold)
    add('sprt',sp>=4.5,hold)
    add('early',local>=2,ll>-.65,5)
    add('sensitive',local>=1,ll>-1.5,5)
    add('agreement',(sp>=4.5)&(local>b),hold)
    add('trusted',(local>b)&trusted,hold)
    add('high',(local>b+1)&trusted&(mean>2),hold)
    add('repeat',(local>b)&pair&(mined>1),hold)
    add('joint',(sp>=4.5)&trusted&(mined>1)&(mean>2),hold)
    for label,t in [('check',1),('verify',3),('strong',5)]:
        confirm=(on&(local>t)&(ll>0)).any(1)[row]
        out[label]=prev['strictest']|(prev['hard_filter']&confirm)
    rail=z[:,:,18]
    for label,t in [('gain',0),('conservative',.5),('open_gain',-.5)]:
        hit=(rail>r+t)&(prior(rail,h)>1)&(z[:,:,10]>1)
        out[label]=prev['strictest']|hit.any(1)[row]
    out['combined']=out['verify']|out['conservative']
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
            zz=merge_seq(f'{m}_val_{part}.npz',zz)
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
    validation(SEQ_ROOT/sys.argv[1])
