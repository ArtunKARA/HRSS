"""Paired replay. Test labels and intervention metadata enter only after prediction."""
from pair import *
import json


def learned(key):
    return tuple(np.load(HERE/d/(key+'.npz'))['s'] for d in ('scores','burst'))


def recent(c,g,n):
    i=np.arange(len(g))
    first=np.maximum.accumulate(np.where(np.r_[True,g[1:]!=g[:-1]],i,0))
    last=np.maximum.accumulate(np.where(c,i,-1))
    return (last>=first)&(i-last<n)


def decide(x,g,s,b,base,cfg,grid):
    t,confirm,release=cfg
    delta=x-prior(x,g)
    single=(delta!=0).sum(1)==1
    async_seen=recent(single,g,18)
    k=events(x,g)
    h=g[k]
    w,p,v=x[k,:6:3],x[k,1:6:3],x[k,2:6:3]
    dw=abs(w-prior(w,h))
    dv=abs(v-prior(v,h))
    off=(p==0)&(dw==0)&(prior(p,h)==0)
    idle=off&(v>=2)&(v<=8)
    low=(p>0)&(p<120)&(dw<=2)&(v<=9)&(v>=3+(p>=60))
    active=(p>=1000)&(v>10)&(dv<=9)&(dw>=10)&(dw<155)
    high=(s[k]>t)&(b[k]>confirm)
    # Require two separate refreshes to support a weak discrepancy.
    suspect=(s[k]>.65)&(b[k]>.75)

    # Require a fresh discrepancy during motion and exclude large state transitions.
    high_load=(prior(p,h)>1000)&(p>1000)&(prior(v,h)>15)&(v>15)
    ix=np.searchsorted(grid,v)
    candidates=grid[(ix[:,:,None]+np.arange(-3,4)).clip(0,len(grid)-1)]
    product=p[:,:,None,None]+32768*np.arange(3)
    match=((product%np.maximum(1,candidates[:,:,:,None]))==0).any(-1)
    bad=~match[:,:,2:5].any(2)
    severe=~match.any(2)|((v<75)&~match[:,:,1:6].any(2))
    alert=active&high_load&bad&((severe&suspect)|((v<75)&high&prior(bad,h)&prior(high_load,h)))&(dv>0)
    quiet=off&(v==1)&(prior(v,h)>=2)&(prior(p,h)==0)&suspect
    # Sparse weak mismatches can accumulate across normal-looking readings.
    clue=active&high_load&bad&(dv>0)&(v<75)&(s[k]>.5)
    history=np.logical_or.reduce([prior(clue,h,r) for r in range(1,6)])
    ramp=clue&history&suspect
    stopped=(p<220)&(dw<3)&(v>=4)&(v<=8)&(prior(p,h)<230)&high
    strong=idle|low|quiet|alert|ramp|stopped
    support=np.logical_or.reduce([prior(strong,h,r) for r in range(1,5)])&(s[k]>.32)&(b[k]>.50)
    support&=~recent(prior(base,g),g,5)[k,None]
    # Clear the extension as soon as both a plausible voltage and low risk return.
    support&=bad|(v>0)|high
    support&=~((p==0)&(v==0))&(~match[:,:,3]|(p<1000))
    extra=(strong|support).any(1)[np.cumsum(k)-1]&~async_seen
    extra&=~recent(prior(base,g),g,3)|((idle|low|alert).any(1)[np.cumsum(k)-1]&~recent(single,g,24))
    keep=base.copy()
    if release:
        # Isolated return to baseline following a synchronous disturbance.
        end=single&~prior(async_seen,g)&(delta[:,2:6:3]!=0).any(1)&recent(prior(base|extra,g),g,4)
        restored=(delta[:,2::3]!=0)&(abs(delta[:,2::3])<=12)
        clear=end&restored.any(1)
        # A new isolated sample or a large power step overrides recovery.
        renewed=(single&~clear)|(abs(delta[:,1::3])>2000).any(1)
        idx=np.arange(len(g))
        latest=lambda cond: np.maximum.accumulate(np.where(cond,idx,-1))
        keep&=~recent(clear,g,release)|(latest(renewed)>latest(clear))
    return keep|extra


def fold(m,a,n,name,tr,va,te,cfg):
    x,g,_,_,c=load_fold(m,a,n,name,tr,va,te)
    key=f'{m}_{name}'
    for d in ('scores','burst'):
        data=np.load(HERE/d/(key+'.npz'))
        for f,ix in zip(('tr','va','te'),(tr,va,te)):
            np.testing.assert_array_equal(data[f],ix)
    base=np.load(BASE/'steady'/(key+'.npz'))['p']
    args=(x[:-c],g[:-c],*(z[:-c] for z in learned(key)),base)
    grid=grids(n['x'][np.isin(n['g'],a['g'][tr])])[0].astype(int)
    pred=decide(*args,cfg,grid)
    for mask in [slice(None,len(va)+117),args[1]==args[1][-1]]:
        np.testing.assert_array_equal(pred[mask],decide(*(z[mask] for z in args),cfg,grid))
    return pred


def stress(m,n,a,tr,va,te,pred,cfg,kind):
    rows=[]
    limits=np.load(BASE/'steady'/f'{m}_block4.npz')['limits']
    clean_g=n['g'][np.isin(n['g'],a['g'][te])]
    ctrl=pred[len(va)+len(te):]
    for part,(x,g,cases) in enumerate(trials(m,n,a,tr,va,te,kind)):
        folder=BASE if kind=='replication' else HERE
        d=np.load(folder/kind/f'{m}_{part}.npz')
        old=d['old']
        base=old|policy(x,g,evidence(x,g,d['s']),old,limits).any(1)
        grid=grids(n['x'][np.isin(n['g'],a['g'][tr])])[0].astype(int)
        q=decide(x,g,*learned(f'{m}_{kind}_{part}'),base,cfg,grid)
        off=0
        for z,i,j,start in cases:
            before=ctrl[clean_g==i]
            np.testing.assert_array_equal(before[:start],q[off:off+start])
            u=slice(start,start+32)
            w=slice(off+start,off+start+32)
            after=slice(off+start+32,min(off+len(z),off+start+44))
            diff=abs(z[u,j]-n['x'][n['g']==i][u,j])
            mask=diff>0
            p=z[u,(j//3)*3+1]
            rows.append(dict(mode=m,group=i,drive=['BLO','BHL','BHR','BRU','HR','HL'][j//3],
                       family='voltage' if j%3 else 'position',start=start,
                       changed=sum(mask),hits=sum(q[w]&mask),previous=sum(base[w]&mask),
                       control=sum(before[u]&mask),post=sum(q[after]),prior_post=sum(base[after]),
                       post_n=len(q[after]),unit=sum(diff==1),unit_hit=sum(q[w]&(diff==1)),
                       idle=sum(mask&(p==0)),idle_hit=sum(mask&(p==0)&q[w]),
                       low=sum(mask&(p>0)&(p<1000)),low_hit=sum(mask&(p>0)&(p<1000)&q[w])))
            off+=len(z)
        assert off==len(q)
    return rows


def run(out,cfg,kind):
    out.mkdir(exist_ok=False)
    (out/'config.json').write_text(json.dumps(cfg))
    rows,tests=[],[]
    for m in MODES:
        a,n=read(m),normal(m)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            pred=fold(m,a,n,name,tr,va,te,cfg)
            if name=='block4':
                tests.extend(stress(m,n,a,tr,va,te,pred,cfg,kind))
            _,t,c=np.split(pred,[len(va),len(va)+len(te)])
            clean=n['g'][np.isin(n['g'],a['g'][te])]
            for i in np.unique(a['g'][te]):
                k=a['g'][te]==i
                y=a['y'][te][k]
                q=c[clean==i]
                rows.append(dict(mode=m,split=name,group=i,tp=sum(y&t[k]),pos=sum(y),
                           fp=sum((y==0)&t[k]),neg=sum(y==0),clean_fp=sum(q),clean_n=len(q)))
    d=pd.DataFrame(rows)
    d.to_csv(out/'cases.csv',index=False)
    report(d,out)
    z=pd.DataFrame(tests)
    z.to_csv(out/'trials.csv',index=False)
    for keys,file in [(['mode','family'],'stress'),(['mode','family','drive'],'devices')]:
        b=z.groupby(keys)[list(z.columns)[5:]].sum()
        for label,num,den in [('recall','hits','changed'),('before','previous','changed'),
                ('fpr','control','changed'),('after','post','post_n'),('old_after','prior_post','post_n')]:
            b[label]=b[num]/b[den]
        b.to_csv(out/(file+'.csv'))
        if file=='devices':
            print(b.loc[(slice(None),'voltage',['BLO','BHL']),['recall','before','fpr','after','old_after']])
    f=pd.read_csv(out/'by_fold.csv')
    print('Failed splits',sum(f.fpr>=.01),sum(f.clean_fpr>=.01))


if __name__=='__main__':
    run(HERE/sys.argv[1],json.loads(sys.argv[2]),sys.argv[3])
