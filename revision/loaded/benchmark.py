"""Evaluate frozen detectors, keeping clean controls outside the prediction path."""
from detector import *
from loaded_trials import loaded_series,SEED


def apply_all(x,g,q,s,b,base,cuts):
    z=evidence_loaded(x,g,q,s,b)
    out={'previous':base}
    for k in POINTS:
        out[k]=infer(x,g,z,base,cuts[k],k)
    return out


def assess(folder,target=False):
    folder.mkdir(exist_ok=False)
    trials_out=[]
    records=[]
    cutrows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        assert set(a['g'])==set(n['g'])
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            key=f'{m}_{name}'
            data=np.load(OUT/'scores'/(key+'.npz'))
            for f,ids in zip(['tr','va','te'],[tr,va,te]):
                np.testing.assert_array_equal(data[f],ids)
            x,g,_,_,c=load_fold(m,a,n,name,tr,va,te)
            s,b=learned(key)
            r=sum(events(x[-c:],g[-c:]))
            q=data['q']
            cal=evidence_loaded(x[-c:],g[-c:],q[-r:],s[-c:],b[-c:])[0]
            cuts={k:thresholds(cal,k) for k in POINTS}
            cutrows.extend([[m,name,k,*v] for k,v in cuts.items()])
            x,g=x[:-c],g[:-c]
            base=fold(m,a,n,name,tr,va,te,CFG)
            pred=apply_all(x,g,q[:-r],s[:-c],b[:-c],base,cuts)
            for mask in [np.arange(len(g))<len(va)+113,g==g[-1]]:
                check=apply_all(x[mask],g[mask],q[:-r][mask[events(x,g)]],
                           s[:-c][mask],b[:-c][mask],base[mask],cuts)
                for k in pred:
                    np.testing.assert_array_equal(check[k],pred[k][mask])
            clean=n['g'][np.isin(n['g'],a['g'][te])]
            controls={}
            for k,result in pred.items():
                _,t,ctrl=np.split(result,[len(va),len(va)+len(te)])
                controls[k]=ctrl
                for i in np.unique(a['g'][te]):
                    sel=a['g'][te]==i
                    y=a['y'][te][sel]
                    u=ctrl[clean==i]
                    records.append([k,m,name,i,sum(y&t[sel]),sum(y),sum((y==0)&t[sel]),sum(y==0),sum(u),len(u)])
            if name=='block4':
                trials_out.extend(paired(m,a,n,tr,te,cuts,controls,clean,target))
    pd.DataFrame(cutrows,columns=['mode','split','point','BLO','BHL']).to_csv(folder/'cuts.csv',index=False)
    df=pd.DataFrame(records,columns=['point','mode','split','group','tp','pos','fp','neg','clean_fp','clean_n'])
    df.to_csv(folder/'cases.csv',index=False)
    ref=pd.read_csv(HERE/'final'/'cases.csv')
    pd.testing.assert_frame_equal(df[df.point=='previous'][ref.columns].reset_index(drop=True),ref)
    summary(df,folder)
    stress=pd.DataFrame(trials_out)
    stress.to_csv(folder/'trials.csv',index=False)
    details(stress,folder)


def paired(m,a,n,tr,te,cuts,controls,clean,target):
    limits=np.load(BASE/'steady'/f'{m}_block4.npz')['limits']
    grid=grids(n['x'][np.isin(n['g'],a['g'][tr])])[0].astype(int)
    if target:
        ref=n['x'][np.isin(n['g'],a['g'][tr])]
        work=(loaded_series(n,chunk,ref,SEED+i) for i,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)))
    else:
        work=generate(m,a,n,tr,te,NEW,1)
    for part,(x,g,cases) in enumerate(work):
        data=np.load(OUT/'target'/f'{m}_target_{part}.npz' if target else OUT/'scores'/f'{m}_new_{part}.npz')
        d=np.load(OUT/('target' if target else 'replay')/f'{m}_{part}.npz')
        old=d['old']
        first=old|policy(x,g,evidence(x,g,d['s']),old,limits).any(1)
        s,b=data['s'],data['b']
        base=decide(x,g,s,b,first,CFG,grid)
        result=apply_all(x,g,data['q'],s,b,base,cuts)
        off=0
        for sample,i,j,start in cases:
            w=slice(off+start,off+start+32)
            after=slice(off+start+32,min(off+start+44,off+len(sample)))
            u=slice(start,start+32)
            diff=abs(sample[u,j]-n['x'][n['g']==i,j][u])
            valid=diff>0
            loaded=valid&(sample[u,(j//3)*3+1]>=1000)
            for k,flags in result.items():
                ctrl=controls[k][clean==i]
                np.testing.assert_array_equal(ctrl[:start],flags[off:off+start])
                alarms=flags[w]
                yield dict(point=k,mode=m,group=i,start=start,drive=['BLO','BHL','BHR','BRU','HR','HL'][j//3],
                    family='voltage' if j%3 else 'position',changed=sum(valid),hits=sum(alarms&valid),
                    high=sum(loaded),caught=sum(alarms&loaded),matched=sum(ctrl[u]&loaded),
                    unit=sum((diff==1)&loaded),unit_hits=sum((diff==1)&loaded&alarms),
                    post=sum(flags[after]),post_n=len(flags[after]))
            off+=len(sample)
        assert off==len(g)


def summary(df,folder):
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    d=df.merge(meta[['mode','group','kind']],on=['mode','group'],validate='many_to_one')
    assert len(d)==len(df)
    for key in ['tp','pos']:
        d['power_'+key]=d[key].where(d.kind=='power',0)
    d['protocol']=d.split.str.replace(r'^(group|check|repeat|fresh)\d$',r'\1',regex=True)
    for key in ['split','protocol']:
        t=d.groupby(['point','mode',key])[['tp','pos','fp','neg','clean_fp','clean_n','power_tp','power_pos']].sum()
        t['f1']=2*t.tp/(t.pos+t.tp+t.fp)
        t['fpr']=t.fp/t.neg
        t['control_fpr']=t.clean_fp/t.clean_n
        t['power']=t.power_tp/t.power_pos.replace(0,np.nan)
        t.to_csv(folder/(key+'.csv'))
        if key=='split':
            assert len(t)==46*(1+len(POINTS))
            print(t.groupby(level=0).agg({'fpr':['max',lambda z:sum(z>=.01)],'control_fpr':'max'}).round(5))


def details(z,folder):
    def rates(t):
        t['recall']=t.hits/t.changed
        t['loaded_recall']=t.caught/t.high.replace(0,np.nan)
        t['recovery']=t.post/t.post_n
        return t
    fields=['changed','hits','high','caught','matched','unit','unit_hits','post','post_n']
    rates(z.groupby(['point','mode','family'])[fields].sum()).to_csv(folder/'families.csv')
    t=z[(z.family=='voltage')&z.drive.isin(['BLO','BHL'])]
    u=rates(t.groupby(['point','mode','drive'])[fields].sum())
    u.to_csv(folder/'drives.csv')
    print(u.loaded_recall.unstack(['mode','drive']).round(4))
    print(rates(t.groupby('point')[fields].sum()).round(4).to_string())
    rng=np.random.default_rng(982)
    rows=[]
    for (mode,drive),frame in t.groupby(['mode','drive']):
        frame=frame.groupby(['group','point'],as_index=False)[['caught','high']].sum()
        b=frame.pivot(index='group',columns='point',values='caught')
        h=frame[frame.point=='previous'].set_index('group').loc[b.index,'high']
        idx=rng.integers(len(b),size=(5000,len(b)))
        counts=h.values[idx].sum(1)
        old=b.previous.values[idx].sum(1)
        for k in POINTS:
            hits=b[k].values[idx].sum(1)
            ok=counts>0
            lo,hi=np.quantile(hits[ok]/counts[ok],[.025,.975])
            dl,dh=np.quantile((hits-old)[ok]/counts[ok],[.025,.975])
            rows.append([mode,drive,k,sum(h>0),sum(b[k]>0),lo,hi,dl,dh])
    pd.DataFrame(rows,columns=['mode','drive','point','eligible','detected','low','high','gain_low','gain_high']).to_csv(folder/'intervals.csv',index=False)


if __name__=='__main__':
    assess(OUT/sys.argv[1],'--target' in sys.argv)
