"""Run frozen rules on grouped replay and archived perturbation draws."""
from policy_seq import *


def compare(x,g,q,s,b,base,cut,ref,sc,limits,z,cal):
    prev=original(x,g,q,s,b,base,cut)
    obs=observations(x,g,q,s,b,ref)
    return decisions(x,g,obs,sc,prev,limits,z,cal)


def stress(m,a,n,tr,te,ref,cut,controls,clean,bounds,label,cal):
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
        predictions=compare(x,g,data['q'],s,b,base,cut,ref,sc,bounds,z,cal)
        off=0
        for sample,i,j,start in cases:
            w=slice(off+start,off+start+32)
            after=slice(off+start+32,min(off+start+44,off+len(sample)))
            u=slice(start,start+32)
            diff=abs(sample[u,j]-n['x'][n['g']==i,j][u])
            assert sample[start,j-1]>=1000
            high=(diff>0)&(sample[u,j-1]>=1000)
            for point,p in predictions.items():
                ctrl=controls[point][clean==i]
                np.testing.assert_array_equal(ctrl[:start],p[off:off+start])
                alarms=p[w]
                yield dict(point=point,mode=m,group=i,start=start,drive='BLO' if j==2 else 'BHL',
                    high=sum(high),caught=sum(alarms&high),matched=sum(ctrl[u]&high),
                    unit=sum((diff==1)&high),unit_hits=sum((diff==1)&high&alarms),
                    post=sum(p[after]),post_n=len(p[after]),detected=int(any(alarms&high)),eligible=int(any(high)))
            off+=len(sample)
        assert off==len(g)


def run(out):
    out.mkdir(exist_ok=False)
    cases=[]
    trials={"old":[],"new":[]}
    sources=[]
    diagnostics=[]
    for m in MODES:
        a,n=read(m),normal(m)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            x,g,c,q,s,b,cut,ref,sc,bounds,calobs,nc=prepare_cost(m,a,n,name,tr,va,te)
            z,cal,stats=calibrate(m,name,tr,va,te,x,g,c,sc,nc,calobs)
            diagnostics.extend(stats)
            z=z[:-nc]
            x,g,q,s,b,sc=x[:-c],g[:-c],q[:-nc],s[:-c],b[:-c],sc[:,:-nc]
            base=fold(m,a,n,name,tr,va,te,CFG)
            predictions=compare(x,g,q,s,b,base,cut,ref,sc,bounds,z,cal)
            for mask in [np.arange(len(x))<len(va)+117,g==g[-1]]:
                check=compare(x[mask],g[mask],q[mask[events(x,g)]],s[mask],b[mask],base[mask],cut,ref,sc[:,mask[events(x,g)]],bounds,z[mask[events(x,g)]],cal)
                for point in predictions:
                    np.testing.assert_array_equal(check[point],predictions[point][mask])
            clean=n['g'][np.isin(n['g'],a['g'][te])]
            controls={}
            for point,p in predictions.items():
                _,t,ctrl=np.split(p,[len(va),len(va)+len(te)])
                controls[point]=ctrl
                for i in np.unique(a['g'][te]):
                    k=a['g'][te]==i
                    y=a['y'][te][k]
                    u=ctrl[clean==i]
                    cases.append(dict(point=point,mode=m,split=name,group=i,tp=sum(y&t[k]),
                        pos=sum(y),fp=sum((y==0)&t[k]),neg=sum(y==0),clean_fp=sum(u),clean_n=len(u)))
            ix=slice(len(va),len(va)+len(te))
            legacy=np.load(ROOT/'joint'/('fresh' if name.startswith('fresh') else 'budget')/f'{m}_{name}.npz')
            power=legacy['power'][ix]>=legacy['limit']
            prev=predictions['hybrid'][ix]
            fp=prev&(a['y'][te]==0)
            new=predictions['check'][ix]
            sources.append(dict(mode=m,split=name,step=ref[0],prev_fp=sum(fp),power_overlap=sum(power&fp),
                        fp_removed=sum(fp&~new),new_fp=sum(new&~prev&(a['y'][te]==0)),
                        lost_tp=sum(prev&~new&(a['y'][te]==1)),added_tp=sum(new&~prev&(a['y'][te]==1))))
            if name=='block4':
                for label in trials:
                    trials[label].extend(stress(m,a,n,tr,te,ref,cut,controls,clean,bounds,label,cal))
    pd.DataFrame(diagnostics).to_csv(out/'calibration.csv',index=False)
    pd.DataFrame(sources).to_csv(out/'sources.csv',index=False)
    d=pd.DataFrame(cases)
    d.to_csv(out/'cases.csv',index=False)
    ref=pd.read_csv(WORK/'results/cases.csv').query("point=='hybrid'").drop(columns='point')
    pd.testing.assert_frame_equal(d.query("point=='hybrid'")[ref.columns].reset_index(drop=True),ref.reset_index(drop=True))
    for label,rows in trials.items():
        (out/label).mkdir()
        frame=pd.DataFrame(rows)
        if label=="old":
            archived=pd.read_csv(WORK/'results/new/trials.csv').query("point=='hybrid'").drop(columns='point')
            pd.testing.assert_frame_equal(frame.query("point=='hybrid'")[archived.columns].reset_index(drop=True),archived.reset_index(drop=True))
        summarize(out/label,d,frame)


def summarize(out,d,t):
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    d=d.merge(meta[['mode','group','kind']],on=['mode','group'],validate='many_to_one')
    for k in ['tp','pos']:
        d['power_'+k]=d[k].where(d.kind=='power',0)
    d['protocol']=d.split.str.replace(r'^(group|check|repeat|fresh)\d$',r'\1',regex=True)
    for key in ['split','protocol']:
        z=d.groupby(['point','mode',key])[['tp','pos','fp','neg','clean_fp','clean_n','power_tp','power_pos']].sum()
        z['f1']=2*z.tp/(z.pos+z.tp+z.fp)
        z['fpr']=z.fp/z.neg
        z['control_fpr']=z.clean_fp/z.clean_n
        z['power']=z.power_tp/z.power_pos.replace(0,np.nan)
        z.to_csv(out/(key+'.csv'))
        if key=='split':
            assert len(z)==46*25
            f=z.groupby(level=0).agg(worst=('fpr','max'),violations=('fpr',lambda v:sum(v>=.01)),control=('control_fpr','max'))
        else:
            for m in MODES:
                u=z.xs((m,'group'),level=('mode','protocol'))
                f[m+'_fp']=u.fp
                f[m+'_power']=u.power
    t.to_csv(out/'trials.csv',index=False)
    for fields,file in [(['point','mode','drive'],'drives'),(['point'],'pooled')]:
        b=t.groupby(fields)[['high','caught','matched','unit','unit_hits','post','post_n','detected','eligible']].sum()
        b['recall']=b.caught/b.high
        b['after']=b.post/b.post_n
        b.to_csv(out/(file+'.csv'))
        if file=='drives':
            print(b.recall.unstack(['mode','drive']).round(4))
    f=f.join(b[['recall','after']])
    f.to_csv(out/'comparison.csv')
    print(f.round(4).to_string())


if __name__=='__main__':
    run(SEQ_ROOT/sys.argv[1])
