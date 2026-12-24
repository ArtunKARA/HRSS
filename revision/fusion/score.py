from combine import decide,reference
from train import OUT,ROOT,np,pd,prepare,data

def replay(m,a,n,path):
    d,groups,x,g=prepare(a,n,path.name)
    saved=np.load(path)
    for name in ['tr','va','te']:
        np.testing.assert_array_equal(saved[name],d[name])
    mask=np.isin(n['g'],groups)
    ref=reference(*(n[k][mask] for k in ('x','t','g')))
    va,k,c=d['va'],d['te'],d['clean']
    t=np.r_[a['t'][np.r_[va,k]],n['t'][c]]
    args=(x,t,g,d['power'][:len(g)],d['motion'][:len(g)],saved['state'],saved['refresh'])
    def calc(ix):
        return decide(*(v[ix] for v in args),ref,d['limit'],d['cutoff'],m=='standard')
    pred=calc(slice(None))
    for ix in (slice(None,len(va)+117),slice(len(va),len(va)+len(k)),g==g[-1]):
        for name,v in calc(ix).items():
            np.testing.assert_array_equal(v,pred[name][ix])
    tests={};controls={}
    for name,p in pred.items():
        _,tests[name],controls[name]=np.split(p,[len(va),len(va)+len(k)])
    power=np.load(ROOT/'lattice/verified'/path.name)
    np.testing.assert_array_equal(power['index'],k)
    np.testing.assert_array_equal(power['pred'],tests['power'])
    np.testing.assert_array_equal(power['control'],controls['power'])
    return k,c,tests,controls

def run(out):
    out.mkdir(exist_ok=False)
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    rows=[];cycles=[]
    for m in ('optimized','standard'):
        a,n=data(m)
        kinds=meta[meta['mode']==m].set_index('group').kind
        paths=sorted((OUT/'models').glob(m+'_*.npz'))
        assert len(paths)==23
        for path in paths:
            name=path.stem.split('_')[1]
            k,c,preds,ctrl=replay(m,a,n,path)
            np.savez_compressed(out/path.name,index=k,clean=c,**preds,**{'clean_'+r:p for r,p in ctrl.items()})
            g=a['g'][k]
            paired=np.r_[np.diff(g)==0,False]
            np.testing.assert_array_equal(k[paired]+1,k[np.flatnonzero(paired)+1])
            for label,ix,off in [('original',paired,0),('earlier',paired,1),('full',np.ones(len(k),bool),0)]:
                j=k[ix]
                truth=a['y'][j+off].astype(bool)
                h=g[ix]
                power=truth&(kinds[h].to_numpy()=='power')
                for rule,v in preds.items():
                    p=v[ix]
                    rows.append([m,name,label,rule,(truth&p).sum(),truth.sum(),(p&~truth).sum(),(~truth).sum(),
                                 (p&power).sum(),power.sum(),ctrl[rule].sum(),len(c)])
                    if name.startswith('group') or name in ('block3','block4'):
                        for group in np.unique(h):
                            z=h==group
                            cycles.append([m,name,label,rule,group,kinds[group],(truth&p&z).sum(),
                                           (truth&z).sum(),(p&~truth&z).sum(),(~truth&z).sum()])
    r=pd.DataFrame(rows,columns='mode split label rule tp pos fp neg hit power clean_fp clean_n'.split())
    r['fpr']=r.fp/r.neg
    r['recall']=r.hit/r.power
    r['f1']=2*r.tp/(r.tp+r.pos+r.fp)
    r.to_csv(out/'folds.csv',index=False)
    pd.DataFrame(cycles,columns='mode split label rule cycle kind tp pos fp neg'.split()).to_csv(out/'cycles.csv',index=False)
    b=r[r.split.str.startswith('group')].groupby(['mode','label','rule'])[['tp','pos','fp','neg','hit','power']].sum()
    b['f1']=2*b.tp/(b.tp+b.pos+b.fp)
    b['recall']=b.hit/b.power
    b.to_csv(out/'groups.csv')
    z=r.groupby(['rule','label']).agg(worst=('fpr','max'),failures=('fpr',lambda x:sum(x>=.01)),passing=('recall',lambda x:sum(x>.8)))
    for m,s in [('optimized','block4'),('optimized','group1'),('standard','block3')]:
        u=r[(r['mode']==m)&(r.split==s)].set_index(['rule','label'])
        z[s+'_f1']=u.f1
        z[s+'_power']=u.recall
    z.to_csv(out/'summary.csv')
    print(z.round(5).to_string())

if __name__=='__main__':
    run(OUT/'scores')
