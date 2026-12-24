from generate import HERE,ROOT,np,data,sys
from rules import apply,reference
import pandas as pd

def arrays(m,a,n,path):
    d=np.load(path)
    scores=np.load(ROOT/'fusion/models'/path.name) if path.parent.name=='integer_replay' else d
    tr,va,te,c=(d[k] for k in ('tr','va','te','clean'))
    for k in ('tr','va','te'):
        np.testing.assert_array_equal(d[k],scores[k])
    g=a['g']
    assert not set(g[tr])&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
    np.testing.assert_array_equal(c,np.flatnonzero(np.isin(n['g'],g[te])))
    train=np.isin(n['g'],g[tr])
    ref=reference(*(n[k][train] for k in ('x','t','g')))
    j=np.r_[va,te]
    x=np.vstack([a['x'][j],n['x'][c]])
    t=np.r_[a['t'][j],n['t'][c]]
    ids=np.r_[g[j],n['g'][c]+len(g)]
    from generate import f
    tree=f.cKDTree(f.phase(n['x'][train],n['t'][train]))
    dist,stall=f.detect(tree,x,t,ids)
    motion=f.prior((np.minimum(dist,f.prior(dist,ids))>d['cutoff'])|stall,ids)
    motion[np.r_[True,ids[1:]!=ids[:-1]]]=False
    inputs=(x,t,ids,d['power'][:len(x)],motion,scores['state'],scores['refresh'])
    extra=(ref,d['limit'],d['cutoff'],m=='standard')
    return te,c,inputs,extra,slice(len(va),len(j))

def run(out,new=False,partial=False):
    out.mkdir(exist_ok=False)
    rows=[];detail=[]
    for m in ('standard','optimized'):
        a,n=data(m)
        files=sorted((HERE/'scores').glob(m+'_new*.npz')) if new else [
          *sorted((ROOT/'lattice/integer_replay').glob(m+'_*.npz')),*sorted((HERE/'scores').glob(m+'_extra*.npz'))]
        if not partial:assert len(files)==(1 if new else 28)
        for path in files:
            name=path.stem.split('_')[1]
            k,c,args,params,test=arrays(m,a,n,path)
            def predict(w):
                return apply(*(v[w] for v in args),*params)
            pred=predict(slice(None))
            if new:
                selected=(HERE/'frozen.txt').read_text(encoding='utf-8-sig').strip()
                pred={selected:pred[selected]}
            for w in (test,slice(None,test.start+97)):
                check=predict(w)
                for key,v in pred.items():
                    np.testing.assert_array_equal(check[key],v[w])
            if not new:
                if name.startswith('extra'):
                    old=np.load(ROOT/'fusion/replication'/f'{m}_{name[-1]}.npz')['flag']
                else:
                    old=np.load(ROOT/'fusion/scores'/path.name)['fusion']
                np.testing.assert_array_equal(pred['fusion'][test],old)
            np.savez_compressed(out/path.name,index=k,clean=c,keys=list(pred),flags=np.stack([v[test] for v in pred.values()]),
                                controls=np.stack([v[-len(c):] for v in pred.values()]))
            meta=pd.read_csv(ROOT/'specialists/provenance.csv')
            groups=meta[(meta['mode']==m)&(meta.kind=='power')].group
            h=a['g'][k]
            pair=np.r_[h[1:]==h[:-1],False]
            assert np.array_equal(k[pair]+1,k[np.flatnonzero(pair)+1])
            for label in ('original','earlier','full'):
                ok=pair if label!='full' else np.ones(len(k),bool)
                y=a['y'][k[ok]+int(label=='earlier')].astype(bool)
                power=y&np.isin(h[ok],groups)
                for key,v in pred.items():
                    p=v[test][ok]
                    rows.append([m,name,label,key,(p&y).sum(),y.sum(),(p&~y).sum(),(~y).sum(),(p&power).sum(),power.sum(),v[-len(c):].sum(),len(c)])
                    if (m,name) in [('standard','block3'),('optimized','block4'),('optimized','group1')]:
                        for i in np.unique(h[ok][power]):
                            z=power&(h[ok]==i)
                            detail.append([m,name,label,key,i,(p&z).sum(),z.sum()])
    r=pd.DataFrame(rows,columns='mode split label rule tp pos fp neg hit power clean_fp clean_n'.split())
    r['f1']=2*r.tp/(r.tp+r.pos+r.fp)
    r['fpr']=r.fp/r.neg
    r['recall']=r.hit/r.power
    r.to_csv(out/'folds.csv',index=False)
    if new:
        print(r.to_string(index=False))
        return
    pd.DataFrame(detail,columns='mode split label rule cycle hit power'.split()).to_csv(out/'cycles.csv',index=False)
    z=r.groupby('rule').agg(worst=('fpr','max'),fail=('fpr',lambda x:sum(x>=.01)))
    for m,s in [('standard','block3'),('optimized','block4'),('optimized','group1')]:
        u=r[(r['mode']==m)&(r.split==s)].groupby('rule')
        z[s+'_hits']=u.hit.min()
        z[s+'_f1']=u.f1.min()
    z.to_csv(out/'summary.csv')
    print(z.sort_values(['fail','block3_hits','block4_f1'],ascending=[True,False,False]).round(5).head(14))

if __name__=='__main__':
    run(HERE/sys.argv[1],'--new' in sys.argv,'--partial' in sys.argv)

