"""New split seed. No archived predictions as inputs."""
from train import np,pd,data,OUT,ROOT,st,aligned
from combine import decide,reference
import fresh as f
from sklearn.model_selection import GroupKFold

def run(out):
    out.mkdir(exist_ok=False)
    records=[]
    for m in ('optimized','standard'):
        a,n=data(m)
        g=a['g']
        folds=[ix for _,ix in GroupKFold(5,shuffle=True,random_state=923181).split(g,groups=g)]
        for i,te in enumerate(folds):
            va=folds[(i+1)%5]
            tr=np.flatnonzero(~np.isin(g,g[np.r_[va,te]]))
            groups=np.unique(g[tr])
            assert not set(groups)&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            for path in (ROOT/'lattice/integer_replay').glob(m+'_*.npz'):
                assert not np.array_equal(np.load(path)['te'],te)
            train=np.isin(n['g'],groups)
            norm={k:n[k][train] for k in ('x','t','g')}
            ref=reference(norm['x'],norm['t'],norm['g'])
            cutoff=100*f.tolerance(norm['x'],norm['t'],norm['g'])
            tree=f.cKDTree(f.phase(norm['x'],norm['t']))
            cal=np.flatnonzero(np.isin(n['g'],g[va]))
            clean=np.flatnonzero(np.isin(n['g'],g[te]))
            j=np.r_[va,te]
            c=np.r_[cal,clean]
            x=np.vstack([a['x'][j],n['x'][c]])
            t=np.r_[a['t'][j],n['t'][c]]
            h=np.r_[g[j],n['g'][c]+len(g)]
            scores=[]
            for fn,args in [(f.original,()),(f.fit,())]+[(f.fit,(s,2)) for s in f.SEEDS]:
                support,models,r,b=fn(norm,groups,*args)
                np.testing.assert_array_equal(np.sort(np.r_[r,b]),groups)
                scores.append(f.predict(x,h,support,models))
            bag=f.combine(scores[2:],h).max(1)
            raw=(f.combine(scores[:2],h).max(1)+bag)/2
            power=f.confidence(raw,bag,h)
            limit=max(-np.log(.04),f.limits(power[:len(va)],a['y'][va]==0,power[len(j):len(j)+len(cal)],.004))
            dist,stall=f.detect(tree,x,t,h)
            motion=f.prior((np.minimum(dist,f.prior(dist,h))>cutoff)|stall,h)
            motion[np.r_[True,h[1:]!=h[:-1]]]=False
            state=st.score(x,h,*st.fit(norm,groups))
            refresh=aligned.infer(x,h,*aligned.fit_aligned(norm,groups))
            def predict(z):
                return decide(x[z],t[z],h[z],power[z],motion[z],state[z],refresh[z],ref,limit,cutoff,m=='standard')['fusion']
            p=predict(slice(None))
            test=p[len(va):len(j)]
            np.testing.assert_array_equal(test,predict(slice(len(va),len(j))))
            np.savez_compressed(out/f'{m}_{i}.npz',train=tr,val=va,test=te,flag=test,clean=clean,
                                control=p[-len(clean):],cutoff=cutoff,limit=limit)
            print(m,i,flush=True)
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    for path in sorted(out.glob('*.npz')):
        m,fold=path.stem.split('_')
        a,_=data(m)
        z=np.load(path)
        k=z['test']
        ix=np.r_[np.diff(a['g'][k])==0,False]
        assert np.array_equal(k[ix]+1,k[np.flatnonzero(ix)+1])
        for off in (0,1):
            y=a['y'][k[ix]+off].astype(bool)
            p=z['flag'][ix]
            power=y&np.isin(a['g'][k[ix]],meta[(meta['mode']==m)&(meta.kind=='power')].group)
            records.append([m,fold,off,sum(p&y),sum(y),sum(p&~y),sum(~y),sum(p&power),sum(power),z['control'].sum(),len(z['control'])])
    r=pd.DataFrame(records,columns='mode fold offset tp pos fp neg hit power clean_fp clean_n'.split())
    r['fpr']=r.fp/r.neg
    r['f1']=2*r.tp/(r.tp+r.fp+r.pos)
    r.to_csv(out/'folds.csv',index=False)
    print(r.groupby('offset').fpr.agg(['max',lambda x:sum(x>=.01)]))

if __name__=='__main__':
    run(OUT/'replication')
