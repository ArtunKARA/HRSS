"""Recompute primary decisions using only newly rebuilt integer scores."""
from evaluate import OUT,ROOT,read,np,pd,paired
from cusum import fit,rail
from model import bases

def verify(dest):
    dest.mkdir(exist_ok=False)
    r=pd.read_csv(OUT/'cusum/folds.csv')
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    rows=[]
    for m in ['standard','optimized']:
        x,t,g,y=read(m,'anomalous')
        nx,nt,ng,_=read(m,'normal')
        groups=meta[(meta['mode']==m)&(meta.kind=='power')].group
        assert x.dtype.kind=='i' and nx.dtype.kind=='i'
        paths=sorted((OUT/'integer_replay').glob(m+'_*.npz'))
        assert len(paths)==23
        for path in paths:
            split=path.stem.split('_')[1]
            z=np.load(path)
            original=np.load(ROOT/'joint'/('fresh' if split.startswith('fresh') else 'budget')/path.name)
            for key in ['tr','va','te','clean','motion','power','limit','cutoff']:
                np.testing.assert_array_equal(z[key],original[key])
            tr,va,k,c=[z[key] for key in ['tr','va','te','clean']]
            assert not set(g[tr])&set(g[np.r_[va,k]]) and not set(g[va])&set(g[k])
            train=np.isin(ng,g[tr])
            model=fit(np.c_[nx[train],ng[train]])
            def replay(xx,tt,gg,start):
                ix=slice(start,start+len(xx))
                p=z['power'][ix]/z['limit']
                motion=z['motion'][ix]
                def decide(w):
                    base=bases(xx[w],tt[w],gg[w],p[w],motion[w],(nx[train],nt[train]),z['cutoff'],None)['guard']
                    delta=rail(xx[w],gg[w],model)['cusum'].any(1)
                    return base,delta
                base,delta=decide(slice(None))
                for w in [slice(None,117),slice(None,len(xx)//2),gg==gg[-1]]:
                    a,b=decide(w)
                    np.testing.assert_array_equal(a,base[w])
                    np.testing.assert_array_equal(b,delta[w])
                return base,delta
            b,d=replay(x[k],t[k],g[k],len(va))
            cb,cd=replay(nx[c],nt[c],ng[c],len(va)+len(k))
            mask=paired(g,k)
            pred=b|d
            ctrl=cb|cd
            np.savez_compressed(dest/path.name,index=k,base=b,rail=d,pred=pred,clean=c,control=ctrl,model=model)
            for label in ['original','earlier','full']:
                take=mask if label!='full' else np.ones(len(k),bool)
                ix=k[take]
                truth=y[ix+int(label=='earlier')]
                power=truth&np.isin(g[ix],groups)
                p=pred[take]
                vals=[sum(p&truth),sum(truth),sum(p&~truth),sum(~truth),sum(p&power),sum(power),ctrl.sum(),len(ctrl)]
                s=r[(r['mode']==m)&(r.split==split)&(r.label==label)&(r.key=='guard_cusum')].iloc[0]
                assert vals==s[['tp','pos','fp','neg','hit','power','clean_fp','clean_n']].tolist()
                assert 100*vals[2]<vals[3] and 100*vals[6]<vals[7]
                if m=='optimized' and split in ('group1','block4'):
                    assert vals[4]*5>vals[5]*4
                rows.append([m,split,label,*model,*vals])
    a=pd.DataFrame(rows,columns='mode split label step size drift cut tp pos fp neg hit power clean_fp clean_n'.split())
    assert len(a)==138
    a['fpr']=a.fp/a.neg
    a['recall']=a.hit/a.power
    a['f1']=2*a.tp/(a.pos+a.tp+a.fp)
    a.to_csv(dest/'folds.csv',index=False)
    stats=r[r.key.isin(['guard_cusum','guard_none','dual_cusum','dual_none'])&r.split.str.startswith('group')]
    b=stats.groupby(['mode','key','label'])[['hit','power','tp','pos','fp','neg']].sum()
    b['f1']=2*b.tp/(b.pos+b.tp+b.fp)
    b['recall']=b.hit/b.power
    b.to_csv(dest/'pooled.csv')
    print('46 integer score files matched, 138 evaluations verified.')

if __name__=='__main__':
    verify(OUT/'verified')
