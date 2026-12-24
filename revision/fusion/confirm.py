from train import OUT,ROOT,np,pd,data,prepare
from combine import lag,reference,decide
from model import bases

def filters(full,three,power,base,ratio,motion,g):
    seen=lag(full,g)
    confirmed=seen&lag(seen,g)
    rail=power&~base
    strong=ratio>=1.5
    return dict(fusion=full,three=three,confirm=full&(seen|strong),
                confirm2=full&(confirmed|strong),plain=full&seen,plain2=full&confirmed,
                threshold=full&(seen|(ratio>=1)),threshold2=full&(confirmed|(ratio>=1)),
                rail=full&(seen|rail|strong),rail2=full&(confirmed|rail|strong),
                other=full&(seen|motion|strong),other2=full&(confirmed|motion|strong),
                strict=three&(lag(three,g)|strong),strict2=three&(lag(three,g)&lag(lag(three,g),g)|strong))

def prior_runs(m,a,n):
    for path in sorted((OUT/'models').glob(m+'_*.npz')):
        d,groups,x,g=prepare(a,n,path.name)
        train=np.isin(n['g'],groups)
        ref=reference(n['x'][train],n['t'][train],n['g'][train])
        t=np.r_[a['t'][np.r_[d['va'],d['te']]],n['t'][d['clean']]]
        saved=np.load(path)
        p=d['power'][:len(g)]
        motion=d['motion'][:len(g)]
        b=bases(x,t,g,p/d['limit'],motion,ref[0],d['cutoff'],None)['guard']
        r=decide(x,t,g,p,motion,saved['state'],saved['refresh'],ref,d['limit'],d['cutoff'],m=='standard')
        old=np.load(OUT/'scores'/path.name)
        start=len(d['va'])
        args=[r['fusion'],r['three'],r['power'],b,p/d['limit'],motion,g]
        yield path.stem.split('_')[1],d['te'],start,len(d['clean']),args,old['fusion'],old['clean_fusion']

def additional(m):
    for i in range(5):
        name=f'{m}_{i}.npz'
        d=np.load(OUT/'replication'/name)
        z=np.load(OUT/'components'/name)
        args=[z[k] for k in ['full','three','power','base','ratio','motion','g']]
        yield 'extra'+str(i),d['test'],len(d['val']),len(d['clean']),args,d['flag'],d['control']

def run(out,extra):
    out.mkdir(exist_ok=False)
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    rows=[]
    for m in ('optimized','standard'):
        a,n=data(m)
        kinds=meta[(meta['mode']==m)&(meta.kind=='power')].group
        for name,k,start,nc,args,old,ctrl in (additional(m) if extra else prior_runs(m,a,n)):
            h=a['g'][k]
            np.testing.assert_array_equal(h,args[-1][start:start+len(k)])
            paired=np.r_[h[1:]==h[:-1],False]
            assert np.array_equal(k[paired]+1,k[np.flatnonzero(paired)+1])
            values=filters(*args)
            flags=filters(*(z[start:start+len(k)] for z in args))
            np.testing.assert_array_equal(flags['fusion'],old)
            np.testing.assert_array_equal(values['fusion'][-nc:],ctrl)
            for key,v in flags.items():
                np.testing.assert_array_equal(v,values[key][start:start+len(k)])
                assert not (v&~old).any()
                for label in ('original','earlier','full'):
                    ix=paired if label!='full' else np.ones(len(k),bool)
                    y=a['y'][k[ix]+int(label=='earlier')].astype(bool)
                    p=v[ix]
                    power=y&np.isin(h[ix],kinds)
                    rows.append([m,name,label,key,sum(y&p),sum(y),sum(~y&p),sum(~y),sum(power&p),sum(power),sum(values[key][-nc:]),nc])
            np.savez_compressed(out/f'{m}_{name}.npz',index=k,**flags)
    q=pd.DataFrame(rows,columns='mode split label rule tp pos fp neg hit power clean_fp clean_n'.split())
    q['fpr']=q.fp/q.neg
    q['recall']=q.hit/q.power
    q['f1']=2*q.tp/(q.pos+q.tp+q.fp)
    q.to_csv(out/'folds.csv',index=False)

if __name__=='__main__':
    import sys
    extra='--extra' in sys.argv
    run(OUT/('extra' if extra else 'confirmation'),extra)
