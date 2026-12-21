"""Extra development starts drawn from the validation cycles, never from test cycles."""
from rules_nn import *
from drive_nets import Network,torch,score
import pair,sequence,load_model

def build_dev(dest):
    dest.mkdir(exist_ok=False)
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        groups=np.unique(a['g'][tr])
        raw=n['x'][np.isin(n['g'],groups)]
        ref=training(a,n,tr)
        models=[]
        for arch,state in zip(('tcn','gru'),torch.load(DIR/'pilot'/f'{m}.pt',map_location='cpu',weights_only=True)):
            model=Network(arch,35)
            model.load_state_dict(state)
            models.append(model.eval())
        point=pair.train(n,groups)
        burst=sequence.train_sequence(n,groups)
        legacy=load_model.fit_models(n,groups)
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][va]),4)):
            assert not set(chunk)&set(a['g'][te])
            x,g,cases=loaded_series(n,chunk,raw,41994+part)
            p=score(x,g,ref,models)
            q=load_model.score_loaded(x,g,legacy)
            s,b=[pair.score(x,g,model) for model in (point,burst)]
            np.savez_compressed(dest/f'{m}_{part}.npz',p=p,q=q,s=s,b=b)
        print(m,flush=True)


def measure(src,out):
    rows=[]
    for m in MODES:
        a,n=read(m),normal(m)
        name,tr,va,te=next(plan(a))
        raw=n['x'][np.isin(n['g'],a['g'][tr])]
        *_,ref,p,cal=prepare_fold(m,a,n,name,tr,va,te)
        for part,chunk in enumerate(np.array_split(np.unique(a['g'][va]),4)):
            x,g,cases=loaded_series(n,chunk,raw,41994+part)
            d=np.load(src/f'{m}_{part}.npz')
            obs=observations(x,g,d['q'],d['s'],d['b'],ref)
            flags=combine(x,g,obs,d['p'],np.zeros(len(g),bool),cal)
            off=0
            for sample,i,j,start in cases:
                w=slice(off+start,off+start+32)
                u=slice(start,start+32)
                diff=abs(sample[u,j]-n['x'][n['g']==i,j][u])
                high=(diff>0)&(sample[u,j-1]>=1000)
                for k,flag in flags.items():
                    rows.append([m,k,'BLO' if j==2 else 'BHL',sum(high),sum(flag[w]&high)])
                off+=len(sample)
    z=pd.DataFrame(rows,columns=['mode','point','drive','high','caught']).groupby(['mode','point','drive']).sum()
    z['recall']=z.caught/z.high
    z.to_csv(out,mode='x')
    print(z.recall.unstack(['mode','drive']).round(4))


if __name__=='__main__':
    if '--build' in sys.argv:
        build_dev(DIR/'val_cache')
    measure(DIR/'val_cache',DIR/sys.argv[1])
