from pathlib import Path
import sys
from model import np,fit,rail,bases
import pandas as pd
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/'dual'))
from diagnose import paired
from policy import policies,reference

def read(m,source):
    df=pd.read_csv(f'Data/HRSS_{source}_{m}.csv')
    return (np.rint(df.iloc[:,2:].to_numpy()).astype(int),df.Timestamp.to_numpy(),
            df.Timestamp.diff().lt(0).cumsum().to_numpy(),df.Labels.to_numpy(bool))

def simulate(x,g,model,m):
    rng=np.random.default_rng(290431)
    for cycle in np.unique(g):
        sample=x[g==cycle]
        if len(sample)<32:continue
        h=np.zeros(len(sample),int)
        for j in (13,16):
            start=rng.integers(4,len(sample)-24)
            w=slice(start,start+24)
            gain=rng.choice([-1,1])*rng.uniform(.1,.4)
            p=sample[w,j]
            for name,q in [('gain',p*(1+gain)),('offset',p+gain*16000),('ramp',p*(1+gain*np.linspace(0,1,len(p))))]:
                z=sample.copy()
                z[w,j]=np.rint(q).clip(0,32767)
                mask=z[:,j]!=sample[:,j]
                for key,flag in rail(z,h,model).items():
                    v=flag[:,(j-13)//3]
                    yield [m,cycle,j,start,gain,name,key,mask.sum(),sum(v&mask),sum(v&~mask),sum(~mask)]

def run(out):
    out.mkdir(exist_ok=False)
    rows=[];stress=[];trace=[]
    meta=pd.read_csv(ROOT/'specialists/provenance.csv')
    for m in ('standard','optimized'):
        x,t,g,y=read(m,'anomalous')
        nx,nt,ng,_=read(m,'normal')
        power_groups=meta[(meta['mode']==m)&(meta.kind=='power')].group
        for path in sorted((ROOT/'dual/flags').glob(m+'_*.npz')):
            name=path.stem.split('_')[1]
            d=np.load(ROOT/'joint'/('fresh' if name.startswith('fresh') else 'budget')/path.name)
            tr,va,k,c=[d[key] for key in ('tr','va','te','clean')]
            assert not set(g[tr])&set(g[np.r_[va,k]]) and not set(g[va])&set(g[k])
            np.testing.assert_array_equal(c,np.flatnonzero(np.isin(ng,g[k])))
            train=np.isin(ng,g[tr])
            ref=(nx[train],nt[train])
            model=fit(np.c_[ref[0],ng[train]])
            high=np.load(path)['flag']
            old=np.load(ROOT/'dual/te'/path.name)
            np.testing.assert_array_equal(old['index'],k)
            def predict(xx,tt,gg,start):
                ix=slice(start,start+len(gg))
                p=d['power'][ix]/d['limit']
                motion=d['motion'][ix]
                dual=dict(policies(reference(*ref),xx,tt,gg,high[ix],p,motion,d['cutoff']))['high' if m=='standard' else 'guard0.8']
                b=bases(xx,tt,gg,p,motion,ref,d['cutoff'],dual)
                a=rail(xx,gg,model)
                for z in (slice(None,len(gg)//2),gg==gg[-1]):
                    for key,v in rail(xx[z],gg[z],model).items():
                        np.testing.assert_array_equal(v,a[key][z])
                return {key+'_'+method:base|flag for key,base in b.items()
                        for method,flag in [('none',False)]+[(u,v.any(1)) for u,v in a.items()]}
            pred=predict(x[k],t[k],g[k],len(va))
            np.testing.assert_array_equal(pred['dual_none'],old['high' if m=='standard' else 'guard0.8'])
            ctrl=predict(nx[c],nt[c],ng[c],len(va)+len(k))
            np.savez_compressed(out/path.name,index=k,model=model,keys=list(pred),flags=np.packbits(np.stack(list(pred.values())),axis=1),
                                controls=np.packbits(np.stack(list(ctrl.values())),axis=1),clean=c)
            if name=='block4':stress.extend(simulate(nx[c],ng[c],model,m))
            ok=paired(g,k)
            for lab,mask,offset in [('original',ok,0),('earlier',ok,1),('full',np.ones(len(k),bool),0)]:
                j=k[mask]
                truth=y[j+offset]
                power=truth&np.isin(g[j],power_groups)
                for key,flag in pred.items():
                    p=flag[mask]
                    rows.append([m,name,lab,key,*model[:2],np.sum(p&truth),truth.sum(),np.sum(p&~truth),sum(~truth),
                                 np.sum(p&power),power.sum(),ctrl[key].sum(),len(c)])
                    if (m,name) in [('optimized','group1'),('optimized','block4'),('standard','block3')]:
                        for i in np.unique(g[j][power]):
                            z=power&(g[j]==i)
                            trace.append([m,name,lab,key,i,np.sum(z&p),z.sum()])
        print(m,flush=True)
    r=pd.DataFrame(rows,columns='mode split label key step size tp pos fp neg hit power clean_fp clean_n'.split())
    r['fpr']=r.fp/r.neg
    r['recall']=r.hit/r.power
    r['f1']=2*r.tp/(r.tp+r.pos+r.fp)
    r.to_csv(out/'folds.csv',index=False)
    pd.DataFrame(stress,columns='mode cycle drive start gain type rule changed hits extra unchanged'.split()).to_csv(out/'stress.csv',index=False)
    pd.DataFrame(trace,columns='mode split label key cycle hit power'.split()).to_csv(out/'cycles.csv',index=False)
    a=r[r.label!='full']
    z=a.groupby('key').fpr.agg(['max',lambda x:sum(x>=.01)])
    for m,s in [('optimized','group1'),('optimized','block4'),('standard','block3')]:
        z=z.join(a[(a['mode']==m)&(a.split==s)].pivot(index='key',columns='label',values='hit').add_prefix(s))
    z.to_csv(out/'summary.csv')
    print(z.sort_values(['<lambda_0>','group1earlier'],ascending=[True,False]).head(12).to_string())

if __name__=='__main__':
    run(OUT/'results')

