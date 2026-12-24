from diagnose import inputs,load,paired,HERE,ROOT,np,pd
from policy import policies,reference
import sys

def evaluate(stage,out):
    out.mkdir(exist_ok=False)
    rows=[]
    for m in ('standard','optimized'):
        x,g,y,kind=inputs(m)
        t=pd.read_csv(f'Data/HRSS_anomalous_{m}.csv').Timestamp.to_numpy()
        normal=pd.read_csv(f'Data/HRSS_normal_{m}.csv')
        nx=normal.iloc[:,2:].to_numpy()
        nt=normal.Timestamp.to_numpy()
        ng=normal.Timestamp.diff().lt(0).cumsum().to_numpy()
        for path in sorted((HERE/'flags').glob(m+'_*.npz')):
            split=path.stem.split('_')[1]
            d,h=load(path)
            tr,va,te=d['tr'],d['va'],d['te']
            assert not set(g[tr])&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            train=np.isin(ng,g[tr])
            tree=reference(nx[train],nt[train])
            def predict(xx,tt,gg,start):
                ix=slice(start,start+len(xx))
                args=(xx,tt,gg,h[ix],d['power'][ix]/d['limit'],d['motion'][ix])
                def calc(z):
                    return dict(policies(tree,*(v[z] for v in args),d['cutoff']))
                allp=calc(slice(None))
                for z in (slice(None,len(xx)//2),gg==gg[-1]):
                    for key,val in calc(z).items():
                        np.testing.assert_array_equal(val,allp[key][z])
                return allp
            k=va if stage=='va' else te
            preds=predict(x[k],t[k],g[k],0 if stage=='va' else len(va))
            controls={}
            if stage=='te':
                c=d['clean']
                np.testing.assert_array_equal(c,np.flatnonzero(np.isin(ng,g[te])))
                controls=predict(nx[c],nt[c],ng[c],len(va)+len(te))
                np.savez_compressed(out/path.name,index=k,**preds)
            mask=paired(g,k)
            for name,v in preds.items():
                if stage=='va' and name.startswith('guard'): continue
                for label in ('original','earlier','full'):
                    ix=mask if label!='full' else np.ones(len(k),bool)
                    j=k[ix]
                    truth=y[j+int(label=='earlier')]
                    p=v[ix]
                    power=truth&(kind[j]=='power')
                    ctrl=controls.get(name,[])
                    rows.append([m,split,name,label,sum(p&truth),sum(truth),sum(p&~truth),sum(~truth),sum(p&power),sum(power),sum(ctrl),len(ctrl)])
    r=pd.DataFrame(rows,columns='mode split rule label tp pos fp neg hit power clean_fp clean_n'.split())
    r['fpr']=r.fp/r.neg
    r['recall_power']=r.hit/r.power
    r['f1']=2*r.tp/(r.tp+r.pos+r.fp)
    r.to_csv(out/'folds.csv',index=False)
    for m,u in r[r.label!='full'].groupby('mode'):
        print(m)
        z=u.groupby('rule').fpr.agg(['max',lambda a:sum(a>=.01)])
        for lab,b in u[u.split.str.startswith('group')].groupby('label'):
            q=b.groupby('rule').sum(numeric_only=True)
            z[lab]=q.hit/q.power
            z[lab+'F1']=2*q.tp/(q.tp+q.pos+q.fp)
        print(z.round(5).to_string())
if __name__=='__main__':
    stage=sys.argv[1]
    assert stage in ('va','te')
    evaluate(stage,HERE/stage)

