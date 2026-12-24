"""Cycle bootstrap against the archived guard alone using fixed test decisions."""
from evaluate import *

def compute(folder):
    rows=[]
    for m,i,a,tr,va,te in cases():
        guard=np.load(HERE.parent/'dual/te'/f'{m}_group{i}.npz')
        np.testing.assert_equal(te,guard['index'])
        old=guard['guard0.8'].astype(bool)
        for name in ['DGOT','TabQuantile']:
            d=np.load(folder/(name+'_eval')/f'{m}_{i}.npz')
            score=np.mean([d[model+'_long_linked'].astype(float) for model in ['LGB','RF','XGB']],axis=0)
            v,t=np.split(score,[len(va)])
            alarm=old|(t>max(v[a['y'][va]==0]))
            g=a['g'][te]
            for group in np.unique(g):
                k=np.flatnonzero(g==group)[:-1]
                assert (te[k]+1==te[k+1]).all()
                for shift in [0,1]:
                    y=a['y'][te[k]+shift].astype(bool)
                    rows.append([m,name,shift,group,y.sum(),old[k].sum(),(old[k]&y).sum(),alarm[k].sum(),(alarm[k]&y).sum()])
    c=pd.DataFrame(rows,columns='mode method shift cycle pos pred0 tp0 pred1 tp1'.split())
    result=[]
    for keys,z in c.groupby(['mode','method','shift']):
        z=z.sort_values('cycle')
        np.testing.assert_equal(z.cycle.to_numpy(),np.arange(len(z)))
        weights=np.random.default_rng(75942).multinomial(len(z),np.full(len(z),1/len(z)),size=5000)
        pos,p0,tp0,p1,tp1=(np.vstack([np.ones(len(z)),weights])@z[['pos','pred0','tp0','pred1','tp1']].values).T
        delta=2*tp1/np.maximum(1,p1+pos)-2*tp0/np.maximum(1,p0+pos)
        result.append([*keys,int(tp1[0]-tp0[0]),int((p1-p0-tp1+tp0)[0]),delta[0],*np.quantile(delta[1:],[.025,.975])])
    r=pd.DataFrame(result,columns='mode method shift extra_tp extra_fp delta low high'.split())
    r.to_csv(folder/'report/cascade_bootstrap.csv',mode='x',index=False)
    print(r.round(5).to_string(index=False))
if __name__=='__main__':
    compute(ROOT/sys.argv[1])
