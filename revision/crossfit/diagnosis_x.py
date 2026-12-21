from audit_x import interval
from context_x import *

out=XDIR/'diagnosis'
out.mkdir(exist_ok=False)
root=XDIR/'results'
s=pd.read_csv(root/'calibration.csv')
for k in ['forecast_mae','product_mae']:
    print(k,np.average(s[k],weights=s.n))
d=pd.read_csv(root/'cases.csv')
p=d.pivot(index=['mode','split','group'],columns='point',values='fp')
p=p[['pair_only','voted','plain_filter','hard_filter','strictest']]
p=p[p.max(axis=1)>0].reset_index()
p.to_csv(out/'alarm_sources.csv',index=False)
print(p.query("mode=='optimized' and split=='fresh2'").to_string(index=False))
rows=[]
for label in ['old','new']:
    t=pd.read_csv(root/label/'trials.csv')
    rng=np.random.default_rng(19763)
    sums=[]
    for m in MODES:
        v=t[t['mode']==m].groupby(['group','point'])[['high','caught','matched']].sum().unstack()
        a,b='strictest','pair_only'
        y=v[[('high',a),('caught',a),('caught',b),('matched',a),('matched',b)]].to_numpy()
        sums.append(y[rng.integers(len(y),size=(5000,len(y)))].sum(1))
    rows.append(interval(label,a,b,'all','all',sum(sums)))
df=pd.DataFrame(rows,columns=pd.read_csv(XDIR/'audit/intervals.csv').columns)
df.to_csv(out/'secondary.csv',index=False)
print(df.to_string(index=False))
