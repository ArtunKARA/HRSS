from common_np import *
out=DEST/'diagnosis'
out.mkdir(exist_ok=False)
rows=[]
for label in ('old','new'):
    d=pd.read_csv(DEST/'results'/label/'trials.csv')
    for (m,j),t in d.groupby(['mode','drive']):
        for size in ['one','larger']:
            t=t.copy()
            t['target']=t.unit if size=='one' else t.high-t.unit
            t['hits']=t.unit_hits if size=='one' else t.caught-t.unit_hits
            s=t.groupby('point')[['target','hits']].sum()
            assert s.target.nunique()==1
            rows.append([label,m,j,size,s.target.iloc[0],*[s.loc[p,'hits'] for p in ['strict','joint','cycle5','hybrid']]])
v=pd.DataFrame(rows,columns=['series','mode','drive','steps','n','strict','joint','cycle5','hybrid'])
v['gap']=v.hybrid-v.joint
v.to_csv(out/'gap.csv',index=False)
print(v.groupby(['series','steps'])[['n','joint','hybrid','gap']].sum())
print(v.query("series=='new'").to_string(index=False))
t=pd.read_csv(DEST/'results/new/split.csv')
t=t[t.point=='cycle5'].copy()
t['excess']=t.fp-((t.neg-1)//100)
t[t.excess>0].to_csv(out/'violations.csv',index=False)
print(t[t.excess>0][['mode','split','fp','neg','excess']])
