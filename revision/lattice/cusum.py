import evaluate as ev
from model import fit as fit_grid,lag,error,np
from phase import static_table,bases

def events(x,g,j,model):
    p,v=x[:,j],x[:,j+1]
    k=np.r_[True,(g[1:]!=g[:-1])|(np.diff(p)!=0)|(np.diff(v)!=0)]
    h=g[k]
    u,w=p[k],v[k]
    z=error(u,w,*model)
    pos=x[k,12::3]
    moved=abs(pos-lag(pos,h))
    live=(moved>0).all(1)&(w>40)&(lag(np.ones(len(h)),h)>0)
    still=(moved==0).all(1)&(w>=23)&(w<=32)
    return k,h,u,w,z,live,still

def fit(train):
    model=fit_grid(train)
    # Preserve cycle boundaries during normal fitting.
    g=train[:,18]
    values=[]
    for j in (13,16):
        _,_,_,_,z,live,_=events(train[:,:18],g,j,model)
        values.extend(z[live])
    drift,cut=np.quantile(values,[.95,.999],method='higher')
    return *model,drift,cut

def accumulate(z,live,drift,cut):
    state=0.
    score=np.zeros(len(z))
    for i,v in enumerate(z):
        if not live[i]:
            state=0.
        else:
            state=max(0.,min(2*cut,state+min(v,2*cut)-drift))
        score[i]=state
    return score

def rail(x,g,model):
    assert x.dtype.kind=='i' and x.shape[1]==18
    step,size,drift,cut=model
    result={}
    a,b=static_table(step)
    for j in (13,16):
        k,h,u,w,z,live,still=events(x,g,j,(step,size))
        gap=np.where(a[u.clip(0,32767)],abs(b-w[:,None]),1000).min(1)
        hard=(u>=32768)|(u<0)
        idx=np.cumsum(k)-1
        s=accumulate(z,live,drift,cut)
        persistent=accumulate(z,live,drift,2*cut)
        for name,alarm in dict(cusum=s>cut,half=s>.5*cut,slow=persistent>cut,
                               conservative=persistent>1.5*cut,
                               instantaneous=live&(z>cut+drift)).items():
            for suffix,extra in [('',False),('_static',still&(gap>4)),('_gap',still&(z>cut))]:
                result.setdefault(name+suffix,[]).append((alarm|hard|extra)[idx])
    return {k:np.column_stack(v) for k,v in result.items()}

if __name__=='__main__':
    ev.fit=fit
    ev.rail=rail
    ev.bases=bases
    ev.run(ev.OUT/'cusum')
