from model import np,lag,error
from functools import lru_cache

@lru_cache(None)
def static_table(step):
    q=np.arange(2048)*step//1000000
    w=q[:32]
    valid=(q[:,None]>=52*w)&(q[:,None]<=74*w)
    out=np.zeros((32768,len(w)),bool)
    i,j=np.where(valid)
    out[q[i]*w[j]%32768,j]=True
    return out,w

def rail(x,g,model):
    assert x.dtype.kind=='i'
    result={}
    a,b=static_table(model[0])
    for j in (13,16):
        p,v=x[:,j],x[:,j+1]
        k=np.r_[True,(g[1:]!=g[:-1])|(np.diff(p)!=0)|(np.diff(v)!=0)]
        h=g[k]
        u,w=p[k],v[k]
        z=error(u,w,*model)
        pos=x[k,12::3]
        moved=np.abs(pos-lag(pos,h))
        live=(moved>0).all(1)&(w>40)&(lag(np.ones(len(h)),h)>0)
        still=(moved==0).all(1)&(w>=23)&(w<=32)
        gap=np.where(a[u.clip(0,32767)],abs(b-w[:,None]),1000).min(1)
        static=still&(gap>4)
        hard=(u>=32768)|(u<0)
        idx=np.cumsum(k)-1
        for cut in (.1,.15):
            strong=live&(z>cut)
            prev=lag(strong,h)
            confirm=strong&prev
            recent=prev|lag(prev,h)
            hold=lag(confirm,h)|lag(lag(confirm,h),h)
            latch=hard|strong|(live&((recent&(z>.02))|hold))
            run=hard|strong|(live&recent)
            start=strong&~lag(live,h)
            accel=hard|start|confirm|(live&(hold|((z>.02)&recent)))
            for name,t in dict(latch=latch,run=run,accel=accel).items():
                for label,add in [('base',False),('static',static),('double',static&lag(static,h)),('severe',(z>cut)&still)]:
                    result.setdefault(f'{name}{cut}_{label}',[]).append((t|add)[idx])
    return {k:np.column_stack(v) for k,v in result.items()}

def bases(x,t,g,power,motion,ref,limit,dual):
    from model import bases as old
    d=old(x,t,g,power,motion,ref,limit,dual)
    del d['unfiltered'],d['power']
    strong=power>=1
    sustained=strong&lag(strong,g)
    for i in range(4):
        sustained &= lag(sustained,g)
    recent=np.zeros_like(strong)
    for _ in range(4):
        recent=lag(recent|sustained,g)
    d['sustain']=d['guard']|(recent&(power>.25))
    return d

if __name__=='__main__':
    import evaluate
    evaluate.rail=rail
    evaluate.bases=bases
    evaluate.run(evaluate.OUT/'phase')
