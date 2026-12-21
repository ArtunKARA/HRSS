"""Causal, drive-conditioned TCN and GRU. All time axes point from past to present."""
from replay_data import *
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
LENGTH=10
KIN=16
ARCHS=['tcn','gru']


def product_voltage(p,dw,grid):
    # All plausible latent voltage/current products. The observed voltage is excluded.
    values=grid[(grid>=6)&(grid<=130)]
    lookup=np.zeros(grid[-1]+1,bool)
    lookup[grid]=True
    out=[]
    for start in range(0,len(p),2048):
        sl=slice(start,start+2048)
        voltage=values[None,:,None]
        amp=(p[sl,None,None]+32768*np.arange(3))/voltage
        valid=(amp==amp.round())&(amp>=40)&(amp<850)&lookup[amp.astype(int).clip(0,grid[-1])]
        speed=dw[sl,None,None]
        cost=abs(amp-400)/120+abs(speed/1.4-voltage)/8
        rank=np.where(valid,cost,999).min(-1)
        choice=values[rank.argmin(1)]
        out.append(np.column_stack([choice,valid.sum((1,2)),rank.min(1).clip(0,10)]))
    return np.vstack(out)


def inputs(x,g,j,grid):
    w,p,v=x[:,3*j:3*j+3].T
    lag=lambda z:prior(z,g)
    step=w-lag(w)
    dw=abs(step)
    dp=p-lag(p)
    est,n,cost=product_voltage(p,dw,grid).T
    est=np.where(p<1000,0,np.where(n>0,est,dw.clip(0,160)/1.4))
    peer=3 if j==0 else 2
    kin=np.column_stack([np.full(len(x),j),w/900,p/30000,dw/100,step/100,dp/30000,
         lag(p)/30000,est/100,n/5,cost/5,(dw-est*1.4)/12,p>=1000,
         x[:,peer*3]/1000,x[:,peer*3+1]/30000,x[:,12]/1000,x[:,15]/1000])
    assert kin.shape[1]==KIN
    return kin.clip(-5,5),est


def waveform(v,kin,est,grid):
    p=np.rint(kin[:,:,2]*30000).astype(int)
    ix=np.searchsorted(grid,v)
    steps=np.arange(-5,6)
    u=grid[(ix[:,:,None]+steps).clip(1,len(grid)-1)]
    lookup=np.zeros(grid[-1]+1,bool)
    lookup[grid]=True
    ok=np.zeros_like(u,bool)
    for wrap in [0,32768,65536]:
        current=(p[:,:,None]+wrap)/u
        ok|=(current==current.round())&(current>=30)&(current<=850)&lookup[current.astype(int).clip(0,grid[-1])]
    dist=np.where(ok,abs(steps),8).min(-1)
    gap=v-est
    dv=np.diff(v,axis=1,prepend=v[:,:1])
    motion=kin[:,:,3]*100
    fast=(v>=75)|(motion>110)
    return np.stack([v/100,gap/3,abs(gap)/3,dv/4,abs(dv)/4,(motion-1.4*v)/6,
        dist,dist==0,dist==1,dist>=2,dist>=3,dist>=4,dist/(1+fast.astype(int)),
        fast,(p>=1000)&(motion>4),ok[:,:,4],ok[:,:,6],ok[:,:,3],ok[:,:,7]],axis=2).clip(-5,5)


def windows(x,g,j,grid):
    kin,est=inputs(x,g,j,grid)
    # Left-pad with the initial state, never another cycle or a future sample.
    i=np.arange(len(g))
    first=np.maximum.accumulate(np.where(np.r_[True,g[1:]!=g[:-1]],i,0))
    sel=np.flatnonzero(x[:,3*j+1]>=1000)
    idx=np.maximum(first[sel,None],sel[:,None]+np.arange(1-LENGTH,1))
    return sel,kin[idx],est[idx],x[idx,3*j+2]


class Tower(nn.Module):
    def __init__(self,arch,dim,width):
        super().__init__()
        self.arch=arch
        if arch=='tcn':
            self.enter=nn.Linear(dim,width)
            self.layers=nn.ModuleList([nn.Conv1d(width,width,3,dilation=d) for d in [1,2,4]])
        else:
            self.rnn=nn.GRU(dim,width,batch_first=True)

    def forward(self,x):
        if self.arch=='gru':
            return self.rnn(x)[0][:,-1]
        h=F.silu(self.enter(x)).transpose(1,2)
        for conv in self.layers:
            h=h+F.silu(conv(F.pad(h,(2*conv.dilation[0],0))))
        return h[:,:,-1]


class Network(nn.Module):
    def __init__(self,arch,dim):
        super().__init__()
        self.forecast=nn.Sequential(Tower(arch,KIN,12),nn.Linear(12,1))
        self.burst=Tower(arch,dim,24)
        self.classifier=nn.Sequential(nn.Linear(26,16),nn.SiLU(),nn.Linear(16,2))

    def forward(self,x):
        correction=self.forecast(x[:,:,:KIN])
        residual=x[:,-1,KIN+1:KIN+2]-correction.detach()
        logits=self.classifier(torch.cat([self.burst(x),residual,residual.abs()],1))
        return correction[:,0],logits


def examples(n,groups,ref):
    rng=np.random.default_rng(417)
    mask=np.isin(n['g'],groups)
    x=n['x'][mask].astype(int)
    g=n['g'][mask]
    scale=np.ptp(np.percentile(x,[1,99],axis=0),axis=0)
    support=grids(x)[0]
    k=events(x,g)
    x,g=x[k],g[k]
    feats,labels=[],[]
    for j in (0,1):
        _,kin,est,v=windows(x,g,j,ref[1])
        for rep in range(9):
            start=rng.integers(-2,LENGTH,size=(len(v),1))
            end=start+rng.integers(6,14,size=(len(v),1))
            on=(np.arange(LENGTH)>=start)&(np.arange(LENGTH)<end)&(rep>1)
            noise=rng.normal(size=v.shape)*scale[3*j+2]*rng.uniform(.019,.042,(len(v),1))
            u=v.copy()
            u[on]=project(v[on]+np.rint(noise[on]),support)
            features=np.concatenate([kin,waveform(u,kin,est,ref[1])],axis=2)
            feats.append(features.astype('float32'))
            labels.append(np.column_stack([(v[:,-1]-est[:,-1])/3,u[:,-1]!=v[:,-1],on[:,-1]]))
    return torch.from_numpy(np.vstack(feats)),torch.tensor(np.vstack(labels),dtype=torch.float32)


def fit_temporal(n,groups,ref):
    X,Y=examples(n,groups,ref)
    models=[]
    for arch in ARCHS:
        torch.manual_seed(1407)
        net=Network(arch,X.shape[-1])
        opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.004)
        for epoch in range(10):
            for ids in torch.randperm(len(X)).split(512):
                y=Y[ids]
                corr,logits=net(X[ids])
                loss=F.smooth_l1_loss(corr,y[:,0],beta=.3)+F.binary_cross_entropy_with_logits(logits,y[:,1:])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                opt.step()
        models.append(net.eval())
    return models


@torch.inference_mode()
def score(x,g,ref,models):
    k=events(x,g)
    x,g=x[k],g[k]
    out=np.zeros((len(x),2,2,3),dtype='float32')
    for j in (0,1):
        sel,kin,est,v=windows(x,g,j,ref[1])
        if not len(sel):
            continue
        f=torch.tensor(np.concatenate([kin,waveform(v,kin,est,ref[1])],2),dtype=torch.float32)
        for i,model in enumerate(models):
            corr,raw=model(f)
            out[sel,j,i,0]=est[:,-1]+3*corr.numpy()
            out[sel,j,i,1:]=raw.numpy()
    return out


def build(out,which):
    out.mkdir(exist_ok=False)
    for mode in MODES:
        a,n=read(mode),normal(mode)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            if (name=='block4')!=(which=='pilot'):
                continue
            x,g,c,q,s,b,cut=prepare(mode,a,n,name,tr,va,te)
            ref=training(a,n,tr)
            models=fit_temporal(n,np.unique(a['g'][tr]),ref)
            pred=score(x,g,ref,models)
            prefix=score(x[:335],g[:335],ref,models)
            np.testing.assert_allclose(prefix,pred[:len(prefix)],atol=1e-4)
            np.savez_compressed(out/f'{mode}_{name}.npz',pred=pred,tr=tr,va=va,te=te)
            if name=='block4':
                torch.save([model.state_dict() for model in models],out/f'{mode}.pt')
                raw=n['x'][np.isin(n['g'],a['g'][tr])]
                for part,(u,h,_) in enumerate(generate(mode,a,n,tr,va,34218,4)):
                    np.savez_compressed(out/f'{mode}_dev_{part}.npz',pred=score(u,h,ref,models))
                for label,seed in [('old',582097),('new',NEURAL_SEED)]:
                    for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
                        u,h,_=loaded_series(n,chunk,raw,seed+part)
                        np.savez_compressed(out/f'{mode}_{label}_{part}.npz',pred=score(u,h,ref,models))
            print(mode,name,flush=True)


if __name__=='__main__':
    build(DIR/sys.argv[1],sys.argv[1])
