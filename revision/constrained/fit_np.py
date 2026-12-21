"""Training-only empirical type-I constraints, iterative mining and a BLO residual model."""
from common_np import *
from drive_nets import examples,torch,nn,F,windows,waveform
torch.set_num_threads(1)
TARGET=.004


def features(x,physics):
    # Only present and preceding refreshes. The clean counterfactual is never an input.
    history=x[:,-6:,16:]
    z=[x[:,-1,:],history[:,-2,:],history[:,-3:].mean(1),history.mean(1),history.amax(1)]
    if physics:
        # Estimate voltage drop vs motion using load from the product estimate.
        power=x[:,:,2]*30000
        estimate=x[:,:,7]*100
        motion=x[:,:,3]*100
        speed=motion/1.4
        u=x[:,:,16]*100
        current=power/estimate.clamp_min(1)
        mismatch=(u-speed).abs()-(estimate-speed).abs()
        # Focus on moving samples without a large step in speed.
        inside=(power>=1000)&(motion>4)&(motion<110)&(x[:,:,0]==0)
        residual=torch.stack([(current-400)/80,(estimate-speed)/3,mismatch,
            (u-estimate)/2,(u-speed)/3,(u-estimate).abs()/2],2).clamp(-4,4)
        residual=residual*inside[:,:,None]
        z.extend([residual[:,-1],residual[:,-2],residual[:,-3:].mean(1),
                  residual.abs().amax(1),inside[:,-1,None].float()])
    return torch.cat(z,1)


def train(n,groups,ref):
    X,Y=examples(n,groups,ref)
    # One copy of every untouched training update, no validation scores.
    clean=torch.zeros(len(X),dtype=torch.bool)
    for j in (0,1):
        idx=torch.where(X[:,-1,0]==j)[0].reshape(9,-1)
        assert torch.equal(X[idx[0]],X[idx[1]])
        clean[idx[0]]=True
    assert Y[clean,1:].sum()==0
    pos=Y[:,1].bool()
    assert not (clean&pos).any()
    group=X[:,-1,0].long()*2+(X[:,-1,3]>1.10).long()
    strata=[torch.where(clean&(group==i))[0] for i in range(4)]
    # Sparse high-speed strata share a training constraint with their drive.
    strata=[r if len(r)>=80 else torch.where(clean&(group//2==i//2))[0] for i,r in enumerate(strata)]
    strata=[r for i,r in enumerate(strata) if not any(torch.equal(r,z) for z in strata[:i])]
    models=[]
    logs=[]
    for name in ['bce','np','iterative','physics']:
        torch.manual_seed(486)
        A=features(X,name=='physics')
        net=nn.Sequential(nn.Linear(A.shape[1],48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.007)
        lam=torch.full((len(strata),),.8)
        mined=torch.empty(0,dtype=torch.long)
        rng=torch.Generator().manual_seed(2001)
        for epoch in range(16):
            for ids in torch.randperm(len(X),generator=rng).split(1024):
                y=Y[ids,1]
                pred=net(A[ids]).squeeze(-1)
                loss=F.binary_cross_entropy_with_logits(pred,y)
                if name!='bce' and epoch>=3:
                    # Neyman-Pearson surrogate: missed changes plus constrained clean risk.
                    # Random within-stratum subsamples, not calibration or test rows.
                    neg=torch.stack([r[torch.randint(len(r),(96,),generator=rng)] for r in strata])
                    if len(mined):
                        neg=torch.cat([neg,torch.stack([r[torch.randint(len(r),(16,),generator=rng)] for r in mined])],1)
                    margins=net(A[neg]).squeeze(-1)
                    risk=(.25*F.softplus((margins+.5)/.25)).mean(1)
                    fn=F.softplus(-pred[y>0]).mean() if y.sum()>0 else 0.
                    loss=.3*loss+.7*fn+(lam*(risk-TARGET)).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                opt.step()
            with torch.no_grad():
                allscores=net(A).flatten()
                fp=torch.stack([(allscores[r]>0).float().mean() for r in strata])
                if name!='bce' and epoch>=3:
                    lam=(lam+12*(fp-TARGET)).clamp(.25,40.)
                if name in ('iterative','physics') and epoch>=3:
                    mined=[r[allscores[r].topk(max(1,len(r)//40)).indices] for r in strata]
                for i,r in enumerate(strata):
                    logs.append([name,epoch,i,len(r),fp[i].item(),lam[i].item(),
                                 len(mined[i]) if len(mined) else 0])
        models.append(net.eval())
    return models,pd.DataFrame(logs,columns=['model','epoch','stratum','n','train_fpr','dual','next_hard'])


@torch.inference_mode()
def score_np(x,g,ref,models):
    k=events(x,g)
    x,g=x[k],g[k]
    z=np.full((len(g),2,len(models)),-20.,dtype=np.float32)
    for j in [0,1]:
        sel,kin,est,v=windows(x,g,j,ref[1])
        if not len(sel):
            continue
        X=torch.tensor(np.concatenate([kin,waveform(v,kin,est,ref[1])],2),dtype=torch.float32)
        for i,model in enumerate(models):
            z[sel,j,i]=model(features(X,i==3)).flatten().numpy()
    return z


def worker(out,i,count):
    tasks=[]
    for m in MODES:
        a,n=read(m),normal(m)
        tasks.extend((m,name,tr,va,te,a,n) for name,tr,va,te in [*splits(a),*fresh(a)])
    tasks.sort(key=lambda z:z[1]!='block4')
    for m,name,tr,va,te,a,n in tasks[i::count]:
        x,g,*_=prepare(m,a,n,name,tr,va,te)
        groups=np.unique(a['g'][tr])
        ref=training(a,n,tr)
        models,log=train(n,groups,ref)
        log.to_csv(out/f'{m}_{name}.csv',index=False)
        z=score_np(x,g,ref,models)
        prefix=score_np(x[:420],g[:420],ref,models)
        np.testing.assert_allclose(prefix,z[:len(prefix)],atol=.0001)
        np.savez_compressed(out/f'{m}_{name}.npz',z=z,tr=tr,va=va,te=te)
        if name=='block4':
            torch.save([net.state_dict() for net in models],out/f'{m}.pt')
            raw=n['x'][np.isin(n['g'],groups)]
            for label,seed,idx in [('val',41994,va),('old',NEW_SEED,te),('new',SEED_NP,te)]:
                for part,chunk in enumerate(np.array_split(np.unique(a['g'][idx]),4)):
                    u,h,_=loaded_series(n,chunk,raw,seed+part)
                    np.savez_compressed(out/f'{m}_{label}_{part}.npz',z=score_np(u,h,ref,models))
        print(m,name,flush=True)


if __name__=='__main__':
    worker(DEST/sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
