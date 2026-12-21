"""Cost-sensitive and hard-negative TCN/GRU ablation within each training split."""
from draw_mining import *
from drive_nets import torch,Network,ARCHS,F,examples,windows,waveform,KIN
import copy

VARIANTS=('plain','cost','mine','both','drive','speed')


def update(net,X,Y,ids,clean,epochs,cost=False,hard=None,seed=901,lr=.003):
    net.train()
    rng=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.004)
    for epoch in range(epochs):
        order=ids[torch.randperm(len(ids),generator=rng)]
        for row in order.split(512):
            # Replay clean high-scoring windows, never any validation or test samples.
            if hard is not None and len(hard):
                row=torch.cat([row,hard[torch.randint(len(hard),(max(1,len(row)//12),),generator=rng)]])
            y=Y[row]
            corr,raw=net(X[row])
            loss=F.smooth_l1_loss(corr,y[:,0],beta=.3)+F.binary_cross_entropy_with_logits(raw,y[:,1:])
            if cost:
                # Smooth false-alarm penalty. Penalize confident clean errors most heavily.
                risk=F.softplus(raw-.7)*torch.sigmoid(raw)
                loss=loss+2.5*(risk*clean[row,None]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
    return net.eval()


def fit(n,groups,ref,mode):
    X,Y=examples(n,groups,ref)
    ids=torch.arange(len(X))
    drive=X[:,-1,0].long()
    fast=X[:,-1,3]>1.10
    # examples() emits nine equal-sized repetitions per drive. The first two
    # are unchanged. Mine only one copy of each distinct source refresh.
    clean=torch.zeros(len(X),dtype=torch.bool)
    unique=[]
    for j in range(2):
        rows=ids[drive==j]
        assert len(rows)%9==0
        batches=rows.reshape(9,-1)
        assert torch.equal(X[batches[0]],X[batches[1]])
        clean[batches[:2].flatten()]=True
        unique.append(batches[0])
    assert Y[clean,1:].sum()==0
    models=[]
    counts=[]
    for arch in ARCHS:
        torch.manual_seed(1407)
        warm=update(Network(arch,X.shape[-1]),X,Y,ids,clean,5,lr=.006)
        with torch.no_grad():
            raw=warm(X[clean])[1]
            r=torch.full((len(X),),-100.)
            r[clean]=.65*raw[:,0]+.35*raw[:,1]
            hard=[]
            for j,rows in enumerate(unique):
                for regime in [False,True]:
                    block=rows[fast[rows]==regime]
                    if not len(block):
                        continue
                    # Include all positive-logit errors and the top 2 percent by stratum.
                    limit=min(0.,torch.quantile(r[block],.98).item())
                    difficult=block[r[block]>=limit]
                    hard.append(difficult)
                    counts.append([arch,j,int(regime),len(block),int((r[block]>0).sum()),len(difficult),limit])
            mined=torch.cat(hard)
            assert clean[mined].all() and len(torch.unique(mined))==len(mined)
        branches={}
        for label in VARIANTS[:4]:
            branches[label]=update(copy.deepcopy(warm),X,Y,ids,clean,4,label in ('cost','both'),
                        mined if label in ('mine','both') else None)
        for j in range(2):
            subset=ids[drive==j]
            difficult=mined[drive[mined]==j]
            branches[j]=update(copy.deepcopy(branches['both']),X,Y,subset,clean,2,True,difficult,lr=.0015)
        if mode=='optimized':
            subset=ids[(drive==1)&fast]
            difficult=mined[(drive[mined]==1)&fast[mined]]
            if len(subset)>=128:
                branches['fast']=update(copy.deepcopy(branches[1]),X,Y,subset,clean,3,True,difficult,lr=.001)
        models.append(branches)
    return models,counts


@torch.inference_mode()
def score(x,g,ref,models):
    k=events(x,g)
    x,g=x[k],g[k]
    result=np.zeros((6,len(x),2,2,3),dtype='float32')
    for j in (0,1):
        sel,kin,est,v=windows(x,g,j,ref[1])
        if not len(sel):
            continue
        f=torch.tensor(np.concatenate([kin,waveform(v,kin,est,ref[1])],2),dtype=torch.float32)
        for i,bank in enumerate(models):
            for index,key in enumerate([*VARIANTS[:4],j]):
                corr,logits=bank[key](f)
                result[index,sel,j,i,0]=est[:,-1]+3*corr.numpy()
                result[index,sel,j,i,1:]=logits.numpy()
            result[5,sel,j,i]=result[4,sel,j,i]
            mask=kin[:,-1,3]>1.10
            if j==1 and 'fast' in bank and mask.any():
                corr,logits=bank['fast'](f[mask])
                result[5,sel[mask],j,i,0]=est[mask,-1]+3*corr.numpy()
                result[5,sel[mask],j,i,1:]=logits.numpy()
    return result


def run(out,worker,workers):
    schedule=[]
    for m in MODES:
        a,n=read(m),normal(m)
        for name,tr,va,te in [*splits(a),*fresh(a)]:
            schedule.append((m,name,tr,va,te,a,n))
    schedule.sort(key=lambda z:z[1]!='block4')
    for m,name,tr,va,te,a,n in schedule[worker::workers]:
        x,g,c,q,s,b,cut=prepare(m,a,n,name,tr,va,te)
        groups=np.unique(a['g'][tr])
        ref=training(a,n,tr)
        models,counts=fit(n,groups,ref,m)
        pred=score(x,g,ref,models)
        prefix=score(x[:335],g[:335],ref,models)
        np.testing.assert_allclose(prefix,pred[:,:prefix.shape[1]],atol=.0002)
        np.savez_compressed(out/f'{m}_{name}.npz',pred=pred,tr=tr,va=va,te=te)
        pd.DataFrame(counts,columns=['network','drive','fast','normal','positive_logit','mined','cut']).to_csv(out/f'{m}_{name}.csv',index=False)
        if name=='block4':
            torch.save([{k:v.state_dict() for k,v in bank.items()} for bank in models],out/f'{m}.pt')
            raw=n['x'][np.isin(n['g'],groups)]
            for label,seed,idx in [('val',41994,va),('old',NEURAL_SEED,te),('new',NEW_SEED,te)]:
                for part,chunk in enumerate(np.array_split(np.unique(a['g'][idx]),4)):
                    u,h,_=loaded_series(n,chunk,raw,seed+part)
                    np.savez_compressed(out/f'{m}_{label}_{part}.npz',pred=score(u,h,ref,models))
        print(m,name,flush=True)


if __name__=='__main__':
    run(WORK/sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
