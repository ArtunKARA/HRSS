"""Compact temporal comparators for the remaining Table 6 families, not legacy replicas."""
from benchmark import *
from concurrent.futures import ProcessPoolExecutor
FAMILIES=['CNN','RNN','GRU','CNN_LSTM','Encoder','EncoderDecoder','TFT_style']


class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.head=nn.Linear(16,1)
        if name in ('CNN','CNN_LSTM'):
            self.conv=nn.Sequential(nn.Conv1d(18,16,3,padding=1),nn.ReLU(),nn.Conv1d(16,16,3,padding=1),nn.ReLU())
            if name=='CNN_LSTM':
                self.rnn=nn.LSTM(16,16,batch_first=True)
        if name in ('RNN','GRU'):
            self.rnn=getattr(nn,name)(18,16,batch_first=True)
        if name.startswith('Encoder'):
            self.embed=nn.Linear(18,16)
            self.pos=nn.Parameter(.02*torch.randn(1,16,16))
            self.enc=nn.TransformerEncoderLayer(16,2,32,dropout=.1,batch_first=True)
            if name=='EncoderDecoder':
                self.dec=nn.TransformerDecoderLayer(16,2,32,dropout=.1,batch_first=True)
        if name=='TFT_style':
            self.select=nn.Sequential(nn.Linear(18,18),nn.Softmax(dim=-1))
            self.rnn=nn.LSTM(18,16,batch_first=True)
            self.attn=nn.MultiheadAttention(16,2,batch_first=True)
            self.gate=nn.Sequential(nn.Linear(16,32),nn.GLU())
            self.norm=nn.LayerNorm(16)

    def forward(self,x):
        n=self.name
        if n.startswith('CNN'):
            x=self.conv(x.transpose(1,2)).transpose(1,2)
            x=x.mean(1) if n=='CNN' else self.rnn(x)[0][:,-1]
        elif n.startswith('Encoder'):
            z=self.embed(x)+self.pos
            x=self.enc(z)[:,-1] if n=='Encoder' else self.dec(z[:,-1:],self.enc(z[:,:-1]))[:,0]
        elif n=='TFT_style':
            seq=self.rnn(18*self.select(x)*x)[0]
            h=self.attn(seq[:,-1:],seq,seq,need_weights=False)[0][:,0]
            x=self.norm(seq[:,-1]+self.gate(h))
        else:
            x=self.rnn(x)[0][:,-1]
        return self.head(x).flatten()


def worker(task):
    mode,f=task
    out=HERE/'networks'
    torch.set_num_threads(2)
    a=read(mode)
    tr,va,te=list(partitions(a,False))[f]
    archive=np.load(HERE/'benchmark'/f'{mode}_{f}.npz')
    trace=dict(train=tr,val=va,test=te)
    for key,ix in trace.items():
        np.testing.assert_array_equal(archive[key],ix)
    rows=[]
    for name in FAMILIES:
        torch.manual_seed(42)
        t=clock()
        norm=StandardScaler().fit(a['x'][tr])
        x=windows(a,tr,norm)
        y=torch.tensor(a['y'][tr],dtype=torch.float32)
        net=Model(name)
        optimizer=torch.optim.Adam(net.parameters(),lr=.003)
        for _ in range(15):
            for i in torch.randperm(len(x)).split(256):
                optimizer.zero_grad()
                nn.functional.binary_cross_entropy_with_logits(net(x[i]),y[i]).backward()
                optimizer.step()
        training=clock()-t
        net.eval()
        @torch.no_grad()
        def predict(ix):
            return torch.cat([net(b).sigmoid() for b in windows(a,ix,norm).split(512)]).numpy()
        val=predict(va)
        th=cutoff(a['y'][va],val)
        t=clock()
        test=predict(te)
        elapsed=clock()-t
        trace[name]=np.r_[val,test]
        assert np.isfinite(trace[name]).all()
        p,r,_=m.precision_recall_curve(a['y'][te],test)
        rows.append(dict(mode=mode,fold=f,model=name,fit0=sum(y.numpy()==0),fit1=int(y.sum()),
            train_seconds=training,test_seconds=elapsed,n_test=len(te),auprc_trapezoid=m.auc(r,p),
            **metrics(a['y'][te],test,th,a['e'][te])))
    np.savez_compressed(out/f'{mode}_{f}.npz',**trace)
    pd.DataFrame(rows).to_csv(out/f'{mode}_{f}.csv',index=False)
    print(task,flush=True)


if __name__=='__main__':
    out=HERE/'networks'
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(worker,[(mode,i) for mode in MODES for i in range(5)]))
