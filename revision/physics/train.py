import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'diffusion'))
from common import *
from sklearn.preprocessing import QuantileTransformer
import long_dgot,long_tab

def fit(device,name,start,stride):
    if device=='cuda':
        assert torch.cuda.is_available()
    label=torch.cuda.get_device_name() if device=='cuda' else 'CPU'
    short='short' in sys.argv
    folder=ROOT/device/('short' if short else '.')/name
    folder.mkdir(parents=True,exist_ok=True)
    net=long_dgot if name=='DGOT' else long_tab
    net.STEPS=1280 if name=='DGOT' else 4096
    if device=='cuda' and name=='DGOT' and 'eager' not in sys.argv:
        import graph_dgot as net
        net.STEPS=1280
    if short: net.STEPS=256 if name=='DGOT' else 2048
    for k,(m,i,a,tr,va,te) in enumerate(cases()):
        if k%stride!=start: continue
        path=folder/f'{m}_{i}.npz'
        if path.exists():
            with np.load(path) as d:
                np.testing.assert_equal(d['train'],tr)
                assert len(d['loss'])==net.STEPS
            continue
        seed=1200+i+100*MODES.index(m)
        torch.manual_seed(seed)
        np.random.seed(seed)
        t=time.monotonic()
        x=a['x'][tr]; y=a['y'][tr]
        lo=x.min(0); hi=x.max(0)
        u=(2*(x-lo)/np.maximum(hi-lo,1)-1).astype('float32')
        if name=='TabQuantile':
            normal=QuantileTransformer(n_quantiles=1000,output_distribution='normal',random_state=42)
            u=normal.fit_transform(u)
        n=len(y)-2*y.sum()
        print(label,name,m,i,net.STEPS,flush=True)
        z,loss,_=net.generate(torch.tensor(u,device=device),torch.tensor(y,device=device),a['g'][tr],n)
        z=z.detach().cpu().numpy()
        assert np.isfinite(loss).all() and np.isfinite(z).all() and z.shape==(n,18)
        if name=='TabQuantile': z=normal.inverse_transform(z)
        samples=np.rint((lo+(z+1)*.5*(hi-lo)).clip(lo,hi))
        with path.open('xb') as f:
            np.savez_compressed(f,train=tr,samples=samples,loss=loss,device=label,seed=seed,seconds=time.monotonic()-t,sha=a['sha'])
        print(round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
