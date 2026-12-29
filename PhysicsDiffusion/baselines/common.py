import os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO_ROOT=HERE.parents[1]
CYCLE_EVAL_DIR=REPO_ROOT/'CycleEvaluation'
UP=HERE/'upstream'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='2'
sys.path[:0]=[str(UP/d) for d in ['einops-src','tqdm-src']]+[str(CYCLE_EVAL_DIR)]
from experiment import np,pd,read,partitions,MODES,cutoff
import torch
torch.set_num_threads(2)
STEPS=256
BATCH=64
def cases():
    for m in MODES:
        a=read(m)
        a['x']=np.rint(a['x'])
        for i,(tr,va,te) in enumerate(partitions(a,False)):
            g=a['g']
            assert not set(g[tr])&set(g[np.r_[va,te]]) and not set(g[va])&set(g[te])
            before_path=CYCLE_EVAL_DIR/'benchmark'/f'{m}_{i}.npz'
            if before_path.exists():
                before=np.load(before_path)
                for k,v in zip(['train','val','test'],[tr,va,te]):
                    np.testing.assert_array_equal(v,before[k])
            yield m,i,a,tr,va,te

def run(name,generate):
    folder=HERE/name
    folder.mkdir(exist_ok=False)
    for m,i,a,tr,va,te in cases():
        start=time.monotonic()
        seed=1200+i+100*MODES.index(m)
        torch.manual_seed(seed)
        np.random.seed(seed)
        x=a['x'][tr]; y=a['y'][tr]
        count=len(y)-2*sum(y)
        lo,hi=x.min(0),x.max(0)
        u=torch.tensor(2*(x-lo)/np.maximum(hi-lo,1)-1,dtype=torch.float32)
        samples,loss,info=generate(u,torch.tensor(y),a['g'][tr],count)
        raw=lo+(samples.detach().numpy()+1)*.5*(hi-lo)
        assert raw.shape[-1]==18 and np.isfinite(raw).all() and np.isfinite(loss).all()
        added=raw.clip(lo,hi).round()
        seconds=time.monotonic()-start
        np.savez_compressed(folder/f'{m}_{i}.npz',train=tr,seed=seed,lo=lo,hi=hi,samples=added,
                            loss=loss,seconds=seconds,overflow=np.mean((raw<lo)|(raw>hi)),**info)
        print(name,m,i,round(seconds,1),added.shape,flush=True)
