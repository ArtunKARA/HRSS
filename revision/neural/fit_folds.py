"""Independent deterministic workers, each owning separate files."""
from pathlib import Path
import sys,subprocess
from concurrent.futures import ThreadPoolExecutor

if __name__=='__main__':
    if len(sys.argv)==2:
        path=Path(__file__).resolve().parent/sys.argv[1]
        path.mkdir(exist_ok=False)
        def worker(i):
            subprocess.run([sys.executable,__file__,str(path),str(i)],check=True)
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(worker,range(5)))
    else:
        from drive_nets import *
        i=0
        for mode in MODES:
            a,n=read(mode),normal(mode)
            for name,tr,va,te in [*splits(a),*fresh(a)]:
                if name=='block4':
                    continue
                i+=1
                if i%5!=int(sys.argv[2]):
                    continue
                x,g,c,q,s,b,cut=prepare(mode,a,n,name,tr,va,te)
                ref=training(a,n,tr)
                models=fit_temporal(n,np.unique(a['g'][tr]),ref)
                p=score(x,g,ref,models)
                prefix=score(x[:335],g[:335],ref,models)
                np.testing.assert_allclose(prefix,p[:len(prefix)],atol=1e-4)
                np.savez_compressed(Path(sys.argv[1])/f'{mode}_{name}.npz',pred=p,tr=tr,va=va,te=te)
                print(mode,name,flush=True)
