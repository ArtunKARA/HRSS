from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,sys

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    folder=sys.argv[1]
    (root/folder).mkdir(exist_ok=False)
    workers=5
    def worker(i):
        subprocess.run([sys.executable,str(root/'train_cost.py'),folder,str(i),str(workers)],check=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(worker,range(workers)))
