from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'joint'))
import fresh as f

def rebuild(path):
    old_read=f.read
    def rounded(mode):
        a=old_read(mode)
        a['x']=a['x'].round()
        return a
    f.read=rounded
    def partition(a):
        yield from f.splits(a)
        yield from f.fresh(a)
    f.run(path,partition)

if __name__=='__main__':
    rebuild(OUT/'integer_replay')
