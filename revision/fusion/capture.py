"""Rebuild identical replication decisions and save component evidence separately."""
from train import np,OUT
import replicate as r
import combine
from model import bases

def run(dest):
    dest.mkdir(exist_ok=False)
    index=0
    def capture(x,t,g,p,m,s,b,ref,limit,cut,standard):
        nonlocal index
        y=combine.decide(x,t,g,p,m,s,b,ref,limit,cut,standard)
        name=('standard' if standard else 'optimized')+'_'+str(index//2%5)+'.npz'
        d=np.load(OUT/'replication'/name)
        if index%2==0:
            val=len(d['val'])
            test=len(d['test'])
            clean=len(d['clean'])
            np.testing.assert_array_equal(y['fusion'][val:val+test],d['flag'])
            np.testing.assert_array_equal(y['fusion'][-clean:],d['control'])
            core=bases(x,t,g,p/limit,m,ref[0],cut,None)['guard']
            np.savez_compressed(dest/name,ratio=p/limit,motion=m,base=core,full=y['fusion'],three=y['three'],power=y['power'],g=g)
        index+=1
        return y
    r.decide=capture
    r.run(dest/'replay')
    assert index==20

if __name__=='__main__':
    run(OUT/'components')
