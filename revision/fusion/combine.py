"""No targets, anomaly types or cycle-specific coefficients enter decisions."""
from train import np,ROOT,sys,monitor,guarded,stable
sys.path.insert(0,str(ROOT/'lattice'))
from model import lag,bases
# The legacy joint and lattice packages both have a module named policy.
joint_policy=sys.modules.pop('policy',None)
import cusum
if joint_policy is not None:
    sys.modules['policy']=joint_policy

def reference(nx,nt,ng):
    assert nx.dtype.kind=='i'
    return (nx,nt),stable.grids(nx),cusum.fit(np.c_[nx,ng])

def decide(x,t,g,power,motion,state,refresh,ref,limit,cutoff,standard):
    assert x.dtype.kind=='i' and x.shape[1]==18
    phase,grids,model=ref
    ratio=power/limit
    firm=ratio>=1
    raw=firm|motion
    guard=bases(x,t,g,ratio,motion,phase,cutoff,None)['guard']
    rail=cusum.rail(x,g,model)['cusum'].any(1)
    core=guard|rail
    sensor,carry=monitor.alerts(x,g,power,limit)
    event=raw|sensor|carry
    pos,volt=guarded.detect(x,g,state,event)
    stage=event|pos|volt
    full=stage|stable.plus(x,g,refresh,stage,grids)
    def confirm(signal,n):
        allowed=signal&~raw
        past=signal
        for _ in range(n):
            past=lag(past,g)
            allowed &= past
        return core|allowed
    fusion=confirm(full,2)
    active=firm.copy()
    for _ in range(4):
        active &= lag(active,g)
    hold=np.zeros_like(firm)
    for _ in range(4):
        hold=lag(hold|active,g)
    return dict(power=core,async_only=confirm(event,2),state=confirm(stage,2),
                fusion=fusion,one=confirm(full,1),three=confirm(full,3),
                direct=full|rail,mixed=(full|rail) if standard else fusion,
                sustain=fusion|(hold&(ratio>.25)))
