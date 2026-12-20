"""Classify recent bursts and downweight unchanged samples within them."""
from pair import *


def train_sequence(n,groups):
    mask=np.isin(n['g'],groups)
    x=n['x'][mask].astype(int)
    g=n['g'][mask]
    grid=grids(x)[0]
    scale=np.ptp(np.percentile(x,[1,99],axis=0),axis=0)
    e=events(x,g)
    x,g=x[e],g[e]
    rng=np.random.default_rng(8612)
    X,Y,W=[],[],[]
    for j in (0,1):
        v=x[:,3*j+2]
        for r in range(12):
            u=v.copy()
            width=rng.integers(6,15)
            step=np.arange(len(v))+rng.integers(2*width)
            on=(step%(2*width))<width
            noise=rng.normal(size=len(v))*rng.uniform(.018,.04)*scale[3*j+2]
            u[on]=project(u[on]+np.rint(noise[on]),grid)
            X.append(features(x,g,j,u))
            Y.append(on)
            W.append(np.where(on&(u==v),.2,1))
    m=LGBMClassifier(n_estimators=125,num_leaves=16,min_child_samples=100,
                     learning_rate=.09,n_jobs=4,verbosity=-1,random_state=8612)
    return m.fit(np.vstack(X),np.concatenate(Y),sample_weight=np.concatenate(W)).booster_


if __name__=='__main__':
    import pair
    pair.train=train_sequence
    build(Path(sys.argv[1]))
