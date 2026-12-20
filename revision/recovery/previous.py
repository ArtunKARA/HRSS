from likelihood import *


def prepare(m,a,n,name,tr,va,te):
    x,g,_,_,c=load_fold(m,a,n,name,tr,va,te)
    key=f'{m}_{name}'
    s,b=learned(key)
    data=np.load(OUT/'scores'/(key+'.npz'))
    for f,ix in zip(('tr','va','te'),(tr,va,te)):
        np.testing.assert_array_equal(data[f],ix)
    q=data['q']
    count=sum(events(x[-c:],g[-c:]))
    clean=evidence_loaded(x[-c:],g[-c:],q[-count:],s[-c:],b[-c:])[0]
    cut=thresholds(clean,'strict')
    return x,g,c,q,s,b,cut


def original(x,g,q,s,b,base,cut):
    return infer(x,g,evidence_loaded(x,g,q,s,b),base,cut,'strict')
