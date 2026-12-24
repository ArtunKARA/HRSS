from confirm import filters,bases,OUT,pd
import importlib.util
spec=importlib.util.spec_from_file_location('fusion_challenge',OUT/'challenge.py')
challenge=importlib.util.module_from_spec(spec)
spec.loader.exec_module(challenge)
from combine import decide

def compare(x,t,g,p,m,s,b,ref,limit,cut,standard):
    results=decide(x,t,g,p,m,s,b,ref,limit,cut,standard)
    base=bases(x,t,g,p/limit,m,ref[0],cut,None)['guard']
    return filters(results['fusion'],results['three'],results['power'],base,p/limit,m,g)

if __name__=='__main__':
    challenge.decide=compare
    out=OUT/'challenge_final'
    out.mkdir(exist_ok=False)
    for mode in ('optimized','standard'):
        t=pd.DataFrame(challenge.trials(mode),columns='mode cycle drive start kind rule changed hits matched fp neg'.split())
        old=pd.read_csv(OUT/'challenge'/f'{mode}.csv')
        def reference(a):
            return a[a.rule=='fusion'].reset_index(drop=True)
        pd.testing.assert_frame_equal(reference(t),reference(old))
        t.to_csv(out/f'{mode}.csv',index=False)
        print(mode,flush=True)


