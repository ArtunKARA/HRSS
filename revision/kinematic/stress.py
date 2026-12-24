from generate import HERE,ROOT,np
from rules import apply
import importlib.util
import pandas as pd
spec=importlib.util.spec_from_file_location("fusion_challenge",ROOT/'fusion/challenge.py')
challenge=importlib.util.module_from_spec(spec)
spec.loader.exec_module(challenge)

def run(out):
    out.mkdir(exist_ok=False)
    frozen=(HERE/'frozen.txt').read_text(encoding='utf-8-sig').strip()
    def predict(*args):
        results=apply(*args)
        return {k:results[k] for k in ('fusion',frozen,'once_reset_off')}
    challenge.decide=predict
    parts=[]
    for mode in ('optimized','standard'):
        old=pd.read_csv(ROOT/'fusion/challenge'/f'{mode}.csv')
        t=pd.DataFrame(challenge.trials(mode),columns=old.columns)
        def base(a):return a[a.rule=='fusion'].reset_index(drop=True)
        pd.testing.assert_frame_equal(base(t),base(old))
        parts.append(t)
        t.to_csv(out/f'{mode}.csv',index=False)
        print(mode,flush=True)
    b=pd.concat(parts).groupby(['rule','kind'])[['hits','changed','matched','fp','neg']].sum()
    b['recall']=b.hits/b.changed
    b['unchanged_alarm']=b.fp/b.neg
    b.to_csv(out/'summary.csv')
    print(b.loc[frozen].round(4))

if __name__=='__main__':
    run(HERE/'stress')
