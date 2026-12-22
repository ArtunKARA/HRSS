from measure import main,paired,b,np,pd,BASE
from tempfile import TemporaryDirectory
import contextlib,io

def verify():
    with TemporaryDirectory() as tmp:
        dest=BASE.__class__(tmp)/'repeat'
        with contextlib.redirect_stdout(io.StringIO()):
            main(dest)
        for f in dest.glob('*.csv'):
            assert f.read_bytes()==(BASE/'results'/f.name).read_bytes()
    rows=[]
    for mode in b.MODES:
        a=b.read(mode)
        for path in sorted((BASE/'high').glob(mode+'_*.npz')):
            data=np.load(path)
            te=data['test']
            ix=paired(a,te)
            flag=data['flag'][np.isin(te,ix)]
            y=a['y']
            up=y[ix]<y[ix+1]
            down=y[ix]>y[ix+1]
            assert np.all(np.diff(ix)>0)
            assert sum(flag&up)-sum(flag&down)==sum(flag&y[ix+1])-sum(flag&y[ix])
            starts=ix[up]
            # Include original terminal records for the onset-only diagnostic.
            pred=np.zeros(len(y),bool)
            pred[te]=data['flag']
            rows.append([mode,path.stem.split('_')[1],sum(up),sum(flag&up),sum(pred[starts+1]),
                         sum(down),sum(flag&down),sum(y[te[~np.isin(te,ix)]]),sum(y[ix+1])])
    v=pd.DataFrame(rows,columns='mode split new_start start_alarm next_alarm removed_end end_alarm terminal_positive earlier_positive'.split())
    v.to_csv(BASE/'boundaries.csv',index=False,mode='x')
    print(v[v.split.str.startswith('group')].groupby('mode').sum(numeric_only=True).to_string())
    print('All tables reproduced')

if __name__=='__main__':
    verify()
