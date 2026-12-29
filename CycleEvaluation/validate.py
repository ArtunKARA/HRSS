"""Independent score replay and figures. Run after audit and benchmark."""
from benchmark import *
from sklearn.metrics import auc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def validate(out):
    out.mkdir(exist_ok=False)
    df=pd.read_csv(HERE/'benchmark/folds.csv')
    assert len(df)==190 and not df.duplicated(['mode','fold','model']).any()
    checks=[]
    for mode in MODES:
        a=read(mode)
        for fold,(tr,va,te) in enumerate(partitions(a,False)):
            block=df[(df['mode']==mode)&(df.fold==fold)]
            assert set(block.model)==set(NAMES)
            raw=np.load(HERE/'benchmark'/f'{mode}_{fold}.npz')
            archived=np.load(HERE/'results'/f'{mode}_group_{fold}.npz')
            for key,ix in zip(('train','val','test'),(tr,va,te)):
                np.testing.assert_array_equal(raw[key],ix)
            for r in block.itertuples():
                s=raw[r.model]
                assert len(s)==len(va)+len(te)
                x,y,info=prepare(a,tr,r.model)
                assert sum(y==0)==r.fit0 and sum(y==1)==r.fit1
                if r.model in ('IF','OCSVM','LOF','AE'):
                    assert not y.any()
                if r.model in ('RF_over','RF_blocks'):
                    assert len(y)==2*y.sum()
                    assert set(map(tuple,x))<=set(map(tuple,a['x'][tr]))
                th=cutoff(a['y'][va],s[:len(va)])
                vals=metrics(a['y'][te],s[len(va):],th,a['e'][te])
                p,rec,_=m.precision_recall_curve(a['y'][te],s[len(va):])
                vals['auprc_trapezoid']=auc(rec,p)
                for key,value in vals.items():
                    np.testing.assert_allclose(getattr(r,key),value,atol=1e-9)
                if r.model in archived:
                    error=abs(s-archived[r.model]).max()
                    checks.append([mode,fold,r.model,error])
                    if r.model in ('RF','LSTM'):
                        assert error<1e-5
    pd.DataFrame(checks,columns=['mode','fold','model','max_abs_score_diff']).to_csv(out/'replay.csv',index=False)
    plt.rcParams.update({'font.size':14,'pdf.fonttype':42})
    proto_df=pd.read_csv(HERE/'results/protocol_comparison.csv')
    for key,models,labels in [
        ('split',['RF','RF','LSTM'],['RF · random rows','RF · held-out cycles','LSTM · held-out cycles']),
        ('sampling',['RF','RF_weight','RF_over','RF_under','RF_blocks','RF_smote'],
         ['Original','Class weights','Random oversampling','Random undersampling','Contiguous blocks','SMOTE'])]:
        fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
        pos=np.arange(len(labels))
        for i,mode in enumerate(MODES):
            if key=='split':
                v=proto_df[proto_df['mode']==mode].set_index(['protocol','model'])
                values=[v.loc[(p,n),'f1'] for p,n in zip(['row','group','group'],models)]
            else:
                values=df[df['mode']==mode].groupby('model').ap.mean().loc[models]
            bar=ax.barh(pos+(i-.5)*.37,values,.36,color=['#0D5870','#C55C21'][i],label=mode.title())
            ax.bar_label(bar,fmt='%.3f',padding=4,fontsize=12)
        ax.set_yticks(pos,labels)
        ax.invert_yaxis()
        ax.set_xlim(0,1.1 if key=='split' else .44)
        ax.set_xlabel('Mean F1 across five folds' if key=='split' else 'Mean average precision across five held-out cycle folds')
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
        ax.spines[['right','top']].set_visible(False)
        for ext in ['svg','png']:
            fig.savefig(out/f'{key}.{ext}',dpi=180)
        plt.close(fig)
    print('190 new evaluations validated')

if __name__=='__main__':
    validate(HERE/'verified')
