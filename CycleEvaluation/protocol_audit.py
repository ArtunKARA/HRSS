"""Audit dataset class counts, cycle/interval isolation, and streaming workload summary."""
from benchmark import *
import json
from pathlib import Path

def audit(out):
    out.mkdir(parents=True,exist_ok=True)
    counts=[]; checks=[]; events=[]; summary=[]
    for mode in MODES:
        a=read(mode)
        for kind in ['normal','anomalous','SMOTE','undersample']:
            path=ROOT/'Data'/f'HRSS_{kind}_{mode}.csv'
            d=pd.read_csv(path)
            assert d.Labels.isin([0,1]).all()
            counts.append([mode,kind,len(d),sum(d.Labels==0),sum(d.Labels==1),d.Labels.mean(),
                {('standard','undersample'):5706,('optimized','undersample'):4496}.get((mode,kind),None),
                hashlib.sha256(path.read_bytes()).hexdigest()])
        for e in np.unique(a['e'][a['y']==1]):
            ix=np.flatnonzero(a['e']==e)
            assert np.all(np.diff(ix)==1)
            events.append([mode,e,a['g'][ix[0]],ix[0],ix[-1],len(ix),a['t'][ix[0]],a['t'][ix[-1]],np.ptp(a['t'][ix])])
        for protocol in ('group','row'):
            for f,(tr,va,te) in enumerate(partitions(a,protocol=='row')):
                data=np.load(HERE/'results'/f'{mode}_{protocol}_{f}.npz')
                parts=[tr,va,te]
                for key,ix in zip(('train','val','test'),parts):
                    np.testing.assert_array_equal(data[key],ix)
                np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.arange(len(a['g'])))
                gr=[set(a['g'][i]) for i in parts]
                ev=[set(a['e'][i][a['y'][i]==1]) for i in parts]
                train=set(map(tuple,a['x'][tr]))
                dup=sum(tuple(row) in train for row in a['x'][te])
                common=lambda b:[len(b[i]&b[j]) for i,j in [(0,1),(0,2),(1,2)]]
                if protocol=='group':
                    assert not any(common(gr)+common(ev)+[dup])
                    norm=StandardScaler().fit(a['x'][tr])
                    for ix in parts:
                        w=windows(a,ix,norm).numpy()
                        assert w.shape==(len(ix),16,18)
                        start=np.flatnonzero(np.r_[True,np.diff(a['g'])!=0])
                        for lag in range(16):
                            partner=np.maximum(ix-lag,start[a['g'][ix]])
                            assert np.isin(partner,ix).all() and (partner<=ix).all()
                            np.testing.assert_allclose(w[:,15-lag],norm.transform(a['x'][partner]),atol=1e-5)
                checks.append([mode,protocol,f,*map(len,parts),*common(gr),*common(ev),dup,dup/len(te)])
                for model in ['RF','LSTM'] if protocol=='group' else ['RF']:
                    score=data[model]
                    threshold=cutoff(a['y'][va],score[:len(va)])
                    summary.append(dict(mode=mode,protocol=protocol,fold=f,model=model,
                        **metrics(a['y'][te],score[len(va):],threshold,a['e'][te])))
    pd.DataFrame(counts,columns='mode source rows negative positive rate legacy_note_under_negative sha256'.split()).to_csv(out/'class_counts.csv',index=False)
    pd.DataFrame(checks,columns='mode split fold train val test groups_train_val groups_train_test groups_val_test intervals_train_val intervals_train_test intervals_val_test repeated_test_vectors proportion'.split()).to_csv(out/'isolation.csv',index=False)
    pd.DataFrame(events,columns='mode interval cycle first_row last_row rows start end timestamp_span'.split()).to_csv(out/'intervals.csv',index=False)
    pd.DataFrame(summary).groupby(['mode','protocol','model'])[['accuracy','precision','recall','f1','ap','auc','fpr']].mean().to_csv(out/'protocol_comparison.csv')
    q=json.loads((ROOT/'ModelandPerformanceAnalysis/results/bv_suite/bv_bigdata_suite_results.json').read_text())['routing_quality']
    assert q['normal_threshold']==.2 and q['anomaly_threshold']==.8
    live=pd.read_json(next((ROOT/'SparkKafkaStreaming/results/live_metrics').glob('*.jsonl')),lines=True)
    rows=[]
    for label,vector,total in [('replay',[q[k] for k in ['normal_topic_count','uncertain_band_count','anomaly_topic_count']],49552),
                               ('logged',live[['normal_count','uncertain_count','anomaly_count']].sum().tolist(),live.records_processed.sum())]:
        assert sum(vector)==total
        rows.append([label,total,*vector,vector[1]/total,1-vector[1]/total])
    pd.DataFrame(rows,columns='source n normal review alarm review_load reduction'.split()).to_csv(out/'workload.csv',index=False)
    print(len(events),'intervals checked')


if __name__=='__main__':
    audit(HERE/'results')
