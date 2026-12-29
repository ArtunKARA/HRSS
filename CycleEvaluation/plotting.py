"""Generate streaming, threshold-tradeoff, and binary review-reduction figures and tables."""
from benchmark import *
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.size':14,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
navy,teal,red='#123E59','#006B63','#A83C16'
out=HERE/'figures'
out.mkdir(parents=True,exist_ok=True)
res_dir=HERE/'results'
res_dir.mkdir(parents=True,exist_ok=True)
d=json.loads((ROOT/'ModelandPerformanceAnalysis/results/bv_suite/bv_bigdata_suite_results.json').read_text())
def save(fig,i):
    for ext in ['pdf','svg']:
        fig.savefig(out/f'fig{i}.{ext}',bbox_inches='tight',pad_inches=.13)
    plt.close(fig)

def diagram(i,lanes):
    fig,ax=plt.subplots(figsize=(9.8,len(lanes)*1.62))
    ax.set(xlim=(0,1),ylim=(0,len(lanes)))
    ax.axis('off')
    for row,(label,nodes) in enumerate(lanes):
        y=len(lanes)-row-.58
        color=[navy,teal,red][row%3]
        ax.text(.005,y+.33,label,weight='bold',color=color,va='bottom')
        w=1/len(nodes)
        for k,text in enumerate(nodes):
            x=k*w
            ax.add_patch(FancyBboxPatch((x+.006,y-.25),w-.052,.50,boxstyle='round,pad=0.003,rounding_size=0.006',
                ec=color,fc=color+'0D',lw=1.6))
            ax.text(x+w/2-.020,y,text,ha='center',va='center',fontsize=13,color=navy)
            if k+1<len(nodes) and not (i==4 and row==1) and i!=2:
                ax.annotate('',(x+w+.004,y),(x+w-.044,y),arrowprops=dict(arrowstyle='->',color=color,lw=1.8))
    save(fig,i)

diagram(1,[('Offline evaluation',['Labelled HRSS\nrecordings','Split by cycle\nbefore fitting','Train models\nvalidate cutoffs','Evaluate on\nheld-out cycles']),
           ('Archived streaming pipeline',['Kafka input\nrecords','Spark Streaming\nmicro-batches','Saved random\nforest','Route scores\nto three topics'])])
diagram(2,[('Physical layout by level  ·  schematic, not to scale',['Upper fixed belt\nBLO','Moving belts\nBHL and BHR','Lower fixed belt\nBRU']),
           ('Vertical motion',['Left rail HL and right rail HR','Raise or lower the moving belts'])])
diagram(3,[('Standard  ·  sequential motion',['1   BRU','2   HL + HR\nlift','3   BHL + BHR\ntransfer','4   BLO']),
           ('Optimized  ·  overlapping motion',['1   BRU','2   Lift and transfer\nconcurrently','3   BLO'])])
diagram(4,[('Scoring path',['Producer','Kafka\nmodel-input','Spark\nRF score s','Routing\npolicy']),
           ('Mutually exclusive output topics',['Normal\ns ≤ 0.20','Review\n0.20 < s ≤ 0.80','Alarm\ns > 0.80'])])
fig,axs=plt.subplots(2,1,figsize=(8,6.7),layout='constrained')
for ax,col,title in zip(axs,['avg_input_s','avg_process_s'],['Input rate (records/s)','Reported processing rate (records/s)']):
    p=pd.DataFrame(d['delay_matrix']).pivot(index='data_flow_rate_ms',columns='batch_interval_s',values=col)
    v=p.to_numpy()
    ax.imshow(v,aspect='auto',cmap='Blues',vmin=0)
    for j,k in np.ndindex(v.shape):
        ax.text(k,j,f'{v[j,k]:,.2f}',ha='center',va='center',color='white' if v[j,k]>v.max()*.6 else navy)
    ax.set_xticks(range(4),p.columns)
    ax.set_yticks(range(3),p.index)
    ax.set(xlabel='Batch interval (s)',ylabel='Input interval (ms)')
    ax.set_title(title,loc='left',color=navy)
save(fig,5)
fig,axs=plt.subplots(2,2,figsize=(9,6.7),layout='constrained')
for k,(ax,col,title) in enumerate(zip(axs.flat,['mean_batch_ms','peak_jvm_on_heap_mib','time_s','task_time_s'],
    ['Mean batch time (s)','Peak JVM heap (MiB)','Elapsed time (s)','Task time (s)'])):
    a=pd.DataFrame(d['batch_interval_sweep' if k<2 else 'core_sweep'])
    xx=a['batch_interval_s' if k<2 else 'cores']
    ax.plot(xx,a[col]/(1000 if not k else 1),'-o',color=navy if k<2 else teal,lw=2.5)
    ax.set_xticks(xx)
    ax.set_xlabel('Batch interval (s)' if k<2 else 'Cores')
    ax.set_title(title,loc='left',color=navy,fontsize=14)
    ax.grid(axis='y',alpha=.25)
save(fig,6)
t=pd.DataFrame(d['threshold_sweep'])
t=t[t.anomaly_threshold.eq(.8)].sort_values('normal_threshold')
t.to_csv(res_dir/'threshold_sweep.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
ax.plot(t.review_load_ratio*100,t.effective_recall_with_review*100,'o-',lw=2,color=teal)
for th,txt in [(.2,'Deployed'),(.4,'Alternative')]:
    r=t[t.normal_threshold.eq(th)].iloc[0]
    assert r.uncertain_band_count+r.normal_topic_count+r.anomaly_topic_count==49552
    ax.annotate(f'{txt}   n = {th:.2f}',(100*r.review_load_ratio,100*r.effective_recall_with_review),
        xytext=(-10,9 if th==.2 else 8),textcoords='offset points',ha='right',color=navy,fontsize=12)
ax.set(xlabel='Review load (%)',ylabel='Effective recall with review (%)')
ax.grid(alpha=.25)
ax.margins(x=.22,y=.21)
save(fig,7)
rows=[]
for j,(mode,neg,pos,rec,fpr) in enumerate([('standard',17975,5670,.9626,.0115),('optimized',15117,4517,.95,.0125)]):
    counts=pd.read_csv(res_dir/'class_counts.csv')
    for name,v0,v1 in [('anomalous',neg,pos),('SMOTE',neg,neg),('undersample',pos,pos)]:
        v=counts[(counts['mode']==mode)&(counts.source==name)].iloc[0]
        assert (v.negative,v.positive)==(v0,v1)
    rate=pos/(pos+neg)
    reduction=1-(rate*rec+(1-rate)*fpr)
    assert round(reduction*100,2)==[76.04,77.18][j]
    rows.append([mode,rate,rec,fpr,reduction])
pd.DataFrame(rows,columns=['mode','prevalence','recall','fpr','binary_reduction']).to_csv(res_dir/'binary_review_reduction.csv',index=False)
