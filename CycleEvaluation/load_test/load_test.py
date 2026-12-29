"""Isolated loopback Kafka + local Spark Core versus a single-process Python baseline."""
import sys
from pathlib import Path
LOAD_TEST_DIR=Path(__file__).resolve().parent
if str(LOAD_TEST_DIR.parent) not in sys.path:
    sys.path.insert(0,str(LOAD_TEST_DIR.parent))
from benchmark import *
import struct,subprocess,tempfile,socket,os,shutil,uuid,base64,json
from contextlib import ExitStack


def export(path):
    a=read('standard')
    tr,_,te=next(partitions(a,False))
    forest=RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1).fit(a['x'][tr],a['y'][tr])
    with (path/'forest.bin').open('wb') as out:
        out.write(struct.pack('>i',len(forest.estimators_)))
        for estimator in forest.estimators_:
            t=estimator.tree_
            out.write(struct.pack('>i',t.node_count))
            for i,f in enumerate(t.feature):
                value=t.threshold[i] if f>=0 else t.value[i,0,1]/t.value[i,0].sum()
                out.write(struct.pack('>iiid',f,t.children_left[i],t.children_right[i],value))
    np.savetxt(path/'input.csv',a['x'][te],delimiter=',',fmt='%.17g')
    return forest


def baseline(path,forest):
    data=(path/'input.csv').read_text().splitlines()
    results=[]
    for run,rate in enumerate([100,100,500,2000]):
        n=rate*(2 if run==0 else 5)
        start=clock()
        c0=time.process_time()
        i=0
        while i<n:
            time.sleep(.1)
            end=min(n,int((clock()-start)*rate)+1,i+1000)
            batch=np.array([data[j%len(data)].split(',') for j in range(i,end)],dtype=np.float32)
            score=forest.predict_proba(batch)[:,1]
            done=clock()
            cpu=time.process_time()-c0
            for j,s in enumerate(score,i):
                results.append([run,rate,j,(done-start-j/rate)*1000,s,cpu])
            i=end
    return pd.DataFrame(results,columns='run rate offset latency_ms score cpu_seconds'.split())


def probe(jars,out):
    out.mkdir(exist_ok=False)
    path=Path(tempfile.mkdtemp(prefix='hrss-probe-'))
    forest=export(path)
    py=baseline(path,forest)
    py.to_csv(out/'python.csv',index=False)
    home=Path(os.environ['JAVA_HOME'])/'bin'
    cp=str(path)+os.pathsep+str(jars/'*')
    java=[str(home/'java.exe'),'-Duser.language=en','-Duser.country=US','-cp',cp]
    subprocess.run([str(home/'javac.exe'),'-cp',cp,'-d',str(path),str(LOAD_TEST_DIR/'LoadProbe.java')],check=True)
    with ExitStack() as stack:
        socks=[stack.enter_context(socket.socket()) for _ in range(2)]
        for s in socks:
            s.bind(('127.0.0.1',0))
        p,q=[s.getsockname()[1] for s in socks]
    config=path/'local.properties'
    config.write_text(f"""process.roles=broker,controller
node.id=1
controller.quorum.voters=1@127.0.0.1:{q}
listeners=PLAINTEXT://127.0.0.1:{p},CONTROLLER://127.0.0.1:{q}
advertised.listeners=PLAINTEXT://127.0.0.1:{p}
controller.listener.names=CONTROLLER
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
inter.broker.listener.name=PLAINTEXT
num.partitions=1
offsets.topic.replication.factor=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
log.dirs={(path/'data').as_posix()}
""")
    uid=base64.urlsafe_b64encode(uuid.uuid4().bytes).decode().rstrip('=')
    subprocess.run(java+['kafka.tools.StorageTool','format','-t',uid,'-c',str(config)],check=True,cwd=path)
    with (path/'broker.log').open('w') as log:
        broker=subprocess.Popen(java+['-Xmx768m','kafka.Kafka',str(config)],cwd=path,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(80):
                if broker.poll() is not None:
                    raise RuntimeError((path/'broker.log').read_text()[-1800:])
                try:
                    with socket.create_connection(('127.0.0.1',p),.5):
                        break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError('Broker not ready')
            subprocess.run(java+['-Xmx2g','--add-opens=java.base/sun.nio.ch=ALL-UNNAMED',
                '--add-opens=java.base/java.nio=ALL-UNNAMED','LoadProbe',f'127.0.0.1:{p}'],
                cwd=path,check=True,timeout=180,env={**os.environ,'SPARK_LOCAL_IP':'127.0.0.1'})
        finally:
            if broker.poll() is None:
                broker.terminate()
            broker.wait(timeout=15)
    shutil.copyfile(path/'jvm.csv',out/'jvm.csv')
    summarize(out)


def summarize(out):
    py,jvm=[pd.read_csv(out/name) for name in ('python.csv','jvm.csv')]
    np.testing.assert_allclose(py[['run','offset','score']],jvm[['run','offset','score']],atol=1e-10)
    rows=[]
    for name,d in [('python',py),('kafka_spark',jvm)]:
        for run,v in d.groupby('run'):
            if not run:
                continue
            rate=v.rate.iloc[0]
            assert len(v)==rate*5
            elapsed=(len(v)-1)/rate+v.latency_ms.iloc[-1]/1000
            rows.append(dict(engine=name,target=rate,n=len(v),throughput=len(v)/elapsed,
                p50_ms=v.latency_ms.median(),p95_ms=v.latency_ms.quantile(.95),
                cpu_s=v.cpu_seconds.max(),peak_sampled_heap_mb=v.heap_bytes.max()/2**20 if name!='python' else None,
                peak_poll_lag=v.lag_after_poll.max() if name!='python' else None))
    df=pd.DataFrame(rows)
    df.to_csv(out/'summary.csv',index=False)
    print(df.to_string(index=False))


if __name__=='__main__':
    probe(Path(sys.argv[1]).resolve(),LOAD_TEST_DIR/sys.argv[2])
