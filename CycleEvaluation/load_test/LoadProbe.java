import java.io.*;
import java.nio.file.*;
import java.time.Duration;
import java.util.*;
import java.util.concurrent.atomic.AtomicReference;
import java.lang.management.ManagementFactory;
import org.apache.kafka.clients.consumer.*;
import org.apache.kafka.clients.producer.*;
import org.apache.kafka.common.TopicPartition;
import org.apache.spark.SparkConf;
import org.apache.spark.api.java.*;
import org.apache.spark.broadcast.Broadcast;

public class LoadProbe {
    static class Tree implements Serializable {
        int[] feature,left,right;
        double[] value;
        Tree(DataInputStream d) throws IOException {
            int n=d.readInt();
            feature=new int[n]; left=new int[n]; right=new int[n]; value=new double[n];
            for(int i=0;i<n;i++){
                feature[i]=d.readInt(); left[i]=d.readInt(); right[i]=d.readInt(); value[i]=d.readDouble();
            }
        }
        double score(float[] x){
            int i=0;
            while(feature[i]>=0) i=x[feature[i]]<=value[i]?left[i]:right[i];
            return value[i];
        }
    }
    static double predict(Tree[] bank,String record){
        String[] fields=record.split(",");
        float[] x=new float[18];
        for(int i=0;i<18;i++) x[i]=Float.parseFloat(fields[i]);
        double s=0;
        for(Tree t:bank) s+=t.score(x);
        return s/bank.length;
    }
    static String address;
    static long cpu(){
        return ((com.sun.management.OperatingSystemMXBean)ManagementFactory.getOperatingSystemMXBean()).getProcessCpuTime();
    }
    public static void main(String[] args) throws Exception {
        address=args[0];
        Tree[] bank;
        try(DataInputStream d=new DataInputStream(new BufferedInputStream(new FileInputStream("forest.bin")))){
            bank=new Tree[d.readInt()];
            for(int i=0;i<bank.length;i++) bank[i]=new Tree(d);
        }
        List<String> rows=Files.readAllLines(Paths.get("input.csv"));
        SparkConf conf=new SparkConf().setAppName("HRSS-load-check").setMaster("local[2]")
            .set("spark.ui.enabled","false").set("spark.driver.bindAddress","127.0.0.1")
            .set("spark.driver.host","127.0.0.1").set("spark.default.parallelism","2");
        Properties p=new Properties();
        p.put("bootstrap.servers",address);
        p.put("key.serializer","org.apache.kafka.common.serialization.StringSerializer");
        p.put("value.serializer","org.apache.kafka.common.serialization.StringSerializer");
        p.put("acks","all");
        try(JavaSparkContext sc=new JavaSparkContext(conf);
            KafkaProducer<String,String> sender=new KafkaProducer<>(p);
            PrintWriter out=new PrintWriter("jvm.csv")){
            sc.setLogLevel("ERROR");
            Broadcast<Tree[]> forest=sc.broadcast(bank);
            out.println("run,rate,offset,latency_ms,lag_after_poll,score,cpu_seconds,heap_bytes");
            for(int run=0;run<4;run++){
                int rate=new int[]{100,100,500,2000}[run];
                int n=rate*(run==0?2:5);
                String topic="hrss-local-"+run;
                sender.partitionsFor(topic);
                Properties q=new Properties();
                q.put("bootstrap.servers",address);
                q.put("key.deserializer","org.apache.kafka.common.serialization.StringDeserializer");
                q.put("value.deserializer","org.apache.kafka.common.serialization.StringDeserializer");
                q.put("enable.auto.commit","false");
                q.put("auto.offset.reset","earliest");
                q.put("max.poll.records","1000");
                try(KafkaConsumer<String,String> reader=new KafkaConsumer<>(q)){
                    TopicPartition tp=new TopicPartition(topic,0);
                    reader.assign(Collections.singleton(tp));
                    reader.seek(tp,0);
                    if(reader.endOffsets(Collections.singleton(tp)).get(tp)!=0) throw new IOException("Topic reused");
                    long start=System.nanoTime(), c0=cpu();
                    AtomicReference<Exception> failure=new AtomicReference<>();
                    Thread thread=new Thread(()->{
                        try{
                            for(int i=0;i<n;i++){
                                long due=start+i*1000000000L/rate;
                                long ns;
                                while((ns=due-System.nanoTime())>0) java.util.concurrent.locks.LockSupport.parkNanos(ns);
                                sender.send(new ProducerRecord<>(topic,0,Long.toString(due),rows.get(i%rows.size())),
                                    (result,error)->{if(error!=null) failure.set(error);});
                            }
                            sender.flush();
                        }catch(Exception e){failure.set(e);}
                    });
                    thread.start();
                    int count=0;
                    while(count<n){
                        if(failure.get()!=null) throw failure.get();
                        if(System.nanoTime()-start>90000000000L) throw new IOException("Timeout");
                        Thread.sleep(100);
                        ConsumerRecords<String,String> records=reader.poll(Duration.ofMillis(100));
                        if(records.isEmpty()) continue;
                        long lag=reader.endOffsets(Collections.singleton(tp)).get(tp)-reader.position(tp);
                        List<String> batch=new ArrayList<>();
                        for(ConsumerRecord<String,String> r:records) batch.add(r.value());
                        List<Double> scores=sc.parallelize(batch,2).map(s->predict(forest.value(),s)).collect();
                        long end=System.nanoTime();
                        long mem=Runtime.getRuntime().totalMemory()-Runtime.getRuntime().freeMemory();
                        double seconds=(cpu()-c0)*1e-9;
                        int j=0;
                        for(ConsumerRecord<String,String> r:records){
                            if(count++!=r.offset()) throw new IOException("Offset mismatch");
                            out.println(run+","+rate+","+r.offset()+","+(end-Long.parseLong(r.key()))/1e6+","+lag+","+scores.get(j++)+","+seconds+","+mem);
                        }
                        out.flush();
                    }
                    thread.join();
                    System.out.println("Completed "+rate+" records/s");
                }
            }
        }
    }
}
