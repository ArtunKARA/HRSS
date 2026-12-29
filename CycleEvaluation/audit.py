import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

bv = json.loads((ROOT / "ModelandPerformanceAnalysis/results/bv_suite/bv_bigdata_suite_results.json").read_text())
p = next(p for p in bv["policy_benchmark"] if p["policy_name"]=="route_uncertain_policy")
total = bv["routing_score_source"]["sample_count"]
assert total == sum(p[k+"_topic_count"] for k in ("normal","anomaly","review"))
print("Replay", total, p["review_topic_count"], p["review_topic_count"]/total)
log = pd.read_json(ROOT / "SparkKafkaStreaming/results/live_metrics/live_kafka_metrics_20260503-124414.jsonl", lines=True)
assert (log[["normal_count","anomaly_count","uncertain_count"]].sum(axis=1)==log.records_processed).all()
print("Log", len(log), log.records_processed.sum(), log.uncertain_count.sum(),
      log.uncertain_count.sum()/log.records_processed.sum(), log.routing_policy.unique())
for mode in ["standard", "optimized"]:
    for kind in ["normal","anomalous","SMOTE","undersample"]:
        d = pd.read_csv(ROOT / f"Data/HRSS_{kind}_{mode}.csv")
        print(mode, kind, d.Labels.value_counts().to_dict())
