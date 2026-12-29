# EffiTrack

EffiTrack is a data-centric anomaly detection and evaluation framework for high-rack storage system (HRSS) sensor data. The project combines Apache Spark preprocessing, classical machine learning, deep learning, transformer-style models, cycle-grouped evaluation, differentiable physics-informed diffusion augmentation (`DGOT-Phys`), and a Spark/Kafka live anomaly detection path.

This repository contains the runnable project code, datasets, configuration files, result summaries, and the model artifact needed by the live Random Forest Kafka pipeline.

## Project Structure

```text
Data/
  HRSS datasets and prepared benchmark variants
DatasetAndPreprocessing/
  Scala/Spark preprocessing, anomaly labeling, SMOTE, outlier handling, undersampling
ModelandPerformanceAnalysis/
  Python and Scala evaluation code, runtime configs, result exporters, selected summaries
SparkKafkaStreaming/
  Spark/Kafka producer-consumer flow and saved Random Forest pipeline artifact
Visualization/
  Python visualization scripts and generated plot images
CycleEvaluation/
  Cycle-grouped evaluation protocol, 10-model benchmark, temporal comparators,
  streaming trade-off plots, and isolated local Kafka-Spark vs. Python load test
PhysicsDiffusion/
  Differentiable physics-informed diffusion augmentation (DGOT-Phys, TabDDPM-Q-Phys),
  multi-seed SMOTE/diffusion synthetic quality audits, and generative augmentation baselines
```

## Main Capabilities

- HRSS anomaly dataset preparation with Scala/Spark.
- Class balancing with undersampling, SMOTE, and differentiable physics-informed diffusion (`DGOT-Phys`, `TabDDPM-Q-Phys`).
- Classical ML evaluation: Logistic Regression, Random Forest, SVM, Decision Tree, KNN, Naive Bayes, XGBoost, LightGBM, CatBoost.
- Non-classical and temporal evaluation: CNN, RNN, LSTM, GRU, Autoencoder, Transformer variants, CNN-LSTM hybrid, and cycle-grouped cross-validation.
- Publication-oriented metric exports in CSV, Markdown, LaTeX, and Excel workbook formats.
- Live Random Forest anomaly routing with Spark Streaming and Kafka, plus isolated local throughput load testing.
- Visualization scripts for correlation, distributions, time-series anomaly views, pair plots, power components, and architecture diagrams.

## Requirements

- Java and sbt for the Scala/Spark modules.
- Scala `2.11.8` and Apache Spark `2.3.1` dependencies are declared in each `build.sbt`.
- Python `3.10` to `3.12` for the experiment, evaluation, and diffusion modules.
- Kafka and ZooKeeper for the live streaming workflow.

Install Python dependencies from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r ModelandPerformanceAnalysis/requirements.txt
python -m pip install -r CycleEvaluation/requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ModelandPerformanceAnalysis\requirements.txt
python -m pip install -r CycleEvaluation\requirements.txt
```

## Dataset Source

The HRSS data used by this project is based on the public Kaggle dataset:

```text
https://www.kaggle.com/datasets/inIT-OWL/high-storage-system-data-for-energy-optimization
```

Prepared datasets are included under `Data/`, including original normal/anomalous files and balanced benchmark variants.

## Running Experiments

List available models and datasets:

```bash
python ModelandPerformanceAnalysis/src/main/python/run_experiments.py --list-models
python ModelandPerformanceAnalysis/src/main/python/run_experiments.py --list-datasets
```

Run a compact Random Forest benchmark:

```bash
python ModelandPerformanceAnalysis/src/main/python/run_experiments.py \
  --datasets real_imbalanced real_downsample_balanced real_smote_balanced \
  --models random_forest \
  --runs 3 \
  --output-dir ModelandPerformanceAnalysis/results/experiments/manual_random_forest
```

Run the full configured data-driven suite with the provided Windows script:

```powershell
ModelandPerformanceAnalysis\scripts\run\run_selected_data_driven_v2.ps1
```

## Scala/Spark Modules

Compile each Scala/Spark module separately:

```bash
cd DatasetAndPreprocessing
sbt compile

cd ../ModelandPerformanceAnalysis
sbt compile

cd ../SparkKafkaStreaming
sbt compile
```

## Live Kafka Path

The live path uses:

- Training/model family: Random Forest
- Saved pipeline artifact: `SparkKafkaStreaming/model_artifacts/random_forest_smote_standard_pipeline`
- Training data: `Data/HRSS_SMOTE_standard.csv`
- Live input data: `Data/HRSS_normal_standard.csv` and `Data/HRSS_anomalous_standard.csv`
- Kafka input topic: `model-input`
- Kafka output topics: `anomalies3`, `normal_data`, `uncertain_data`

After Kafka and ZooKeeper are running locally, use:

```cmd
ModelandPerformanceAnalysis\scripts\run\run_live_bv_kafka_suite.cmd
```

## Included Results

Selected result artifacts are included to document the benchmark outputs without committing bulk intermediate logs:

- `ModelandPerformanceAnalysis/results/summaries/`
- `ModelandPerformanceAnalysis/results/tables/`
- `ModelandPerformanceAnalysis/results/workbooks/`
- `ModelandPerformanceAnalysis/results/bv_suite/BV_BigData_Test_Suite.xlsx`
- `ModelandPerformanceAnalysis/results/bv_suite/bv_bigdata_suite_results.json`
- `SparkKafkaStreaming/results/live_metrics/live_kafka_metrics_20260503-124414.jsonl`
- `CycleEvaluation/results/` and `CycleEvaluation/load_test/results/` (cycle-grouped splits, 10-model comparison, local load test)
- `PhysicsDiffusion/results/`, `PhysicsDiffusion/tables/`, `PhysicsDiffusion/baselines/results/`, and `PhysicsDiffusion/figures/` (multi-seed `DGOT-Phys`, `TabDDPM-Q-Phys`, and `SMOTE` quality/classification tables and architecture diagram)

## Paper Reproducibility Map (Tables 1–25)

| Paper Reference | Description | Script(s) | Output Artifact(s) |
|---|---|---|---|
| **Tables 2–3** | HRSS dataset schema and archived class distributions (Raw, Undersampling, SMOTE) | `DatasetAndPreprocessing/`, `CycleEvaluation/protocol_audit.py` | `Data/HRSS_*.csv`, `CycleEvaluation/results/class_counts.csv` |
| **Table 4 & Section 4.6.2** | Local Kafka–Spark vs. single-process Python load-testing environment and throughput (100 / 500 / 2,000 rec/s) | `CycleEvaluation/load_test/load_test.py`, `CycleEvaluation/load_test/LoadProbe.java` | `CycleEvaluation/load_test/results/summary.csv` |
| **Tables 5–7, 10, 14, 16** | Initial cross-family benchmark (Classical ML, Deep Learning, Hybrid, Transformer) | `ModelandPerformanceAnalysis/src/main/python/run_experiments.py` | `ModelandPerformanceAnalysis/results/summaries/formal_data_driven_v2_summary_all.csv` |
| **Table 8** | Deployment Spark ML Random Forest pipeline configuration and export | `SparkKafkaStreaming/src/main/scala/spark/RandomForestModelExport.scala` | `SparkKafkaStreaming/model_artifacts/random_forest_smote_standard_pipeline/` |
| **Table 9 & Sections 3.1 / 4.1** | Process-level standard vs. optimized indicators and contiguous anomaly intervals (106 / 115) | `CycleEvaluation/audit.py`, `CycleEvaluation/protocol_audit.py` | `Data/HRSS_anomalous_*.csv`, `CycleEvaluation/results/intervals.csv` |
| **Section 3.2.4, Tables 11–13** | Multi-seed differentiable physics-informed diffusion (`DGOT-Phys`, `TabDDPM-Q-Phys`) vs. `SMOTE`, `Diffusion-TS`, `DGOT`, and `TabDDPM-Q` (3 seeds × 10 cycle-grouped folds) | `PhysicsDiffusion/baselines/sources.py`, `PhysicsDiffusion/baselines/compare.py`, `PhysicsDiffusion/{train_dgot,train_tabddpm,eval_dgot,eval_tabddpm,eval_smote_quality,generate_tables}.py` | `PhysicsDiffusion/tables/augmentation_comparison.csv`, `synthetic_quality_full.csv`, `synthetic_quality_5methods.csv`, `multiseed_stability.csv` |
| **Section 4.4 & Table 15** | Cycle-grouped vs. random-row split isolation (~87% feature overlap) and 10-model cycle-grouped benchmark (RF, XGBoost, LightGBM, CatBoost, 16×18 LSTM, Transformer Encoder, IF, OCSVM, LOF, AE) | `CycleEvaluation/experiment.py`, `CycleEvaluation/{benchmark,networks,summarize}.py` | `CycleEvaluation/results/split_summary.csv`, `isolation.csv`, `model_comparison.csv` |
| **Tables 17–25 & Figs. 4–6** | Binary review reduction, Kafka–Spark live replay (31,479 records), big-data parameter sweeps, and three-band threshold calibration | `SparkKafkaStreaming/`, `ModelandPerformanceAnalysis/scripts/run/run_bv_full_suite.py`, `CycleEvaluation/plotting.py` | `SparkKafkaStreaming/results/live_metrics/live_kafka_metrics_20260503-124414.jsonl`, `ModelandPerformanceAnalysis/results/bv_suite/bv_bigdata_suite_results.json`, `CycleEvaluation/results/{binary_review_reduction,threshold_sweep}.csv` |

See [CycleEvaluation/README.md](CycleEvaluation/README.md) and [PhysicsDiffusion/README.md](PhysicsDiffusion/README.md) for commands to reproduce the cycle-grouped evaluation, local streaming load test, and `DGOT-Phys` experiments.

Key project findings represented by these files:

- On the real imbalanced HRSS benchmark, Random Forest reached high anomaly coverage while substantially reducing manual review volume.
- On the SMOTE-balanced real benchmark, Random Forest produced the strongest balanced score among the evaluated model families.
- The strongest operational models are CPU-friendly classical ML models, which lowers deployment complexity compared with GPU-heavy alternatives.
- The benchmark suite preserves classical ML cross-validation and repeated hold-out evaluation for deep, transformer, and hybrid models.

## Packaging Notes

This repository is structured for reproducible code-focused distribution and excludes:

- LaTeX manuscript sources and compiled PDFs.
- IDE metadata.
- sbt `target/` build outputs.
- Spark warehouse folders.
- Bulk intermediate logs and raw generator `.npz` checkpoints.
