# Cycle-Grouped Evaluation and Streaming Load Test

This module provides reproducible scripts and summary CSVs for the cycle-grouped cross-validation protocol, extended classical and temporal model benchmarks, contiguous anomaly interval audits, streaming trade-off visualizations, and the isolated local Kafka–Spark vs. Python load test.

## Directory Layout

- `audit.py`, `experiment.py`, `temporal.py`, `figure.py`, `verify.py`, `test_cycle_evaluation.py`: Core 5-fold cycle-grouped (`GroupKFold`, `random_state=42`) vs. random-row split protocol, causal 16×18 sliding-window LSTM, score verification, and unit tests.
- `protocol_audit.py`, `benchmark.py`, `networks.py`, `summarize.py`, `validate.py`: Extended 10-model cycle-grouped benchmark (Table 15), split isolation checks (Section 4.4), and contiguous interval inventory (`106` standard / `115` optimized intervals; Table 9 and Sections 3.1/4.1).
- `plotting.py`: Streaming trade-off figures (Figs. 4–6), binary review-reduction reconciliation (`results/binary_review_reduction.csv`, Table 17), and three-band threshold sweep (`results/threshold_sweep.csv`, Table 25).
- `load_test/`: Isolated loopback Kafka–Spark vs. single-process Python load test (`load_test.py`, `LoadProbe.java`, `pom.xml`, `results/summary.csv`) at 100, 500, and 2,000 records/s (Table 4 and Section 4.6.2).
- `results/`: Summary CSVs for cycle-grouped vs. random-row splits (`split_summary.csv`, `split_metrics.csv`, `split_segments.csv`), dataset audits (`class_counts.csv`, `intervals.csv`, `isolation.csv`, `protocol_comparison.csv`, `workload.csv`), 10-model comparisons (`model_comparison.csv`, `model_folds.csv`), binary review reduction (`binary_review_reduction.csv`), and threshold sweeps (`threshold_sweep.csv`).

## Quick Start

Install Python dependencies from the repository root:

```bash
python -m pip install -r CycleEvaluation/requirements.txt
```

Run protocol unit tests and audit dataset intervals:

```bash
python CycleEvaluation/test_cycle_evaluation.py
python CycleEvaluation/audit.py
```

Run the core cycle-grouped vs. random-row benchmark:

```bash
python CycleEvaluation/experiment.py CycleEvaluation/results_run
python CycleEvaluation/verify.py CycleEvaluation/results_run
```

Run the local Kafka–Spark vs. Python load test (requires JDK 17 and Kafka/Spark JARs fetched via `mvn dependency:copy-dependencies` using `CycleEvaluation/load_test/pom.xml`):

```bash
python CycleEvaluation/load_test/load_test.py <path-to-jars> out
```
