| Method | Seeds / Budget | Std F1 | Opt F1 | Std AP | Opt AP | Std FPR | Opt FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Augmentation | Fixed (CPU) | 41.97% | 39.78% | 35.78% | 34.50% | 58.54% | 55.79% |
| Undersampling | 1 seed | 40.77% | 40.09% | 32.96% | 34.39% | 65.79% | 58.35% |
| Oversampling | 1 seed | 41.49% | 39.81% | 35.13% | 33.92% | 64.85% | 60.50% |
| Positive-Block Resampling | 1 seed | 41.56% | 39.40% | 36.50% | 33.46% | 61.71% | 58.40% |
| SMOTE | 1 seed | 41.01% | 38.58% | 34.44% | 32.87% | 59.33% | 56.49% |
| Diffusion-TS (rows) | 1 seed / 256 upd | 41.64% | 38.66% | 35.25% | 35.94% | 57.91% | 56.62% |
| TabDDPM (raw, pilot) | 1 seed / 256 upd | 41.67% | 39.64% | 36.68% | 36.26% | 53.79% | 56.12% |
| DGOT Baseline (prior GPU) | 1 seed / 1,280 upd | 41.88% | 40.44% | 35.03% | 36.15% | 62.66% | 58.18% |
| DGOT Post-hoc Projected (prior GPU) | 1 seed / 1,280 upd | 41.62% | 39.59% | 34.74% | 35.38% | 58.92% | 54.72% |
| TabDDPM-Q Baseline (prior GPU) | 1 seed / 4,096 upd | 41.86% | 40.72% | 38.83% | 37.22% | 55.58% | 52.86% |
| TabDDPM-Q Post-hoc Projected (prior GPU) | 1 seed / 4,096 upd | 41.78% | 39.81% | 37.55% | 35.34% | 53.50% | 55.50% |
| DGOT Baseline (multi-seed GPU) | 3 seeds / 1,280 upd | 41.55 ± 0.13% | 39.87 ± 0.31% | 35.53 ± 0.39% | 35.72 ± 0.23% | 59.24 ± 0.96% | 57.15 ± 1.17% |
| DGOT Physics-Loss (multi-seed GPU) | 3 seeds / 1,280 upd | 41.99 ± 0.17% | 39.71 ± 0.44% | 35.45 ± 1.20% | 35.36 ± 0.14% | 58.42 ± 0.48% | 58.69 ± 0.32% |
| TabDDPM-Q Baseline (multi-seed GPU) | 3 seeds / 4,096 upd | 41.91 ± 0.98% | 40.74 ± 1.15% | 37.99 ± 1.00% | 37.41 ± 0.40% | 54.14 ± 1.61% | 53.71 ± 2.67% |
| TabDDPM-Q Physics-Loss (multi-seed GPU) | 3 seeds / 4,096 upd | 41.46 ± 0.09% | 40.50 ± 0.46% | 38.60 ± 0.31% | 37.35 ± 0.88% | 55.95 ± 1.07% | 55.62 ± 3.95% |
