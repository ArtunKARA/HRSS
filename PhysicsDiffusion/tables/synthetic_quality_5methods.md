# Synthetic Positive Sample Quality Across Five Augmentation Methods (Table 13 Expansion)

All five methods are evaluated on the exact same 10 cycle-grouped HRSS folds (5 standard + 5 optimized) across 3 independent random seeds (`seed_id in {0, 1, 2}`) with integer-rounded 18-channel inputs (`np.rint`), equalized training class balance (`n_gen = len(y_train) - 2 * sum(y_train)`), and the canonical `quality.py:evaluate_quality` evaluator fitted strictly on each fold's training split. Reported standard deviations are sample SDs (`ddof=1`) across the 3 seed-level 10-fold means. Real training-positive `pv_residual_mae` reference across the 10 folds is `0.2284`.

## 1. Compact Point-Estimate Table (Table 13 Layout)

| Metric | SMOTE | DGOT | DGOT-Phys | DGOT Δ | TabDDPM-Q | TabDDPM-Q-Phys | TabDDPM-Q Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Correlation MAE | 0.0070 | 0.2766 | 0.0795 | -71.3% | 0.2623 | 0.2817 | +7.4% |
| HR–HL correlation MAE | 0.0076 | 0.2761 | 0.0581 | -79.0% | 0.1921 | 0.2071 | +7.8% |
| Power–voltage residual MAE | 0.2250 | 0.6439 | 0.1989 | -69.1% | 1.1072 | 1.1873 | +7.2% |
| Unique samples | 58.27% | 100.00% | 100.00% | -- | 96.40% | 93.69% | -2.72 pp |
| Exact positive-sample copies | 51.96% | 0.00% | 0.00% | -- | 0.00% | 0.00% | -- |

## 2. Full Multi-Seed Mean ± SD Table (3 Seeds × 10 Group Folds)

| Metric | SMOTE | DGOT | DGOT-Phys | DGOT Δ | TabDDPM-Q | TabDDPM-Q-Phys | TabDDPM-Q Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Correlation MAE | 0.0070 ± 0.0007 | 0.2766 ± 0.0161 | 0.0795 ± 0.0088 | -71.3% | 0.2623 ± 0.0080 | 0.2817 ± 0.0152 | +7.4% |
| HR–HL correlation MAE | 0.0076 ± 0.0012 | 0.2761 ± 0.0104 | 0.0581 ± 0.0069 | -79.0% | 0.1921 ± 0.0154 | 0.2071 ± 0.0333 | +7.8% |
| Power–voltage residual MAE | 0.2250 ± 0.0004 | 0.6439 ± 0.0262 | 0.1989 ± 0.0115 | -69.1% | 1.1072 ± 0.0130 | 1.1873 ± 0.1994 | +7.2% |
| Unique samples | 58.27 ± 0.27% | 100.00 ± 0.00% | 100.00 ± 0.00% | -- | 96.40 ± 1.05% | 93.69 ± 2.00% | -2.72 pp |
| Exact positive-sample copies | 51.96 ± 0.27% | 0.00 ± 0.00% | 0.00 ± 0.00% | -- | 0.00 ± 0.00% | 0.00 ± 0.00% | -- |
| Power–voltage manifold distance | 0.0079 ± 0.0001 | 0.1502 ± 0.0126 | 0.0442 ± 0.0022 | -70.6% | 0.2849 ± 0.0175 | 0.3089 ± 0.0666 | +8.4% |
| Marginal Wasserstein distance | 0.0040 ± 0.0004 | 0.2045 ± 0.0025 | 0.0773 ± 0.0021 | -62.2% | 0.1676 ± 0.0090 | 0.1869 ± 0.0156 | +11.6% |
| Unseen P–V pairs (pos.) | 28.14 ± 0.20% | 89.76 ± 1.86% | 92.77 ± 0.42% | +3.01 pp | 56.58 ± 2.64% | 55.66 ± 4.54% | -0.91 pp |
| Unseen HR–HL rail blocks (pos.) | 45.02 ± 0.34% | 100.00 ± 0.00% | 100.00 ± 0.00% | -- | 95.00 ± 0.68% | 90.05 ± 4.12% | -4.95 pp |

## 3. SMOTE Rounding and Implementation Sensitivity Check

In the integer-rounded HRSS training folds, `66.51%` of positive rows are repeated sensor states, so `51.61%` of SMOTE's `k=5` nearest-neighbor pairs satisfy `pos[i] == pos[j]`. Consequently, exact positive-sample copying (`51.96%` rounded vs. `51.61%` unrounded) and reduced uniqueness (`58.27%` rounded vs. `58.58%` unrounded) are structural properties of local k-NN interpolation on discrete sensor states rather than artifacts of `np.rint` integer rounding. Rounding eliminates `48.39%` fractional rows (preventing decimal-feature leakage) while leaving correlation and residual metrics virtually unchanged.

| SMOTE Variant | Corr MAE | HR–HL Corr MAE | P–V Res MAE | P–V Dist | Wasserstein | Unseen P–V (Pos) | Unique | Exact Pos Copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Benchmark SMOTE (k=5, np.rint, 3 seeds) | 0.0070 ± 0.0007 | 0.0076 ± 0.0012 | 0.2250 ± 0.0004 | 0.0079 ± 0.0001 | 0.0040 ± 0.0004 | 28.14 ± 0.20% | 58.27 ± 0.27% | 51.96 ± 0.27% |
| Benchmark SMOTE (k=5, unrounded float64, 3 seeds) | 0.0070 ± 0.0007 | 0.0076 ± 0.0012 | 0.2246 ± 0.0004 | 0.0088 ± 0.0001 | 0.0041 ± 0.0004 | 32.52 ± 0.24% | 58.58 ± 0.26% | 51.61 ± 0.25% |
| imblearn SMOTE (k=5, np.rint, 3 seeds) | 0.0071 ± 0.0002 | 0.0085 ± 0.0015 | 0.2254 ± 0.0007 | 0.0079 ± 0.0001 | 0.0040 ± 0.0002 | 28.08 ± 0.14% | 58.25 ± 0.30% | 51.98 ± 0.23% |
| Benchmark SMOTE (k=5, np.rint, seed=42 pilot) | 0.0075 | 0.0079 | 0.2252 | 0.0078 | 0.0047 | 27.74% | 57.74% | 52.53% |

## 4. Technical Interpretation

- **SMOTE vs. generative models:** SMOTE achieves low empirical correlation MAE (`0.0070 ± 0.0007`), HR–HL correlation MAE (`0.0076 ± 0.0012`), power–voltage residual MAE (`0.2250 ± 0.0004`, closely tracking the real positive residual `0.2284`), and marginal Wasserstein distance (`0.0040 ± 0.0004`) by interpolating linearly along short Euclidean segments between observed training positives. However, this local interpolation incurs substantial memorization and diversity loss: `51.96 ± 0.27%` of generated rows are exact copies of training positives and only `58.27 ± 0.27%` are unique, while non-duplicate interpolations still produce `28.14 ± 0.20%` unseen positive power–voltage pairs and `45.02 ± 0.34%` unseen 6-channel HR–HL rail blocks.
- **DGOT vs. DGOT-Phys:** Incorporating `PhysicsSensorLoss` during DGOT training reduces 18×18 correlation MAE by `71.3%` (`0.2766 -> 0.0795`), HR–HL rail correlation MAE by `79.0%` (`0.2761 -> 0.0581`), power–voltage residual MAE by `69.1%` (`0.6439 -> 0.1989`, comparable to the real positive residual `0.2284`), continuous P–V manifold distance by `70.6%` (`0.1502 -> 0.0442`), and Wasserstein distance by `62.2%` (`0.2045 -> 0.0773`), while maintaining `100.00%` unique samples and `0.00%` exact positive copying.
- **TabDDPM-Q vs. TabDDPM-Q-Phys:** Although physics regularization reduces training-time `x0_hat` physics loss and lowers discrete unseen P–V pairs (`56.58% -> 55.66%`, `-0.91 pp`) and unseen HR–HL rail blocks (`95.00% -> 90.05%`, `-4.95 pp`), unclipped 64-step stochastic reverse sampling in quantile-normal space accumulates tail drift, yielding modest post-sampling increases in continuous correlation MAE (`+7.4%`), HR–HL correlation MAE (`+7.8%`), and power–voltage residual MAE (`+7.2%`), alongside a minor drop in uniqueness (`96.40% -> 93.69%`, `-2.72 pp`) while preserving `0.00%` exact positive copies.
