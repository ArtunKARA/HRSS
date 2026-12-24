# Supplementary experiment on minority-class augmentation

We evaluated adaptations of [DGOT](https://github.com/MLneuers/DGOT/tree/bb5ea8b54d8c005ef4651cc17110e034d6bfab77), [TabDDPM](https://proceedings.mlr.press/v202/kotelnikov23a.html) and [Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS/tree/566307e6cf2d8095e58de4c6e3a6ae965b69b5b5) against five-neighbor SMOTE and sampling controls. We used the original labels and rounded the 18 sensor channels to integers. We grouped observations by timestamp resets and partitioned the 106 standard and 111 optimized cycles separately into five folds. In each rotation, three folds supplied training observations, one supplied validation observations and one supplied test observations. We fitted all transformations and generators exclusively on training cycles. Validation F1 determined each classifier’s decision threshold. All validation and test observations were real dataset rows without augmentation.

Each primary generator received 256 updates with batches of 64. We clipped generated values to training ranges and rounded them before classification. We balanced the training classes for the tabular oversampling arms and evaluated random forests, XGBoost and LightGBM with 100 trees each. Diffusion-TS learned from fully positive 16-step windows within training cycles. We flattened generated windows for tabular evaluation and separately compared intact windows using an LSTM with 32 hidden units. The LSTM oversampling arms added equal numbers of windows, with one target per window.

|Training condition|Standard F1 (%)|Optimized F1 (%)|Standard FPR (%)|Optimized FPR (%)|
|---|---:|---:|---:|---:|
|Original|41.97|39.78|58.54|55.79|
|SMOTE|41.01|38.58|59.33|56.49|
|DGOT|41.31|39.71|58.65|56.86|
|TabDDPM|41.67|39.64|53.80|56.12|
|Diffusion-TS|41.64|38.66|57.91|56.62|
|TabDDPM sensitivity analysis|42.11|41.16|54.23|53.97|

Values are unweighted means across three tree classifiers and five folds. We added the sensitivity analysis after observing that 50.17% of generated TabDDPM values required clipping. This analysis combined a training-only quantile transformation with 2,048 updates, precluding attribution to either change alone. For DGOT, all six classifier-by-mode paired 95% bootstrap intervals for the pooled F1 difference versus SMOTE included zero (5,000 cycle resamples, fixed predictions, no multiplicity adjustment). In the LSTM experiment, Diffusion-TS achieved 43.66% and 36.93% mean F1 in standard and optimized modes, respectively. Whole-window SMOTE achieved 43.90% and 34.24%, and random repetition achieved 41.75% and 37.28%.

The high false-positive rates limit operational use. In a secondary analysis, we set thresholds using only negative validation scores to keep empirical validation FPR below 1%. No optimized-mode combination maintained this bound across all five test folds. Among standard-mode combinations satisfying the bound in every fold, the highest mean recall was 2.01%.

After rounding, 52.53% of SMOTE rows exactly matched training rows. No exact matches were observed for the diffusion methods, although this check cannot exclude memorization. In DGOT samples, 93.99% of drive-specific power–voltage pairs were absent from the corresponding training support. Unseen pairs alone do not establish physical infeasibility. All channels remained unchanged in 69.80% of adjacent steps in positive training windows and in 0% of generated Diffusion-TS steps. These results motivate explicit evaluation of sensor dependencies and dwell times before adoption. The study used a limited CPU budget and previously examined cycles. Independent validation remains necessary.
