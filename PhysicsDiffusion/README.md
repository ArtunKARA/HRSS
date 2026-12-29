# Differentiable Physics-Informed Diffusion (`DGOT-Phys` & `TabDDPM-Q-Phys`)

This module implements `PhysicsSensorLoss`, `DifferentiableQuantileInverse`, and the multi-seed training, downstream evaluation, and synthetic quality audit for `DGOT`, `DGOT-Phys`, `TabDDPM-Q`, `TabDDPM-Q-Phys`, `SMOTE`, and single-seed generative baselines (`baselines/`) on the 18-channel HRSS dataset (Section 3.2.4, Tables 11–13).

## Protocol Summary

- **Inputs:** 18 integer-rounded (`np.rint`) numerical HRSS sensor channels (6 drives × Position, Power, Voltage); `Timestamp` and `Labels` are excluded.
- **Splits:** 5-fold cycle-grouped cross-validation (`GroupKFold(5, shuffle=True, random_state=42)`) across both operating modes (`10` folds total: 3 folds train, 1 validation, 1 test). All scalers, quantile transforms, `PhysicsSensorLoss` parameters, and synthetic generators are fitted on the training fold only.
- **Seeds & Budgets:** 3 independent generator seeds per fold (`120` generative training runs total):
  - `DGOT` / `DGOT-Phys`: `1,280` updates, batch size `64`, `4` reverse diffusion steps, `λ_phys = 0.50` (`phys_mode="both"`).
  - `TabDDPM-Q` / `TabDDPM-Q-Phys`: `4,096` updates, batch size `64`, `64` diffusion steps, `1,000` quantiles, `λ_phys = 0.04`.
- **PhysicsSensorLoss Weights:** `w_corr = 1.00`, `w_pv = 0.50`, `w_rail = 0.50`, `w_pair = 1.00`, `w_bound = 0.25`.
- **Downstream Evaluation:** Equalized integer-rounded training sets evaluated with 100-tree Random Forest, XGBoost, and LightGBM (`360` classifier fits), using validation-F1 optimal thresholds on native imbalanced validation splits.

## Key Files

- `common.py`: Configuration, cycle-grouped fold iteration, train-only min-max scaling, and I/O helpers.
- `physics_loss.py`: Differentiable 5-component `PhysicsSensorLoss` and `DifferentiableQuantileInverse`.
- `quality.py`: Train-fold-only synthetic quality metrics (18×18 correlation MAE, HR–HL correlation MAE, power–voltage residual MAE, manifold distance, Wasserstein distance, uniqueness, and exact-copy rate).
- `train_dgot.py` / `train_tabddpm.py`: Multi-seed GPU trainers for baseline and physics-informed variants.
- `eval_dgot.py` / `eval_tabddpm.py`: Downstream CPU classifier evaluation (RF, XGBoost, LightGBM).
- `eval_smote_quality.py`: Matched 3-seed × 10-fold SMOTE quality evaluation and 5-method comparison table export (`tables/synthetic_quality_5methods.{csv,md,tex}`).
- `generate_tables.py`: Multi-seed aggregation, 5,000-resample paired cycle bootstrap, and CSV/Markdown/LaTeX table export (`tables/augmentation_comparison.*`, `tables/synthetic_quality_full.*`, `tables/multiseed_stability.*`).
- `verify.py`: Read-only split, result, and table consistency verification.
- `test_physics_loss.py`: Unit tests for split isolation, gradient flow, quantile inverse parity, and quality metrics.
- `draw_architecture.py`: Generates `figures/dgot_phys_architecture.{png,svg}`.
- `baselines/`: Pinned upstream generator fetcher (`sources.py`) and single-seed augmentation baselines (`No augmentation`, `Undersampling`, `Oversampling`, `Positive-block resampling`, `SMOTE`, `Diffusion-TS`, `TabDDPM`, `DGOT`) with summary CSVs in `baselines/results/`.

## Reproducing Results

1. Fetch pinned upstream generator architectures (`DGOT`, `tab-ddpm`, `Diffusion-TS`):

```bash
python PhysicsDiffusion/baselines/sources.py
```

2. Run unit tests and verify committed results and tables:

```bash
python PhysicsDiffusion/test_physics_loss.py
python PhysicsDiffusion/verify.py
```

3. Run multi-seed training and evaluation (GPU recommended for diffusion training):

```bash
python PhysicsDiffusion/train_dgot.py --variants dgot_base dgot_phys
python PhysicsDiffusion/eval_dgot.py --variants dgot_base dgot_phys
python PhysicsDiffusion/train_tabddpm.py --variants tabddpm_base tabddpm_phys
python PhysicsDiffusion/eval_tabddpm.py --variants tabddpm_base tabddpm_phys
python PhysicsDiffusion/generate_tables.py
python PhysicsDiffusion/eval_smote_quality.py
```

4. Regenerate tables directly from committed result CSVs or regenerate the architecture figure:

```bash
python PhysicsDiffusion/generate_tables.py --tables-only
python PhysicsDiffusion/draw_architecture.py
```
