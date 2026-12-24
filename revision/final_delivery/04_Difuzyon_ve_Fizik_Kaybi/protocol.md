# Frozen Experimental Protocol: Differentiable Physics-Informed Diffusion for HRSS

**Status:** Frozen prior to training and downstream evaluation.  
**Directory:** `revision/physics_loss/` (strictly isolated; zero modifications to existing files in `Data/`, `revision/diffusion/`, `revision/physics/`, or any earlier `revision/*` folder).

---

## 1. Datasets, Inputs, and Split Integrity

- **Source datasets:** `Data/HRSS_anomalous_standard.csv` (`standard`) and `Data/HRSS_anomalous_optimized.csv` (`optimized`), verified by SHA-256 against `revision/experiment.py`.
- **Sensor features (18 integer-rounded channels):** Six drives, three channels each `(Position [Weg], Power, Voltage)`:
  - `BLO`: indices `(0, 1, 2)` — `I_w_BLO_Weg`, `O_w_BLO_power`, `O_w_BLO_voltage`
  - `BHL`: indices `(3, 4, 5)` — `I_w_BHL_Weg`, `O_w_BHL_power`, `O_w_BHL_voltage`
  - `BHR`: indices `(6, 7, 8)` — `I_w_BHR_Weg`, `O_w_BHR_power`, `O_w_BHR_voltage`
  - `BRU`: indices `(9, 10, 11)` — `I_w_BRU_Weg`, `O_w_BRU_power`, `O_w_BRU_voltage`
  - `HR`: indices `(12, 13, 14)` — `I_w_HR_Weg`, `O_w_HR_power`, `O_w_HR_voltage`
  - `HL`: indices `(15, 16, 17)` — `I_w_HL_Weg`, `O_w_HL_power`, `O_w_HL_voltage`
  - Coupled rail block: `HR-HL` channels `12..17`.
- **Anti-leakage input rules:**
  - All 18 channels are rounded to integers (`np.rint`) before scaling, generation, and downstream classification (zero decimal/fractional leakage).
  - Timestamps, anomaly subtype provenance (`specialists/provenance.csv`), future rows, and normal-file donor rows are strictly excluded from all generative models, physics losses, and classifiers.
- **Exact preserved group splits:** 5-fold `GroupKFold(5, shuffle=True, random_state=42)` over machine cycles per mode (`standard`, `optimized`), rotating 3 groups train / 1 group val / 1 group test (10 folds total). Every fold's `(train, val, test)` indices are asserted bit-for-bit identical to `revision/checklist/benchmark/{mode}_{fold}.npz` and `revision/joint/budget/{mode}_group{fold}.npz`, with strictly disjoint cycle IDs across train, val, and test.

---

## 2. Multi-Seed Schedule and Matched Training Budgets

- **Seeds:** 3 independent generator seeds per fold (`seed_id in {0, 1, 2}`):
  - `seed(mode, fold, seed_id) = 1200 + fold + 100 * MODES.index(mode) + 1000 * seed_id`
  - `seed_id = 0` matches the exact base seed schedule of `revision/physics/train.py` (`1200..1204` for standard, `1300..1304` for optimized).
  - `seed_id = 1` (`2200..2204`, `2300..2304`) and `seed_id = 2` (`3200..3204`, `3300..3304`) provide two independent replications.
  - Total generative runs per family: `2 variants (base, phys) × 3 seeds × 10 folds = 60 runs` per family (`120 runs` total across DGOT and TabDDPM).
- **Matched update budgets & hardware:**
  - **DGOT:** `1,280` generator/discriminator update steps, batch size `64`, RTX 5070 Laptop GPU (`torch 2.9.1+cu128`).
  - **TabDDPM (Quantile):** `4,096` denoising update steps, batch size `64`, `QuantileTransformer(n_quantiles=1000, output_distribution='normal', random_state=42)` fitted strictly on each fold's unit-scaled training split, RTX 5070 Laptop GPU.
- **Synthetic positive sample count:** Equalized class balance on the training fold: `n_gen = len(y_train) - 2 * sum(y_train)`. Generated outputs are mapped to physical sensor space, clipped to `[lo_train, hi_train]`, and rounded via `np.rint`.

---

## 3. Differentiable Physics-Informed Sensor Loss (`PhysicsSensorLoss`)

All statistics, predictors, quantile tables, and support tables inside `PhysicsSensorLoss` and `DifferentiableQuantileInverse` are fitted **exclusively on each fold's integer-rounded training split `(x_train, y_train)`** (zero access to `val` or `test`).

Given a minibatch of generated positive-class reconstructions `x_phys` in physical sensor space (from DGOT's unit-space `x0_hat` via affine inverse scaling, or from TabDDPM's quantile-space `x0_hat` via `DifferentiableQuantileInverse` weighted by `alpha_bar_t`):

$$\mathcal{L}_{\text{phys}} = w_{\text{corr}}\,\mathcal{L}_{\text{corr}} + w_{\text{pv}}\,\mathcal{L}_{\text{pv}} + w_{\text{rail}}\,\mathcal{L}_{\text{rail}} + w_{\text{pair}}\,\mathcal{L}_{\text{pair}} + w_{\text{bound}}\,\mathcal{L}_{\text{bound}}$$

1. **Correlation & Moment Structure Loss ($\mathcal{L}_{\text{corr}}$, default $w_{\text{corr}}=1.0$):** Smooth-L1 matching between the batch 18×18 Pearson correlation matrix and the training-positive correlation matrix $R_{\text{pos}}$, plus a mild standardized mean/std regularizer (`0.15 × (mean² + (std - 1)²)`) to prevent variance collapse and preserve diversity.
2. **Per-Drive Power-Voltage Consistency Loss ($\mathcal{L}_{\text{pv}}$, default $w_{\text{pv}}=0.5$):** For each of the 6 drives, frozen closed-form degree-2 polynomial Ridge predictors (fitted on standardized `x_pos`) predict standardized `power` from `(voltage, position)` and `voltage` from `(power, position)`. Smooth-L1 residuals are weighted by each predictor's training-fold $R^2$ clipped to `[0.1, 1.0]`.
3. **HR-HL Coupled Rail Loss ($\mathcal{L}_{\text{rail}}$, default $w_{\text{rail}}=0.5$):** Combines (i) 6×6 HR-HL rail correlation matrix matching, (ii) bidirectional cross-rail Ridge predictors (`HR <-> HL` weighted by training $R^2$), and (iii) soft hinge penalty on rail position desynchronization $|Weg_{\text{HR}} - Weg_{\text{HL}}|$ exceeding the training-positive 95th percentile plus rail-difference moment matching.
4. **Differentiable Soft Nearest-Pair Support Loss ($\mathcal{L}_{\text{pair}}$, default $w_{\text{pair}}=1.0$, $\tau=0.025$):** For each drive $d$, computes standardized Euclidean distances $d_{b,m}$ from generated `(power, voltage)` pairs to all unique training-positive `(power, voltage)` pairs $P_d$, using the exact Gibbs-gradient soft-min distance $\sum_m \operatorname{sg}(\operatorname{softmax}_m(-d_{b,m}/\tau))\, d_{b,m}$ (strictly non-negative, identical gradient to $-\tau \log\sum_m e^{-d_{b,m}/\tau}$, uniform over unique pairs to avoid mode collapse).
5. **Soft Support Bound Penalty ($\mathcal{L}_{\text{bound}}$, default $w_{\text{bound}}=0.25$):** Standardized squared ReLU penalty outside the training fold `[lo_train, hi_train]` interval to suppress out-of-range clipping overflow.

**Differentiable Inverse Quantile (`DifferentiableQuantileInverse`):** Matches `sklearn.QuantileTransformer.inverse_transform` in forward value via uniform-grid piecewise-linear interpolation on `ndtr(z)` with a zero-forward-perturbation straight-through monotone gradient floor (`grad_floor=1e-2`) so gradients flow cleanly even across flat zero plateaus in power/voltage quantiles.

---

## 4. Synthetic Quality Metrics (`quality.py`)

Evaluated strictly against each fold's training split `(x_train, y_train)`:
- `unseen_pair_pos`, `unseen_pair_all`: rate of `(power, voltage)` pairs unseen in `pos_train` / full `x_train`.
- `unseen_rails_pos`, `worst_block_pos`: rate of unseen 6-channel HR-HL blocks / worst of 5 sensor blocks vs `pos_train`.
- `corr_mae`, `hr_hl_corr_mae`: MAE of 18×18 full and 6×6 rail correlation matrices vs `pos_train`.
- `pv_residual_mae`, `pv_manifold_dist`, `zero_activity_mismatch`, `rail_gap_gt10`: continuous and physical-consistency diagnostics.
- `unique_ratio`, `copy_positive`, `copy_train`, `median_nearest_pos`, `wasserstein_pos`: diversity, non-memorization, and marginal fidelity diagnostics.

---

## 5. Downstream Classifiers and Strictly Validation-Only Guard0.8 Integration

- **Standalone downstream classifiers:** For every `(variant, seed_id, mode, fold)`, train 100-tree `RandomForestClassifier`, `XGBClassifier`, and `LGBMClassifier` (`random_state=42`) on CPU using equalized integer-rounded `[x_train; samples]`. Thresholds are chosen strictly via validation F1 (`cutoff(y_val, scores_val)`). Primary standalone metric: mean test F1 across seeds, folds, and 3 classifiers per mode (reporting mean ± std across the 3 seeds), plus AP, precision, recall, FPR, AUC.
- **Strictly validation-only model & confirmation selection for `guard0.8` integration:**
  - Uses matched 10 group folds and frozen `revision/dual/te/{mode}_group{fold}.npz` (`guard0.8`) alarms; excludes the last row of each cycle identically for `shift=0` (original) and `shift=1` (shifted) labels.
  - Candidate generators (`dgot_base`, `dgot_phys`, `tabddpm_base`, `tabddpm_phys`, and multi-seed ensemble mean) and confirmation threshold rules (e.g., validation-negative upper margin / conformal quantile / consecutive confirmation) are scored **exclusively on validation folds** (monitoring validation FPR on both `shift=0` and `shift=1` validation labels and validation F1 — **zero test access during selection**).
  - Target operational constraint: max fold FPR `< 1.0%` in BOTH `standard` and `optimized` modes on BOTH `shift=0` and `shift=1`.
  - Full transparency: report (a) per-mode validation-selected policy, (b) single unified validation-selected policy across both modes, and (c) every individual variant across all 3 seeds, with 5,000-resample paired cycle bootstrap 95% CIs (`rng=75942`) and `specialists/provenance.csv` power recall.
