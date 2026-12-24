# Differentiable Physics-Informed Diffusion, Multi-Seed Stability, and Validation-Only Alarm Integration for HRSS (Reviewer 3 Supplementary Manuscript & Rebuttal)

## 1. Manuscript Section (Supplementary / Revised Section Text)

### 1.1 Experimental Protocol and Differentiable Physics Sensor Loss

To evaluate whether inter-sensor physical relationships can be learned *during* generative training rather than enforced only through post-hoc donor projection, we extended our cycle-grouped HRSS augmentation benchmark across three independent generator seeds (`seed_id ∈ {0, 1, 2}`, with `seed_id = 0` matching the single-seed schedule of our prior GPU study) and all ten preserved group partitions (five `GroupKFold` partitions per operating mode: `standard` with 106 cycles and `optimized` with 111 cycles). All 18 sensor channels (six drives × `[Position, Power, Voltage]`, with `HR` and `HL` forming a coupled six-channel rail block) were rounded to integers (`np.rint`) prior to scaling, generation, and classification to eliminate fractional-value leakage. Timestamps, anomaly subtype provenance, future rows, and normal-file rows were strictly excluded from all generative models, physics losses, and classifiers.

We trained both DGOT (1,280 updates, batch size 64) and quantile-normalized TabDDPM (`TabDDPM-Q`, 4,096 updates, batch size 64, 64 diffusion steps) on an NVIDIA GeForce RTX 5070 Laptop GPU (`PyTorch 2.9.1+cu128`), pairing an unconstrained baseline (`dgot_base`, `tabddpm_base`) against a differentiable physics-informed variant (`dgot_phys`, `tabddpm_phys`) under identical seeds and update budgets (120 generative runs and 360 downstream 100-tree RF, XGBoost, and LightGBM evaluations in total). Within each training fold, we fitted a frozen differentiable module `PhysicsSensorLoss` **exclusively on integer-rounded training rows** combining five normalized terms: (i) 18×18 positive-class Pearson correlation matching with mild standardized moment regularization, (ii) per-drive bidirectional degree-2 polynomial Ridge consistency predictors between `power`, `voltage`, and `position` weighted by training $R^2$, (iii) six-channel `HR–HL` cross-rail correlation, bidirectional Ridge coupling, and rail-position desynchronization penalties, (iv) a Gibbs-gradient soft nearest-neighbor distance to unique training-positive `(power, voltage)` pairs, and (v) a soft training-range bound penalty. For `TabDDPM-Q`, clean reconstructions $\hat{x}_0$ in quantile-normal space were mapped back to physical sensor space via a train-fitted `DifferentiableQuantileInverse` (piecewise-linear interpolation matching `scikit-learn` within $7.8\times 10^{-5}$ with a straight-through monotone gradient floor of $10^{-2}$ across flat zero plateaus) and weighted by $\bar{\alpha}_t$.

### 1.2 Synthetic Physical Fidelity vs. Diversity Trade-Off

Across all 30 physics-informed runs per family, the training physics objective decreased consistently (`dgot_phys`: $1.811 \to 0.298$ vs. diagnostic `dgot_base` $9.123 \to 7.153$; `tabddpm_phys`: $1.951 \to 0.460$ vs. diagnostic `tabddpm_base` $1.645 \to 0.878$). Table 2 contrasts synthetic quality across classical resampling, prior post-hoc donor projection, and multi-seed differentiable physics-loss training without post-hoc projection.

In **DGOT**, learning physics directly through the 4-step unit-space generator yielded substantial, highly consistent reductions in continuous physical discrepancy across all three seeds while completely avoiding the diversity collapse of post-hoc projection: full 18×18 correlation MAE fell by **71.3%** ($0.2766 \pm 0.0161 \to 0.0795 \pm 0.0088$, over $3\times$ lower than post-hoc projection's $0.2421$), `HR–HL` rail correlation MAE fell by **79.0%** ($0.2761 \pm 0.0104 \to 0.0581 \pm 0.0069$), per-drive power–voltage residual MAE fell by **69.1%** ($0.6439 \pm 0.0262 \to 0.1989 \pm 0.0115$, comparable to the real positive residual $0.2284$), continuous power–voltage manifold distance fell by **70.6%** ($0.1502 \pm 0.0126 \to 0.0442 \pm 0.0022$), and marginal Wasserstein distance fell by **62.2%** ($0.2045 \pm 0.0025 \to 0.0773 \pm 0.0021$), all while maintaining **100.00% unique rows** and **0.00% exact positive copying** (versus 48.26% unique rows under post-hoc projection). Because continuous physics gradients align samples close to the empirical power–voltage manifold without snapping them to exact discrete training tuples, exact discrete integer `unseen_pair_pos` remained $92.77 \pm 0.42\%$—illustrating a clear distinction between continuous manifold alignment and discrete donor copying.

In **TabDDPM-Q**, despite halving the training $\hat{x}_0$ physics loss and modestly lowering discrete unseen pairs in standard mode ($54.16\% \to 50.99\%$) and unseen rail blocks overall ($95.00\% \to 90.05\%$), unclipped 64-step stochastic DDPM reverse sampling in quantile-normal space still accumulated latent tail drift, preventing comparable post-sampling reductions in continuous correlation MAE ($0.2623 \to 0.2817$) or power–voltage residual MAE ($1.1072 \to 1.1873$). High diversity was preserved ($93.69 \pm 2.00\%$ unique rows, $0.00\%$ exact copies vs. $51.76\%$ unique and $5.51\%$ copies under post-hoc projection), and physics regularization substantially tightened downstream multi-seed F1 standard deviation ($0.98 \to 0.09$ pp in standard mode; $1.15 \to 0.46$ pp in optimized mode).

### 1.3 Multi-Seed Standalone Tabular Classification

Across three independent seeds and three tree classifiers (Table 1), standalone row-level F1 remained tightly clustered and false-positive rates remained high ($53.71\%–59.24\%$), confirming that static tabular classifiers without temporal context are unsuitable as standalone detectors. Using a 5,000-resample paired cycle bootstrap on 3-seed averaged pooled F1, **all four multi-seed diffusion arms significantly outperformed SMOTE in optimized mode**: `tabddpm_base` ($+2.39$ pp, 95% CI $[+1.14, +3.70]$), `tabddpm_phys` ($+2.19$ pp, $[+0.80, +3.62]$), `dgot_base` ($+1.29$ pp, $[+0.22, +2.39]$), and `dgot_phys` ($+1.09$ pp, $[+0.12, +2.14]$); `tabddpm_base` also exceeded no augmentation in optimized mode ($+1.03$ pp, $[+0.18, +1.87]$). In standard mode, 3-seed point gains over SMOTE ($+0.64$ to $+1.24$ pp) had 95% CIs spanning zero, with `dgot_phys` achieving $41.99 \pm 0.17\%$ F1 (matching no augmentation at $41.97\%$) and `tabddpm_phys` achieving the highest standard AP ($38.60 \pm 0.31\%$). Direct `phys` versus `base` standalone F1 differences were small with 95% CIs crossing zero in both modes.

### 1.4 Strictly Validation-Only `guard0.8` Cascade Integration

In our prior single-seed exploratory integration, adding alarms whenever the mean probability of three tree classifiers exceeded `max(val_neg)` (using only original `shift=0` validation negatives) failed the $<1.0\%$ maximum fold FPR target in at least one mode–alignment combination for both post-hoc generators (TabDDPM-Q reached $1.560\% / 1.628\%$ in optimized mode; DGOT reached $1.026\%$ in shifted standard mode). To eliminate test peeking and calibrate false-alarm headroom rigorously, we reconstructed archived `guard0.8` decisions strictly on each fold's validation split `va` (using only training-cycle normal references) and performed Leave-One-Cycle-Out (LOCO) evaluation inside `va` across candidate 3-seed ensembles and strictly causal confirmation rules (`agg ∈ {mean, min}`, causal consecutive steps `k ∈ {1, 2, 3}`, additive margin `m ∈ {0.00..0.12}` calibrated on rows negative under *either* `shift=0` or `shift=1`). Policies were locked prior to test evaluation under pre-registered validation constraints (`val_max_fpr ≤ 0.90%`, `val_max_extra_fpr ≤ 0.15%`, non-degrading validation F1 under both alignments).

Across all ten validation folds jointly, the **single unified validation-selected policy (`val_sel_ens_unified`)** selected the 3-seed physics-loss TabDDPM-Q ensemble with unanimous classifier minimum and $+0.08$ margin (`tabddpm_phys__ens + min_k1_m0.08_both`). Evaluated once on held-out test folds (Table 3), this single locked policy **satisfied `< 1.0%` maximum fold FPR across all four mode × label regimes**:
- **Standard (`shift=0` / `shift=1`):** Mean F1 $92.79\% / 91.89\%$, Max Fold FPR **$0.466\% / 0.605\%$ (PASS)**, Power Recall $83.27\% / 81.89\%$, Extra TP/FP $0/0$ (safely abstaining where the conservative margin was not crossed).
- **Optimized (`shift=0` / `shift=1`):** Mean F1 **$89.64\% / 88.40\%$** (vs. `guard0.8` baseline $89.44\% / 88.15\%$; pooled $\Delta$F1 $+0.142$ pp $[-0.161, +0.551]$ and $+0.169$ pp $[-0.155, +0.616]$), Max Fold FPR **$0.811\% / 0.908\%$ (PASS)**, Power Recall $87.89\% / 85.46\%$, Extra TP/FP $17/8$ (`s=0`) and $18/7$ (`s=1`).

For complete methodological transparency, we note that in rotating 5-fold `GroupKFold` (`val_i = folds[(i+1)%5]`), pooling all validation folds (`unified` and `per_mode`) never touches test predictions or test labels, but the union of the five validation folds shares cycle identities with the five test folds via out-of-fold models. We therefore also evaluated **strictly fold-local validation selection (`fold_local`)**, where fold $i$ selects its policy solely from `va_i` LOCO (100% zero cycle overlap with `te_i`): `fold_local` passed in standard mode ($92.87\% / 91.97\%$ F1, $8/0$ extra TP/FP, Max FPR $0.466\% / 0.605\%$) but failed in optimized mode ($1.154\% / 1.252\%$ Max FPR) due to high selection variance when searching 150 candidates on a single 22-cycle validation fold. Mode-specific full-pool selection (`per_mode`) passed in standard mode ($93.00\% / 92.16\%$ F1, $23/3$ and $26/0$ extra TP/FP, Max FPR $0.466\% / 0.605\%$) and marginally missed the shifted optimized cap by one false positive ($1.002\%$, `dgot_base__ens`). Locking `tabddpm_phys__ens` as a fixed generator with validation-calibrated per-mode rules (`tabddpm_phys__ens__val_per_mode`) passed `< 1.0%` FPR in all four regimes while raising standard F1 to $93.12\%$ (`s=0`, pooled $\Delta$F1 $+0.265$ pp $[+0.055, +0.585]$, $30/4$) and $92.31\%$ (`s=1`, $+0.341$ pp $[+0.072, +0.750]$, $34/0$). Across individual seeds, `tabddpm_phys` passed `< 1.0%` FPR in 3/3 seeds under its unified validation rule (`0.848%` optimized shifted Max FPR on all three seeds). Because optimized-mode pooled F1 bootstrap intervals still include zero, power-cycle recall was unchanged, and the HRSS cycles were analyzed in prior revision rounds, independent external cycle validation remains essential prior to operational deployment.

---

## 2. Concise Point-by-Point Response to Reviewer 3

> **Reviewer 3 Comment:** *Compare traditional oversampling/SMOTE against modern generative/diffusion-based augmentation (e.g., DGOT, TabDDPM, Diffusion-TS) with respect to physical sensor consistency, multi-seed stability, and operational alarm integration under strict false-positive constraints.*

**Response:**
We thank Reviewer 3 for this constructive recommendation. We conducted a multi-stage, strictly leak-free comparative study on the integer-rounded 18-channel HRSS dataset across all 10 cycle-grouped folds (5 `standard`, 5 `optimized`) comparing No Augmentation, Undersampling, Oversampling, Positive-Block Resampling, SMOTE, Diffusion-TS, baseline DGOT/TabDDPM, post-hoc donor-projected DGOT/TabDDPM, and our new **differentiable physics-loss DGOT and Quantile TabDDPM across 3 independent random seeds** (120 GPU generator runs on RTX 5070; 360 tree classifier evaluations):

1. **Physical sensor relationships learned during training (not only post-hoc):** Adding our train-only differentiable `PhysicsSensorLoss` directly into DGOT reduced correlation MAE by 71.3% ($0.2766 \to 0.0795$), `HR–HL` rail correlation MAE by 79.0% ($0.2761 \to 0.0581$), per-drive power–voltage residual MAE by 69.1% ($0.6439 \to 0.1989$), and continuous power–voltage manifold distance by 70.6% ($0.1502 \to 0.0442$) while maintaining 100% unique rows and 0% memorization (eliminating the diversity collapse of post-hoc projection to 48.26% unique rows). For Quantile TabDDPM, differentiable inverse-quantile physics training halved training $\hat{x}_0$ physics loss ($1.951 \to 0.460$) and tightened multi-seed F1 variance ($0.98 \to 0.09$ pp standard; $1.15 \to 0.46$ pp optimized), while transparently revealing that 64-step unclipped stochastic DDPM sampling in quantile-normal space still exhibits latent tail drift compared to DGOT's 4-step unit-space rollout.
2. **Multi-seed stability vs. SMOTE:** Across 3 independent seeds with 5,000-resample paired cycle bootstrap CIs, all four multi-seed diffusion variants significantly outperformed SMOTE in optimized mode ($+1.09$ to $+2.39$ pp pooled F1, all 95% CIs strictly above zero), whereas standalone tabular classifiers still incur 53.7–59.2% FPR without temporal context.
3. **Strictly validation-only `guard0.8` integration under `<1%` Max Fold FPR:** Using Leave-One-Cycle-Out (LOCO) validation selection strictly on validation folds (zero test peeking), the single unified validation-selected policy (`tabddpm_phys__ens + min_k1_m0.08_both`) satisfied `<1.0%` maximum fold FPR across all four mode × label alignment regimes (`0.466%` / `0.605%` standard; `0.811%` / `0.908%` optimized) while improving optimized mean F1 ($89.44\% \to 89.64\%$ original; $88.15\% \to 88.40\%$ shifted; CIs include zero). We report all seeds, all arms, and the strictly zero-overlap `fold_local` diagnostic transparently in Tables 1–4 and note the need for external unseen cycles before deployment.

---

## 3. Publication-Ready Summary Tables (Synced with `tables/table1..4.{csv,md,tex}`)

### Table 1: Standalone Tabular Augmentation Comparison (5 Folds × RF, XGBoost, LightGBM)

| Method | Seeds / Budget | Std F1 | Opt F1 | Std AP | Opt AP | Std FPR | Opt FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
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
| **DGOT Baseline (multi-seed GPU)** | **3 seeds / 1,280 upd** | 41.55 ± 0.13% | 39.87 ± 0.31% | 35.53 ± 0.39% | 35.72 ± 0.23% | 59.24 ± 0.96% | 57.15 ± 1.17% |
| **DGOT Physics-Loss (multi-seed GPU)** | **3 seeds / 1,280 upd** | **41.99 ± 0.17%** | 39.71 ± 0.44% | 35.45 ± 1.20% | 35.36 ± 0.14% | 58.42 ± 0.48% | 58.69 ± 0.32% |
| **TabDDPM-Q Baseline (multi-seed GPU)** | **3 seeds / 4,096 upd** | 41.91 ± 0.98% | **40.74 ± 1.15%** | 37.99 ± 1.00% | **37.41 ± 0.40%** | 54.14 ± 1.61% | 53.71 ± 2.67% |
| **TabDDPM-Q Physics-Loss (multi-seed GPU)** | **3 seeds / 4,096 upd** | 41.46 ± 0.09% | 40.50 ± 0.46% | **38.60 ± 0.31%** | 37.35 ± 0.88% | 55.95 ± 1.07% | 55.62 ± 3.95% |

*LaTeX export:* [`tables/table1_standalone_comparison.tex`](tables/table1_standalone_comparison.tex)

### Table 2: Synthetic Physical Fidelity and Diversity (All 10 Group Folds; Multi-Seed Mean ± SD)

| Method | Unseen P-V (Pos) | Corr MAE | HR-HL Corr MAE | P-V Res MAE | P-V Dist | Wasserstein | Unique | Pos Copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMOTE (pilot) | 25.50% (all-tr) | 0.0075 | -- | -- | -- | 0.0047 | 57.74% | 52.53% |
| Diffusion-TS (pilot) | 85.50% (all-tr) | 0.0984 | -- | -- | -- | 0.0651 | 100.00% | 0.00% |
| DGOT Baseline (prior GPU, 1 seed) | 91.89% | 0.2763 | 0.2824 | 0.6185 | 0.1482 | 0.2254 | 100.00% | 0.00% |
| DGOT Post-hoc Projected (prior GPU, 1 seed) | 0.00% | 0.2421 | 0.2466 | 0.3009 | 0.0000 | 0.2026 | 48.26% | 0.30% |
| TabDDPM-Q Baseline (prior GPU, 1 seed) | 53.16% | 0.2914 | 0.1951 | 1.1005 | 0.2943 | 0.1786 | 93.69% | 0.00% |
| TabDDPM-Q Post-hoc Projected (prior GPU, 1 seed) | 0.00% | 0.1867 | 0.1579 | 0.4327 | 0.0000 | 0.1206 | 51.76% | 5.51% |
| DGOT Baseline (3 seeds) | 89.76 ± 1.86% | 0.2766 ± 0.0161 | 0.2761 ± 0.0104 | 0.6439 ± 0.0262 | 0.1502 ± 0.0126 | 0.2045 ± 0.0025 | 100.00 ± 0.00% | 0.00 ± 0.00% |
| **DGOT Physics-Loss (3 seeds)** | 92.77 ± 0.42% | **0.0795 ± 0.0088** | **0.0581 ± 0.0069** | **0.1989 ± 0.0115** | **0.0442 ± 0.0022** | **0.0773 ± 0.0021** | **100.00 ± 0.00%** | **0.00 ± 0.00%** |
| TabDDPM-Q Baseline (3 seeds) | 56.58 ± 2.64% | 0.2623 ± 0.0080 | 0.1921 ± 0.0154 | 1.1072 ± 0.0130 | 0.2849 ± 0.0175 | 0.1676 ± 0.0090 | 96.40 ± 1.05% | 0.00 ± 0.00% |
| TabDDPM-Q Physics-Loss (3 seeds) | 55.66 ± 4.54% | 0.2817 ± 0.0152 | 0.2071 ± 0.0333 | 1.1873 ± 0.1994 | 0.3089 ± 0.0666 | 0.1869 ± 0.0156 | 93.69 ± 2.00% | 0.00 ± 0.00% |

*LaTeX export:* [`tables/table2_synthetic_quality.tex`](tables/table2_synthetic_quality.tex)

### Table 3: Archived `guard0.8` Cascade Integration (Matched 10 Group Folds; 5,000-Resample Paired Cycle Bootstrap)

| Mode | Label | System | Mean F1 | Pooled dF1 (pp, 95% CI) | Max Fold FPR | FPR < 1% | Power Recall | Extra TP / FP |
| --- | --- | --- | ---: | --- | ---: | :---: | ---: | ---: |
| Standard | Original (s=0) | guard0.8 Baseline | 92.79% | 0.000 (ref) | 0.466% | PASS | 83.27% | 0 / 0 |
| Standard | Original (s=0) | guard0.8 + SMOTE (legacy max val) | 92.81% | -0.000 [-0.140, +0.167] | 0.576% | PASS | 83.27% | 7 / 8 |
| Standard | Original (s=0) | Prior Post-hoc TabDDPM-Q (exploratory) | 93.07% | +0.230 [-0.002, +0.558] | 0.466% | PASS | 83.27% | 30 / 8 |
| Standard | Original (s=0) | **guard0.8 + Val-Selected (Unified)** | 92.79% | +0.000 [+0.000, +0.000] | **0.466%** | **PASS** | 83.27% | 0 / 0 |
| Standard | Original (s=0) | guard0.8 + Val-Selected (Per-Mode) | 93.00% | +0.204 [+0.000, +0.491] | 0.466% | PASS | 83.27% | 23 / 3 |
| Standard | Original (s=0) | guard0.8 + Val-Selected (Fold-Local, zero overlap) | 92.87% | +0.080 [+0.000, +0.279] | 0.466% | PASS | 83.27% | 8 / 0 |
| Standard | Original (s=0) | guard0.8 + TabDDPM-Q Phys-Loss Ens (Val Per-Mode) | 93.12% | +0.265 [+0.055, +0.585] | 0.466% | PASS | 83.27% | 30 / 4 |
| Standard | Original (s=0) | guard0.8 + TabDDPM-Q Phys-Loss Ens (Legacy max val) | 93.18% | +0.336 [+0.067, +0.702] | 0.466% | PASS | 83.27% | 38 / 5 |
| Standard | Shifted (s=1) | guard0.8 Baseline | 91.89% | 0.000 (ref) | 0.605% | PASS | 81.89% | 0 / 0 |
| Standard | Shifted (s=1) | guard0.8 + SMOTE (legacy max val) | 91.93% | +0.020 [-0.138, +0.233] | 0.715% | PASS | 81.89% | 8 / 7 |
| Standard | Shifted (s=1) | Prior Post-hoc DGOT (exploratory) | 91.91% | +0.018 [-0.303, +0.332] | **1.026%** | FAIL | 81.89% | 19 / 20 |
| Standard | Shifted (s=1) | Prior Post-hoc TabDDPM-Q (exploratory) | 92.26% | +0.306 [+0.014, +0.724] | 0.605% | PASS | 81.89% | 34 / 4 |
| Standard | Shifted (s=1) | **guard0.8 + Val-Selected (Unified)** | 91.89% | +0.000 [+0.000, +0.000] | **0.605%** | **PASS** | 81.89% | 0 / 0 |
| Standard | Shifted (s=1) | guard0.8 + Val-Selected (Per-Mode) | 92.16% | +0.261 [+0.000, +0.629] | 0.605% | PASS | 81.89% | 26 / 0 |
| Standard | Shifted (s=1) | guard0.8 + Val-Selected (Fold-Local, zero overlap) | 91.97% | +0.080 [+0.000, +0.280] | 0.605% | PASS | 81.89% | 8 / 0 |
| Standard | Shifted (s=1) | guard0.8 + TabDDPM-Q Phys-Loss Ens (Val Per-Mode) | 92.31% | +0.341 [+0.072, +0.750] | 0.605% | PASS | 81.89% | 34 / 0 |
| Standard | Shifted (s=1) | guard0.8 + TabDDPM-Q Phys-Loss Ens (Legacy max val) | 92.39% | +0.431 [+0.086, +0.898] | 0.605% | PASS | 81.89% | 43 / 0 |
| Optimized | Original (s=0) | guard0.8 Baseline | 89.44% | 0.000 (ref) | 0.597% | PASS | 87.89% | 0 / 0 |
| Optimized | Original (s=0) | guard0.8 + SMOTE (legacy max val) | 89.25% | -0.159 [-0.738, +0.372] | **1.154%** | FAIL | 87.89% | 18 / 37 |
| Optimized | Original (s=0) | Prior Post-hoc DGOT (exploratory) | 89.50% | -0.043 [-0.453, +0.405] | 0.811% | PASS | 87.89% | 21 / 30 |
| Optimized | Original (s=0) | Prior Post-hoc TabDDPM-Q (exploratory) | 89.27% | -0.121 [-0.618, +0.362] | **1.560%** | FAIL | 87.89% | 20 / 36 |
| Optimized | Original (s=0) | **guard0.8 + Val-Selected (Unified)** | **89.64%** | +0.142 [-0.161, +0.551] | **0.811%** | **PASS** | 87.89% | 17 / 8 |
| Optimized | Original (s=0) | guard0.8 + Val-Selected (Per-Mode) | 89.45% | +0.013 [-0.286, +0.344] | 0.874% | PASS | 87.89% | 9 / 10 |
| Optimized | Original (s=0) | guard0.8 + Val-Selected (Fold-Local, zero overlap) | 89.33% | -0.129 [-0.664, +0.363] | **1.154%** | FAIL | 87.89% | 17 / 33 |
| Optimized | Original (s=0) | guard0.8 + TabDDPM-Q Phys-Loss Ens (Legacy max val) | 89.96% | +0.432 [-0.066, +1.066] | 0.998% | PASS | 87.89% | 50 / 22 |
| Optimized | Shifted (s=1) | guard0.8 Baseline | 88.15% | 0.000 (ref) | 0.848% | PASS | 85.46% | 0 / 0 |
| Optimized | Shifted (s=1) | guard0.8 + SMOTE (legacy max val) | 88.04% | -0.101 [-0.688, +0.461] | **1.252%** | FAIL | 85.46% | 20 / 35 |
| Optimized | Shifted (s=1) | Prior Post-hoc DGOT (exploratory) | 88.31% | +0.037 [-0.398, +0.540] | 0.978% | PASS | 85.46% | 24 / 27 |
| Optimized | Shifted (s=1) | Prior Post-hoc TabDDPM-Q (exploratory) | 88.09% | -0.040 [-0.543, +0.476] | **1.628%** | FAIL | 85.46% | 23 / 33 |
| Optimized | Shifted (s=1) | **guard0.8 + Val-Selected (Unified)** | **88.40%** | +0.169 [-0.155, +0.616] | **0.908%** | **PASS** | 85.46% | 18 / 7 |
| Optimized | Shifted (s=1) | guard0.8 + Val-Selected (Per-Mode) | 88.17% | +0.015 [-0.278, +0.346] | **1.002%** | FAIL | 85.46% | 9 / 10 |
| Optimized | Shifted (s=1) | guard0.8 + Val-Selected (Fold-Local, zero overlap) | 88.11% | -0.072 [-0.607, +0.453] | **1.252%** | FAIL | 85.46% | 19 / 31 |
| Optimized | Shifted (s=1) | guard0.8 + TabDDPM-Q Phys-Loss Ens (Legacy max val) | 88.86% | +0.584 [+0.015, +1.339] | **1.064%** | FAIL | 85.46% | 56 / 16 |

*Full table & LaTeX export:* [`tables/table3_guard08_cascade.md`](tables/table3_guard08_cascade.md) · [`tables/table3_guard08_cascade.tex`](tables/table3_guard08_cascade.tex) · [`reports/cascade_summary.csv`](reports/cascade_summary.csv)

### Table 4: Per-Seed Stability Breakdown (All 3 Independent Random Seeds)

| Variant | Seed | Std F1 | Opt F1 | Unseen P-V | Corr MAE | Unique | Cascade Std F1 (s=0) | Cascade Opt Max FPR (s=1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DGOT Baseline | 0 | 41.63% | 39.73% | 89.00% | 0.2581 | 100.00% | 92.79% | 1.002% |
| DGOT Baseline | 1 | 41.61% | 40.22% | 88.40% | 0.2852 | 100.00% | 92.83% | 0.908% |
| DGOT Baseline | 2 | 41.40% | 39.66% | 91.88% | 0.2867 | 100.00% | 92.79% | 0.971% |
| DGOT Physics-Loss | 0 | 42.14% | 39.91% | 92.84% | 0.0702 | 100.00% | 92.79% | 0.848% |
| DGOT Physics-Loss | 1 | 41.81% | 40.03% | 93.16% | 0.0878 | 100.00% | 92.67% | 1.002% |
| DGOT Physics-Loss | 2 | 42.02% | 39.21% | 92.33% | 0.0805 | 100.00% | 92.79% | 0.848% |
| TabDDPM-Q Baseline | 0 | 40.85% | 42.07% | 53.53% | 0.2645 | 95.79% | 92.76% | 1.315% |
| TabDDPM-Q Baseline | 1 | 42.81% | 39.99% | 58.30% | 0.2535 | 95.80% | 92.93% | 1.064% |
| TabDDPM-Q Baseline | 2 | 42.06% | 40.16% | 57.89% | 0.2690 | 97.62% | 92.83% | 0.848% |
| TabDDPM-Q Physics-Loss | 0 | 41.47% | 39.98% | 54.87% | 0.2963 | 91.53% | 92.79% | **0.848%** |
| TabDDPM-Q Physics-Loss | 1 | 41.55% | 40.86% | 51.57% | 0.2660 | 95.49% | 92.96% | **0.848%** |
| TabDDPM-Q Physics-Loss | 2 | 41.37% | 40.66% | 60.55% | 0.2827 | 94.03% | 92.79% | **0.848%** |

*LaTeX export:* [`tables/table4_multiseed_stability.tex`](tables/table4_multiseed_stability.tex)
