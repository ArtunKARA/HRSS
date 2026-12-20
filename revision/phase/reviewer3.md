# Evidence for the experimental revision

Proposed wording for the response letter. Match the section and table references to the final manuscript before submission.

## Comments 1 and 2 — overlap and contribution

[Bayraktar and Gökçen](https://dergipark.org.tr/tr/download/article-file/1273723) reported identical class counts for both modes. Their reported accuracy cannot establish how well a model generalizes across runs. We do not infer an undocumented split in their work. [Kadomskyi](https://ceur-ws.org/Vol-2845/Paper_2.pdf) also studied HRSS, distinguishing amplitude deviations from changes in timing and stage sequence. This makes a comparison with temporal models necessary. Its normal-cycle training and evaluation design differs from ours, so we do not claim a numerical improvement over that study.

We studied whether a reference trajectory learned from other normal runs helps distinguish operating-phase variation from anomalous behavior. We also examined whether the reference transfers between operating modes. We used the same five run-disjoint folds, classifier settings and threshold rule for five input representations. Timestamps were used as elapsed time since a detected cycle start. No terminal timestamp or future observation entered the features. Each training row was compared with a reference excluding its own normal counterpart. Neither the test runs nor their normal counterparts contributed to fitting or threshold selection.

With instantaneous sensor values, mean F1 was 0.429 in standard mode and 0.415 in optimized mode. Combining motion history and deviations from the reference yielded 0.839 and 0.803. These estimates apply to held-out runs from the same mode. On the final block in file order F1 was 0.279 and 0.312. File order is not a verified calendar order. With an unmodified reference transferred between modes, every target row triggered an alarm. Using separate known-normal target runs for the reference, while retaining the source classifier and threshold, yielded F1 of 0.758 for standard-to-optimized transfer and 0.706 for the reverse. This is adaptation with target normal data.

## Comment 4 — temporal consistency

We tested interpolation in the derived feature space against replication of contiguous observed anomaly segments and perturbation of the cycle-start estimate. In an observed trajectory a nonzero one-step sensor change implies zero elapsed time since the last change of that sensor. We counted synthetic rows violating this identity. This is a necessary consistency check for the derived representation. It cannot establish the electrical feasibility of raw SMOTE samples. The sensor schema describes position, power and voltage. We have no calibrated current channel or actuator tolerances. We excluded synthetic interpolation from the primary model.

## Comment 5 — baselines

The original revision includes XGBoost, LightGBM, CatBoost, Isolation Forest, One-Class SVM, novelty LOF and a bottleneck autoencoder. Four novelty detectors fit only normal training rows and use labelled validation data for threshold selection. The new controlled study keeps CatBoost fixed to isolate representation effects. Only the phase and combined representations require additional normal reference recordings. The comparison does not establish superiority of one classifier family.

## Comment 6 — annotation provenance

The [inIT data card](https://www.kaggle.com/datasets/init-owl/high-storage-system-data-for-energy-optimization) supplies binary labels. We report 106 and 115 positive intervals in 106 and 111 timestamp-defined groups. These are empirical counts. They cannot identify independent physical failures, adjudicators or severity levels. The recording format also varies substantially across the file. We report the fraction of non-integer observations by split and round the sensor inputs in the primary model. A fault log or generator specification must be obtained before assigning causes to individual intervals.

## Reporting safeguards

One correct alarm does not turn a whole interval into correct predictions. We report unadjusted pointwise F1 and interval coverage separately, following the concern raised by [Kim et al.](https://arxiv.org/abs/2109.05257). The strong within-mode result is exploratory because these runs were reused across research iterations. Independent collection remains necessary. Comment 3 on the original figure typography requires the manuscript sources.
