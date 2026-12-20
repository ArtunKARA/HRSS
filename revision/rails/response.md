# Proposed text for the experimental revision

We trained separate rail and conveyor classifiers. The rail classifier uses both drives and their relative motion. Each specialist tracks the last two distinct sensor states. A training-only reference captures observed power values and empirical quantization patterns. We have no controller specification establishing a physical interpretation of the encoding features.

In five run-disjoint folds, pooled recall on power-only runs increased from 72.0% to 82.1% in standard mode and from 84.8% to 90.4% in optimized mode. Recall on the two rails together increased from 37.7% to 65.9% and from 51.1% to 60.0%, respectively. Only seven and five rail runs contributed to these estimates. In each case a positive prediction on an annotated power deviation was also supported by the corresponding drive classifier.

The pooled false-positive rates were 0.91% and 0.80% on negative rows in the anomaly recordings, and 0.32% and 0.25% on held-out normal counterparts. The target was not met in every fold. One standard-mode fold reached 1.96%. The stricter policy also reduced pooled F1 across all anomaly types from 0.856 to 0.842 and from 0.844 to 0.754. We therefore treat this result as a trade-off specific to power monitoring.

We repeated matched perturbations at the same locations and evaluated an additional grid of durations and gains after fixing the decision rule. Recall on perturbed rows of the affected drive reached 73.0% and 72.2% on the first grid and 78.4% and 75.1% on the second. These stress tests reuse normal trajectories. They neither demonstrate independent physical failures nor establish performance on a new machine.

We used normal counterparts for retrospective attribution, never as predictor inputs for the corresponding held-out run. The tests informed exploratory development. Independent recordings with controller specifications and source-confirmed fault identities are needed to establish transferability.
