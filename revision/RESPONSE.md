# Proposed response to the reviewers

Working draft. The experiments below have been run. Insert section and table numbers after editing the manuscript. Do not claim that the unresolved items have been addressed.

## Reviewer 3, comments 1 and 2

Bayraktar and Gökçen (2020, [DOI](https://doi.org/10.33461/uybisbbd.790369)) studied the same HRSS setting. Both class counts match ours in each operating mode. Their comparison already established that a random forest can achieve high classification accuracy on these data. We could not establish from the published description whether training and test sets were disjoint by run. We therefore make no claim about leakage in their experiment.

We investigated how much performance carries over to unseen runs and to the other operating mode. We inferred run boundaries from timestamp resets. In random row splits, 87.1% and 87.0% of test rows in the standard and optimized modes respectively had an identical 18-dimensional training vector. In run-disjoint splits neither mode had such matches. Mean random forest F1 fell from 0.932 to 0.423 and from 0.931 to 0.412. These comparisons change the split while keeping the estimator and validation rule fixed. They do not isolate the causal effect of duplicates.

Adding lagged differences increased mean average precision on held-out runs from 0.360 to 0.410 and from 0.360 to 0.421. However, source-calibrated thresholds transferred poorly. In the optimized-to-standard direction this variant flagged nearly all normal rows. The practical finding is that ranking quality and the reliability of a deployed threshold require separate evaluation.

## Reviewer 3, comments 4 and 5

Resampling was restricted to training data. We compared no resampling, class weighting, random undersampling, SMOTE and resampling contiguous positive blocks. In each mode about two fifths of SMOTE interpolations joined distinct labelled intervals. Such pairs warrant scrutiny, although crossing an interval boundary does not establish physical impossibility. We also checked whether synthetic rows introduced unseen combinations of active power channels. Engineering tolerances and phase annotations are unavailable. We cannot certify the physical validity of synthetic rows. SMOTE yielded lower mean average precision than the unmodified training data in both modes.

The comparison includes XGBoost, LightGBM and CatBoost. Isolation Forest, One-Class SVM, Local Outlier Factor and a bottleneck autoencoder used only normal training rows for fitting. All decision thresholds used labelled source validation rows. We report threshold-free average precision alongside false positive rates, precision, recall and F1.

## Reviewer 3, comment 6 and Reviewer 1, comments 2 and 8

The [dataset provider](https://www.kaggle.com/datasets/init-owl/high-storage-system-data-for-energy-optimization) distributes separate normal and anomalous recordings. We used the supplied binary labels in the two anomalous files. Positive rows constitute 23.98% and 23.01% of these selected recordings. These percentages cannot estimate field failure incidence. We identified 106 and 115 contiguous positive intervals within inferred runs. These are descriptive intervals. Independent fault identities, severity, injection details and adjudication require additional provenance. The archived balanced files were excluded from the new evaluation.

## Reviewer 1, comments 5–7

The earlier input layout grouped simultaneous sensor values. The new LSTM uses the current observation and up to 15 preceding observations from the same run. We pad short histories using the first observation of the run.

The earlier binary workload estimate assumed that every predicted positive required review. The three-way policy sends scores above 0.8 to the alarm topic and scores at or below 0.2 to the normal topic. The remainder goes to review. In the replay, 42,854 of 49,552 records went to review, implying a review reduction of 13.52% relative to reviewing all records. The archived live log separately shows 27,986 of 31,479 records routed to review. We recommend removing the earlier 76.56% estimate from deployment claims.

## Outstanding evidence

Reviewer 1, comments 1, 3 and 4, minor comments and Reviewer 3, comment 3 require the manuscript, original figures and execution environment. Report hardware from the actual run and distinguish the engineering rationale for messaging and replay from a measured need for distributed capacity. See PLAN.md for the detailed checklist.
