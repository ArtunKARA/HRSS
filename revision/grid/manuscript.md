# Experimental note for Reviewer 3

To test whether detection depended on asynchronous changes or values outside the observed measurement grid, we aligned the start and subsequent perturbations to system refreshes and projected voltage readings onto the training support. Each trial perturbed one channel. We replayed the previous detector and the extended detector on identical sequences. We counted system alarms on changed samples, without event-level adjustment.

On a second set of synthetic perturbations, position recall rose from 61.04% to 76.62% in standard mode and from 59.92% to 71.09% in optimized mode. Voltage recall rose from 26.26% to 52.82% and from 16.88% to 43.96%, respectively. These results indicate residual difficulty with small in-grid perturbations. Detection does not establish channel attribution.

Pooled five-fold power recall remained 84.06% and 90.16%. Pooled false positives increased from 88 to 100 in optimized mode and stayed at 74 in standard mode. Recorded split-level false positive rates remained below 1%, with a maximum of 30/3066. Alarm persistence in the first twelve samples after synthetic interventions ranged from 8.28% to 17.93% across mode and family combinations.

Model fitting and calibration used separate groups from evaluation. Historical split results informed rule development. The second perturbation series used a fixed rule and fresh random draws on the same underlying cycles. Independent operational validation and comparison against related methods on a common protocol remain necessary.
