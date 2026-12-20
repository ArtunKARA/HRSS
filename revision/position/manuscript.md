# Position and voltage sensitivity

## Recorded benchmark

We evaluated a causal consistency rule that flags repeated updates of a position or voltage channel following an isolated change. We also evaluated a short power monitoring window after an isolated power update. The system combines these alarms with the previous detector. All changes are computed after rounding, and history resets at cycle boundaries. The benchmark contains constructed deviations. Results refer to labelled rows, and a system alarm does not identify the faulty channel.

In the final fifth of cycles, standard-mode F1 increased from 70.24% to 91.75% and optimized-mode F1 from 74.07% to 93.86%. The position and voltage rule alone accounted for 183 and 182 additional detections. The power window added six and one further detections, respectively. Power-only sensitivity reached 257/319 and 180/218. False positives were 21/4774 and 21/3840 negative rows. The standard-mode power result is only one detection above the minimum count required to exceed 80%. Across the primary grouped folds the new system produced one additional false positive in standard mode and eight in optimized mode.

## Sensitivity to how faults are generated

The synthetic experiment perturbed one of twelve position and voltage channels in a 32-sample window per held-out normal cycle and channel. Perturbation magnitude was scaled to the training 1st–99th percentile range. We compared independent Gaussian noise, Gaussian noise held between sensor refreshes, and signed constant offsets. The refreshed noise can also change at the intervention boundary. We counted only rows changed after rounding, using the injection window directly. Replicas reuse the same cycles. These are diagnostic stress tests without a physical feasibility constraint.

| Perturbation at 15% scale | Standard position | Optimized position | Standard voltage | Optimized voltage |
|---|---:|---:|---:|---:|
| Independent noise | 95.4% | 95.4% | 90.8% | 92.8% |
| Refresh-aligned noise | 60.4% | 62.0% | 11.4% | 21.9% |
| Constant offset | 88.3% | 89.5% | 16.5% | 32.8% |

The gain depends strongly on the timing of updates. At 3% scale, refresh-aligned voltage recall fell to 1.8% and 5.0%. The detector may exploit the injection process. Testing on independently recorded sensor faults is necessary before drawing conclusions about general fault detection.

## Suggested response to Reviewer 3

We have separated the streaming implementation from the contribution of the detector. We now report paired component comparisons, results on the final file segment, and a sensitivity analysis in which perturbations follow the sensor refresh schedule. The latter reveals a limitation of the apparent improvement on the recorded benchmark. We inspected benchmark errors while developing the rules, so the repeated partitions and seed experiments measure robustness on the same data. They cannot establish independent generalization or superiority to the cited method. A matched implementation of that method remains necessary for a direct comparison.
