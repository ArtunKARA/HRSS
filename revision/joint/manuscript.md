# Experimental evaluation

## Recorded benchmark

We split cycles into five groups within each mode. Three groups supplied training references, one supplied calibration data and one was reserved for scoring. Each cycle contributed once to the pooled test counts. We kept normal counterparts in the same partition. The detector used rounded observations, elapsed time since reset and current or previous sensor states. It had no access to the final duration, subsequent samples or the paired test reference. Normal counterparts of held-out cycles were scored separately as controls.

We combined nearest-neighbour position and timing deviations with power models trained on perturbed training cycles. Recovery examples exposed the models to normal readings after a perturbation. We used a validation false-positive budget of 0.4% for the power component and monitored the combined rule separately. We report row-level F1 as 2TP/(2TP+FP+FN). Power recall uses positive rows from equal-length cycles with differences confined to a single power channel. This subgroup contained 16 cycles per mode.

| Mode | TP | FN | FP | TN | F1 | Power recall | FPR | Highest primary fold FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard | 4877 | 793 | 55 | 17920 | 92.00% | 418/508 | 0.306% | 0.574% |
| Optimized | 3621 | 896 | 73 | 15044 | 88.20% | 403/447 | 0.483% | 0.809% |

The previous power-focused rule scored 84.23% and 75.42% F1 with 163 and 121 false positives. The revised rule reduced false positives by 108 and 48. Power detections changed by +1 and −1. In the optimized mode one fold detected only 15 of 38 power positives. The pooled rates therefore obscure substantial heterogeneity.

Cycle bootstrap percentile intervals from 5,000 resamples of fixed predictions were 88.33–94.49% and 82.60–92.27% for F1 and 69.89–90.62% and 77.99–97.98% for power recall. These intervals omit retraining and model selection uncertainty. Ordered evaluation on the final fifth yielded 70.24% and 74.07% F1. This block lacked the longer and shorter cycle families and included many position and voltage deviations missed by the detector. File order alone does not establish acquisition chronology.

## Controlled synthetic power interventions

We replayed two sets of interventions on normal cycles from the final block. Only the affected drive was credited, and only alarms within the injected window counted. Each denominator counts window samples across replicas. Repeated windows share source cycles.

| Grid | Standard | Optimized |
|---|---:|---:|
| I | 41137/56448 (72.88%) | 38418/53568 (71.72%) |
| II | 41048/52344 (78.42%) | 40935/55008 (74.42%) |

Unmodified windows produced one alarm in 9,408 samples for standard grid I and none in the other three settings. The benchmark labels include constructed deviations. Neither experiment establishes field fault prevalence or production reliability.

## Scope of the contribution and response to Reviewer 3

We distinguish the streaming infrastructure from the detector evaluation. Our additional evidence concerns cycle separation, recovery training, false alarms on normal controls, file-order sensitivity and controlled perturbations. These experiments do not independently establish algorithmic novelty relative to the cited work. A direct comparison requires the cited method under the same splits and scoring definitions.

We examined several designs on the same benchmark. After fixing the final rule we retrained under a further partition with seed 20261222. F1 was 92.08% and 88.14%, with power recall of 81.50% and 89.93%. The highest false-positive rate in this repeat was 0.771%. These results measure sensitivity to partitioning. Independent acquisitions remain necessary for confirmation.
