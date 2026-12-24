### Exploratory integer-input power analysis

We rounded all 18 sensor channels before processing and retained the original time axis. We fitted an empirical power–voltage compatibility table on normal training cycles and accumulated rail discrepancies over distinct moving states. We retrained the five power models per split and reproduced the archived power scores, thresholds and motion decisions across 46 cycle-disjoint splits. The same predictions were evaluated under supplied and earlier within-cycle labels, excluding each final observation in the paired comparison.

Optimized group1 power-cycle recall reached 34/38 and 33/38, and optimized final-block recall reached 198/218 and 195/218. Maximum paired false-positive rates were 0.8783% and 0.8803%. The two target splits share a rail cycle. Standard block3 recall remained 17/34 in both alignments. Optimized final-block all-anomaly F1 was 72.18% and 71.34%, below the more comprehensive archived system.

For fresh rounded and range-clipped rail perturbations, the combined detector identified 1,690/2,155 gain changes, 1,680/2,155 offsets and 1,739/2,065 ramp observations. Only observations changed by injection entered these denominators. Prior inspection of these source cycles informed hypothesis development. The compatibility model is empirical, and independent physical validation remains necessary.
