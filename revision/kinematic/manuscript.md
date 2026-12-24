### Exploratory rail monitoring and alarm confirmation

We monitored isolated rail power changes using integer-valued sensor inputs and past observations. Following isolated position updates, the system suppressed delayed motion alarms when neither current sensor evidence nor above-threshold power supported them. All decisions were causal. Both label alignments were evaluated on identical observations, excluding the last observation of each cycle.

After comparing 38 configurations on 56 previously inspected splits, we froze a secondary configuration. In standard block3, power-cycle recall was 33/34 with supplied labels and 32/34 with earlier labels. Only two HL cycles contributed these positives. In the optimized final block, F1 reached 92.20% and 90.60%, with power-cycle recall of 90.83% and 89.45%. Maximum false-positive rates across the 56 development and two additional splits were 0.900% and 0.989%. The additional standard split yielded power-cycle recall of 77.48% and 75.68%. These are overlapping partitions of the same dataset, and the isolated-update pattern may depend on the injection process.

In separate synthetic stress tests, the alarm rate on unchanged observations reached 2.16% under synchronized voltage perturbations. The sub-1% result applies to the labeled dataset splits and does not extend to all stress scenarios.
