# Detector evaluation and response to Reviewer 3

## Contribution relative to earlier work

[Bayraktar and Gökçen (2020)](https://dergipark.org.tr/tr/download/article-file/1273723) already compared classifiers in the HRSS setting and reported approximately 98% accuracy for Random Forest. We could not verify cycle separation from the article. We therefore draw no inference about leakage in that experiment.

We compared a 150-tree Random Forest using rounded raw sensor values with the temporal detector on identical train, validation and test cycles. At a 0.5 cutoff the pooled standard and optimized RF F1 scores were 27.45% and 23.45%, with false-positive rates of 8.43% and 8.06%. A 1% validation false-positive budget yielded 2.70% and 8.28% test F1. The revised detector reached 94.37% and 91.15% F1 at 0.41% and 0.58% false-positive rates. These results describe the local implementations. The temporal detector uses additional training references, engineered features and synthetic augmentation. We cannot attribute the difference to the classifier alone or compare our F1 directly to the published accuracy.

## Robustness to the intervention protocol

We perturbed voltage on one drive at a time for 32 samples. Gaussian noise had a standard deviation of 3% of the training 1st–99th percentile span. With identical historical windows, the revised detector increased standard and optimized recall from 1.85% and 4.99% to 83.16% and 85.48%. We then required even the first deviation to coincide with a sensor refresh. On new perturbations of the same final 22 and 23 cycles, recall was 70.95% and 78.62%. Cycle bootstrap 95% percentile intervals from 5,000 resamples were 67.65–74.43% and 74.12–82.56%. These intervals condition on fitted predictions.

To assess whether the detector exploited the encoding of the injected signal, we projected perturbed voltages onto an empirical grid estimated from training data. Recall dropped to 27.13% and 16.67%. Projection changes both severity and the number of samples that differ from the original. The estimated grid does not ensure physical consistency with power or motor dynamics. The original perturbations can also introduce negative values. Neither intervention validates performance on real equipment failures.

A separate diagnostic learner trained with grid projection improved recall on those projected windows to 45.89% and 25.16%. Its unprojected recall was 75.94% and 79.96%. It was evaluated only on the final split, after examining the stress results. We did not include it in the primary 46 evaluations.

## Limitations

We excluded held-out counterparts from training and calculated decisions from observed prefixes. We inspected results from several candidate rules on this benchmark. New injections on reused cycles evaluate intervention sensitivity and do not provide an independent external test. Low-amplitude position faults beginning at a refresh remained below target at 62.00% and 61.05%. Reported power recall counts system alarms during power-only labelled deviations. It does not establish drive localization. The primary improvement concerns voltage sensitivity, with unchanged grouped power detection counts and additional false positives.
