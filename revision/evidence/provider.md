# Draft for the HRSS data custodian

Subject — HRSS public release and annotation provenance

Dear inIT data team,

We are revising a study using the four HRSS CSV files from the Kaggle release listed as version 2 on 19 July 2018. Could you help us confirm the following details, or point us to the original documentation?

1. Were all anomalous cycles created by editing the corresponding normal cycles, or were any equipment faults recorded directly? Is there a release-specific generator, seed, event manifest or mapping between files?
2. Within each timestamp-reset cycle the released label matches the previous row's sensor difference from the same-index normal reference, including missing counterparts. Was this offset intentional? How should the final row and unequal-length cycles be interpreted?
3. What constituted one independent event? Which channels, durations, severity parameters and timestamps were used? Which role or team reviewed the labels and by what procedure?
4. Could you confirm the official expansions of BLO, BRU, BHL, BHR, HR and HL, the units of Weg, voltage and power, the availability of calibrated current, and any phase or actuator constraints?

A public reference or a brief written confirmation would be much appreciated. Thank you.
