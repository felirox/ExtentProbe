# Leakage protocol — null / shuffled / oracle triad

`L` = (shuffled − null) / (oracle − null): the share of the published text
gain that a caption belonging to a *different image* already supplies.
Extent = the size word (polyp, breast US) or the lobe-extent phrase (CXR).
Sufficiency = extent alone vs null; necessity = cost of removing extent.
All figures are % of the published gain, paired bootstrap 10 000, seed 0.

| model                       |    n | ref             |   null |   shuffled |   oracle |   published gain | L (prior %)           | extent sufficiency %   | extent necessity %   |
|:----------------------------|-----:|:----------------|-------:|-----------:|---------:|-----------------:|:----------------------|:-----------------------|:---------------------|
| MedCLIPSeg Kvasir->Kvasir   |  100 | oracle          |  81.04 |      81.04 |    90.15 |             9.11 | -0.1 [-59.7, 35.3]    | 87.7 [77.7, 95.3]      | 51.8 [31.0, 69.3]    |
| MedCLIPSeg Kvasir->ClinicDB |   61 | oracle          |  69.92 |      76.06 |    80.8  |            10.87 | 56.5 [3.2, 91.0]      | 84.1 [62.8, 96.1]      | 67.4 [36.4, 85.0]    |
| MedCLIPSeg Kvasir->CVC300   |   60 | oracle          |  65.32 |      79.49 |    80.84 |            15.53 | 91.3 [80.4, 100.5]    | 85.9 [77.6, 93.3]      | 67.2 [54.9, 78.7]    |
| MedCLIPSeg Kvasir->BKAI     |  100 | oracle          |  54.55 |      73.75 |    79.16 |            24.61 | 78.0 [65.2, 90.3]     | 92.0 [86.4, 96.9]      | 77.2 [66.9, 86.6]    |
| MedCLIPSeg Kvasir->ColonDB  |  360 | oracle          |  59.17 |      60.96 |    71.89 |            12.72 | 14.1 [-11.9, 34.1]    | 98.3 [92.8, 104.5]     | 68.2 [59.5, 76.8]    |
| MedCLIPSeg BUSI->BUSI       |   78 | oracle          |  71.73 |      59.5  |    85.73 |            14    | -87.4 [-204.4, -22.9] | 80.8 [64.8, 92.5]      | 35.5 [18.7, 66.8]    |
| MedCLIPSeg Covid19->Covid19 | 2113 | oracle          |  60.24 |      70.67 |    83.41 |            23.17 | 45.0 [41.4, 48.5]     | 90.9 [89.3, 92.4]      | 45.6 [43.8, 47.5]    |
| RecLMIS Covid19->Covid19    | 2113 | x_lvit_original |  70.53 |      72.66 |    85.21 |            14.68 | 14.5 [8.9, 19.8]      | 87.8 [86.1, 89.5]      | 58.0 [55.8, 60.1]    |
