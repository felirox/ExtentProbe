# Per-attribute sufficiency vs necessity

Both are shares of the same published gain (`oracle` − `null`).
Sufficiency = that slot alone vs no caption. Necessity = cost of blanking it.
Redundancy = sufficiency − necessity: how much of the slot's content the
other slots can stand in for. Paired bootstrap 10 000, seed 0.

| split                    | attribute            | sufficiency %        | necessity %       | redundancy (pts)   |
|:-------------------------|:---------------------|:---------------------|:------------------|:-------------------|
| polyp pooled (5 targets) | extent (size / lobe) | 93.5 [90.0, 97.0]    | 68.8 [63.3, 74.1] | +24.7              |
| polyp pooled (5 targets) | location             | -1.8 [-6.7, 3.0]     | 11.3 [7.9, 15.1]  | -13.0              |
| polyp pooled (5 targets) | count                | -5.5 [-8.4, -2.9]    | -1.6 [-3.4, 0.2]  | -4.0               |
| polyp pooled (5 targets) | shape                | -23.1 [-28.8, -17.9] | -1.1 [-4.1, 1.4]  | -21.9              |
| polyp pooled (5 targets) | colour               | -42.7 [-50.0, -36.4] | 0.7 [-0.1, 1.6]   | -43.4              |
| BUSI                     | extent (size / lobe) | 80.8 [64.3, 92.4]    | 35.5 [19.0, 65.8] | +45.3              |
| BUSI                     | location             | 76.6 [59.9, 88.2]    | 10.9 [1.4, 22.4]  | +65.7              |
| BUSI                     | count                | -15.4 [-98.6, 31.7]  | 0.2 [-0.8, 1.3]   | -15.6              |
| BUSI                     | shape                | 54.1 [23.1, 74.3]    | -0.2 [-2.8, 2.1]  | +54.3              |
| BUSI                     | colour               | —                    | —                 | —                  |
| QaTa-COV19               | extent (size / lobe) | 90.9 [89.3, 92.4]    | 45.6 [43.7, 47.5] | +45.2              |
| QaTa-COV19               | location             | —                    | 22.9 [20.3, 25.7] | —                  |
| QaTa-COV19               | count                | —                    | 1.8 [1.1, 2.5]    | —                  |
| QaTa-COV19               | laterality           | —                    | 1.4 [0.6, 2.1]    | —                  |
| Kvasir                   | extent (size / lobe) | 87.7 [77.9, 95.2]    | 51.8 [30.6, 69.2] | +35.9              |
| Kvasir                   | location             | -6.6 [-24.9, 8.5]    | 6.8 [0.7, 15.3]   | -13.4              |
| Kvasir                   | count                | -12.4 [-25.9, -3.3]  | 0.7 [-2.9, 4.3]   | -13.1              |
| Kvasir                   | shape                | -41.1 [-70.1, -23.4] | 1.2 [-0.9, 3.9]   | -42.2              |
| Kvasir                   | colour               | -55.2 [-88.2, -35.9] | 1.0 [-0.1, 2.5]   | -56.3              |
| ClinicDB                 | extent (size / lobe) | 84.1 [62.4, 96.0]    | 67.4 [37.3, 84.8] | +16.7              |
| ClinicDB                 | location             | 4.1 [-12.8, 25.7]    | 18.5 [4.8, 49.1]  | -14.4              |
| ClinicDB                 | count                | -6.1 [-21.5, 8.0]    | -0.8 [-10.9, 6.6] | -5.3               |
| ClinicDB                 | shape                | -2.4 [-31.5, 22.9]   | 2.3 [-2.3, 8.6]   | -4.7               |
| ClinicDB                 | colour               | -32.6 [-69.2, -11.5] | 1.7 [-1.3, 6.4]   | -34.4              |
| CVC300                   | extent (size / lobe) | 85.9 [77.8, 93.1]    | 67.2 [54.6, 78.9] | +18.7              |
| CVC300                   | location             | 5.8 [-6.8, 17.1]     | 11.7 [0.3, 25.8]  | -5.9               |
| CVC300                   | count                | -2.4 [-5.9, 1.4]     | 1.4 [-1.8, 5.5]   | -3.8               |
| CVC300                   | shape                | -24.4 [-43.2, -9.9]  | 5.9 [3.1, 9.0]    | -30.3              |
| CVC300                   | colour               | -37.9 [-57.5, -23.5] | -0.7 [-2.0, 0.4]  | -37.2              |
| BKAI                     | extent (size / lobe) | 92.0 [86.5, 97.0]    | 77.2 [67.0, 86.7] | +14.8              |
| BKAI                     | location             | -13.9 [-24.8, -5.5]  | 4.3 [-0.4, 10.3]  | -18.2              |
| BKAI                     | count                | -0.5 [-5.6, 3.9]     | 1.5 [-1.8, 5.6]   | -2.0               |
| BKAI                     | shape                | -16.2 [-26.2, -9.1]  | 1.0 [-2.3, 3.6]   | -17.2              |
| BKAI                     | colour               | -30.1 [-43.0, -20.7] | 0.3 [-1.3, 1.9]   | -30.4              |
| ColonDB                  | extent (size / lobe) | 98.3 [92.6, 104.6]   | 68.2 [59.7, 76.6] | +30.1              |
| ColonDB                  | location             | 3.4 [-4.7, 10.6]     | 14.8 [9.5, 20.9]  | -11.4              |
| ColonDB                  | count                | -7.4 [-12.2, -3.4]   | -4.4 [-7.6, -1.9] | -3.0               |
| ColonDB                  | shape                | -25.9 [-35.1, -18.7] | -4.7 [-11.0, 0.4] | -21.3              |
| ColonDB                  | colour               | -49.3 [-62.1, -39.8] | 1.0 [-0.4, 2.7]   | -50.4              |
