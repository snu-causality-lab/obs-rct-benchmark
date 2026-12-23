# R-Design trust addendum (Step 2): analysis

Protocol: docs/RDESIGN_TRUST.md; records: docs/RDESIGN_TRUST_RECORDS.md. Q1 and Q2 are the primary families; the others are exploratory. Target CATE MSE, seed-paired differences (alternative minus reference), two-sided paired t-tests, Holm at 0.05 within each family.

- Admission: **pass**.
- Seeds: 64 (62000-62063).
- Units found: 256 of 256.
- Not sealed: V1 temperature commit b70c6f7c1bdce6717827e953029652741e0d7db7.

## Label counts by family

| Family | better | descriptive | inconclusive | negligible | worse |
|---|---:|---:|---:|---:|---:|
| Q1 | 3 | 0 | 12 | 0 | 1 |
| Q2 | 1 | 0 | 15 | 0 | 0 |
| S1 | 0 | 0 | 6 | 0 | 2 |
| S2 | 0 | 0 | 8 | 0 | 0 |
| S3 | 0 | 0 | 15 | 0 | 1 |
| S4 | 12 | 0 | 4 | 0 | 0 |
| S5 | 1 | 0 | 15 | 0 | 0 |
| S6 | 3 | 0 | 9 | 1 | 3 |
| S6_descriptive | 0 | 16 | 0 | 0 | 0 |

## Contrasts

| Family | Alternative | Reference | Mechanism | Budget | Mean diff [95% CI] | Relative | Pairs | Holm p | Status | Label |
|---|---|---|---|---:|---|---:|---:|---:|---|---|
| Q1 | GaussBeta@uniform | TSR@uniform | M0 | 64 | 0.006962 [-0.0005821, 0.01451] | 0.0285 | 64/64 | 0.768 | tested | inconclusive |
| Q1 | BMA@uniform | TSR@uniform | M0 | 64 | 0.1129 [-0.1188, 0.3445] | 0.462 | 64/64 | 1 | tested | inconclusive |
| Q1 | GaussBeta@uniform | TSR@uniform | M0 | 128 | 0.001843 [-0.0004156, 0.004101] | 0.0181 | 64/64 | 1 | tested | inconclusive |
| Q1 | BMA@uniform | TSR@uniform | M0 | 128 | -0.01105 [-0.01631, -0.005797] | -0.109 | 64/64 | 0.00118 | tested | better |
| Q1 | GaussBeta@uniform | TSR@uniform | M3 | 64 | -0.1591 [-0.2325, -0.08575] | -0.119 | 64/64 | 0.000807 | tested | better |
| Q1 | BMA@uniform | TSR@uniform | M3 | 64 | -0.0004216 [-0.1312, 0.1303] | -0.000316 | 64/64 | 1 | tested | inconclusive |
| Q1 | GaussBeta@uniform | TSR@uniform | M3 | 128 | -0.1463 [-0.1901, -0.1024] | -0.172 | 64/64 | 1.21e-07 | tested | better |
| Q1 | BMA@uniform | TSR@uniform | M3 | 128 | -0.1224 [-0.2103, -0.03448] | -0.144 | 64/64 | 0.0854 | tested | inconclusive |
| Q1 | GaussBeta@uniform | TSR@uniform | M7 | 64 | -0.002752 [-0.01376, 0.008258] | -0.00768 | 64/64 | 1 | tested | inconclusive |
| Q1 | BMA@uniform | TSR@uniform | M7 | 64 | 0.0265 [-0.03724, 0.09025] | 0.0739 | 64/64 | 1 | tested | inconclusive |
| Q1 | GaussBeta@uniform | TSR@uniform | M7 | 128 | -0.0003428 [-0.003679, 0.002994] | -0.0014 | 64/64 | 1 | tested | inconclusive |
| Q1 | BMA@uniform | TSR@uniform | M7 | 128 | 0.03562 [-0.01752, 0.08876] | 0.146 | 64/64 | 1 | tested | inconclusive |
| Q1 | GaussBeta@uniform | TSR@uniform | PC | 64 | -0.009829 [-0.04039, 0.02073] | -0.0104 | 64/64 | 1 | tested | inconclusive |
| Q1 | BMA@uniform | TSR@uniform | PC | 64 | 0.4511 [0.2043, 0.6978] | 0.479 | 64/64 | 0.00688 | tested | worse |
| Q1 | GaussBeta@uniform | TSR@uniform | PC | 128 | 0.008336 [-0.002334, 0.019] | 0.0208 | 64/64 | 1 | tested | inconclusive |
| Q1 | BMA@uniform | TSR@uniform | PC | 128 | 0.02811 [-0.0125, 0.06872] | 0.0702 | 64/64 | 1 | tested | inconclusive |
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | M0 | 64 | -0.004516 [-0.04911, 0.04008] | -0.0228 | 64/64 | 1 | tested | inconclusive |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | M0 | 64 | 0.05633 [-0.04622, 0.1589] | 0.263 | 64/64 | 1 | tested | inconclusive |
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | M0 | 128 | 0.0218 [-0.01405, 0.05765] | 0.217 | 64/64 | 1 | tested | inconclusive |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | M0 | 128 | -0.04521 [-0.09625, 0.005832] | -0.423 | 64/64 | 1 | tested | inconclusive |
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | M3 | 64 | 0.06013 [-0.09457, 0.2148] | 0.0473 | 64/64 | 1 | tested | inconclusive |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | M3 | 64 | -0.2107 [-0.4666, 0.04526] | -0.139 | 64/64 | 1 | tested | inconclusive |
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | M3 | 128 | 0.04978 [-0.09472, 0.1943] | 0.0588 | 64/64 | 1 | tested | inconclusive |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | M3 | 128 | -0.1748 [-0.3351, -0.01437] | -0.191 | 64/64 | 0.465 | tested | inconclusive |
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | M7 | 64 | -0.007301 [-0.107, 0.09236] | -0.0178 | 64/64 | 1 | tested | inconclusive |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | M7 | 64 | -0.009067 [-0.1575, 0.1393] | -0.0225 | 64/64 | 1 | tested | inconclusive |
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | M7 | 128 | -0.005185 [-0.05426, 0.04389] | -0.023 | 64/64 | 1 | tested | inconclusive |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | M7 | 128 | 0.00223 [-0.05054, 0.055] | 0.0101 | 64/64 | 1 | tested | inconclusive |
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | PC | 64 | -0.009042 [-0.166, 0.1479] | -0.00672 | 64/64 | 1 | tested | inconclusive |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | PC | 64 | -0.6331 [-0.9832, -0.2829] | -0.28 | 64/64 | 0.00964 | tested | better |
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | PC | 128 | -0.009913 [-0.07419, 0.05436] | -0.0181 | 64/64 | 1 | tested | inconclusive |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | PC | 128 | -0.2386 [-0.4356, -0.04152] | -0.303 | 64/64 | 0.277 | tested | inconclusive |
| S1 | TSR@rdesign | TSR@uniform | M0 | 64 | -0.06066 [-0.1475, 0.02618] | -0.248 | 64/64 | 0.838 | tested | inconclusive |
| S1 | TSR@rdesign | TSR@uniform | M0 | 128 | -0.002984 [-0.0648, 0.05883] | -0.0293 | 64/64 | 1 | tested | inconclusive |
| S1 | TSR@rdesign | TSR@uniform | M3 | 64 | 0.1007 [-0.1103, 0.3117] | 0.0756 | 64/64 | 1 | tested | inconclusive |
| S1 | TSR@rdesign | TSR@uniform | M3 | 128 | 0.1498 [-0.01843, 0.318] | 0.176 | 64/64 | 0.48 | tested | inconclusive |
| S1 | TSR@rdesign | TSR@uniform | M7 | 64 | 0.04606 [-0.09446, 0.1866] | 0.128 | 64/64 | 1 | tested | inconclusive |
| S1 | TSR@rdesign | TSR@uniform | M7 | 128 | -0.02567 [-0.094, 0.04265] | -0.105 | 64/64 | 1 | tested | inconclusive |
| S1 | TSR@rdesign | TSR@uniform | PC | 64 | 0.4691 [0.2072, 0.731] | 0.498 | 64/64 | 0.00536 | tested | worse |
| S1 | TSR@rdesign | TSR@uniform | PC | 128 | 0.141 [0.05389, 0.2281] | 0.352 | 64/64 | 0.0136 | tested | worse |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | M0 | 64 | -0.09906 [-0.215, 0.01685] | -0.35 | 64/64 | 0.741 | tested | inconclusive |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | M0 | 128 | -0.03134 [-0.1046, 0.04189] | -0.241 | 64/64 | 1 | tested | inconclusive |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | M3 | 64 | 0.03414 [-0.1587, 0.227] | 0.0244 | 64/64 | 1 | tested | inconclusive |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | M3 | 128 | 0.09754 [-0.03461, 0.2297] | 0.108 | 64/64 | 1 | tested | inconclusive |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | M7 | 64 | -0.06353 [-0.2398, 0.1128] | -0.136 | 64/64 | 1 | tested | inconclusive |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | M7 | 128 | -0.04561 [-0.1203, 0.0291] | -0.173 | 64/64 | 1 | tested | inconclusive |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | PC | 64 | -0.0225 [-0.3605, 0.3155] | -0.0157 | 64/64 | 1 | tested | inconclusive |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | PC | 128 | -0.009905 [-0.1375, 0.1177] | -0.018 | 64/64 | 1 | tested | inconclusive |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | M0 | 64 | -0.0583 [-0.1472, 0.0306] | -0.232 | 64/64 | 1 | tested | inconclusive |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | M0 | 64 | -0.0868 [-0.3559, 0.1823] | -0.243 | 64/64 | 1 | tested | inconclusive |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | M0 | 128 | 0.01861 [-0.0467, 0.08392] | 0.18 | 64/64 | 1 | tested | inconclusive |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | M0 | 128 | -0.02897 [-0.06509, 0.007142] | -0.319 | 64/64 | 1 | tested | inconclusive |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | M3 | 64 | 0.158 [-0.09279, 0.4087] | 0.135 | 64/64 | 1 | tested | inconclusive |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | M3 | 64 | -0.03117 [-0.2807, 0.2184] | -0.0234 | 64/64 | 1 | tested | inconclusive |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | M3 | 128 | 0.1924 [0.01319, 0.3717] | 0.273 | 64/64 | 0.501 | tested | inconclusive |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | M3 | 128 | 0.01264 [-0.1675, 0.1928] | 0.0174 | 64/64 | 1 | tested | inconclusive |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | M7 | 64 | 0.04644 [-0.08689, 0.1798] | 0.131 | 64/64 | 1 | tested | inconclusive |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | M7 | 64 | 0.009374 [-0.138, 0.1567] | 0.0243 | 64/64 | 1 | tested | inconclusive |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | M7 | 128 | -0.02384 [-0.0841, 0.03642] | -0.0977 | 64/64 | 1 | tested | inconclusive |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | M7 | 128 | -0.05578 [-0.1305, 0.01895] | -0.199 | 64/64 | 1 | tested | inconclusive |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | PC | 64 | 0.4032 [0.1926, 0.6139] | 0.433 | 64/64 | 0.00483 | tested | worse |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | PC | 64 | 0.2361 [-0.1497, 0.6218] | 0.169 | 64/64 | 1 | tested | inconclusive |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | PC | 128 | 0.1282 [0.03854, 0.2178] | 0.314 | 64/64 | 0.0866 | tested | inconclusive |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | PC | 128 | 0.1203 [-0.006206, 0.2467] | 0.281 | 64/64 | 0.806 | tested | inconclusive |
| S4 | GaussBeta@uniform | PureRCT@uniform | M0 | 64 | -0.8906 [-1.131, -0.65] | -0.78 | 64/64 | 2.82e-09 | tested | better |
| S4 | BMA@uniform | PureRCT@uniform | M0 | 64 | -0.7847 [-0.915, -0.6543] | -0.687 | 64/64 | 6.78e-17 | tested | better |
| S4 | GaussBeta@uniform | PureRCT@uniform | M0 | 128 | -0.411 [-0.4985, -0.3236] | -0.799 | 64/64 | 1.37e-12 | tested | better |
| S4 | BMA@uniform | PureRCT@uniform | M0 | 128 | -0.4239 [-0.5127, -0.3352] | -0.824 | 64/64 | 8.18e-13 | tested | better |
| S4 | GaussBeta@uniform | PureRCT@uniform | M3 | 64 | -0.1564 [-0.4224, 0.1097] | -0.118 | 64/64 | 0.979 | tested | inconclusive |
| S4 | BMA@uniform | PureRCT@uniform | M3 | 64 | 0.00235 [-0.225, 0.2297] | 0.00177 | 64/64 | 1 | tested | inconclusive |
| S4 | GaussBeta@uniform | PureRCT@uniform | M3 | 128 | 0.01985 [-0.08713, 0.1268] | 0.029 | 64/64 | 1 | tested | inconclusive |
| S4 | BMA@uniform | PureRCT@uniform | M3 | 128 | 0.04372 [-0.05326, 0.1407] | 0.0639 | 64/64 | 1 | tested | inconclusive |
| S4 | GaussBeta@uniform | PureRCT@uniform | M7 | 64 | -0.5825 [-0.734, -0.4309] | -0.621 | 64/64 | 1.03e-09 | tested | better |
| S4 | BMA@uniform | PureRCT@uniform | M7 | 64 | -0.5532 [-0.693, -0.4134] | -0.59 | 64/64 | 4.66e-10 | tested | better |
| S4 | GaussBeta@uniform | PureRCT@uniform | M7 | 128 | -0.2425 [-0.3365, -0.1485] | -0.498 | 64/64 | 1.63e-05 | tested | better |
| S4 | BMA@uniform | PureRCT@uniform | M7 | 128 | -0.2065 [-0.2878, -0.1253] | -0.425 | 64/64 | 1.81e-05 | tested | better |
| S4 | GaussBeta@uniform | PureRCT@uniform | PC | 64 | -1.861 [-2.081, -1.64] | -0.666 | 64/64 | 6.85e-24 | tested | better |
| S4 | BMA@uniform | PureRCT@uniform | PC | 64 | -1.4 [-1.629, -1.171] | -0.501 | 64/64 | 3.75e-17 | tested | better |
| S4 | GaussBeta@uniform | PureRCT@uniform | PC | 128 | -1.893 [-2.04, -1.746] | -0.822 | 64/64 | 6.45e-34 | tested | better |
| S4 | BMA@uniform | PureRCT@uniform | PC | 128 | -1.873 [-2.035, -1.712] | -0.814 | 64/64 | 2.25e-31 | tested | better |
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | M0 | 64 | 0.009318 [-0.03925, 0.05788] | 0.0507 | 64/64 | 1 | tested | inconclusive |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | M0 | 64 | 0.08672 [-0.01277, 0.1862] | 0.472 | 64/64 | 1 | tested | inconclusive |
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | M0 | 128 | 0.02343 [-0.01306, 0.05992] | 0.237 | 64/64 | 1 | tested | inconclusive |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | M0 | 128 | -0.03704 [-0.08312, 0.009039] | -0.375 | 64/64 | 1 | tested | inconclusive |
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | M3 | 64 | -0.1019 [-0.2542, 0.05045] | -0.0711 | 64/64 | 1 | tested | inconclusive |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | M3 | 64 | -0.1323 [-0.3577, 0.09314] | -0.0923 | 64/64 | 1 | tested | inconclusive |
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | M3 | 128 | -0.1036 [-0.2441, 0.03685] | -0.104 | 64/64 | 1 | tested | inconclusive |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | M3 | 128 | -0.2596 [-0.4119, -0.1072] | -0.26 | 64/64 | 0.0185 | tested | better |
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | M7 | 64 | -0.002366 [-0.102, 0.09727] | -0.00585 | 64/64 | 1 | tested | inconclusive |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | M7 | 64 | -0.01018 [-0.1584, 0.138] | -0.0252 | 64/64 | 1 | tested | inconclusive |
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | M7 | 128 | 0.001488 [-0.04669, 0.04967] | 0.0068 | 64/64 | 1 | tested | inconclusive |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | M7 | 128 | 0.005516 [-0.05008, 0.06112] | 0.0252 | 64/64 | 1 | tested | inconclusive |
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | PC | 64 | -0.07566 [-0.2385, 0.0872] | -0.0536 | 64/64 | 1 | tested | inconclusive |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | PC | 64 | 0.2181 [-0.04776, 0.4839] | 0.155 | 64/64 | 1 | tested | inconclusive |
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | PC | 128 | -0.004506 [-0.06789, 0.05888] | -0.00832 | 64/64 | 1 | tested | inconclusive |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | PC | 128 | 0.007361 [-0.1252, 0.1399] | 0.0136 | 64/64 | 1 | tested | inconclusive |
| S6 | GaussBetaRaw@uniform | TSR@uniform | M0 | 64 | 0.0007855 [-0.001442, 0.003013] | 0.00321 | 64/64 | 1 | tested | inconclusive |
| S6 | BMA_LOO@uniform | TSR@uniform | M0 | 64 | 0.4878 [0.234, 0.7417] | 1.99 | 64/64 | 0.00374 | tested | worse |
| S6 | GaussBetaRaw@uniform | TSR@uniform | M0 | 128 | 1.906e-05 [-0.0008262, 0.0008643] | 0.000187 | 64/64 | 1 | tested | inconclusive |
| S6 | BMA_LOO@uniform | TSR@uniform | M0 | 128 | 0.1269 [0.05816, 0.1955] | 1.25 | 64/64 | 0.00563 | tested | worse |
| S6 | GaussBetaRaw@uniform | TSR@uniform | M3 | 64 | -0.1209 [-0.1809, -0.06088] | -0.0907 | 64/64 | 0.00217 | tested | better |
| S6 | BMA_LOO@uniform | TSR@uniform | M3 | 64 | 0.1034 [-0.1091, 0.316] | 0.0776 | 64/64 | 1 | tested | inconclusive |
| S6 | GaussBetaRaw@uniform | TSR@uniform | M3 | 128 | -0.1202 [-0.1546, -0.08582] | -0.141 | 64/64 | 3.38e-08 | tested | better |
| S6 | BMA_LOO@uniform | TSR@uniform | M3 | 128 | -0.1743 [-0.2847, -0.06396] | -0.205 | 64/64 | 0.0245 | tested | better |
| S6 | GaussBetaRaw@uniform | TSR@uniform | M7 | 64 | -0.01104 [-0.02377, 0.00169] | -0.0308 | 64/64 | 0.616 | tested | inconclusive |
| S6 | BMA_LOO@uniform | TSR@uniform | M7 | 64 | 0.3603 [0.2134, 0.5073] | 1 | 64/64 | 0.000105 | tested | worse |
| S6 | GaussBetaRaw@uniform | TSR@uniform | M7 | 128 | -0.005511 [-0.008643, -0.002379] | -0.0226 | 64/64 | 0.00899 | tested | negligible |
| S6 | BMA_LOO@uniform | TSR@uniform | M7 | 128 | 0.1183 [0.03498, 0.2016] | 0.484 | 64/64 | 0.055 | tested | inconclusive |
| S6 | GaussBetaRaw@uniform | TSR@uniform | PC | 64 | -0.009914 [-0.04087, 0.02105] | -0.0105 | 64/64 | 1 | tested | inconclusive |
| S6 | BMA_LOO@uniform | TSR@uniform | PC | 64 | 0.2342 [0.04964, 0.4187] | 0.249 | 64/64 | 0.11 | tested | inconclusive |
| S6 | GaussBetaRaw@uniform | TSR@uniform | PC | 128 | 0.008336 [-0.002342, 0.01901] | 0.0208 | 64/64 | 0.743 | tested | inconclusive |
| S6 | BMA_LOO@uniform | TSR@uniform | PC | 128 | 0.03079 [-0.01163, 0.0732] | 0.0769 | 64/64 | 0.759 | tested | inconclusive |
| S6_descriptive | GaussBetaRaw@uniform | GaussBeta@uniform | M0 | 64 | -0.006177 [-0.01277, 0.0004147] | -0.0246 | 64/64 |  | tested | descriptive |
| S6_descriptive | BMA_LOO@uniform | BMA@uniform | M0 | 64 | 0.3749 [0.2502, 0.4997] | 1.05 | 64/64 |  | tested | descriptive |
| S6_descriptive | GaussBetaRaw@uniform | GaussBeta@uniform | M0 | 128 | -0.001824 [-0.003781, 0.0001336] | -0.0176 | 64/64 |  | tested | descriptive |
| S6_descriptive | BMA_LOO@uniform | BMA@uniform | M0 | 128 | 0.1379 [0.06861, 0.2072] | 1.52 | 64/64 |  | tested | descriptive |
| S6_descriptive | GaussBetaRaw@uniform | GaussBeta@uniform | M3 | 64 | 0.03823 [0.01613, 0.06033] | 0.0326 | 64/64 |  | tested | descriptive |
| S6_descriptive | BMA_LOO@uniform | BMA@uniform | M3 | 64 | 0.1039 [-0.06018, 0.2679] | 0.078 | 64/64 |  | tested | descriptive |
| S6_descriptive | GaussBetaRaw@uniform | GaussBeta@uniform | M3 | 128 | 0.02606 [0.01215, 0.03997] | 0.037 | 64/64 |  | tested | descriptive |
| S6_descriptive | BMA_LOO@uniform | BMA@uniform | M3 | 128 | -0.05193 [-0.1264, 0.0225] | -0.0714 | 64/64 |  | tested | descriptive |
| S6_descriptive | GaussBetaRaw@uniform | GaussBeta@uniform | M7 | 64 | -0.008289 [-0.0175, 0.0009261] | -0.0233 | 64/64 |  | tested | descriptive |
| S6_descriptive | BMA_LOO@uniform | BMA@uniform | M7 | 64 | 0.3338 [0.2029, 0.4647] | 0.867 | 64/64 |  | tested | descriptive |
| S6_descriptive | GaussBetaRaw@uniform | GaussBeta@uniform | M7 | 128 | -0.005168 [-0.008545, -0.001791] | -0.0212 | 64/64 |  | tested | descriptive |
| S6_descriptive | BMA_LOO@uniform | BMA@uniform | M7 | 128 | 0.08267 [0.01868, 0.1467] | 0.295 | 64/64 |  | tested | descriptive |
| S6_descriptive | GaussBetaRaw@uniform | GaussBeta@uniform | PC | 64 | -8.5e-05 [-0.0009119, 0.0007419] | -9.12e-05 | 64/64 |  | tested | descriptive |
| S6_descriptive | BMA_LOO@uniform | BMA@uniform | PC | 64 | -0.2169 [-0.415, -0.01885] | -0.156 | 64/64 |  | tested | descriptive |
| S6_descriptive | GaussBetaRaw@uniform | GaussBeta@uniform | PC | 128 | 7.72e-07 [-9.296e-05, 9.45e-05] | 1.89e-06 | 64/64 |  | tested | descriptive |
| S6_descriptive | BMA_LOO@uniform | BMA@uniform | PC | 128 | 0.002675 [-0.001227, 0.006577] | 0.00624 | 64/64 |  | tested | descriptive |

M3 "better" for a trust estimator or arm, with the same contrast at PC (protocol, Interpretation):

- Q1 GaussBeta@uniform - TSR@uniform at 64: M3 better; PC inconclusive (-0.009829 [-0.04039, 0.02073]); PC is not worse, so it can count as useful trust updating
- Q1 GaussBeta@uniform - TSR@uniform at 128: M3 better; PC inconclusive (0.008336 [-0.002334, 0.019]); PC is not worse, so it can count as useful trust updating (a non-significant loss at PC is not evidence of no loss)
- S5 BMA@rdesign_trust_bma - TSR@rdesign at 128: M3 better; PC inconclusive (0.007361 [-0.1252, 0.1399]); PC is not worse, so it can count as useful trust updating (a non-significant loss at PC is not evidence of no loss)
- S6 GaussBetaRaw@uniform - TSR@uniform at 64: M3 better; PC inconclusive (-0.009914 [-0.04087, 0.02105]); PC is not worse, so it can count as useful trust updating
- S6 GaussBetaRaw@uniform - TSR@uniform at 128: M3 better; PC inconclusive (0.008336 [-0.002342, 0.01901]); PC is not worse, so it can count as useful trust updating (a non-significant loss at PC is not evidence of no loss)
- S6 BMA_LOO@uniform - TSR@uniform at 128: M3 better; PC inconclusive (0.03079 [-0.01163, 0.0732]); PC is not worse, so it can count as useful trust updating (a non-significant loss at PC is not evidence of no loss)

"Worse" at PC, M0 or M7 for a trust estimator or arm against the fixed offset, reported as discarding a useful offset (protocol, Interpretation):

- Q1 BMA@uniform - TSR@uniform at PC, 64: worse (0.4511 [0.2043, 0.6978]); discards a useful offset
- S6 BMA_LOO@uniform - TSR@uniform at M0, 64: worse (0.4878 [0.234, 0.7417]); discards a useful offset
- S6 BMA_LOO@uniform - TSR@uniform at M0, 128: worse (0.1269 [0.05816, 0.1955]); discards a useful offset
- S6 BMA_LOO@uniform - TSR@uniform at M7, 64: worse (0.3603 [0.2134, 0.5073]); discards a useful offset

## S4 no-loss margin (Bonferroni over S4's conditions)

| Alternative | Mechanism | Budget | Upper bound | Margin | No loss |
|---|---|---:|---:|---:|---|
| GaussBeta@uniform | M0 | 64 | -0.5206 | 0.1142 | True |
| BMA@uniform | M0 | 64 | -0.5842 | 0.1142 | True |
| GaussBeta@uniform | M0 | 128 | -0.2765 | 0.05146 | True |
| BMA@uniform | M0 | 128 | -0.2874 | 0.05146 | True |
| GaussBeta@uniform | M3 | 64 | 0.2528 | 0.133 | False |
| BMA@uniform | M3 | 64 | 0.3521 | 0.133 | False |
| GaussBeta@uniform | M3 | 128 | 0.1844 | 0.06841 | False |
| BMA@uniform | M3 | 128 | 0.1929 | 0.06841 | False |
| GaussBeta@uniform | M7 | 64 | -0.3494 | 0.09383 | True |
| BMA@uniform | M7 | 64 | -0.3382 | 0.09383 | True |
| GaussBeta@uniform | M7 | 128 | -0.09795 | 0.04864 | True |
| BMA@uniform | M7 | 128 | -0.08156 | 0.04864 | True |
| GaussBeta@uniform | PC | 64 | -1.522 | 0.2793 | True |
| BMA@uniform | PC | 64 | -1.048 | 0.2793 | True |
| GaussBeta@uniform | PC | 128 | -1.667 | 0.2302 | True |
| BMA@uniform | PC | 128 | -1.625 | 0.2302 | True |

## Mean target CATE MSE

| Mechanism | Arm | Estimator | Budget | Mean | Median | Q25 | Q75 | OK | Failed | Missing |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 |  | PureObs |  | 0.03558 | 0.0359 | 0.02736 | 0.04229 | 64 | 0 | 0 |
| M0 | uniform | TSR | 64 | 0.2445 | 0.1007 | 0.03778 | 0.3342 | 64 | 0 | 0 |
| M0 | uniform | TSR | 128 | 0.1018 | 0.04426 | 0.03298 | 0.1063 | 64 | 0 | 0 |
| M0 | uniform | PureRCT | 64 | 1.142 | 1.007 | 0.6697 | 1.391 | 64 | 0 | 0 |
| M0 | uniform | PureRCT | 128 | 0.5146 | 0.4699 | 0.2881 | 0.6229 | 64 | 0 | 0 |
| M0 | uniform | GaussBeta | 64 | 0.2515 | 0.1197 | 0.04205 | 0.3668 | 64 | 0 | 0 |
| M0 | uniform | GaussBeta | 128 | 0.1036 | 0.04479 | 0.03389 | 0.1063 | 64 | 0 | 0 |
| M0 | uniform | BMA | 64 | 0.3574 | 0.08311 | 0.03631 | 0.3319 | 64 | 0 | 0 |
| M0 | uniform | BMA | 128 | 0.09073 | 0.04074 | 0.03001 | 0.08033 | 64 | 0 | 0 |
| M0 | uniform | GaussBetaRaw | 64 | 0.2453 | 0.1018 | 0.03778 | 0.3295 | 64 | 0 | 0 |
| M0 | uniform | GaussBetaRaw | 128 | 0.1018 | 0.04438 | 0.03268 | 0.1077 | 64 | 0 | 0 |
| M0 | uniform | BMA_LOO | 64 | 0.7323 | 0.5231 | 0.1276 | 1.046 | 64 | 0 | 0 |
| M0 | uniform | BMA_LOO | 128 | 0.2286 | 0.09458 | 0.0374 | 0.3096 | 64 | 0 | 0 |
| M0 | rdesign | TSR | 64 | 0.1839 | 0.06366 | 0.03596 | 0.1823 | 64 | 0 | 0 |
| M0 | rdesign | TSR | 128 | 0.0988 | 0.04074 | 0.02946 | 0.0664 | 64 | 0 | 0 |
| M0 | rdesign | PureRCT | 64 | 1.145 | 0.9004 | 0.6432 | 1.517 | 64 | 0 | 0 |
| M0 | rdesign | PureRCT | 128 | 0.6512 | 0.5538 | 0.3665 | 0.8862 | 64 | 0 | 0 |
| M0 | rdesign | GaussBeta | 64 | 0.1977 | 0.07435 | 0.03706 | 0.1992 | 64 | 0 | 0 |
| M0 | rdesign | GaussBeta | 128 | 0.1004 | 0.04428 | 0.0305 | 0.07485 | 64 | 0 | 0 |
| M0 | rdesign | BMA | 64 | 0.2143 | 0.05703 | 0.03606 | 0.1682 | 64 | 0 | 0 |
| M0 | rdesign | BMA | 128 | 0.107 | 0.04096 | 0.02865 | 0.07435 | 64 | 0 | 0 |
| M0 | rdesign_zero_offset | TSR | 64 | 0.2829 | 0.07789 | 0.03501 | 0.3723 | 64 | 0 | 0 |
| M0 | rdesign_zero_offset | TSR | 128 | 0.1301 | 0.05587 | 0.03396 | 0.1335 | 64 | 0 | 0 |
| M0 | rdesign_zero_offset | PureRCT | 64 | 1.101 | 0.8762 | 0.649 | 1.542 | 64 | 0 | 0 |
| M0 | rdesign_zero_offset | PureRCT | 128 | 0.6275 | 0.5315 | 0.2795 | 0.8149 | 64 | 0 | 0 |
| M0 | rdesign_zero_offset | GaussBeta | 64 | 0.2897 | 0.08109 | 0.03581 | 0.3723 | 64 | 0 | 0 |
| M0 | rdesign_zero_offset | GaussBeta | 128 | 0.1323 | 0.05654 | 0.03579 | 0.1367 | 64 | 0 | 0 |
| M0 | rdesign_zero_offset | BMA | 64 | 0.2937 | 0.06949 | 0.03747 | 0.2835 | 64 | 0 | 0 |
| M0 | rdesign_zero_offset | BMA | 128 | 0.1184 | 0.04865 | 0.0337 | 0.1002 | 64 | 0 | 0 |
| M0 | rdesign_trust_gauss | TSR | 64 | 0.1864 | 0.06429 | 0.03649 | 0.2143 | 64 | 0 | 0 |
| M0 | rdesign_trust_gauss | TSR | 128 | 0.1191 | 0.05011 | 0.03153 | 0.09618 | 64 | 0 | 0 |
| M0 | rdesign_trust_gauss | PureRCT | 64 | 1.15 | 0.9036 | 0.6325 | 1.558 | 64 | 0 | 0 |
| M0 | rdesign_trust_gauss | PureRCT | 128 | 0.647 | 0.6472 | 0.3362 | 0.8837 | 64 | 0 | 0 |
| M0 | rdesign_trust_gauss | GaussBeta | 64 | 0.1932 | 0.07435 | 0.0369 | 0.2427 | 64 | 0 | 0 |
| M0 | rdesign_trust_gauss | GaussBeta | 128 | 0.1222 | 0.05167 | 0.03273 | 0.1118 | 64 | 0 | 0 |
| M0 | rdesign_trust_gauss | BMA | 64 | 0.2035 | 0.05813 | 0.03606 | 0.214 | 64 | 0 | 0 |
| M0 | rdesign_trust_gauss | BMA | 128 | 0.1075 | 0.04408 | 0.02915 | 0.08425 | 64 | 0 | 0 |
| M0 | rdesign_trust_bma | TSR | 64 | 0.2843 | 0.08973 | 0.03648 | 0.3252 | 64 | 0 | 0 |
| M0 | rdesign_trust_bma | TSR | 128 | 0.07165 | 0.049 | 0.03399 | 0.09228 | 64 | 0 | 0 |
| M0 | rdesign_trust_bma | PureRCT | 64 | 1.134 | 0.8169 | 0.6449 | 1.584 | 64 | 0 | 0 |
| M0 | rdesign_trust_bma | PureRCT | 128 | 0.3912 | 0.3418 | 0.2094 | 0.5134 | 64 | 0 | 0 |
| M0 | rdesign_trust_bma | GaussBeta | 64 | 0.2896 | 0.09686 | 0.03727 | 0.33 | 64 | 0 | 0 |
| M0 | rdesign_trust_bma | GaussBeta | 128 | 0.07288 | 0.05101 | 0.03406 | 0.09263 | 64 | 0 | 0 |
| M0 | rdesign_trust_bma | BMA | 64 | 0.2706 | 0.06491 | 0.0344 | 0.227 | 64 | 0 | 0 |
| M0 | rdesign_trust_bma | BMA | 128 | 0.06176 | 0.04012 | 0.03093 | 0.06609 | 64 | 0 | 0 |
| M3 |  | PureObs |  | 1.427 | 1.41 | 1.298 | 1.631 | 64 | 0 | 0 |
| M3 | uniform | TSR | 64 | 1.332 | 1.249 | 0.7816 | 1.558 | 64 | 0 | 0 |
| M3 | uniform | TSR | 128 | 0.8502 | 0.9232 | 0.4086 | 1.187 | 64 | 0 | 0 |
| M3 | uniform | PureRCT | 64 | 1.33 | 1.066 | 0.6082 | 1.584 | 64 | 0 | 0 |
| M3 | uniform | PureRCT | 128 | 0.6841 | 0.5608 | 0.3213 | 0.8816 | 64 | 0 | 0 |
| M3 | uniform | GaussBeta | 64 | 1.173 | 1.113 | 0.6272 | 1.38 | 64 | 0 | 0 |
| M3 | uniform | GaussBeta | 128 | 0.7039 | 0.6386 | 0.3596 | 0.9288 | 64 | 0 | 0 |
| M3 | uniform | BMA | 64 | 1.332 | 1.244 | 0.8288 | 1.538 | 64 | 0 | 0 |
| M3 | uniform | BMA | 128 | 0.7278 | 0.6344 | 0.3069 | 1.07 | 64 | 0 | 0 |
| M3 | uniform | GaussBetaRaw | 64 | 1.211 | 1.176 | 0.6808 | 1.408 | 64 | 0 | 0 |
| M3 | uniform | GaussBetaRaw | 128 | 0.73 | 0.7069 | 0.3446 | 0.9685 | 64 | 0 | 0 |
| M3 | uniform | BMA_LOO | 64 | 1.436 | 1.222 | 0.6955 | 1.735 | 64 | 0 | 0 |
| M3 | uniform | BMA_LOO | 128 | 0.6759 | 0.6055 | 0.3135 | 0.9558 | 64 | 0 | 0 |
| M3 | rdesign | TSR | 64 | 1.433 | 1.304 | 1.049 | 1.569 | 64 | 0 | 0 |
| M3 | rdesign | TSR | 128 | 1 | 1.113 | 0.5524 | 1.348 | 64 | 0 | 0 |
| M3 | rdesign | PureRCT | 64 | 1.484 | 1.233 | 0.7782 | 1.909 | 64 | 0 | 0 |
| M3 | rdesign | PureRCT | 128 | 1.031 | 0.9065 | 0.5271 | 1.232 | 64 | 0 | 0 |
| M3 | rdesign | GaussBeta | 64 | 1.271 | 1.119 | 0.8544 | 1.372 | 64 | 0 | 0 |
| M3 | rdesign | GaussBeta | 128 | 0.8466 | 0.8705 | 0.4414 | 1.2 | 64 | 0 | 0 |
| M3 | rdesign | BMA | 64 | 1.511 | 1.304 | 0.9404 | 1.78 | 64 | 0 | 0 |
| M3 | rdesign | BMA | 128 | 0.9152 | 0.8282 | 0.4608 | 1.128 | 64 | 0 | 0 |
| M3 | rdesign_zero_offset | TSR | 64 | 1.399 | 1.26 | 1.001 | 1.613 | 64 | 0 | 0 |
| M3 | rdesign_zero_offset | TSR | 128 | 0.9025 | 0.98 | 0.5002 | 1.21 | 64 | 0 | 0 |
| M3 | rdesign_zero_offset | PureRCT | 64 | 1.37 | 1.11 | 0.5508 | 1.774 | 64 | 0 | 0 |
| M3 | rdesign_zero_offset | PureRCT | 128 | 0.8031 | 0.595 | 0.3913 | 1.013 | 64 | 0 | 0 |
| M3 | rdesign_zero_offset | GaussBeta | 64 | 1.285 | 1.134 | 0.707 | 1.628 | 64 | 0 | 0 |
| M3 | rdesign_zero_offset | GaussBeta | 128 | 0.7642 | 0.7108 | 0.4754 | 1.027 | 64 | 0 | 0 |
| M3 | rdesign_zero_offset | BMA | 64 | 1.454 | 1.181 | 0.7929 | 1.637 | 64 | 0 | 0 |
| M3 | rdesign_zero_offset | BMA | 128 | 0.8036 | 0.6624 | 0.3811 | 1.138 | 64 | 0 | 0 |
| M3 | rdesign_trust_gauss | TSR | 64 | 1.416 | 1.248 | 0.9328 | 1.591 | 64 | 0 | 0 |
| M3 | rdesign_trust_gauss | TSR | 128 | 0.9668 | 0.9327 | 0.5698 | 1.158 | 64 | 0 | 0 |
| M3 | rdesign_trust_gauss | PureRCT | 64 | 1.617 | 1.378 | 0.8344 | 1.9 | 64 | 0 | 0 |
| M3 | rdesign_trust_gauss | PureRCT | 128 | 0.9785 | 0.8003 | 0.4963 | 1.157 | 64 | 0 | 0 |
| M3 | rdesign_trust_gauss | GaussBeta | 64 | 1.331 | 1.222 | 0.8687 | 1.479 | 64 | 0 | 0 |
| M3 | rdesign_trust_gauss | GaussBeta | 128 | 0.8964 | 0.7957 | 0.5509 | 1.091 | 64 | 0 | 0 |
| M3 | rdesign_trust_gauss | BMA | 64 | 1.463 | 1.254 | 0.8464 | 1.652 | 64 | 0 | 0 |
| M3 | rdesign_trust_gauss | BMA | 128 | 0.9359 | 0.7705 | 0.518 | 1.143 | 64 | 0 | 0 |
| M3 | rdesign_trust_bma | TSR | 64 | 1.327 | 1.098 | 0.8601 | 1.603 | 64 | 0 | 0 |
| M3 | rdesign_trust_bma | TSR | 128 | 0.8521 | 0.8437 | 0.396 | 1.217 | 64 | 0 | 0 |
| M3 | rdesign_trust_bma | PureRCT | 64 | 1.453 | 1.106 | 0.6177 | 1.877 | 64 | 0 | 0 |
| M3 | rdesign_trust_bma | PureRCT | 128 | 0.7892 | 0.5883 | 0.3793 | 1.138 | 64 | 0 | 0 |
| M3 | rdesign_trust_bma | GaussBeta | 64 | 1.216 | 1.046 | 0.7948 | 1.402 | 64 | 0 | 0 |
| M3 | rdesign_trust_bma | GaussBeta | 128 | 0.7729 | 0.7341 | 0.3762 | 1.061 | 64 | 0 | 0 |
| M3 | rdesign_trust_bma | BMA | 64 | 1.301 | 1.078 | 0.8472 | 1.524 | 64 | 0 | 0 |
| M3 | rdesign_trust_bma | BMA | 128 | 0.7405 | 0.6353 | 0.3636 | 1.091 | 64 | 0 | 0 |
| M7 |  | PureObs |  | 0.1961 | 0.1939 | 0.1619 | 0.2269 | 64 | 0 | 0 |
| M7 | uniform | TSR | 64 | 0.3585 | 0.2409 | 0.1523 | 0.4122 | 64 | 0 | 0 |
| M7 | uniform | TSR | 128 | 0.2443 | 0.1761 | 0.1242 | 0.2778 | 64 | 0 | 0 |
| M7 | uniform | PureRCT | 64 | 0.9383 | 0.8339 | 0.4733 | 1.262 | 64 | 0 | 0 |
| M7 | uniform | PureRCT | 128 | 0.4864 | 0.3931 | 0.247 | 0.6311 | 64 | 0 | 0 |
| M7 | uniform | GaussBeta | 64 | 0.3558 | 0.2403 | 0.1448 | 0.4522 | 64 | 0 | 0 |
| M7 | uniform | GaussBeta | 128 | 0.244 | 0.1793 | 0.1222 | 0.2778 | 64 | 0 | 0 |
| M7 | uniform | BMA | 64 | 0.3851 | 0.244 | 0.1475 | 0.4498 | 64 | 0 | 0 |
| M7 | uniform | BMA | 128 | 0.2799 | 0.1771 | 0.1201 | 0.3408 | 64 | 0 | 0 |
| M7 | uniform | GaussBetaRaw | 64 | 0.3475 | 0.2409 | 0.1425 | 0.4122 | 64 | 0 | 0 |
| M7 | uniform | GaussBetaRaw | 128 | 0.2388 | 0.1666 | 0.1164 | 0.261 | 64 | 0 | 0 |
| M7 | uniform | BMA_LOO | 64 | 0.7189 | 0.5048 | 0.2708 | 0.9785 | 64 | 0 | 0 |
| M7 | uniform | BMA_LOO | 128 | 0.3626 | 0.2451 | 0.1574 | 0.4599 | 64 | 0 | 0 |
| M7 | rdesign | TSR | 64 | 0.4046 | 0.2092 | 0.1507 | 0.5186 | 64 | 0 | 0 |
| M7 | rdesign | TSR | 128 | 0.2186 | 0.1846 | 0.1038 | 0.268 | 64 | 0 | 0 |
| M7 | rdesign | PureRCT | 64 | 1.154 | 0.9836 | 0.4867 | 1.304 | 64 | 0 | 0 |
| M7 | rdesign | PureRCT | 128 | 0.8318 | 0.5689 | 0.3881 | 1.021 | 64 | 0 | 0 |
| M7 | rdesign | GaussBeta | 64 | 0.4095 | 0.2163 | 0.1507 | 0.5186 | 64 | 0 | 0 |
| M7 | rdesign | GaussBeta | 128 | 0.2253 | 0.1908 | 0.1018 | 0.283 | 64 | 0 | 0 |
| M7 | rdesign | BMA | 64 | 0.4035 | 0.2139 | 0.155 | 0.5162 | 64 | 0 | 0 |
| M7 | rdesign | BMA | 128 | 0.2219 | 0.1969 | 0.122 | 0.2577 | 64 | 0 | 0 |
| M7 | rdesign_zero_offset | TSR | 64 | 0.4681 | 0.2659 | 0.1833 | 0.6546 | 64 | 0 | 0 |
| M7 | rdesign_zero_offset | TSR | 128 | 0.2642 | 0.1705 | 0.105 | 0.3585 | 64 | 0 | 0 |
| M7 | rdesign_zero_offset | PureRCT | 64 | 1.041 | 0.8128 | 0.5688 | 1.221 | 64 | 0 | 0 |
| M7 | rdesign_zero_offset | PureRCT | 128 | 0.6564 | 0.5436 | 0.2901 | 0.8084 | 64 | 0 | 0 |
| M7 | rdesign_zero_offset | GaussBeta | 64 | 0.4532 | 0.2613 | 0.1413 | 0.6346 | 64 | 0 | 0 |
| M7 | rdesign_zero_offset | GaussBeta | 128 | 0.2617 | 0.1578 | 0.09673 | 0.3539 | 64 | 0 | 0 |
| M7 | rdesign_zero_offset | BMA | 64 | 0.5554 | 0.264 | 0.1786 | 0.7186 | 64 | 0 | 0 |
| M7 | rdesign_zero_offset | BMA | 128 | 0.2598 | 0.1848 | 0.09572 | 0.3342 | 64 | 0 | 0 |
| M7 | rdesign_trust_gauss | TSR | 64 | 0.4042 | 0.2274 | 0.1681 | 0.5787 | 64 | 0 | 0 |
| M7 | rdesign_trust_gauss | TSR | 128 | 0.2256 | 0.1947 | 0.1322 | 0.2794 | 64 | 0 | 0 |
| M7 | rdesign_trust_gauss | PureRCT | 64 | 1.089 | 0.9198 | 0.4879 | 1.223 | 64 | 0 | 0 |
| M7 | rdesign_trust_gauss | PureRCT | 128 | 0.6969 | 0.5571 | 0.295 | 0.8923 | 64 | 0 | 0 |
| M7 | rdesign_trust_gauss | GaussBeta | 64 | 0.4022 | 0.2508 | 0.1678 | 0.5121 | 64 | 0 | 0 |
| M7 | rdesign_trust_gauss | GaussBeta | 128 | 0.2201 | 0.1872 | 0.1206 | 0.2753 | 64 | 0 | 0 |
| M7 | rdesign_trust_gauss | BMA | 64 | 0.452 | 0.249 | 0.1861 | 0.5229 | 64 | 0 | 0 |
| M7 | rdesign_trust_gauss | BMA | 128 | 0.2329 | 0.1945 | 0.1392 | 0.2871 | 64 | 0 | 0 |
| M7 | rdesign_trust_bma | TSR | 64 | 0.4076 | 0.2779 | 0.1443 | 0.4673 | 64 | 0 | 0 |
| M7 | rdesign_trust_bma | TSR | 128 | 0.2281 | 0.1986 | 0.1166 | 0.3068 | 64 | 0 | 0 |
| M7 | rdesign_trust_bma | PureRCT | 64 | 0.9826 | 0.7444 | 0.4078 | 1.296 | 64 | 0 | 0 |
| M7 | rdesign_trust_bma | PureRCT | 128 | 0.4316 | 0.3236 | 0.1966 | 0.5257 | 64 | 0 | 0 |
| M7 | rdesign_trust_bma | GaussBeta | 64 | 0.3999 | 0.2627 | 0.1431 | 0.481 | 64 | 0 | 0 |
| M7 | rdesign_trust_bma | GaussBeta | 128 | 0.2205 | 0.1969 | 0.1251 | 0.3025 | 64 | 0 | 0 |
| M7 | rdesign_trust_bma | BMA | 64 | 0.3944 | 0.231 | 0.1334 | 0.4486 | 64 | 0 | 0 |
| M7 | rdesign_trust_bma | BMA | 128 | 0.2241 | 0.192 | 0.1071 | 0.3063 | 64 | 0 | 0 |
| PC |  | PureObs |  | 30.85 | 30.81 | 30.33 | 31.34 | 64 | 0 | 0 |
| PC | uniform | TSR | 64 | 0.9422 | 0.7362 | 0.5271 | 1.193 | 64 | 0 | 0 |
| PC | uniform | TSR | 128 | 0.4003 | 0.3734 | 0.2715 | 0.461 | 64 | 0 | 0 |
| PC | uniform | PureRCT | 64 | 2.793 | 2.497 | 2.22 | 3.04 | 64 | 0 | 0 |
| PC | uniform | PureRCT | 128 | 2.302 | 2.283 | 2.177 | 2.57 | 64 | 0 | 0 |
| PC | uniform | GaussBeta | 64 | 0.9323 | 0.6957 | 0.5212 | 1.168 | 64 | 0 | 0 |
| PC | uniform | GaussBeta | 128 | 0.4087 | 0.3674 | 0.2856 | 0.4764 | 64 | 0 | 0 |
| PC | uniform | BMA | 64 | 1.393 | 1.17 | 0.6399 | 1.685 | 64 | 0 | 0 |
| PC | uniform | BMA | 128 | 0.4284 | 0.3768 | 0.2698 | 0.4918 | 64 | 0 | 0 |
| PC | uniform | GaussBetaRaw | 64 | 0.9322 | 0.6941 | 0.5213 | 1.17 | 64 | 0 | 0 |
| PC | uniform | GaussBetaRaw | 128 | 0.4087 | 0.3674 | 0.2856 | 0.4764 | 64 | 0 | 0 |
| PC | uniform | BMA_LOO | 64 | 1.176 | 0.8227 | 0.5362 | 1.416 | 64 | 0 | 0 |
| PC | uniform | BMA_LOO | 128 | 0.4311 | 0.3755 | 0.2715 | 0.4976 | 64 | 0 | 0 |
| PC | rdesign | TSR | 64 | 1.411 | 1.115 | 0.8409 | 1.986 | 64 | 0 | 0 |
| PC | rdesign | TSR | 128 | 0.5413 | 0.4472 | 0.3353 | 0.6446 | 64 | 0 | 0 |
| PC | rdesign | PureRCT | 64 | 2.977 | 2.749 | 2.334 | 3.517 | 64 | 0 | 0 |
| PC | rdesign | PureRCT | 128 | 2.31 | 2.49 | 2.07 | 2.803 | 64 | 0 | 0 |
| PC | rdesign | GaussBeta | 64 | 1.345 | 1.11 | 0.8796 | 1.689 | 64 | 0 | 0 |
| PC | rdesign | GaussBeta | 128 | 0.5467 | 0.469 | 0.358 | 0.646 | 64 | 0 | 0 |
| PC | rdesign | BMA | 64 | 2.262 | 2.15 | 1.448 | 2.858 | 64 | 0 | 0 |
| PC | rdesign | BMA | 128 | 0.7873 | 0.5563 | 0.3638 | 1.009 | 64 | 0 | 0 |
| PC | rdesign_zero_offset | TSR | 64 | 1.434 | 1.135 | 0.7197 | 1.785 | 64 | 0 | 0 |
| PC | rdesign_zero_offset | TSR | 128 | 0.5512 | 0.3938 | 0.3119 | 0.6473 | 64 | 0 | 0 |
| PC | rdesign_zero_offset | PureRCT | 64 | 2.582 | 2.494 | 2.281 | 2.967 | 64 | 0 | 0 |
| PC | rdesign_zero_offset | PureRCT | 128 | 2.241 | 2.276 | 2.135 | 2.511 | 64 | 0 | 0 |
| PC | rdesign_zero_offset | GaussBeta | 64 | 1.405 | 1.047 | 0.728 | 1.729 | 64 | 0 | 0 |
| PC | rdesign_zero_offset | GaussBeta | 128 | 0.5493 | 0.3928 | 0.3045 | 0.6741 | 64 | 0 | 0 |
| PC | rdesign_zero_offset | BMA | 64 | 1.741 | 1.514 | 0.8875 | 2.287 | 64 | 0 | 0 |
| PC | rdesign_zero_offset | BMA | 128 | 0.6272 | 0.4031 | 0.3079 | 0.661 | 64 | 0 | 0 |
| PC | rdesign_trust_gauss | TSR | 64 | 1.374 | 1.11 | 0.8469 | 1.83 | 64 | 0 | 0 |
| PC | rdesign_trust_gauss | TSR | 128 | 0.5263 | 0.4085 | 0.3044 | 0.6875 | 64 | 0 | 0 |
| PC | rdesign_trust_gauss | PureRCT | 64 | 3.045 | 2.861 | 2.498 | 3.487 | 64 | 0 | 0 |
| PC | rdesign_trust_gauss | PureRCT | 128 | 2.101 | 2.315 | 1.262 | 2.922 | 64 | 0 | 0 |
| PC | rdesign_trust_gauss | GaussBeta | 64 | 1.336 | 1.146 | 0.8486 | 1.667 | 64 | 0 | 0 |
| PC | rdesign_trust_gauss | GaussBeta | 128 | 0.5368 | 0.4044 | 0.3133 | 0.7272 | 64 | 0 | 0 |
| PC | rdesign_trust_gauss | BMA | 64 | 2.083 | 1.892 | 1.084 | 2.66 | 64 | 0 | 0 |
| PC | rdesign_trust_gauss | BMA | 128 | 0.7692 | 0.6838 | 0.3584 | 1.024 | 64 | 0 | 0 |
| PC | rdesign_trust_bma | TSR | 64 | 1.243 | 1.065 | 0.6386 | 1.606 | 64 | 0 | 0 |
| PC | rdesign_trust_bma | TSR | 128 | 0.4716 | 0.4278 | 0.2312 | 0.6248 | 64 | 0 | 0 |
| PC | rdesign_trust_bma | PureRCT | 64 | 2.793 | 2.839 | 2.157 | 3.477 | 64 | 0 | 0 |
| PC | rdesign_trust_bma | PureRCT | 128 | 2.39 | 2.63 | 1.202 | 3.185 | 64 | 0 | 0 |
| PC | rdesign_trust_bma | GaussBeta | 64 | 1.22 | 1.077 | 0.6326 | 1.527 | 64 | 0 | 0 |
| PC | rdesign_trust_bma | GaussBeta | 128 | 0.4848 | 0.4293 | 0.2685 | 0.6411 | 64 | 0 | 0 |
| PC | rdesign_trust_bma | BMA | 64 | 1.629 | 1.522 | 0.7617 | 2.224 | 64 | 0 | 0 |
| PC | rdesign_trust_bma | BMA | 128 | 0.5487 | 0.4494 | 0.2908 | 0.6729 | 64 | 0 | 0 |

## Flat, exact-tie and single-arm batches (counts over seeds)

| Mechanism | Arm | k | Batches | Flat | Exact tie | Single arm | Flat only | Seeds with a flat batch |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | rdesign | 1 | 64 | 13 | 2 | 63 | 0 | 45 |
| M0 | rdesign | 2 | 64 | 20 | 7 | 63 | 0 | 45 |
| M0 | rdesign | 3 | 64 | 23 | 9 | 64 | 0 | 45 |
| M0 | rdesign | 4 | 64 | 24 | 10 | 63 | 1 | 45 |
| M0 | rdesign | 5 | 64 | 27 | 14 | 64 | 0 | 45 |
| M0 | rdesign | 6 | 64 | 23 | 11 | 64 | 0 | 45 |
| M0 | rdesign_zero_offset | 1 | 64 | 0 | 0 | 62 | 0 | 0 |
| M0 | rdesign_zero_offset | 2 | 64 | 0 | 0 | 61 | 0 | 0 |
| M0 | rdesign_zero_offset | 3 | 64 | 0 | 0 | 59 | 0 | 0 |
| M0 | rdesign_zero_offset | 4 | 64 | 0 | 0 | 58 | 0 | 0 |
| M0 | rdesign_zero_offset | 5 | 64 | 0 | 0 | 60 | 0 | 0 |
| M0 | rdesign_zero_offset | 6 | 64 | 0 | 0 | 58 | 0 | 0 |
| M0 | rdesign_trust_gauss | 1 | 64 | 13 | 2 | 63 | 0 | 42 |
| M0 | rdesign_trust_gauss | 2 | 64 | 16 | 6 | 60 | 0 | 42 |
| M0 | rdesign_trust_gauss | 3 | 64 | 17 | 7 | 61 | 0 | 42 |
| M0 | rdesign_trust_gauss | 4 | 64 | 23 | 7 | 62 | 0 | 42 |
| M0 | rdesign_trust_gauss | 5 | 64 | 25 | 14 | 63 | 0 | 42 |
| M0 | rdesign_trust_gauss | 6 | 64 | 24 | 9 | 63 | 0 | 42 |
| M0 | rdesign_trust_bma | 1 | 64 | 0 | 0 | 49 | 0 | 16 |
| M0 | rdesign_trust_bma | 2 | 64 | 3 | 0 | 51 | 2 | 16 |
| M0 | rdesign_trust_bma | 3 | 64 | 2 | 0 | 53 | 1 | 16 |
| M0 | rdesign_trust_bma | 4 | 64 | 6 | 0 | 55 | 2 | 16 |
| M0 | rdesign_trust_bma | 5 | 64 | 6 | 0 | 55 | 1 | 16 |
| M0 | rdesign_trust_bma | 6 | 64 | 10 | 0 | 56 | 2 | 16 |
| M3 | rdesign | 1 | 64 | 8 | 3 | 63 | 0 | 26 |
| M3 | rdesign | 2 | 64 | 12 | 4 | 64 | 0 | 26 |
| M3 | rdesign | 3 | 64 | 10 | 2 | 62 | 0 | 26 |
| M3 | rdesign | 4 | 64 | 6 | 1 | 63 | 0 | 26 |
| M3 | rdesign | 5 | 64 | 7 | 3 | 62 | 0 | 26 |
| M3 | rdesign | 6 | 64 | 5 | 2 | 63 | 0 | 26 |
| M3 | rdesign_zero_offset | 1 | 64 | 0 | 0 | 62 | 0 | 0 |
| M3 | rdesign_zero_offset | 2 | 64 | 0 | 0 | 62 | 0 | 0 |
| M3 | rdesign_zero_offset | 3 | 64 | 0 | 0 | 64 | 0 | 0 |
| M3 | rdesign_zero_offset | 4 | 64 | 0 | 0 | 59 | 0 | 0 |
| M3 | rdesign_zero_offset | 5 | 64 | 0 | 0 | 61 | 0 | 0 |
| M3 | rdesign_zero_offset | 6 | 64 | 0 | 0 | 54 | 0 | 0 |
| M3 | rdesign_trust_gauss | 1 | 64 | 6 | 2 | 59 | 0 | 17 |
| M3 | rdesign_trust_gauss | 2 | 64 | 7 | 1 | 63 | 0 | 17 |
| M3 | rdesign_trust_gauss | 3 | 64 | 5 | 1 | 62 | 0 | 17 |
| M3 | rdesign_trust_gauss | 4 | 64 | 4 | 0 | 60 | 0 | 17 |
| M3 | rdesign_trust_gauss | 5 | 64 | 5 | 2 | 64 | 0 | 17 |
| M3 | rdesign_trust_gauss | 6 | 64 | 3 | 0 | 64 | 0 | 17 |
| M3 | rdesign_trust_bma | 1 | 64 | 0 | 0 | 56 | 0 | 3 |
| M3 | rdesign_trust_bma | 2 | 64 | 0 | 0 | 56 | 0 | 3 |
| M3 | rdesign_trust_bma | 3 | 64 | 1 | 0 | 49 | 0 | 3 |
| M3 | rdesign_trust_bma | 4 | 64 | 1 | 0 | 54 | 0 | 3 |
| M3 | rdesign_trust_bma | 5 | 64 | 1 | 0 | 56 | 0 | 3 |
| M3 | rdesign_trust_bma | 6 | 64 | 0 | 0 | 58 | 0 | 3 |
| M7 | rdesign | 1 | 64 | 11 | 2 | 64 | 0 | 27 |
| M7 | rdesign | 2 | 64 | 15 | 4 | 64 | 0 | 27 |
| M7 | rdesign | 3 | 64 | 11 | 4 | 63 | 0 | 27 |
| M7 | rdesign | 4 | 64 | 11 | 4 | 64 | 0 | 27 |
| M7 | rdesign | 5 | 64 | 9 | 3 | 63 | 1 | 27 |
| M7 | rdesign | 6 | 64 | 8 | 3 | 63 | 0 | 27 |
| M7 | rdesign_zero_offset | 1 | 64 | 0 | 0 | 63 | 0 | 0 |
| M7 | rdesign_zero_offset | 2 | 64 | 0 | 0 | 60 | 0 | 0 |
| M7 | rdesign_zero_offset | 3 | 64 | 0 | 0 | 62 | 0 | 0 |
| M7 | rdesign_zero_offset | 4 | 64 | 0 | 0 | 58 | 0 | 0 |
| M7 | rdesign_zero_offset | 5 | 64 | 0 | 0 | 53 | 0 | 0 |
| M7 | rdesign_zero_offset | 6 | 64 | 0 | 0 | 54 | 0 | 0 |
| M7 | rdesign_trust_gauss | 1 | 64 | 7 | 1 | 63 | 0 | 23 |
| M7 | rdesign_trust_gauss | 2 | 64 | 10 | 3 | 61 | 0 | 23 |
| M7 | rdesign_trust_gauss | 3 | 64 | 8 | 2 | 63 | 0 | 23 |
| M7 | rdesign_trust_gauss | 4 | 64 | 9 | 3 | 63 | 0 | 23 |
| M7 | rdesign_trust_gauss | 5 | 64 | 7 | 2 | 62 | 1 | 23 |
| M7 | rdesign_trust_gauss | 6 | 64 | 7 | 4 | 63 | 0 | 23 |
| M7 | rdesign_trust_bma | 1 | 64 | 0 | 0 | 45 | 0 | 5 |
| M7 | rdesign_trust_bma | 2 | 64 | 0 | 0 | 51 | 0 | 5 |
| M7 | rdesign_trust_bma | 3 | 64 | 1 | 0 | 57 | 0 | 5 |
| M7 | rdesign_trust_bma | 4 | 64 | 2 | 0 | 58 | 0 | 5 |
| M7 | rdesign_trust_bma | 5 | 64 | 0 | 0 | 58 | 0 | 5 |
| M7 | rdesign_trust_bma | 6 | 64 | 3 | 0 | 58 | 1 | 5 |
| PC | rdesign | 1 | 64 | 0 | 0 | 61 | 0 | 0 |
| PC | rdesign | 2 | 64 | 0 | 0 | 58 | 0 | 0 |
| PC | rdesign | 3 | 64 | 0 | 0 | 57 | 0 | 0 |
| PC | rdesign | 4 | 64 | 0 | 0 | 59 | 0 | 0 |
| PC | rdesign | 5 | 64 | 0 | 0 | 58 | 0 | 0 |
| PC | rdesign | 6 | 64 | 0 | 0 | 51 | 0 | 0 |
| PC | rdesign_zero_offset | 1 | 64 | 0 | 0 | 63 | 0 | 0 |
| PC | rdesign_zero_offset | 2 | 64 | 0 | 0 | 62 | 0 | 0 |
| PC | rdesign_zero_offset | 3 | 64 | 0 | 0 | 61 | 0 | 0 |
| PC | rdesign_zero_offset | 4 | 64 | 0 | 0 | 63 | 0 | 0 |
| PC | rdesign_zero_offset | 5 | 64 | 0 | 0 | 59 | 0 | 0 |
| PC | rdesign_zero_offset | 6 | 64 | 0 | 0 | 61 | 0 | 0 |
| PC | rdesign_trust_gauss | 1 | 64 | 0 | 0 | 59 | 0 | 0 |
| PC | rdesign_trust_gauss | 2 | 64 | 0 | 0 | 57 | 0 | 0 |
| PC | rdesign_trust_gauss | 3 | 64 | 0 | 0 | 56 | 0 | 0 |
| PC | rdesign_trust_gauss | 4 | 64 | 0 | 0 | 50 | 0 | 0 |
| PC | rdesign_trust_gauss | 5 | 64 | 0 | 0 | 55 | 0 | 0 |
| PC | rdesign_trust_gauss | 6 | 64 | 0 | 0 | 53 | 0 | 0 |
| PC | rdesign_trust_bma | 1 | 64 | 0 | 0 | 57 | 0 | 0 |
| PC | rdesign_trust_bma | 2 | 64 | 0 | 0 | 57 | 0 | 0 |
| PC | rdesign_trust_bma | 3 | 64 | 0 | 0 | 57 | 0 | 0 |
| PC | rdesign_trust_bma | 4 | 64 | 0 | 0 | 59 | 0 | 0 |
| PC | rdesign_trust_bma | 5 | 64 | 0 | 0 | 57 | 0 | 0 |
| PC | rdesign_trust_bma | 6 | 64 | 0 | 0 | 57 | 0 | 0 |

## Bias-region shares (means over seeds and batches)

Uniform recruitment has expectation 0.25 for the pooled and per-arm shares.

| Mechanism | Arm | Pooled share | Arm-mix benchmark | Arm-0 share | Arm-1 share | M3 region share |
|---|---|---:|---:|---:|---:|---:|
| M0 | uniform | 0.243 | 0.245 | 0.245 | 0.25 |  |
| M0 | rdesign | 0.195 | 0.241 | 0.208 | 0.195 |  |
| M0 | rdesign_zero_offset | 0.401 | 0.274 | 0.333 | 0.426 |  |
| M0 | rdesign_trust_gauss | 0.257 | 0.245 | 0.25 | 0.281 |  |
| M0 | rdesign_trust_bma | 0.374 | 0.245 | 0.438 | 0.402 |  |
| M3 | uniform | 0.251 | 0.25 | 0.247 | 0.257 | 0.255 |
| M3 | rdesign | 0.221 | 0.253 | 0.234 | 0.209 | 0.218 |
| M3 | rdesign_zero_offset | 0.338 | 0.247 | 0.31 | 0.347 | 0.337 |
| M3 | rdesign_trust_gauss | 0.296 | 0.249 | 0.225 | 0.372 | 0.296 |
| M3 | rdesign_trust_bma | 0.392 | 0.246 | 0.39 | 0.426 | 0.398 |
| M7 | uniform | 0.246 | 0.243 | 0.243 | 0.251 |  |
| M7 | rdesign | 0.259 | 0.284 | 0.179 | 0.217 |  |
| M7 | rdesign_zero_offset | 0.336 | 0.297 | 0.363 | 0.344 |  |
| M7 | rdesign_trust_gauss | 0.339 | 0.308 | 0.222 | 0.327 |  |
| M7 | rdesign_trust_bma | 0.382 | 0.306 | 0.42 | 0.409 |  |
| PC | uniform | 0.242 | 0.25 | 0.242 | 0.242 |  |
| PC | rdesign | 0.393 | 0.247 | 0.388 | 0.402 |  |
| PC | rdesign_zero_offset | 0.304 | 0.248 | 0.314 | 0.305 |  |
| PC | rdesign_trust_gauss | 0.394 | 0.247 | 0.387 | 0.408 |  |
| PC | rdesign_trust_bma | 0.353 | 0.247 | 0.4 | 0.336 |  |

## Trust states (shares of fits; trust_shares.csv has every index)

| Mechanism | Arm | Fit | Index | Estimator | Quantity | Count / n |
|---|---|---|---:|---|---|---:|
| M0 | uniform | final | 64 | GaussBeta | vhat_positive | 17 / 64 |
| M0 | uniform | final | 64 | GaussBetaRaw | vhat_positive | 12 / 64 |
| M0 | uniform | final | 64 | BMA | evidence_favours_purerct | 4 / 64 |
| M0 | uniform | final | 64 | BMA | offset_only_shortfall | 4 / 64 |
| M0 | uniform | final | 128 | GaussBeta | vhat_positive | 14 / 64 |
| M0 | uniform | final | 128 | GaussBetaRaw | vhat_positive | 13 / 64 |
| M0 | uniform | final | 128 | BMA | evidence_favours_purerct | 0 / 64 |
| M0 | uniform | final | 128 | BMA | offset_only_shortfall | 11 / 64 |
| M0 | rdesign | final | 64 | GaussBeta | vhat_positive | 19 / 64 |
| M0 | rdesign | final | 64 | BMA | evidence_favours_purerct | 4 / 64 |
| M0 | rdesign | final | 64 | BMA | offset_only_shortfall | 5 / 64 |
| M0 | rdesign | final | 128 | GaussBeta | vhat_positive | 17 / 64 |
| M0 | rdesign | final | 128 | BMA | evidence_favours_purerct | 1 / 64 |
| M0 | rdesign | final | 128 | BMA | offset_only_shortfall | 6 / 64 |
| M0 | rdesign_zero_offset | final | 64 | GaussBeta | vhat_positive | 17 / 64 |
| M0 | rdesign_zero_offset | final | 64 | BMA | evidence_favours_purerct | 3 / 64 |
| M0 | rdesign_zero_offset | final | 64 | BMA | offset_only_shortfall | 7 / 64 |
| M0 | rdesign_zero_offset | final | 128 | GaussBeta | vhat_positive | 21 / 64 |
| M0 | rdesign_zero_offset | final | 128 | BMA | evidence_favours_purerct | 2 / 64 |
| M0 | rdesign_zero_offset | final | 128 | BMA | offset_only_shortfall | 6 / 64 |
| M0 | rdesign_trust_gauss | final | 64 | GaussBeta | vhat_positive | 23 / 64 |
| M0 | rdesign_trust_gauss | final | 64 | BMA | evidence_favours_purerct | 3 / 64 |
| M0 | rdesign_trust_gauss | final | 64 | BMA | offset_only_shortfall | 5 / 64 |
| M0 | rdesign_trust_gauss | final | 128 | GaussBeta | vhat_positive | 11 / 64 |
| M0 | rdesign_trust_gauss | final | 128 | BMA | evidence_favours_purerct | 0 / 64 |
| M0 | rdesign_trust_gauss | final | 128 | BMA | offset_only_shortfall | 9 / 64 |
| M0 | rdesign_trust_bma | final | 64 | GaussBeta | vhat_positive | 18 / 64 |
| M0 | rdesign_trust_bma | final | 64 | BMA | evidence_favours_purerct | 1 / 64 |
| M0 | rdesign_trust_bma | final | 64 | BMA | offset_only_shortfall | 7 / 64 |
| M0 | rdesign_trust_bma | final | 128 | GaussBeta | vhat_positive | 18 / 64 |
| M0 | rdesign_trust_bma | final | 128 | BMA | evidence_favours_purerct | 0 / 64 |
| M0 | rdesign_trust_bma | final | 128 | BMA | offset_only_shortfall | 5 / 64 |
| M0 | rdesign_trust_gauss | acquisition_before_budget | 64 | GaussBeta | vhat_positive_any | 20 / 64 |
| M0 | rdesign_trust_gauss | acquisition_before_budget | 128 | GaussBeta | vhat_positive_any | 37 / 64 |
| M3 | uniform | final | 64 | GaussBeta | vhat_positive | 36 / 64 |
| M3 | uniform | final | 64 | GaussBetaRaw | vhat_positive | 37 / 64 |
| M3 | uniform | final | 64 | BMA | evidence_favours_purerct | 20 / 64 |
| M3 | uniform | final | 64 | BMA | offset_only_shortfall | 8 / 64 |
| M3 | uniform | final | 128 | GaussBeta | vhat_positive | 46 / 64 |
| M3 | uniform | final | 128 | GaussBetaRaw | vhat_positive | 43 / 64 |
| M3 | uniform | final | 128 | BMA | evidence_favours_purerct | 24 / 64 |
| M3 | uniform | final | 128 | BMA | offset_only_shortfall | 1 / 64 |
| M3 | rdesign | final | 64 | GaussBeta | vhat_positive | 32 / 64 |
| M3 | rdesign | final | 64 | BMA | evidence_favours_purerct | 18 / 64 |
| M3 | rdesign | final | 64 | BMA | offset_only_shortfall | 1 / 64 |
| M3 | rdesign | final | 128 | GaussBeta | vhat_positive | 38 / 64 |
| M3 | rdesign | final | 128 | BMA | evidence_favours_purerct | 31 / 64 |
| M3 | rdesign | final | 128 | BMA | offset_only_shortfall | 1 / 64 |
| M3 | rdesign_zero_offset | final | 64 | GaussBeta | vhat_positive | 34 / 64 |
| M3 | rdesign_zero_offset | final | 64 | BMA | evidence_favours_purerct | 23 / 64 |
| M3 | rdesign_zero_offset | final | 64 | BMA | offset_only_shortfall | 0 / 64 |
| M3 | rdesign_zero_offset | final | 128 | GaussBeta | vhat_positive | 43 / 64 |
| M3 | rdesign_zero_offset | final | 128 | BMA | evidence_favours_purerct | 24 / 64 |
| M3 | rdesign_zero_offset | final | 128 | BMA | offset_only_shortfall | 1 / 64 |
| M3 | rdesign_trust_gauss | final | 64 | GaussBeta | vhat_positive | 25 / 64 |
| M3 | rdesign_trust_gauss | final | 64 | BMA | evidence_favours_purerct | 19 / 64 |
| M3 | rdesign_trust_gauss | final | 64 | BMA | offset_only_shortfall | 1 / 64 |
| M3 | rdesign_trust_gauss | final | 128 | GaussBeta | vhat_positive | 33 / 64 |
| M3 | rdesign_trust_gauss | final | 128 | BMA | evidence_favours_purerct | 14 / 64 |
| M3 | rdesign_trust_gauss | final | 128 | BMA | offset_only_shortfall | 1 / 64 |
| M3 | rdesign_trust_bma | final | 64 | GaussBeta | vhat_positive | 32 / 64 |
| M3 | rdesign_trust_bma | final | 64 | BMA | evidence_favours_purerct | 16 / 64 |
| M3 | rdesign_trust_bma | final | 64 | BMA | offset_only_shortfall | 2 / 64 |
| M3 | rdesign_trust_bma | final | 128 | GaussBeta | vhat_positive | 33 / 64 |
| M3 | rdesign_trust_bma | final | 128 | BMA | evidence_favours_purerct | 16 / 64 |
| M3 | rdesign_trust_bma | final | 128 | BMA | offset_only_shortfall | 0 / 64 |
| M3 | rdesign_trust_gauss | acquisition_before_budget | 64 | GaussBeta | vhat_positive_any | 35 / 64 |
| M3 | rdesign_trust_gauss | acquisition_before_budget | 128 | GaussBeta | vhat_positive_any | 49 / 64 |
| M7 | uniform | final | 64 | GaussBeta | vhat_positive | 14 / 64 |
| M7 | uniform | final | 64 | GaussBetaRaw | vhat_positive | 14 / 64 |
| M7 | uniform | final | 64 | BMA | evidence_favours_purerct | 7 / 64 |
| M7 | uniform | final | 64 | BMA | offset_only_shortfall | 2 / 64 |
| M7 | uniform | final | 128 | GaussBeta | vhat_positive | 16 / 64 |
| M7 | uniform | final | 128 | GaussBetaRaw | vhat_positive | 19 / 64 |
| M7 | uniform | final | 128 | BMA | evidence_favours_purerct | 5 / 64 |
| M7 | uniform | final | 128 | BMA | offset_only_shortfall | 0 / 64 |
| M7 | rdesign | final | 64 | GaussBeta | vhat_positive | 17 / 64 |
| M7 | rdesign | final | 64 | BMA | evidence_favours_purerct | 2 / 64 |
| M7 | rdesign | final | 64 | BMA | offset_only_shortfall | 1 / 64 |
| M7 | rdesign | final | 128 | GaussBeta | vhat_positive | 22 / 64 |
| M7 | rdesign | final | 128 | BMA | evidence_favours_purerct | 3 / 64 |
| M7 | rdesign | final | 128 | BMA | offset_only_shortfall | 1 / 64 |
| M7 | rdesign_zero_offset | final | 64 | GaussBeta | vhat_positive | 16 / 64 |
| M7 | rdesign_zero_offset | final | 64 | BMA | evidence_favours_purerct | 7 / 64 |
| M7 | rdesign_zero_offset | final | 64 | BMA | offset_only_shortfall | 1 / 64 |
| M7 | rdesign_zero_offset | final | 128 | GaussBeta | vhat_positive | 17 / 64 |
| M7 | rdesign_zero_offset | final | 128 | BMA | evidence_favours_purerct | 0 / 64 |
| M7 | rdesign_zero_offset | final | 128 | BMA | offset_only_shortfall | 0 / 64 |
| M7 | rdesign_trust_gauss | final | 64 | GaussBeta | vhat_positive | 21 / 64 |
| M7 | rdesign_trust_gauss | final | 64 | BMA | evidence_favours_purerct | 5 / 64 |
| M7 | rdesign_trust_gauss | final | 64 | BMA | offset_only_shortfall | 2 / 64 |
| M7 | rdesign_trust_gauss | final | 128 | GaussBeta | vhat_positive | 21 / 64 |
| M7 | rdesign_trust_gauss | final | 128 | BMA | evidence_favours_purerct | 4 / 64 |
| M7 | rdesign_trust_gauss | final | 128 | BMA | offset_only_shortfall | 1 / 64 |
| M7 | rdesign_trust_bma | final | 64 | GaussBeta | vhat_positive | 26 / 64 |
| M7 | rdesign_trust_bma | final | 64 | BMA | evidence_favours_purerct | 1 / 64 |
| M7 | rdesign_trust_bma | final | 64 | BMA | offset_only_shortfall | 0 / 64 |
| M7 | rdesign_trust_bma | final | 128 | GaussBeta | vhat_positive | 26 / 64 |
| M7 | rdesign_trust_bma | final | 128 | BMA | evidence_favours_purerct | 1 / 64 |
| M7 | rdesign_trust_bma | final | 128 | BMA | offset_only_shortfall | 0 / 64 |
| M7 | rdesign_trust_gauss | acquisition_before_budget | 64 | GaussBeta | vhat_positive_any | 24 / 64 |
| M7 | rdesign_trust_gauss | acquisition_before_budget | 128 | GaussBeta | vhat_positive_any | 41 / 64 |
| PC | uniform | final | 64 | GaussBeta | vhat_positive | 37 / 64 |
| PC | uniform | final | 64 | GaussBetaRaw | vhat_positive | 37 / 64 |
| PC | uniform | final | 64 | BMA | evidence_favours_purerct | 20 / 64 |
| PC | uniform | final | 64 | BMA | offset_only_shortfall | 0 / 64 |
| PC | uniform | final | 128 | GaussBeta | vhat_positive | 24 / 64 |
| PC | uniform | final | 128 | GaussBetaRaw | vhat_positive | 24 / 64 |
| PC | uniform | final | 128 | BMA | evidence_favours_purerct | 4 / 64 |
| PC | uniform | final | 128 | BMA | offset_only_shortfall | 0 / 64 |
| PC | rdesign | final | 64 | GaussBeta | vhat_positive | 40 / 64 |
| PC | rdesign | final | 64 | BMA | evidence_favours_purerct | 33 / 64 |
| PC | rdesign | final | 64 | BMA | offset_only_shortfall | 0 / 64 |
| PC | rdesign | final | 128 | GaussBeta | vhat_positive | 29 / 64 |
| PC | rdesign | final | 128 | BMA | evidence_favours_purerct | 16 / 64 |
| PC | rdesign | final | 128 | BMA | offset_only_shortfall | 0 / 64 |
| PC | rdesign_zero_offset | final | 64 | GaussBeta | vhat_positive | 39 / 64 |
| PC | rdesign_zero_offset | final | 64 | BMA | evidence_favours_purerct | 16 / 64 |
| PC | rdesign_zero_offset | final | 64 | BMA | offset_only_shortfall | 0 / 64 |
| PC | rdesign_zero_offset | final | 128 | GaussBeta | vhat_positive | 34 / 64 |
| PC | rdesign_zero_offset | final | 128 | BMA | evidence_favours_purerct | 5 / 64 |
| PC | rdesign_zero_offset | final | 128 | BMA | offset_only_shortfall | 0 / 64 |
| PC | rdesign_trust_gauss | final | 64 | GaussBeta | vhat_positive | 41 / 64 |
| PC | rdesign_trust_gauss | final | 64 | BMA | evidence_favours_purerct | 31 / 64 |
| PC | rdesign_trust_gauss | final | 64 | BMA | offset_only_shortfall | 0 / 64 |
| PC | rdesign_trust_gauss | final | 128 | GaussBeta | vhat_positive | 35 / 64 |
| PC | rdesign_trust_gauss | final | 128 | BMA | evidence_favours_purerct | 24 / 64 |
| PC | rdesign_trust_gauss | final | 128 | BMA | offset_only_shortfall | 0 / 64 |
| PC | rdesign_trust_bma | final | 64 | GaussBeta | vhat_positive | 44 / 64 |
| PC | rdesign_trust_bma | final | 64 | BMA | evidence_favours_purerct | 24 / 64 |
| PC | rdesign_trust_bma | final | 64 | BMA | offset_only_shortfall | 0 / 64 |
| PC | rdesign_trust_bma | final | 128 | GaussBeta | vhat_positive | 37 / 64 |
| PC | rdesign_trust_bma | final | 128 | BMA | evidence_favours_purerct | 8 / 64 |
| PC | rdesign_trust_bma | final | 128 | BMA | offset_only_shortfall | 0 / 64 |
| PC | rdesign_trust_gauss | acquisition_before_budget | 64 | GaussBeta | vhat_positive_any | 51 / 64 |
| PC | rdesign_trust_gauss | acquisition_before_budget | 128 | GaussBeta | vhat_positive_any | 55 / 64 |

## Runtime (unit seconds)

| Mechanism | Units | Median | Max |
|---|---:|---:|---:|
| M0 | 64 | 185.2 | 369.5 |
| M3 | 64 | 177.2 | 362.2 |
| M7 | 64 | 174 | 362 |
| PC | 64 | 174 | 350.5 |

## Failures and missing fits

- none
