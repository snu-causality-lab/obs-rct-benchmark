# R-Design trust addendum (Step 2): analysis

Protocol: docs/RDESIGN_TRUST.md; records: docs/RDESIGN_TRUST_RECORDS.md. Q1 and Q2 are the primary families; the others are exploratory. Target CATE MSE, seed-paired differences (alternative minus reference), two-sided paired t-tests, Holm at 0.05 within each family.

- Admission: **pass**.
- Seeds: 64 (62000-62063).
- Units found: 256 of 256.
- **Sealed**: V1's R-Design temperature commit is not recorded. Every CATE MSE of the four adaptive arms on M0, M3 and M7, and everything computed from one, is in sealed/ and is not reported here; Holm values and labels of Q2, S1, S2, S3, S5 are sealed (their PC rows below show status holm_sealed).

## Label counts by family

| Family | better | descriptive | holm_sealed | inconclusive | negligible | worse |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 3 | 0 | 0 | 12 | 0 | 1 |
| Q2 | 0 | 0 | 4 | 0 | 0 | 0 |
| S1 | 0 | 0 | 2 | 0 | 0 | 0 |
| S2 | 0 | 0 | 2 | 0 | 0 | 0 |
| S3 | 0 | 0 | 4 | 0 | 0 | 0 |
| S4 | 12 | 0 | 0 | 4 | 0 | 0 |
| S5 | 0 | 0 | 4 | 0 | 0 | 0 |
| S6 | 3 | 0 | 0 | 9 | 1 | 3 |
| S6_descriptive | 0 | 16 | 0 | 0 | 0 | 0 |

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
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | PC | 64 | -0.009042 [-0.166, 0.1479] | -0.00672 | 64/64 |  | holm_sealed |  |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | PC | 64 | -0.6331 [-0.9832, -0.2829] | -0.28 | 64/64 |  | holm_sealed |  |
| Q2 | GaussBeta@rdesign_trust_gauss | GaussBeta@rdesign | PC | 128 | -0.009913 [-0.07419, 0.05436] | -0.0181 | 64/64 |  | holm_sealed |  |
| Q2 | BMA@rdesign_trust_bma | BMA@rdesign | PC | 128 | -0.2386 [-0.4356, -0.04152] | -0.303 | 64/64 |  | holm_sealed |  |
| S1 | TSR@rdesign | TSR@uniform | PC | 64 | 0.4691 [0.2072, 0.731] | 0.498 | 64/64 |  | holm_sealed |  |
| S1 | TSR@rdesign | TSR@uniform | PC | 128 | 0.141 [0.05389, 0.2281] | 0.352 | 64/64 |  | holm_sealed |  |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | PC | 64 | -0.0225 [-0.3605, 0.3155] | -0.0157 | 64/64 |  | holm_sealed |  |
| S2 | TSR@rdesign | TSR@rdesign_zero_offset | PC | 128 | -0.009905 [-0.1375, 0.1177] | -0.018 | 64/64 |  | holm_sealed |  |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | PC | 64 | 0.4032 [0.1926, 0.6139] | 0.433 | 64/64 |  | holm_sealed |  |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | PC | 64 | 0.2361 [-0.1497, 0.6218] | 0.169 | 64/64 |  | holm_sealed |  |
| S3 | GaussBeta@rdesign_trust_gauss | GaussBeta@uniform | PC | 128 | 0.1282 [0.03854, 0.2178] | 0.314 | 64/64 |  | holm_sealed |  |
| S3 | BMA@rdesign_trust_bma | BMA@uniform | PC | 128 | 0.1203 [-0.006206, 0.2467] | 0.281 | 64/64 |  | holm_sealed |  |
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
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | PC | 64 | -0.07566 [-0.2385, 0.0872] | -0.0536 | 64/64 |  | holm_sealed |  |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | PC | 64 | 0.2181 [-0.04776, 0.4839] | 0.155 | 64/64 |  | holm_sealed |  |
| S5 | GaussBeta@rdesign_trust_gauss | TSR@rdesign | PC | 128 | -0.004506 [-0.06789, 0.05888] | -0.00832 | 64/64 |  | holm_sealed |  |
| S5 | BMA@rdesign_trust_bma | TSR@rdesign | PC | 128 | 0.007361 [-0.1252, 0.1399] | 0.0136 | 64/64 |  | holm_sealed |  |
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
