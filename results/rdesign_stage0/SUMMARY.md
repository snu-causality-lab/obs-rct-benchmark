# R-Design Stage 0: official-code model comparison

Preflight/exploratory, not confirmatory. Protocol: docs/RDESIGN_STAGE0.md. 64 fixture seeds (61000-61063); target CATE MSE on 2048 scoring rows; uniform recruitment.

Decision: **positive_control_found** (admission: pass).

## Mean target CATE MSE

| Mechanism | Budget | TSR | PureRCT | PureObs | TSR - PureRCT [95% CI] | Holm p | Label |
|---|---:|---:|---:|---:|---|---:|---|
| M0 | 32 | 0.6294 | 2.107 | 0.0355 | -1.477 [-1.814, -1.14] |  | descriptive |
| M3 | 32 | 1.461 | 1.954 | 1.416 | -0.493 [-0.9287, -0.05723] |  | descriptive |
| M7 | 32 | 0.5879 | 1.678 | 0.1948 | -1.09 [-1.372, -0.8076] |  | descriptive |
| PC | 32 | 2.955 | 3.478 | 30.76 | -0.5226 [-1.077, 0.03135] |  | descriptive |
| M0 | 64 | 0.2624 | 0.95 | 0.0355 | -0.6877 [-0.8307, -0.5447] | 2.9e-13 | better |
| M3 | 64 | 1.136 | 0.993 | 1.416 | 0.1431 [-0.03487, 0.3211] | 0.184 | not significant |
| M7 | 64 | 0.3427 | 0.8592 | 0.1948 | -0.5165 [-0.6512, -0.3817] | 5.63e-10 | better |
| PC | 64 | 1.066 | 2.613 | 30.76 | -1.547 [-1.762, -1.332] | 1.02e-20 | better |
| M0 | 128 | 0.1418 | 0.494 | 0.0355 | -0.3522 [-0.4164, -0.288] | 1.89e-15 | better |
| M3 | 128 | 0.832 | 0.7202 | 1.416 | 0.1118 [-0.01874, 0.2424] | 0.184 | not significant |
| M7 | 128 | 0.2295 | 0.4529 | 0.1948 | -0.2233 [-0.3042, -0.1425] | 2.03e-06 | better |
| PC | 128 | 0.4144 | 2.384 | 30.76 | -1.97 [-2.077, -1.863] | 2.57e-43 | better |

Budget 32 rows are descriptive (no Holm family).

## Secondary contrasts (own Holm families)

| Contrast | Mechanism | Budget | Mean diff | Holm p | Label |
|---|---|---:|---:|---:|---|
| TSR - PureObs | M0 | 64 | 0.2269 | 6.77e-06 | worse |
| TSR - PureObs | M3 | 64 | -0.2804 | 0.000369 | better |
| TSR - PureObs | M7 | 64 | 0.1479 | 0.011 | worse |
| TSR - PureObs | PC | 64 | -29.69 | 4.83e-95 | better |
| TSR - PureObs | M0 | 128 | 0.1063 | 0.000835 | worse |
| TSR - PureObs | M3 | 128 | -0.5844 | 1.89e-13 | better |
| TSR - PureObs | M7 | 128 | 0.03475 | 0.22 | not significant |
| TSR - PureObs | PC | 128 | -30.34 | 1.7e-99 | better |
| PureRCT - PureObs | M0 | 64 | 0.9145 | 3.86e-18 | worse |
| PureRCT - PureObs | M3 | 64 | -0.4235 | 9.6e-05 | better |
| PureRCT - PureObs | M7 | 64 | 0.6644 | 2.73e-13 | worse |
| PureRCT - PureObs | PC | 64 | -28.14 | 8.64e-93 | better |
| PureRCT - PureObs | M0 | 128 | 0.4585 | 2.72e-15 | worse |
| PureRCT - PureObs | M3 | 128 | -0.6962 | 2.01e-14 | better |
| PureRCT - PureObs | M7 | 128 | 0.2581 | 2.86e-08 | worse |
| PureRCT - PureObs | PC | 128 | -28.37 | 2.55e-93 | better |

## Descriptives

Max |PureObs - TSR Stage-1| CATE over the scoring sample (both are the same TabPFN-2.5 S-learner fit on the OBS sample), and unit time in seconds.

| Mechanism | Units | Stage-1 diff median | Stage-1 diff max | Missing | Unit s median | Unit s max |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 64 | 0 | 0 | 0 | 47.17 | 137.4 |
| M3 | 64 | 0 | 0 | 0 | 46.71 | 135 |
| M7 | 64 | 0 | 0 | 0 | 46.5 | 134.9 |
| PC | 64 | 0 | 0 | 0 | 46.6 | 130.3 |

## Failures and missing fits

- none
