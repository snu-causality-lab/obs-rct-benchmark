# R-Design Stage 0: official-code model comparison and V1 admission replay

**Preflight/exploratory, not confirmatory.** [Protocol](../../docs/RDESIGN_STAGE0.md) · [analyzer summary](SUMMARY.md) · [decision](decision.json) · [admission record](replay/admission.json) · [checker report](verification.json)

The authors' R-Design code at commit [`4a65a15`](https://github.com/ErdunGAO/R-Design/tree/4a65a15d4d5a4751bb136ffd9835587ef58e1159) fit three of its models: TSR (TabPFN-2.5 offset plus a CMGP on residuals), PureRCT (the same CMGP on trial outcomes) and PureObs (the TabPFN-2.5 S-learner alone). Recruitment was uniform. The run used 64 fixture seeds (61000–61063), OBS 2,048 rows, RCT budgets 32, 64 and 128 after the shared 32-row pilot, and target CATE MSE on 2,048 scoring rows. M0, M3 and M7 are the v1 structural presets. PC is the authors' released synthetic example (CausalICM, dimension 6), enlarged to the v1 sizes. All 256 units and 1,792 fits finished; none failed.

## Primary result: TSR − PureRCT

Seed-paired mean differences in target CATE MSE (64 pairs each). The p-values use Holm within the eight conditions. "Wins" counts seeds where TSR had the lower MSE.

| Mechanism | Budget | TSR | PureRCT | PureObs | TSR − PureRCT [95% CI] | Holm p | Label | Wins |
|---|---:|---:|---:|---:|---|---:|---|---:|
| M0 no hidden confounding | 64 | 0.262 | 0.950 | 0.036 | −0.688 [−0.831, −0.545] | 2.9e-13 | better | 62 |
| M3 localized bias, clean complement | 64 | 1.136 | 0.993 | 1.416 | 0.143 [−0.035, 0.321] | 0.18 | not significant | 22 |
| M7 arm-asymmetric hidden loading | 64 | 0.343 | 0.859 | 0.195 | −0.516 [−0.651, −0.382] | 5.6e-10 | better | 58 |
| PC authors' example | 64 | 1.066 | 2.613 | 30.76 | −1.547 [−1.762, −1.332] | 1.0e-20 | better | 61 |
| M0 | 128 | 0.142 | 0.494 | 0.036 | −0.352 [−0.416, −0.288] | 1.9e-15 | better | 63 |
| M3 | 128 | 0.832 | 0.720 | 1.416 | 0.112 [−0.019, 0.242] | 0.18 | not significant | 26 |
| M7 | 128 | 0.230 | 0.453 | 0.195 | −0.223 [−0.304, −0.143] | 2.0e-06 | better | 52 |
| PC | 128 | 0.414 | 2.384 | 30.76 | −1.970 [−2.077, −1.863] | 2.6e-43 | better | 64 |

**Decision under the fixed rule: positive control found.** Admission passed and TSR beat PureRCT in six of the eight primary conditions. The next step is a separate trust addendum protocol with these settings as its positive control.

The three regimes differ:

- **PC.** The OBS model alone is far off (PureObs 30.8), yet its offset carries structure that the residual GP corrects: TSR beats both PureRCT and PureObs.
- **M0 and M7.** PureObs is already accurate, and the residual GP adds error. TSR beats PureRCT but is worse than PureObs (significantly so at M0 for both budgets and at M7 for budget 64; secondary families in [SUMMARY.md](SUMMARY.md)).
- **M3.** The offset is biased on a quarter of the covariate space. TSR is no better than PureRCT, with a point estimate in PureRCT's favour.

A fixed offset therefore under-borrows where OBS is clean and gains nothing where it is locally biased. Those are the two failure modes a trust-updating design would have to address.

## Admission replay (V1 line 59)

**Admission: pass.** The four admission criteria and every diagnostic hold.

- **A. The released example** (CMGP offset, top-k batch of 5, 19 adaptive rounds). Our adapter path matches the authors' loop exactly in every round: the same candidates, R-EPIG-τ scores (maximum absolute difference 0), arm choices, batch positions and rows, and the same Stage-1 cache.
- **B. The softmax branch** (batch 16, temperatures 1 and 0.5). Each batch and its arms are reproduced from the captured RNG state.
- **C. The TabPFN-2.5 offset** (diagnostic; CUDA). The replay matches in each round (score difference 0), and a Stage-1 refit is identical.
- **D1.** On a known analytic fixture, the scalar Gaussian oracle matches the scores within 7e-17 and agrees on the arms.
- **D2.** On Part A rounds 1, 10 and 19, the oracle error is at most 3e-17. The posterior covariance recomputed independently from the fitted hyperparameters matches within a relative 1.3e-14.
- **D3. The V1 settings on M3 and PC** (diagnostic):
  - setup: TabPFN-2.5 offset, the shared 32-row pilot removed from 2,016 candidates, and a separate 512-row target reference;
  - the oracle passes (error at most 9e-18), and the independent covariance matches within a relative 5.5e-15 (scores within 2.1e-13), with 32 charges.

V1 settings ([admission record](replay/admission.json), `v1_settings`):

| Setting | Verified | Evidence |
|---|---|---|
| TabPFN-2.5 offset | yes | C and D3 |
| Independent target reference | yes | D3 |
| Softmax batch sampling | yes | B |
| Shared pilot inside the authors' loop | no | The authors draw their own warm start; the shared pilot enters only through the adapter (D3). |
| Temperature | no | V1 fixes it before its main run. |

Three observations bear on how V1 runs R-Design:

1. **Temperature 1 is close to uniform sampling.** On the V1-sized D3 pools, the softmax over raw R-EPIG-τ scores is essentially uniform at temperature 1. The maximum-to-minimum probability ratio is 1.00 on M3 and 1.02 on PC, and the effective number of candidates is about 2,016 of 2,016. At temperature 0.5 it concentrates on PC (ratio 668, about 476 effective candidates).
2. **The M3 replay pool gives flat scores.** After the 32-row pilot, the residual GP's fitted signal is negligible: posterior cross-covariances are about 2e-9, against noise variances 2.0 and 2.8 (training condition number 1.39). Every candidate's R-EPIG-τ score is numerically zero and identical across all 2,016 candidates: 2.1e-13 for control and 1.6e-13 for treatment. The softmax is therefore uniform at either temperature.
3. **The arm is then set by the fitted noise.** The authors' arm rule `scores1 > scores0` compares two numerically negligible scores. They are still distinct in float64, and with the residual signal gone each depends mainly on its arm's fitted noise variance. Control's is lower (2.0 against 2.8), so on this pool the rule recommends control for every candidate, and R-Design would buy only control units in such a batch. (Corrected 2026-12-07: an earlier version of this note attributed the arm choice to rounding.)

## Checks and records

The independent checker ([`verify_rdesign_stage0.py`](../../scripts/verify_rdesign_stage0.py)) ran 6,528 checks; none failed. It does the following:

- regenerates the recruitment, scoring and reference samples from the seeds;
- recomputes every MSE from the retained predictions, and checks the authors' `compute_pehe` within 1e-5 relative on seeds 61000 and 61001 of every mechanism;
- re-derives the smoke gate, the paired tests, Holm values, labels and the decision;
- re-derives every replay round, oracle, part pass, the admission and the V1 flags from the stored arrays.

The analysis, the checker and the replay ran from commit `3c909a4`; [jobs](evidence/jobs/) · [job list](evidence/JOBS.txt) · [environment](evidence/environment-freeze-3c909a4.txt) · [checksums of the retained run files](evidence/SHA256SUMS). Prediction and covariance arrays (`.npz`) stay on GSDS with their checksums listed.

**Infrastructure failure and rerun.** The first replay and main submissions (953242, 953243) ran on two nodes where torch could not initialize CUDA ([note](evidence/infrastructure-failure-20261207.txt)). The main workers stopped at the CUDA guard before any unit. The replay wrote C and D3 as skipped; that branch exists for CPU tests. Under the protocol's infrastructure rule, those records were set aside without analysis, and both jobs were rerun with the same commit while excluding the two nodes. The rerun replay's C and D3 ran on CUDA.

## Scope

This is a preflight on fixture seeds with uniform recruitment only.

- It does not evaluate adaptive acquisition, and the comparison is not confirmatory.
- PureObs and TSR fit TabPFN-2.5 separately on the same OBS sample; their Stage-1 CATE predictions on the scoring samples agree exactly (maximum difference 0).
- The authors' `PureObs.compute_pehe` scores trial candidates rather than the target sample; all three models here are scored on one target sample.
