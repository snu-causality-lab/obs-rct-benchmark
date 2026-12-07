# R-Design trust addendum (Step 2): trust-updating estimators and acquisition

**Fixture seeds. Q1 and Q2 are the prespecified primary families; everything else is exploratory.** [Protocol](../../docs/RDESIGN_TRUST.md) · [record layout](../../docs/RDESIGN_TRUST_RECORDS.md) · [analyzer summary](analysis/SUMMARY.md) · [admission record](admission/admission.json) · [seed decision](seed_decision.json) · [checker report](analysis/verification.json)

[Stage 0](../rdesign_stage0/README.md) ran the authors' R-Design code at commit `4a65a15` under uniform recruitment and found a positive control. A fixed TabPFN-2.5 offset helped at PC, M0 and M7. It did not help at M3, where the offset is biased on a quarter of the covariate space. This study adds two models that update their trust in the offset from the trial outcomes. Both are built on the authors' fitted TSR and CMGP objects:

- **Gaussian β** (centered): y = m̄ + β·(m − m̄) + δ + ε, with β ~ N(1, v). Each fit re-learns v by maximum marginal likelihood; at v̂ = 0 the model is exactly TSR.
- **BMA**: an average of TSR, PureRCT and OffsetOnly (the Stage-1 offset alone). Each model is weighted by its maximized marginal likelihood of the trial outcomes.
- **Secondary estimators**, on `uniform` trajectories only: the handoff's uncentered Gaussian β (β·m), and BMA weighted by leave-one-out densities (BMA-LOO).

The user chose these primary and secondary forms (decisions D1 and D2 in the protocol).

The two primary questions:

- **Q1.** On the same uniform trajectories, do the trust estimators beat TSR?
- **Q2.** With the final estimator held fixed, does acquisition driven by a trust model beat the authors' acquisition? `rdesign` is top-k R-EPIG-τ with TSR.

The design:

- **Arms.** Five: `uniform`, `rdesign`, `rdesign_zero_offset`, `rdesign_trust_gauss` and `rdesign_trust_bma`. Each buys six batches of 16 after a shared 32-row pilot.
- **Estimators.** Four, at budgets 64 and 128: TSR, PureRCT, Gaussian β and BMA.
- **Mechanisms.** PC, the authors' example, is the primary positive control; M0 and M7 are secondary ones; M3 is the fourth.
- **Run.** 64 fixture seeds (62000–62063): 256 units and 1,280 trajectories. Every trajectory completed, and no open estimator cell has a failed or missing fit.
- **Compute.** The lab's Slurm cluster (RTX A5000). The user moved Step-2 compute there before any study fit.

## Q1 (primary): trust estimator − TSR on uniform trajectories

The table gives seed-paired mean differences in target CATE MSE (64 pairs each), with Holm over the 16 conditions.

- **Relative** is the difference divided by TSR's mean.
- **W/T/L** (post hoc; not a protocol output) counts the seeds where the trust estimator's MSE was lower than, equal to or higher than TSR's. A Gaussian β tie means v̂ = 0 at the final fit; the estimator is then TSR bit for bit.

| Mechanism | Budget | TSR | Estimator | Difference [95% CI] | Relative | Holm p | Label | W/T/L |
|---|---:|---:|---|---|---:|---:|---|---|
| M0 | 64 | 0.2445 | Gaussian β | +0.0070 [−0.0006, 0.0145] | +2.8% | 0.77 | inconclusive | 6/47/11 |
| M0 | 64 | 0.2445 | BMA | +0.113 [−0.119, 0.344] | +46% | 1 | inconclusive | 49/0/15 |
| M0 | 128 | 0.1018 | Gaussian β | +0.0018 [−0.0004, 0.0041] | +1.8% | 1 | inconclusive | 2/50/12 |
| M0 | 128 | 0.1018 | BMA | −0.0111 [−0.0163, −0.0058] | −10.9% | 0.0012 | **better** | 51/0/13 |
| M3 | 64 | 1.332 | Gaussian β | −0.159 [−0.233, −0.086] | −11.9% | 8.1e-04 | **better** | 30/28/6 |
| M3 | 64 | 1.332 | BMA | −0.0004 [−0.131, 0.130] | −0.03% | 1 | inconclusive | 46/0/18 |
| M3 | 128 | 0.8502 | Gaussian β | −0.146 [−0.190, −0.102] | −17.2% | 1.2e-07 | **better** | 45/18/1 |
| M3 | 128 | 0.8502 | BMA | −0.122 [−0.210, −0.034] | −14.4% | 0.085 | inconclusive | 51/0/13 |
| M7 | 64 | 0.3585 | Gaussian β | −0.0028 [−0.0138, 0.0083] | −0.8% | 1 | inconclusive | 8/50/6 |
| M7 | 64 | 0.3585 | BMA | +0.027 [−0.037, 0.090] | +7.4% | 1 | inconclusive | 43/0/21 |
| M7 | 128 | 0.2443 | Gaussian β | −0.0003 [−0.0037, 0.0030] | −0.1% | 1 | inconclusive | 10/48/6 |
| M7 | 128 | 0.2443 | BMA | +0.036 [−0.018, 0.089] | +14.6% | 1 | inconclusive | 46/0/18 |
| PC | 64 | 0.9422 | Gaussian β | −0.0098 [−0.0404, 0.0207] | −1.0% | 1 | inconclusive | 24/27/13 |
| PC | 64 | 0.9422 | BMA | +0.451 [0.204, 0.698] | +47.9% | 0.0069 | **worse** | 38/0/26 |
| PC | 128 | 0.4003 | Gaussian β | +0.0083 [−0.0023, 0.0190] | +2.1% | 1 | inconclusive | 9/40/15 |
| PC | 128 | 0.4003 | BMA | +0.028 [−0.0125, 0.0687] | +7.0% | 1 | inconclusive | 59/1/4 |

**Reading under the protocol's rules** ([Interpretation](../../docs/RDESIGN_TRUST.md#analysis)):

- **Gaussian β: "better" at M3, which can count as useful trust updating; no loss detected at PC.**
  - It is "better" at M3 at both budgets. PC is inconclusive at both, not "worse", so under the protocol the M3 gain can count as useful trust updating.
  - A non-significant result at PC is not evidence of no loss. PC's CIs reach +2.2% (budget 64) and +4.7% (128) of TSR's mean.
  - M0 and M7 mainly check for harm. Every result there is inconclusive, with CIs between −3.8% and +5.9% of TSR's mean.
  - At M0, though (post hoc, from [scores.csv](analysis/scores.csv)), the estimator lost in more of the seeds where it activated than it won: 11 of 17 at budget 64, and 12 of 14 at 128.
- **BMA: fails the pass condition at PC, budget 64.**
  - There it is "worse" (+48%), which the protocol reports as discarding a useful offset. The protocol's forecast, from Stage-0 likelihoods and MSEs, was +0.47 to +0.61, likely "worse"; the observed +0.45 is just below that range.
  - It is "better" at M0, budget 128 (−11%), and inconclusive elsewhere, including both M3 conditions.
- **Where the BMA differences come from.** These figures are post hoc, from the per-seed weights in [scores.csv](analysis/scores.csv).
  - **PC, budget 64.** In 20 seeds the evidence favoured PureRCT (ℓ_PureRCT > ℓ_TSR, the criterion of the trust-state table below); in all 20, PureRCT's weight was above 0.5. Those seeds sum to +29.6, more than the total of +28.9. The five largest losses (2.2 to 4.1) all had PureRCT weights of at least 0.95. In 19 of the 20 seeds the evidence picked the model with the worse CATE, as the protocol's caveat expected.
  - **M0, budget 128.** In no seed did the evidence favour PureRCT. The 47 seeds where OffsetOnly held a partial weight (0.05 to 0.5) account for −0.64 of the summed −0.71. That weight shrinks τ̂ toward the Stage-1 CATE, which has the lowest MSE at M0 (PureObs 0.036).
  - **M0, budget 64.** Four seeds whose evidence favoured PureRCT add +9.3. The other 51 seeds with a partial OffsetOnly weight (0.05 to 0.5) sum to −1.9.
- **Secondary estimators (S6, exploratory).**
  - **Uncentered Gaussian β.** It tracks the centered one. It is "better" at M3 (−9.1% and −14.1%). The same contrast at PC is inconclusive at both budgets, not "worse": −0.0099 [−0.0409, 0.0210] and +0.0083 [−0.0023, 0.0190]. It is "negligible" at M7, budget 128 (−2.3%), and inconclusive elsewhere. The two forms differ by at most 3.7% of the centered cell's mean.
  - **BMA-LOO, losses.** It is "worse" at M0 (+199% at budget 64, +125% at 128) and at M7, budget 64 (+100%). Each is reported as discarding a useful offset.
  - **BMA-LOO, gains.** It is "better" at M3, budget 128 (−20.5%). The same contrast at PC, budget 128, is inconclusive, not "worse": +0.031 [−0.012, 0.073] (+7.7%).
  - **BMA-LOO at PC, budget 64.** +0.234 [0.050, 0.419] (+25%, Holm p 0.11, inconclusive).

## Q2 (primary): trust-driven acquisition − `rdesign`, estimator fixed

Q2's M0, M3 and M7 rows are sealed. So are the Holm values and labels of the whole family ([Sealed results](#sealed-results)). The PC rows, with unadjusted 95% CIs:

| Budget | Comparison (estimator) | Trust arm | `rdesign` | Difference [95% CI] | Relative |
|---:|---|---:|---:|---|---:|
| 64 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 1.336 | 1.345 | −0.009 [−0.166, 0.148] | −0.7% |
| 64 | `rdesign_trust_bma` − `rdesign` (BMA) | 1.629 | 2.262 | −0.633 [−0.983, −0.283] | −28% |
| 128 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 0.537 | 0.547 | −0.010 [−0.074, 0.054] | −1.8% |
| 128 | `rdesign_trust_bma` − `rdesign` (BMA) | 0.549 | 0.787 | −0.239 [−0.436, −0.042] | −30% |

- **No loss detected at PC.** No trust arm's unadjusted CI lies above zero. That is not evidence of no loss: the Gaussian β arm's CIs reach +11% (budget 64) and +9.9% (128) of `rdesign`'s mean, and the Holm labels stay sealed.
- **The BMA arm's gain** is measured with the BMA estimator. That estimator does poorly on `rdesign` trajectories at PC: 2.262 against TSR's 1.411 at budget 64.
- **Complete procedures (S5).** At PC, budget 64, neither trust arm with its own estimator differs clearly from `rdesign` with TSR: Gaussian β −0.08 [−0.24, 0.09], BMA +0.22 [−0.05, 0.48].
- **How much updating changed acquisition** (the frozen-trust overlap). At batch 6, each trust arm's batch was compared with the batch it would have bought with its trust state frozen at the pilot fit. On average the Gaussian β arm agreed on 11.2–14.0 of 16 (row, arm) pairs, depending on mechanism, and the BMA arm on 1.8–8.3.

**Adaptive acquisition at PC** (S1–S3; Holm sealed, unadjusted CIs):

- **S1, `rdesign` − `uniform` (TSR).** The authors' acquisition did worse than uniform recruitment: +0.469 [0.207, 0.731] at budget 64 (+50%), and +0.141 [0.054, 0.228] at 128 (+35%).
- **S3, each trust arm − `uniform` (that arm's estimator).**
  - Gaussian β arm: also above `uniform`, +0.403 [0.193, 0.614] and +0.128 [0.039, 0.218].
  - BMA arm: +0.236 and +0.120, with CIs that include zero.
- **S2, the offset inside acquisition.** No clear difference, and the intervals are wide: −0.023 [−0.361, 0.316] and −0.010 [−0.138, 0.118], about −25% to +22% of `rdesign_zero_offset`'s mean.
- **Where adaptive arms buy.** Every adaptive arm bought more of its pairs inside the top quartile of offset error than uniform recruitment did. The pooled shares were 0.30 to 0.39, against arm-mix benchmarks of about 0.25.
- **Flat batches.** No PC batch was flat in any arm, so neither the Q2 rows above nor S1–S3 here involve one. The counts at M0, M3 and M7, whose Q2, S1 and S2 rows are sealed, are under [Other open results](#other-open-results).

## Other open results

**S4: each trust estimator − PureRCT on uniform.**

- **M0, M7 and PC.** Both trust estimators are "better" than PureRCT in all 12 conditions. Each also meets the no-loss margin: the Bonferroni upper bound lies below 10% of PureRCT's mean.
- **M3.** All four conditions are inconclusive, and the margin is not met: the upper bounds are 0.18 to 0.35, against margins of 0.068 and 0.133.

**Mean target CATE MSE on uniform trajectories.** PureObs is the Stage-1 CATE: one value per mechanism and seed, the same at both budgets. [SUMMARY.md](analysis/SUMMARY.md) has the quartiles and every PC cell of every arm.

| Mechanism | Budget | PureObs | TSR | PureRCT | Gaussian β | BMA | Gaussian β, uncentered | BMA-LOO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 64 | 0.0356 | 0.2445 | 1.142 | 0.2515 | 0.3574 | 0.2453 | 0.7323 |
| M0 | 128 | 0.0356 | 0.1018 | 0.5146 | 0.1036 | 0.0907 | 0.1018 | 0.2286 |
| M3 | 64 | 1.427 | 1.332 | 1.330 | 1.173 | 1.332 | 1.211 | 1.436 |
| M3 | 128 | 1.427 | 0.8502 | 0.6841 | 0.7039 | 0.7278 | 0.7300 | 0.6759 |
| M7 | 64 | 0.1961 | 0.3585 | 0.9383 | 0.3558 | 0.3851 | 0.3475 | 0.7189 |
| M7 | 128 | 0.1961 | 0.2443 | 0.4864 | 0.2440 | 0.2799 | 0.2388 | 0.3626 |
| PC | 64 | 30.85 | 0.9422 | 2.793 | 0.9323 | 1.393 | 0.9322 | 1.176 |
| PC | 128 | 30.85 | 0.4003 | 2.302 | 0.4087 | 0.4284 | 0.4087 | 0.4311 |

**Best of TSR, PureRCT and PureObs, per seed, on uniform.**

| Mechanism | Best estimator, budget 64 | Best estimator, budget 128 |
|---|---|---|
| M0 | PureObs, 52 of 64 seeds | PureObs, 45 of 64 |
| M3 | PureRCT, 31 of 64 | PureRCT, 42 of 64 |
| M7 | PureObs, 38 of 64 | TSR, 32 of 64 |
| PC | TSR, 62 of 64 | TSR, 64 of 64 |

**Trust states at the final uniform fits** (seeds out of 64):

| Mechanism | Budget | v̂ > 0, centered | v̂ > 0, uncentered | BMA evidence favours PureRCT | TSR optimizer shortfall |
|---|---:|---:|---:|---:|---:|
| M0 | 64 | 17 | 12 | 4 | 4 |
| M0 | 128 | 14 | 13 | 0 | 11 |
| M3 | 64 | 36 | 37 | 20 | 8 |
| M3 | 128 | 46 | 43 | 24 | 1 |
| M7 | 64 | 14 | 14 | 7 | 2 |
| M7 | 128 | 16 | 19 | 5 | 0 |
| PC | 64 | 37 | 37 | 20 | 0 |
| PC | 128 | 24 | 24 | 4 | 0 |

- **Shortfall.** ℓ_TSR fell below ℓ_OffsetOnly by more than the nesting bound ε. GPy's optimum was then worse than the collapsed residual GP would be, so OffsetOnly can outweigh TSR.
- **Activation rate.** If β = 1 and the hyperparameters are fixed, v̂ > 0 in about 32% of fits, or about 20 of 64.
  - Well above that at M3 (36 and 46 of 64) and at PC, budget 64 (37).
  - Near it at PC, budget 128 (24).
  - At or below it at M0 and M7 (12–19 across both forms).
- **During acquisition.** By budget 128, the Gaussian β arm had v̂ > 0 at one or more fits in 37 (M0), 49 (M3), 41 (M7) and 55 (PC) of 64 seeds.

**Flat batches** (of 384 per arm and mechanism: 64 seeds × 6 batches).

- **At M0, M3 and M7:** `rdesign` 130, 48 and 65; the Gaussian β arm 118, 30 and 48; the BMA arm 27, 3 and 6.
- **Never:** at PC, or in `rdesign_zero_offset`.

## Admission, L1 and seeds

- **Admission: pass.** It ran in the smoke job at seed 62999, on the `uniform` trajectories of PC, M3 and M7, after the pilot and after batch 2 (n = 32 and 64).
  - Every check passed on all three mechanisms at both points, with no inconclusive label. PC was therefore conclusive, as required.
  - Each mechanism had 28 checks. At each of the two points these were R0, P0, G0, G1, G2, B0, B1, Z0 and B2, and O1 for each of the four acquisition models and for B2's fixed-weight mixture.
  - [admission.json](admission/admission.json) holds the verdicts and the per-check detail. Its arrays (`arrays.npz`, `l1.npz`) stay in the run directory.
- **L1 (information flow): pass** for all four adaptive arms on all four mechanisms. The perturbed world replaced the unrevealed outcomes, the scoring sample and, for the zero-offset arm, the OBS outcomes. Sentinels that raise on any use replaced the Stage-1 objects that acquisition must not read. Rows, arms and float64 scores were still bitwise identical.
- **Seeds.** Smoke units took 137.9 s on average (M0 138, M3 135, M7 139, PC 139), far below the 1,200 s fallback threshold, so the main run used 64 seeds.
- **Main run.** Four workers shared each RTX A5000. The median unit took 174–185 s and the slowest 350–370 s. Array tasks took about 12 minutes on the `compact` node and about 24 minutes on `comfortable`.

## Checks and records

The independent checker ([`verify_rdesign_trust.py`](../../scripts/verify_rdesign_trust.py)) ran 8,848 checks on all 256 units; none failed. It imports neither the harness nor the analyzer. It does the following:

- regenerates every pool and sample from the seeds, and rebuilds both potential outcomes with its own code (512 data checks);
- re-derives every batch's rows, arms and revealed outcomes from the stored scores under the tie rule (1,536 trajectory checks);
- rebuilds the training set of every acquisition and final fit, with its own LCM code and the stored hyperparameters (3,584 trust checks). From these it recomputes:
  - b, c, v̂ and β̄;
  - the three log likelihoods and the weights;
  - on `uniform`, the leave-one-out densities;
- rebuilds r(x, 1) − r(x, 0), every trust estimator and every MSE (2,816 estimate checks);
- recomputes the per-arm scores of 8 candidates at every batch of seeds 62000–62003 (64 score checks);
- re-derives the binding, the admission, L1, the smoke, the seed decision and the analysis, and checks that sealed results went only to the sealed file.

Every check passed. The checker also recorded two kinds of note:

- **Inconclusive (27).** Batch-level score comparisons in flat batches, which the protocol labels inconclusive. They sit inside 13 of the 64 score checks, and cover `rdesign` and the two trust arms at M0, M3 and M7, seeds 62000–62003. Their per-arm scores differ from the rebuilt covariance by up to a relative 5.9e-4.
- **Not re-derived (4).** The record keeps no trace of the L1 sentinels unless one raised, so it cannot show that they raise on any use. There is one such note per mechanism.

**Records.** Every study job (environment, smoke, main and analysis) ran from commit `7736966`. The development jobs in the job list ran before the freeze, on development seeds only. The files:

- [jobs](evidence/jobs/) · [job list](evidence/JOBS.txt) · [environment](evidence/environment-freeze-7736966.txt) · [checksums of the retained run files](evidence/SHA256SUMS)
- **Here:** the open analysis outputs, the admission JSON, the four smoke records and the seed decision.
- **Run directory only:** the unit records, the admission arrays (`.npz`), `batches.csv`, `final_fits.csv` and `bias_regions.csv`. Their checksums are in SHA256SUMS, which lists every retained run file except `out/analysis/sealed/summary.json` ([Sealed results](#sealed-results)).
- The smoke log here omits GPy's repeated "reconstraining parameters" lines.
- The evidence copies here write the lab cluster's NFS projects directory as `<lab-projects>`. The run directory keeps the files as run, and SHA256SUMS lists the checksums of those originals.

## Sealed results

V1 has not yet recorded its R-Design temperature. Under the protocol's [sequencing rule](../../docs/RDESIGN_TRUST.md#sequencing-with-v1), every CATE MSE of the four adaptive arms on M0, M3 and M7, and everything computed from one, is therefore sealed:

- Q2, S1, S2, S3 and S5 there;
- the Holm values and labels of those five families, including their PC rows;
- the adaptive-arm cells and per-seed records there.

The analyzer and the checker wrote them only to `analysis/sealed/` in the lab run directory. They have not been opened or reported, and they are not in this repository. [SHA256SUMS](evidence/SHA256SUMS) lists their checksums except that of `sealed/summary.json`. Apart from fixed fields, that file holds only label counts, so its checksum could be inverted by trying every count; the checksum stays in the run directory's list. When V1 binds the temperature, a later commit sets that one config value, and the sealed results are released together.

## Scope

- **Data.** The mechanisms are synthetic and were inspected in Stage 0; fresh fixture seeds address sampling within them.
- **The trust models** are simple Bayesian baselines, not the authors' method:
  - a single global scale on the centered offset;
  - a three-model average weighted by outcome evidence.
- **Top-k.** `rdesign` and `rdesign_zero_offset` use top-k batches, so their results do not transfer to V1's softmax arms of the same names.
- **Q2 is incomplete** until the seal lifts.
