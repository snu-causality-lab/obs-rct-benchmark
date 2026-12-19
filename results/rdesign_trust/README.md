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
- **Run.** 64 fixture seeds (62000–62063): 256 units and 1,280 trajectories. Every trajectory completed, and no estimator cell has a failed or missing fit.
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

The table gives seed-paired mean differences in target CATE MSE (64 pairs each), with Holm over the 16 conditions. Relative is the difference divided by `rdesign`'s mean with the same estimator. The M0, M3 and M7 rows, and every Holm value and label, were sealed until the release of 2026-12-19 ([Seal release](#seal-release)).

| Mechanism | Budget | Comparison (estimator) | Trust arm | `rdesign` | Difference [95% CI] | Relative | Holm p | Label |
|---|---:|---|---:|---:|---|---:|---:|---|
| M0 | 64 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 0.1932 | 0.1977 | −0.0045 [−0.0491, 0.0401] | −2.3% | 1 | inconclusive |
| M0 | 64 | `rdesign_trust_bma` − `rdesign` (BMA) | 0.2706 | 0.2143 | +0.0563 [−0.0462, 0.1589] | +26.3% | 1 | inconclusive |
| M0 | 128 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 0.1222 | 0.1004 | +0.0218 [−0.0141, 0.0577] | +21.7% | 1 | inconclusive |
| M0 | 128 | `rdesign_trust_bma` − `rdesign` (BMA) | 0.06176 | 0.1070 | −0.0452 [−0.0963, 0.0058] | −42.3% | 1 | inconclusive |
| M3 | 64 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 1.331 | 1.271 | +0.0601 [−0.0946, 0.2148] | +4.7% | 1 | inconclusive |
| M3 | 64 | `rdesign_trust_bma` − `rdesign` (BMA) | 1.301 | 1.511 | −0.211 [−0.467, 0.045] | −13.9% | 1 | inconclusive |
| M3 | 128 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 0.8964 | 0.8466 | +0.0498 [−0.0947, 0.1943] | +5.9% | 1 | inconclusive |
| M3 | 128 | `rdesign_trust_bma` − `rdesign` (BMA) | 0.7405 | 0.9152 | −0.175 [−0.335, −0.014] | −19.1% | 0.46 | inconclusive |
| M7 | 64 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 0.4022 | 0.4095 | −0.0073 [−0.1070, 0.0924] | −1.8% | 1 | inconclusive |
| M7 | 64 | `rdesign_trust_bma` − `rdesign` (BMA) | 0.3944 | 0.4035 | −0.0091 [−0.1575, 0.1393] | −2.2% | 1 | inconclusive |
| M7 | 128 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 0.2201 | 0.2253 | −0.0052 [−0.0543, 0.0439] | −2.3% | 1 | inconclusive |
| M7 | 128 | `rdesign_trust_bma` − `rdesign` (BMA) | 0.2241 | 0.2219 | +0.0022 [−0.0505, 0.0550] | +1.0% | 1 | inconclusive |
| PC | 64 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 1.336 | 1.345 | −0.0090 [−0.1660, 0.1479] | −0.7% | 1 | inconclusive |
| PC | 64 | `rdesign_trust_bma` − `rdesign` (BMA) | 1.629 | 2.262 | −0.633 [−0.983, −0.283] | −28.0% | 0.0096 | **better** |
| PC | 128 | `rdesign_trust_gauss` − `rdesign` (Gaussian β) | 0.5368 | 0.5467 | −0.0099 [−0.0742, 0.0544] | −1.8% | 1 | inconclusive |
| PC | 128 | `rdesign_trust_bma` − `rdesign` (BMA) | 0.5487 | 0.7873 | −0.239 [−0.436, −0.042] | −30.3% | 0.28 | inconclusive |

**Reading under the protocol's rules** ([Interpretation](../../docs/RDESIGN_TRUST.md#analysis)):

- **Gaussian β arm: no difference detected.** All eight conditions are inconclusive. The point estimates lie between −2.3% and +21.7% of `rdesign`'s mean, and the CIs between −26% and +57%. A non-significant result is not evidence of no difference.
- **BMA arm: "better" at PC, budget 64 (−28%), and inconclusive elsewhere.**
  - The PC gain is measured with the BMA estimator, which does poorly on `rdesign` trajectories at PC: 2.262 against TSR's 1.411 at budget 64. As complete procedures (S5, below), the BMA arm with its estimator does not differ clearly from `rdesign` with TSR at PC: +0.218 [−0.048, 0.484] at budget 64 and +0.007 [−0.125, 0.140] at 128.
  - At M3 its point estimates are −13.9% and −19.1% (Holm p 1 and 0.46).
- **PC, the pass condition.** No Q2 condition is "worse", so neither arm is reported as discarding a useful offset. The BMA arm is "better" at PC, budget 64, and inconclusive at 128, where its unadjusted CI lies below zero (−0.239 [−0.436, −0.042]). The Gaussian β arm's PC results are inconclusive, so no loss is detected there. That is not evidence of no loss: its CIs reach +11% (budget 64) and +9.9% (128) of `rdesign`'s mean.
- **What a difference belongs to.** Under the protocol a Q2 difference belongs to the trust model's acquisition as a whole, not to updating alone. At batch 6, each trust arm's batch was compared with the batch it would have bought with its trust state frozen at the pilot fit. On average the Gaussian β arm agreed on 11.2–14.0 of 16 (row, arm) pairs, depending on mechanism, and the BMA arm on 1.8–8.3.
- **Flat batches** (of 384 per arm and mechanism: 64 seeds × 6 batches). At M0, M3 and M7: `rdesign` 130, 48 and 65; the Gaussian β arm 118, 30 and 48; the BMA arm 27, 3 and 6. There were none at PC or in `rdesign_zero_offset`. At those three mechanisms, differences in Q2, S1 and S2 may act through the strict arm rule in such batches.

## Adaptive acquisition against uniform, and complete procedures (S1–S3, S5; exploratory)

Each cell is the seed-paired difference relative to the reference cell's mean, with its unadjusted 95% CI on the same scale. Bold cells are Holm-significant within their family. Every other cell is inconclusive, which is never evidence of no effect. [contrasts.csv](analysis/contrasts.csv) and [SUMMARY.md](analysis/SUMMARY.md) have the absolute values.

- **S1:** `rdesign` − `uniform`, both with TSR.
- **S2:** `rdesign` − `rdesign_zero_offset`, both with TSR (the offset inside acquisition).
- **S3:** each trust arm − `uniform`, both with that arm's trust estimator.
- **S5:** each trust arm with its trust estimator − `rdesign` with TSR (complete procedures).

| Mechanism | Budget | S1 | S2 | S3, Gaussian β arm | S3, BMA arm | S5, Gaussian β | S5, BMA |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 64 | −25% [−60%, +11%] | −35% [−76%, +6%] | −23% [−59%, +12%] | −24% [−100%, +51%] | +5.1% [−21%, +31%] | +47% [−7%, +101%] |
| M0 | 128 | −2.9% [−64%, +58%] | −24% [−80%, +32%] | +18% [−45%, +81%] | −32% [−72%, +8%] | +24% [−13%, +61%] | −37% [−84%, +9%] |
| M3 | 64 | +7.6% [−8%, +23%] | +2.4% [−11%, +16%] | +13% [−8%, +35%] | −2.3% [−21%, +16%] | −7.1% [−18%, +4%] | −9.2% [−25%, +6%] |
| M3 | 128 | +18% [−2%, +37%] | +11% [−4%, +25%] | +27% [+2%, +53%] | +1.7% [−23%, +26%] | −10% [−24%, +4%] | **−26% [−41%, −11%] better** |
| M7 | 64 | +13% [−26%, +52%] | −14% [−51%, +24%] | +13% [−24%, +51%] | +2.4% [−36%, +41%] | −0.6% [−25%, +24%] | −2.5% [−39%, +34%] |
| M7 | 128 | −11% [−38%, +17%] | −17% [−46%, +11%] | −9.8% [−34%, +15%] | −20% [−47%, +7%] | +0.7% [−21%, +23%] | +2.5% [−23%, +28%] |
| PC | 64 | **+50% [+22%, +78%] worse** | −1.6% [−25%, +22%] | **+43% [+21%, +66%] worse** | +17% [−11%, +45%] | −5.4% [−17%, +6%] | +15% [−3%, +34%] |
| PC | 128 | **+35% [+13%, +57%] worse** | −1.8% [−25%, +21%] | +31% [+9%, +53%] | +28% [−1%, +58%] | −0.8% [−13%, +11%] | +1.4% [−23%, +26%] |

- **No S1 or S3 condition is "better" than uniform recruitment.** At PC the authors' acquisition was "worse": +0.469 [0.207, 0.731] at budget 64 (Holm p 0.0054) and +0.141 [0.054, 0.228] at 128 (0.014). So was the Gaussian β arm at budget 64: +0.403 [0.193, 0.614] (0.0048). The other 21 S1 and S3 conditions are inconclusive, with point estimates from −32% (S3, BMA arm, M0, 128) to +31% (S3, Gaussian β arm, PC, 128).
- **The offset inside acquisition (S2).** All eight conditions are inconclusive, and their CIs run from −80% to +32% of `rdesign_zero_offset`'s mean.
- **Complete procedures (S5).** The BMA procedure is "better" than the authors' at M3, budget 128: −0.260 [−0.412, −0.107] (Holm p 0.018). The same contrast at PC, budget 128, is inconclusive, not "worse": +0.007 [−0.125, 0.140]. Under the protocol the M3 gain can therefore count as useful trust updating, though a non-significant result at PC is not evidence of no loss. Every other S5 condition is inconclusive, and none is "worse".
- **Flat batches.** At M0, M3 and M7, `rdesign` had 130, 48 and 65 flat batches of 384, and `rdesign_zero_offset` none, so S1 and S2 differences there may act through the strict arm rule. The counts for every arm are in the Q2 reading above.
- **Where adaptive arms buy (PC).** Every adaptive arm bought more of its pairs inside the top quartile of offset error than uniform recruitment did. The pooled shares were 0.30 to 0.39, against arm-mix benchmarks of about 0.25.

**Mean target CATE MSE by recruitment arm**: `uniform`, `rdesign` and `rdesign_zero_offset` with TSR, as S1, S2 and S5 compare them, and each trust arm with its own trust estimator. S3's references (`uniform` with Gaussian β or BMA) are in the uniform-trajectory table under [Other results](#other-results), and Q2's references (`rdesign` with Gaussian β or BMA) are in the Q2 table.

| Mechanism | Budget | `uniform` (TSR) | `rdesign` (TSR) | `rdesign_zero_offset` (TSR) | `rdesign_trust_gauss` (Gaussian β) | `rdesign_trust_bma` (BMA) |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 64 | 0.2445 | 0.1839 | 0.2829 | 0.1932 | 0.2706 |
| M0 | 128 | 0.1018 | 0.0988 | 0.1301 | 0.1222 | 0.06176 |
| M3 | 64 | 1.332 | 1.433 | 1.399 | 1.331 | 1.301 |
| M3 | 128 | 0.8502 | 1.000 | 0.9025 | 0.8964 | 0.7405 |
| M7 | 64 | 0.3585 | 0.4046 | 0.4681 | 0.4022 | 0.3944 |
| M7 | 128 | 0.2443 | 0.2186 | 0.2642 | 0.2201 | 0.2241 |
| PC | 64 | 0.9422 | 1.411 | 1.434 | 1.336 | 1.629 |
| PC | 128 | 0.4003 | 0.5413 | 0.5512 | 0.5368 | 0.5487 |

## Other results

**S4: each trust estimator − PureRCT on uniform.**

- **M0, M7 and PC.** Both trust estimators are "better" than PureRCT in all 12 conditions. Each also meets the no-loss margin: the Bonferroni upper bound lies below 10% of PureRCT's mean.
- **M3.** All four conditions are inconclusive, and the margin is not met: the upper bounds are 0.18 to 0.35, against margins of 0.068 and 0.133.

**Mean target CATE MSE on uniform trajectories.** PureObs is the Stage-1 CATE: one value per mechanism and seed, the same at both budgets. [SUMMARY.md](analysis/SUMMARY.md) has the quartiles and every cell of every arm.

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

## Admission, L1 and seeds

- **Admission: pass.** It ran in the smoke job at seed 62999, on the `uniform` trajectories of PC, M3 and M7, after the pilot and after batch 2 (n = 32 and 64).
  - Every check passed on all three mechanisms at both points, with no inconclusive label. PC was therefore conclusive, as required.
  - Each mechanism had 28 checks. At each of the two points these were R0, P0, G0, G1, G2, B0, B1, Z0 and B2, and O1 for each of the four acquisition models and for B2's fixed-weight mixture.
  - [admission.json](admission/admission.json) holds the verdicts and the per-check detail. Its arrays (`arrays.npz`, `l1.npz`) stay in the run directory.
- **L1 (information flow): pass** for all four adaptive arms on all four mechanisms. The perturbed world replaced the unrevealed outcomes, the scoring sample and, for the zero-offset arm, the OBS outcomes. Sentinels that raise on any use replaced the Stage-1 objects that acquisition must not read. Rows, arms and float64 scores were still bitwise identical.
- **Seeds.** Smoke units took 137.9 s on average (M0 138, M3 135, M7 139, PC 139), far below the 1,200 s fallback threshold, so the main run used 64 seeds.
- **Main run.** Four workers shared each RTX A5000. The median unit took 174–185 s and the slowest 350–370 s. Array tasks took about 12 minutes on the `compact` node and about 24 minutes on `comfortable`.

## Checks and records

The independent checker ([`verify_rdesign_trust.py`](../../scripts/verify_rdesign_trust.py)) ran 8,848 checks on all 256 units in the sealed analysis (job 135393), and 8,835 in the release (job 139227): the same checks less the 13 that test the seal. None failed in either. It imports neither the harness nor the analyzer. It does the following:

- regenerates every pool and sample from the seeds, and rebuilds both potential outcomes with its own code (512 data checks);
- re-derives every batch's rows, arms and revealed outcomes from the stored scores under the tie rule (1,536 trajectory checks);
- rebuilds the training set of every acquisition and final fit, with its own LCM code and the stored hyperparameters (3,584 trust checks). From these it recomputes:
  - b, c, v̂ and β̄;
  - the three log likelihoods and the weights;
  - on `uniform`, the leave-one-out densities;
- rebuilds r(x, 1) − r(x, 0), every trust estimator and every MSE (2,816 estimate checks);
- recomputes the per-arm scores of 8 candidates at every batch of seeds 62000–62003 (64 score checks);
- re-derives the binding, the admission, L1, the smoke, the seed decision and the analysis; while the seal held, it also checked that sealed results went only to the sealed file.

Every check passed. Both runs also recorded the same two kinds of note:

- **Inconclusive (27).** Batch-level score comparisons in flat batches, which the protocol labels inconclusive. They sit inside 13 of the 64 score checks, and cover `rdesign` and the two trust arms at M0, M3 and M7, seeds 62000–62003. Their per-arm scores differ from the rebuilt covariance by up to a relative 5.9e-4.
- **Not re-derived (4).** The record keeps no trace of the L1 sentinels unless one raised, so it cannot show that they raise on any use. There is one such note per mechanism.

**Records.** Every study job (environment, smoke, main and analysis) ran from commit `7736966`. The seal release (job 139227) ran that commit's analyzer and checker with the config of commit `22f3b4f`, which differs from the frozen config only in `[v1] temperature_commit`. The development jobs in the job list ran before the freeze, on development seeds only. The files:

- [jobs](evidence/jobs/) · [job list](evidence/JOBS.txt) · [environment](evidence/environment-freeze-7736966.txt) · [release log](evidence/release-139227.log) · [checksums of the retained run files](evidence/SHA256SUMS)
- **Here:** the released analysis outputs, the admission JSON, the four smoke records and the seed decision. The sealed analysis's open outputs are in commit `5425e02`. The release repeats every row of them unchanged, except that the 16 PC rows of Q2, S1, S2, S3 and S5 now carry the Holm values, status and labels that were sealed there ([Seal release](#seal-release)).
- **Run directory only:** the unit records, the admission arrays (`.npz`), `batches.csv`, `final_fits.csv`, `bias_regions.csv` and the sealed analysis (`out/analysis-135393-sealed/`). SHA256SUMS lists every retained run file under its current path.
- The smoke log here omits GPy's repeated "reconstraining parameters" lines.
- The evidence copies here write the lab cluster's NFS projects directory as `<lab-projects>`. The run directory keeps the files as run, and SHA256SUMS lists the checksums of those originals.

## Seal release

Until the release of 2026-12-19, the protocol's [sequencing rule](../../docs/RDESIGN_TRUST.md#sequencing-with-v1) sealed every CATE MSE of the four adaptive arms on M0, M3 and M7, and everything computed from one:

- Q2, S1, S2, S3 and S5 there;
- the Holm values and labels of those five families, including their PC rows;
- the adaptive-arm cells and per-seed records there.

The analysis job 135393 wrote them only to `analysis/sealed/` in the lab run directory, and they were not opened or reported. V1 recorded its temperature on 2026-12-09 in commit `b70c6f7`, on V1's branch `adaptive-common-runner`. Its file `configs/rdesign_v1_temperature.toml` sets temperature 1 with raw R-EPIG scores, as Algorithm 1's reference setting, and cites Stage 0's admission commit `3581fca`, whose fixtures gave nearly uniform candidate probabilities at that temperature. On 2026-12-19, commit `22f3b4f` set `[v1] temperature_commit` to that commit, the only config value that may change after the freeze, and job 139227 released the results:

- It checked that the release snapshot's eight bound scripts are byte-identical to `7736966`'s and that its config differs from the frozen one only in that line. The checker was given the records' code id, `7736966`.
- It renamed the sealed analysis, unchanged, to `out/analysis-135393-sealed/` ([note](evidence/NOTE-seal-release.txt): job 139227, 2026-12-19 17:31:59 KST), because the analyzer refuses to lift the seal while `sealed/` exists. Its 24 files still match their checksums.
- Each released CSV row is identical to a row the sealed analysis wrote, in its open files or in `sealed/`, which held every row of the five families with their Holm values and labels. Of the CSV rows this repository published before, only the Holm values, status (`holm_sealed` to `tested`) and labels of the 16 PC rows of Q2, S1, S2, S3 and S5 changed. summary.json, SUMMARY.md and verification.json changed as the release requires: the sealing state, the release config's hash, the label counts, and 8,835 checks without the 13 seal checks.

## Scope

- **Data.** The mechanisms are synthetic and were inspected in Stage 0; fresh fixture seeds address sampling within them.
- **The trust models** are simple Bayesian baselines, not the authors' method:
  - a single global scale on the centered offset;
  - a three-model average weighted by outcome evidence.
- **Top-k.** `rdesign` and `rdesign_zero_offset` use top-k batches, so their results do not transfer to V1's softmax arms of the same names.
