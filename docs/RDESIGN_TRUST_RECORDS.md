# R-Design trust addendum: record layout

This page describes every file the Step-2 harness and admission write, for the analyzer and the independent checker of [the protocol](RDESIGN_TRUST.md). It is part of the frozen plan. `OUT` is the run's output directory. JSON is written with `allow_nan=False`; a non-finite float is stored as `null`. Row numbers index the 2,048-row candidate pool.

## Files

| Path | Writer | Content |
|---|---|---|
| `OUT/admission/admission.json` | `rdesign_trust_admission.py` | admission verdicts, L1 verdicts, check records |
| `OUT/admission/arrays.npz` | same | arrays for re-deriving R0–O1 |
| `OUT/admission/l1.npz` | same | rows, arms and per-arm scores of L1's two worlds |
| `OUT/smoke/units/<mechanism>/seed-62999.json` | `rdesign_trust_run.py run --smoke` | smoke unit: status and timing only (no npz) |
| `OUT/smoke/gate_blocked.json` | `rdesign_trust_run.py decide-seeds` | written only when the smoke gate blocks |
| `OUT/seed_decision.json` | same | written once, only when the gate passes |
| `OUT/units/<mechanism>/seed-<seed>.json` | `rdesign_trust_run.py run` | main unit record |
| `OUT/units/<mechanism>/seed-<seed>.npz` | same | main unit arrays (written before the JSON, which marks completion) |

A unit is complete when its JSON exists. An infrastructure fault leaves neither file for that unit.

## Main unit JSON

```
schema        "rdesign_trust_unit_v1"
mechanism     "M0" | "M3" | "M7" | "PC"
seed          int
smoke         false
status        "complete"
mbar          float            m̄: mean of stage1_mu_obs (4,096 values) in float64
trajectories  {arm: Trajectory}          the five arms of docs/RDESIGN_TRUST.md
finals        [Final]                    one per (arm, budget): 10 entries
diagnostics   {stage1_seconds, shared_pilot_seconds, arm_seconds: {arm: s},
               tabpfn: {...}, max_gpu_memory_bytes}
data          {meta, n_obs, n_pool, n_eval, n_reference, d, pilot_rows: [32 ints],
               order_sha256, obs_sha256, pool_X_sha256, pool_arms_sha256,
               eval_X_sha256, eval_tau_sha256, reference_X_sha256}
timing        {unit_seconds}
identity      {harness: {<script>: sha256, config: sha256}, code_id, upstream,
               tabpfn_cache, versions, device, host, slurm_job, slurm_array_task}
```

`identity.harness` binds the config and these eight scripts, in every unit record and in the admission record: `rdesign_trust_run.py`, `rdesign_trust_models.py`, `rdesign_trust_admission.py`, `analyze_rdesign_trust.py`, `verify_rdesign_trust.py`, `rdesign_upstream.py`, `rdesign_stage0_run.py` and `rdesign_stage0_replay.py`.

The hashes use `rdesign_stage0_run.array_sha256` (SHA-256 over each array's dtype, shape and bytes, in order). `obs_sha256` covers (obs_X, obs_A, obs_Y) as float32; `pool_X_sha256` the float32 pool covariates; `pool_arms_sha256` the int64 pre-drawn arms; `eval_X_sha256` and `reference_X_sha256` the float64 scoring and reference covariates; `eval_tau_sha256` the float64 scoring truth.

### Trajectory

```
status               "complete" | "failed"
rows                 [int]   revealed rows in revealing order (pilot first): 128 when complete
arms                 [0|1]   the arm revealed for each row
charges              int     outcomes bought through get_trial_outcome (equals len(rows))
batches              [Batch] adaptive arms only, k = 1..6 in order; [] for uniform
failed_before_batch  int     only when failed: the batch whose acquisition fit failed
error                {type, message, traceback}  only when failed
```

The pilot is `order[:32]` of the uniform permutation with the pre-drawn arms; `uniform` then takes `order[32:128]` with their pre-drawn arms.

### Batch (adaptive arms)

```
k                 1..6
n_train           rows revealed before this batch: 32 + 16 (k − 1)
n_candidates      2048 − n_train; the candidates are the remaining rows in ascending order
shared_pilot_fit  true at k = 1 (every adaptive arm reuses the same pilot fits)
fit               {"tsr": CMGP}          rdesign, rdesign_trust_gauss, rdesign_trust_bma
                  {"zero_offset": CMGP}  rdesign_zero_offset, rdesign_trust_bma
trust             Gaussian β arm: {mbar, b, c, z2, v, beta_bar, var_beta, valid}  (centered form)
                  BMA arm: {log_likelihood: {TSR, PureRCT, OffsetOnly},
                            offset_only_noise: [σ̂²₀, σ̂²₁], weights: [w_TSR, w_PureRCT, w_OffsetOnly],
                            delta_offset_only: ℓ_TSR − ℓ_OffsetOnly, delta_purerct: ℓ_TSR − ℓ_PureRCT}
frozen_trust      k ≥ 2 only. Gaussian β arm: {v, var_beta}; BMA arm: {weights}
frozen_batch      trust arms only: {rows: [16], arms: [16]}, the batch the frozen trust state
                  would choose from the same fits (at k = 1, the actual batch)
summary           {score16, score17, n_tied16, n_near16, s0_range: [min, max],
                   s1_range: [min, max], largest_score, score_span, treated_share,
                   flat, exact_tie, single_arm, candidate_treated_share,
                   invalid_log_terms: [n₀, n₁]}
rows, arms        the 16 rows and arms chosen, in revealing order
seconds           {fit, model, score_and_reveal}
```

Definitions, with s₀ and s₁ the float64 per-arm scores of the candidates (in the npz):

- score = float32(max(s₀, s₁)); arm = 1 if s₁ > s₀ else 0;
- order = `np.lexsort((rank[candidates], -score))`, where `rank[order_perm[i]] = i` for the seed's uniform permutation; the batch is `order[:16]`, revealed in that order;
- score16 = score[order[15]], score17 = score[order[16]]; n_tied16 = #(score == score16) in float32; n_near16 = #(|float64(score) − score16| ≤ 1e-12);
- largest_score = max(max s₀, max s₁); score_span = max(score) − min(score);
- flat = score_span ≤ 1e-12 or largest_score < 1e-10; exact_tie = all scores equal; single_arm = all 16 chosen arms equal;
- treated_share = mean of the 16 chosen arms; candidate_treated_share = mean arm over all candidates;
- invalid_log_terms[t] = number of (candidate, reference) pairs whose closed-form denominator Var(yᵢ)·Var(τⱼ) − Cov(yᵢ, τⱼ)² is not positive for arm t.

`b`, `c`, `z2` (= b²/c, `null` when c is not positive and finite), `v` (v̂), `beta_bar`, `var_beta` and `valid` follow the protocol's Gaussian β section; when v̂ = 0, beta_bar = 1 and var_beta = 0.

### CMGP

The fitted hyperparameters of one GPy LCM fit, enough to rebuild the kernel:

```
log_likelihood   GPy log marginal likelihood
num_outputs      the CMGP's dim_outcome (the authors set it to the number of distinct targets)
n_train          training rows
ICM0, ICM1       {rbf_variance, rbf_lengthscale: [d], W: [[...], [...]] (rows of outputs 0 and 1),
                  kappa: [κ₀, κ₁]}
noise_variance   [σ²₀, σ²₁]
optimizer        {status, function_evaluations, f_opt}   when GPy recorded a run
```

Kernel: k((x, t), (x′, t′)) = Σ_q rbf_variance_q · exp(−½ Σ_d (x_d − x′_d)²/ℓ_{q,d}²) · B_q[t, t′] with B_q = W_q W_qᵀ + diag(κ_q). GPy factorizes A = K + diag(σ²_{tᵢ}) + 1e-8·I on the training inputs. GPy holds the training rows in its own order: control rows, then treated rows, each in revealing order. Inputs are the float32 covariates in float64.

Targets: the TSR fit uses η = float32(y − m(x, t)), computed in float32 from the float32 outcome and the Stage-1 pool prediction (`stage1_mu0_pool`/`stage1_mu1_pool`); the zero-offset and PureRCT fits use the float32 outcomes y.

### Final

```
arm, budget
estimators  {name: Estimator}
```

Names: `TSR`, `PureRCT`, `GaussBeta`, `BMA` on every arm; also `GaussBetaRaw` and `BMA_LOO` on `uniform`.

Every estimator has `status` ("ok" | "failed"); a failed one has `error` {type, message[, traceback]}. A trajectory that ended before a budget gets a final whose estimators all failed with error type `TrajectoryEnded`. Otherwise, with status ok:

| Name | Fields |
|---|---|
| TSR | `fit_seconds`, `predict_seconds`, `cmgp` (CMGP), `mse` |
| PureRCT | `fit_seconds`, `predict_seconds`, `cmgp` (CMGP of `regressor.model`), `mse` |
| GaussBeta, GaussBetaRaw | `centered` (true / false), `mbar`, `b`, `c`, `z2`, `v`, `beta_bar`, `var_beta`, `valid`, `mse` |
| BMA | `log_likelihood` {TSR, PureRCT, OffsetOnly}, `offset_only_noise` [σ̂²₀, σ̂²₁], `weights` [w_TSR, w_PureRCT, w_OffsetOnly], `mse` |
| BMA_LOO | `loo` {TSR, PureRCT, OffsetOnly}: summed leave-one-out log densities (OffsetOnly: its ℓ), `weights`, `mse` |

The trust estimators use the same budget's TSR and PureRCT fits (on a dataset holding exactly the trajectory's first `budget` rows), so the GaussBeta b and c come from the TSR fit's `cmgp`, and the BMA ℓ_TSR and ℓ_PureRCT are those two fits' log likelihoods. A failed TSR fails every estimator but PureRCT; a failed PureRCT fails BMA and BMA_LOO.

CATE predictions on the 2,048 scoring rows (all float64 arithmetic unless stated):

- TSR: τ̂ = float32(Stage-1 CATE) + float32(residual CATE) in float32 (`tau__…__TSR`);
- PureRCT: float32 (`tau__…__PureRCT`);
- GaussBeta: float64(τ̂_TSR) + (beta_bar − 1)·Δr, with Δr = r(x, 1) − r(x, 0) (`delta_r__…`); exactly float64(τ̂_TSR) when v = 0;
- BMA: w_TSR·τ̂_TSR + w_PureRCT·τ̂_PureRCT + w_OffsetOnly·τ̂_OffsetOnly (summed in that order from 0), with τ̂_OffsetOnly = `stage1_tau_eval`;
- BMA_LOO: the same with the LOO weights;
- mse = mean((float64(τ̂) − eval_tau)²).

## Main unit npz

| Key | dtype, shape | Content |
|---|---|---|
| `s0__<arm>__<k>`, `s1__<arm>__<k>` | float64 (n_candidates,) | per-arm closed-form scores at batch k, candidates in ascending row order (adaptive arms) |
| `y__<arm>` | float32 (len(rows),) | revealed outcomes in revealing order |
| `tau__<arm>__<budget>__TSR`, `…__PureRCT` | float32 (2048,) | component CATE predictions (status ok only) |
| `delta_r__<arm>__<budget>__centered` | float64 (2048,) | Δr of the centered Gaussian β (when computed) |
| `delta_r__uniform__<budget>__raw` | float64 (2048,) | Δr of the uncentered form |
| `stage1_mu0_pool`, `stage1_mu1_pool` | as TabPFN returns, (2048,) | m(x, 0), m(x, 1) on the pool (TSR's Stage-1 cache) |
| `stage1_mu_reference` | float64 (2, 512) | m on the reference rows |
| `stage1_mu_eval` | float64 (2, 2048) | m on the scoring rows |
| `stage1_tau_eval` | float32 (2048,) | Stage-1 CATE on the scoring rows (τ̂_OffsetOnly) |
| `stage1_mu_obs` | float64 (2, 2048) | m on the OBS rows (m̄ is their mean) |
| `eval_tau` | float64 (2048,) | scoring truth |

The Gaussian β basis is h = m − m̄ (centered) or h = m (uncentered), evaluated at the training rows from the pool cache, at the reference from `stage1_mu_reference` and at the scoring rows from `stage1_mu_eval`. r(x, t) = h(x, t) − K((x, t), X)A⁻¹h_train with the TSR fit's kernel.

## Smoke unit JSON

As the main record, but `mbar` and `data.eval_tau_sha256` are `null`; each trajectory keeps only `status`, `charges`, `n_batches` (and `failed_before_batch` and `error` when failed); every estimator keeps only `status`, `fit_seconds`, `predict_seconds` and `error`. No metric, trust state or array is written.

## Seed decision

`decide-seeds` reads the admission record and the four smoke records.

- `status: "incomplete"`, `missing: [...]`: a record is missing (rerun the smoke); nothing is written.
- `status: "blocked"`, `smoke_failures: [...]`, `smoke_unit_seconds`: admission failed, or a smoke trajectory or estimator failed; written to `OUT/smoke/gate_blocked.json`. Entries, mechanism by mechanism in config order: `<mechanism>:<arm>:trajectory` for each trajectory not complete, then `<mechanism>:<arm>@<budget>:<estimator>` for each estimator not ok, both in the smoke record's order; last, `admission:fail` when admission failed.
- `status: "decided"`, `rule`, `smoke_unit_seconds`, `mean_smoke_unit_seconds`, `seeds`: written once to `OUT/seed_decision.json`; seeds are 62000–62063 when the mean of the four unit times is at most 1,200 s, else 62000–62031.

## Admission JSON

```
schema           "rdesign_trust_admission_v1"
admission        "pass" | "fail"
verdicts         {mechanism: {checks: {"<check>@<n>": bool}, inconclusive: [str], pass}}
pc_inconclusive  [str]   PC's inconclusive labels (any one fails admission)
l1               {mechanism: {pass, arms: {arm: L1Arm}, error?}}
mechanisms       {mechanism: {mechanism, points: {"32": Point, "64": Point},
                               fits: {"<n>": Fit}, score_checks: {"32": {model: ScoreCheck},
                               "64": {...}}, errors: [Error], data}}
                 or {mechanism, error: Error} when the mechanism's setup (problem, Stage 1,
                 trajectory) raised
settings         {degenerate_score, rtol, g2_rtol, g2_slack, z0_rtol, p0_mean_rtol,
                  condition_limit, fixed_v, fixed_weights, v_grid, g1_block, points, models}
seconds, identity
```

`admission` is "pass" when every mechanism's verdict passes, PC has no inconclusive label and L1 passes on every mechanism.

`settings` holds the harness's constants exactly as written: `degenerate_score` 1e-08, `rtol` 1e-08, `g2_rtol` 1e-10, `g2_slack` 1e-09, `z0_rtol` 1e-10, `p0_mean_rtol` 1e-06, `condition_limit` 1000000.0, `fixed_v` 0.5, `fixed_weights` [0.5, 0.3, 0.2], `v_grid` [0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0], `g1_block` [16, 64, 256] (candidate positions, reference units, scoring rows), `points` {"32": [48], "64": [80, 96, 112]} (each full point, as a string key, with the later fits allowed for a degenerate model), `models` ["tsr", "gauss", "bma", "zero_offset", "mix_fixed"].

Error: `type`, `message`, `traceback` (Stage 0's `failure`). A method error raised inside a check, an admission fit or an L1 world is recorded and fails that item; an infrastructure fault writes no admission record. Verdict labels for errors: `setup` (the mechanism's setup raised) and `fits@<n>` (the fits at point n raised; later points are not attempted).

Fit (every point fitted, including the later fits for a degenerate model): `n`, `rows`, `arms`, `n_candidates`, `tsr` (CMGP), `zero_offset` (CMGP), `mbar`. At n = 32 the fits are the adaptive arms' shared pilot fit itself.

Point: the Fit fields and one record per check `R0`, `P0`, `G0`, `G1`, `G2`, `B0`, `B1`, `Z0`. A check that raised is `{pass: false, error: Error}`. Otherwise its fields are these (thresholds in `settings`):

- `R0`: for `tsr` (the TSR residual fit) and `zero_offset`: `first` and `second` (CMGP records of the fit and of the refit after a different global NumPy state), `same_parameters` (the used parameters below equal exactly), `same_log_likelihood`, `same_predictions` (mean and covariance bitwise on the R0 probe) and `pass` (all three); then `pass` (both). The used parameters, in this order: for ICM0 then ICM1, rbf_variance, the lengthscales, W row by row, κ; then the two noise variances. The other coregionalization rows GPy holds never enter the likelihood and are not recorded. The R0 probe is candidate positions 0–31 (in `n<n>_cand_rows` order) followed by reference units 0–31, on the float32-rounded covariates in float64. Each stored prediction is the CMGP's own `predict` on the probe (GPy's `predict` with each output's noise, `full_cov=True`): a mean of shape (128, 1) and a covariance of shape (128, 128), float64, on [candidate Y0, reference Y0, candidate Y1, reference Y1] restricted to the probe; for `tsr` it is the residual CMGP's prediction of η, without the offset.
- `P0`: `cov_sha256_direct` and `cov_sha256_predict_mus` (digests of the harness's direct joint covariance and of `predict_mus`'s), `covariance_bitwise`, `mean_max_relative_error`, `pass` (bitwise covariance and mean error ≤ `p0_mean_rtol`).
- `G0`: `tsr` {mean_sha256, cov_sha256} and, per form (`centered`, `raw`), `same_mean`, `same_cov`, `same_scores`, `same_tau`, `mean_sha256`, `cov_sha256` and `pass` (all four `same_*`); then `pass` (both forms). `same_mean` and `same_cov`: the form's joint mean and covariance at v = 0 equal TSR's bitwise (all four are float64, so each holds exactly when the form's digest equals `tsr`'s); `same_scores`: both arms' score vectors equal TSR's bitwise; `same_tau`: the form's τ̂ (float64) equals the float32 test τ̂ converted to float64, element by element. The two τ̂ arrays differ in dtype, so their digests always differ; `same_tau` compares values.
- `G1`: per form and v, an entry `<form>_fixed` (v = `fixed_v` = 0.5) and `<form>_vhat` (v = v̂): {v, condition_number, mean_relative_error, cov_relative_error, tau_relative_error, inconclusive, pass (all three errors ≤ `rtol`)}, or exactly {v: 0.0, skipped: "v_hat = 0 (G0 covers it)"} when that v is 0. Then `inconclusive` (any entry) and `pass` (every entry not skipped passes or is inconclusive). The mean and covariance are compared on G1's block (below); τ̂ on the first 256 scoring rows.
- `G2`: per form: `v_hat`, `grid` [{v, closed_form, cholesky}] over the sorted union of `v_grid` and, when v̂ > 0, {v̂/2, v̂, 2v̂}; `max_relative_gap` (largest |closed_form − cholesky| / |cholesky|), `best_minus_at_v_hat` (largest grid Cholesky value minus the value at v̂), `max_condition_number`, `inconclusive`, `pass` (gap ≤ `g2_rtol` and best − at v̂ ≤ `g2_slack`). Then `inconclusive` (either form) and `pass` (each form passes or is inconclusive). `closed_form` = ℓ_TSR − ½ log(1 + v·c) + ½ v·b²/(1 + v·c), with ℓ_TSR the GPy log likelihood; `cholesky` is the log density of η under A + v·h·hᵀ from its own Cholesky factor.
- `B0`: booleans `TSR`, `PureRCT` (one-hot weights: mean, covariance and scores bitwise that model's), `OffsetOnly_zero_scores`, `tsr_mean_is_offset_plus_residual`, `pass` (all four), and `digests` {TSR and PureRCT: {mean_sha256, cov_sha256, model_mean_sha256, model_cov_sha256}, offset_plus_residual: {rebuilt_sha256, tsr_mean_sha256}}.
- `B1`: `eta_regenerated` (η recomputed from the regenerated outcomes equals TSR's bitwise); for `TSR` (on η) and `PureRCT` (the zero-offset CMGP, on y): {gpy, independent, relative_error, condition_number, inconclusive, pass}, with `loo_relative_error` added at n = 64 and required for `pass`; `OffsetOnly` {noise_harness, noise_independent, log_likelihood_harness, log_likelihood_independent, pass}; `inconclusive` (TSR or PureRCT); `pass` (`eta_regenerated`, OffsetOnly's pass, and TSR and PureRCT each passing or inconclusive).
- `Z0`: `zero_offset` and `purerct` (CMGP records of the zero-offset CMGP and of the authors' PureRCT CMGP on the same rows), `zero_offset_cov_sha256`, `purerct_cov_sha256`, `mean_relative_error`, `cov_relative_error` (over the full joint layout), `pass` (both ≤ `z0_rtol`).
- A digest is the SHA-256 of the array's dtype string, its shape string and its C-order bytes, concatenated.
- A relative error is max |a − b| / max |b| over the arrays compared, b being the independent or reference value.

**Shared arrays.** Within a point the checks digest and store the same arrays, so these are equal exactly: digest(`n<n>_P0_mean_direct`) = G0 `tsr.mean_sha256` = B0 `digests.TSR.model_mean_sha256` = B0 `digests.offset_plus_residual.tsr_mean_sha256` (TSR's joint mean); P0 `cov_sha256_direct` = G0 `tsr.cov_sha256` = B0 `digests.TSR.model_cov_sha256` (TSR's joint covariance); digest(`n<n>_Z0_zero_offset_mean`) = B0 `digests.PureRCT.model_mean_sha256` and Z0 `zero_offset_cov_sha256` = B0 `digests.PureRCT.model_cov_sha256` (the zero-offset CMGP's joint mean and covariance); `n<n>_G0_tsr_raw<t>` and `n<n>_B0_TSR_model_raw<t>` are bitwise `O1_tsr_n<n>_raw<t>`, and `n<n>_B0_PureRCT_model_raw<t>` is bitwise `O1_zero_offset_n<n>_raw<t>`, when that model's first attempt at n is stored. These means are float64 of shape (2·(n_candidates + n_reference),) (n_reference = 512 in the study config), and these score vectors float64 of shape (n_candidates,).

**Joint layout and blocks.** Every admission covariance is of noisy outcomes (each arm's noise variance on the diagonal), on the joint layout [candidate Y0, reference Y0, candidate Y1, reference Y1]. The candidates are the rows of `n<n>_cand_rows` in that order; the reference is the 512 target-reference units in order. Covariates are the float32-rounded values in float64. A block for candidate positions P and reference units U takes, rows and columns alike, [candidate Y0 at P, reference Y0 at U, candidate Y1 at P, reference Y1 at U]. G1's and Z0's block: P = 0, …, 15 and U = 0, …, 63. B2's block: P = the mixture's checked positions (`O1_mix_fixed_n<n>_positions`) and U = all 512 units. G1's τ̂ is float64 on the float32-rounded scoring covariates: the TSR τ̂ plus (β̄ − 1)·(r(x, 1) − r(x, 0)), as the final estimator computes it, against the direct posterior's difference of the two arms' means.

**Conditioning.** The condition number recorded is that of the training matrix the recomputation factors: for G1, A + v·h·hᵀ of that form and v; for G2, the largest over the grid; for B1, the model's A; for B2, the larger of TSR's and the zero-offset CMGP's A. A check is inconclusive exactly when that number exceeds `condition_limit` (1e6). Nothing else makes a check inconclusive; R0, P0, G0, B0 and Z0 are never inconclusive.

**Verdicts.** `verdicts.<mechanism>.checks` holds, for each full point n ∈ {32, 64}:
- `<check>@<n>` for the eight point checks, equal to the check's `pass`. G1, G2 and B1 count an inconclusive part as passing, so an inconclusive check is true there, and its label `<check>@<n>` is listed in `inconclusive`.
- For each conclusive score check, `O1:<model>@<n>` (the last attempt's O1 pass) and, for `mix_fixed`, `B2@<n>` (the last attempt's `B2.pass or B2.inconclusive`; when B2 is inconclusive its label `B2@<n>` is listed). n is the point (32 or 64), not the fit the attempt used.
- `fits@<n>` = false for each recorded fits error.
- A mechanism whose setup raised has `checks` = {setup: false} and an empty `inconclusive`.

The `inconclusive` list is sorted. `pass` is true when every value in `checks` is true. A ScoreCheck is not conclusive only when its model stayed degenerate at every allowed fit; an attempt that raised is not degenerate, and a B2 inconclusive by conditioning leaves the ScoreCheck conclusive.

ScoreCheck: `attempts` (one per fit tried, in order n, then the later fits for a degenerate model) and `conclusive`. An attempt has `model`, `n`, `largest_score`, `degenerate`, and, when not degenerate, `O1` {max_abs_error, bound, arm_agreement, pass} and, for `mix_fixed`, `B2` {mean_relative_error, cov_relative_error, score_relative_error, condition_number, inconclusive, pass}. An attempt that raised has `error`, `O1` {pass: false} and, for `mix_fixed`, `B2` {pass: false, inconclusive: false}. A model that stays degenerate is labelled `O1:<model>@<n>`; for `mix_fixed` also `B2@<n>`.

- **Checked candidates.** The 16 positions (in `n<n>_cand_rows`) that the batch rule picks from the model's own scores at that fit, plus 48 drawn by `rng.choice(rest, size=min(48, len(rest)), replace=False)`, where `rest` is the other positions in ascending order and `rng` is stream 11 with spawn key (0x52445330, 11, mechanism index, n, model index), n being the fit the attempt used (32, 48, 64, 80, 96 or 112). The union is sorted.
- **O1.** With `expected` the scalar-oracle scores of the checked candidates (two columns, arms 0 and 1) and `actual` the closed-form scores at the same positions: `bound` = `rtol` · max |expected|; `max_abs_error` = max |actual − expected|; `arm_agreement` holds when, for every candidate, argmax of expected equals (actual₁ > actual₀) or |expected₀ − expected₁| ≤ bound; `pass` = max_abs_error ≤ bound and arm_agreement.

L1 per mechanism: `pass`, `arms` and `perturbation`; when its setup (problem, Stage 1 or shared pilot fit) raised, `error` instead of `perturbation`, an empty `arms` and `pass` false. `perturbation` holds the digests (`outcomes_sha256`, `eval_X_sha256`, `eval_tau_sha256`, `obs_Y_sha256`) of the four draws from `numpy.random.default_rng(SeedSequence(smoke seed, spawn_key=(0x52445330, 12, mechanism index)))`, made in this order:
1. replacement outcomes: `standard_normal((n_pool, 2)) * 10`, cast to float32 (row, arm);
2. scoring covariates: `uniform(-2, 2, size=(n_eval, d))`, float64;
3. scoring truths: `standard_normal(n_eval)`, float64;
4. OBS outcomes: `standard_normal(n_obs) * 10`, cast to float32.

L1Arm: `rows`, `arms`, `scores` (bools: bitwise equal across the two worlds), `pass` and `world_inputs`; or `{pass: false, error: {world: "real" | "perturbed", type, message, traceback}}` when a world raised, for example a sentinel, with `world_inputs` when the perturbed world was built. `world_inputs` holds the digests of what the perturbed world was built from: `outcomes_sha256` (the perturbed oracle's outcome array, (n_pool, 2) float32: the stream-12 replacement outcomes with every (row, arm) pair that the real trajectory revealed, pilot included, set back to its real float32 outcome; the oracle reveals from this array only), `eval_X_sha256`, `eval_tau_sha256` and `obs_Y_sha256` (the replacement OBS outcomes for `rdesign_zero_offset`, the real float32 OBS outcomes otherwise). The l1.npz keys name the perturbed world `world`.

Models (index = stream-11 model index): 0 `tsr`, 1 `gauss` (centered, v̂), 2 `bma` (fitted weights), 3 `zero_offset`, 4 `mix_fixed` (weights 0.5, 0.3, 0.2 over TSR, zero-offset CMGP, OffsetOnly).

### Admission arrays (`arrays.npz`)

Every key starts with `<mechanism>_`. For every point fitted (Fit), n ∈ {32, 48, 64, 80, 96, 112}:

| Key (after the prefix) | Content |
|---|---|
| `n<n>_train_rows`, `n<n>_train_arms`, `n<n>_train_y`, `n<n>_cand_rows` | the fit's training set and candidates |

For each full point n ∈ {32, 64}:

| Key (after the prefix) | Content |
|---|---|
| `n<n>_R0_<tsr\|zero_offset>_<first\|second>_<mean\|cov>` | predictions of the first fit and the refit on the R0 probe (mean (128, 1), covariance (128, 128)) |
| `n<n>_P0_mean_direct`, `n<n>_P0_mean_predict_mus` | the two joint means |
| `n<n>_G0_tsr_raw0`, `…_raw1`, `n<n>_G0_tau_tsr` | TSR's per-arm scores and the test τ̂ (0, 1, …, 7, float32) |
| `n<n>_G0_<centered\|raw>_raw0`, `…_raw1`, `…_tau` | the v = 0 form's scores and τ̂ (float64) |
| `n<n>_B0_<TSR\|PureRCT>_raw0`, `…_raw1` | scores of the one-hot mixture |
| `n<n>_B0_<TSR\|PureRCT>_model_raw0`, `…_model_raw1` | scores of that model itself |
| `n<n>_B0_OffsetOnly_raw0`, `…_raw1` | scores of the OffsetOnly-only mixture |
| `n<n>_G1_<centered\|raw>_<fixed\|vhat>_<mean_block\|cov_block\|tau>` | Gaussian β block (16 candidates, 64 references) and τ̂ on the first 256 scoring rows |
| `n<n>_G1_positions`, `n<n>_G1_reference_units`, `n<n>_G1_h_train_centered`, `n<n>_G1_h_train_raw` | G1's block and the bases in GPy order |
| `n<n>_B1_loo_<TSR\|PureRCT>` | leave-one-out log densities at n = 64, GPy order |
| `n<n>_Z0_<zero_offset\|purerct>_mean` | the two full joint means |
| `n<n>_Z0_<zero_offset\|purerct>_cov_block` | the two covariances on Z0's block |
| `stage1_mu0_pool`, `stage1_mu1_pool`, `stage1_mu_reference`, `stage1_mu_eval`, `stage1_mu_obs` | the admission trajectory's Stage-1 predictions |

For each score-check attempt (key infix `<model>_n<n>`, n the fit actually used); a degenerate attempt keeps only the scores:

| Key | Content |
|---|---|
| `O1_<model>_n<n>_raw0`, `…_raw1` | the closed-form per-arm scores of all candidates |
| `O1_<model>_n<n>_positions` | the checked candidate positions (sorted) |
| `O1_<model>_n<n>_var_y` | (64, 2) Var(y) of the checked candidates per arm |
| `O1_<model>_n<n>_cov_y_tau` | (64, 2, 512) Cov(y_i, τ_j) |
| `O1_<model>_n<n>_var_tau` | (512,) Var(τ_j) |
| `B2_mix_fixed_n<n>_mean_block` | the mixture mean on B2's block |

The oracle score of candidate i under arm t is the mean over references j of ½[log Var(τ_j) − log(Var(τ_j) − Cov(y_i, τ_j)²/Var(y_i))].

### L1 arrays (`l1.npz`)

`<mechanism>_<arm>_<real|world>_rows`, `…_arms` (the 64 rows and arms after two batches, pilot first) and `…_s0_<k>`, `…_s1_<k>` for k = 1, 2. When the perturbed world raised, only the real world's rows and arms are kept.

## Analysis outputs

The analyzer (`scripts/analyze_rdesign_trust.py --config C --run OUT --upstream U [--output OUT/analysis]`) writes the open results to `OUT/analysis/` and, while the config's `[v1] temperature_commit` is empty, the sealed results to `OUT/analysis/sealed/`, which is not opened or reported until the seal lifts. The checker (`scripts/verify_rdesign_trust.py --config C --run OUT --upstream U --upstream-tar T --code-id ID`) re-derives the files below and writes `OUT/analysis/verification.json` {pass, n_checks, n_failed, passed_by_kind, failed: [...]}. CSV floats are written with `repr` precision; an empty field is a missing value.

**Config binding.** Both tools accept a record's config hash only if it equals the SHA-256 of the config file given when `[v1] temperature_commit` is empty. When it holds a commit, the accepted hash is that of the config text with exactly that one quoted value emptied again (one substitution of `temperature_commit = "<commit>"` by `temperature_commit = ""`); a config that differs in anything else is refused. `summary.json` and `SUMMARY.md` name the commit when one is recorded.

**Sealed rows.** A row is sealed when its mechanism is M0, M3 or M7 and an arm it involves is adaptive (anything but `uniform`). Sealed rows appear only in `sealed/`; open files never hold their MSEs or anything computed from them. In a family that contains a sealed condition (Q2, S1, S2, S3, S5), the open `contrasts.csv` keeps the PC rows with `p_holm` and `label` empty and `status = holm_sealed`; `sealed/contrasts.csv` holds every row of those families with their Holm values and labels. When the seal is lifted (a temperature commit is recorded), `sealed/` is not written and every row is open.

| File | One row per | Columns |
|---|---|---|
| `scores.csv` | mechanism, seed, arm, budget, estimator | mechanism, seed, arm, budget, estimator, status, mse, error_type, v, beta_bar, w_tsr, w_purerct, w_offset_only |
| `cells.csv` | mechanism, arm, estimator, budget | mechanism, arm, estimator, budget, n_expected, n_ok, n_failed, n_missing, mean_mse, sd_mse, median_mse, q25_mse, q75_mse |
| `contrasts.csv` | family condition | family, alternative, reference, mechanism, budget, n_expected, n_pairs, mean_alternative, mean_reference, mean_diff, relative_diff, sd_diff, ci_low, ci_high, t, df, p_raw, p_holm, status, label, cc_n_pairs, cc_mean_diff, cc_ci_low, cc_ci_high, cc_p_raw, adv_mean_diff, adv_ci_low, adv_ci_high, adv_p_raw, s4_ci_high_bonferroni, s4_margin, s4_no_loss |
| `batch_flags.csv` | mechanism, arm, k | mechanism, arm, k, n_batches, flat, exact_tie, single_arm, flat_only, n_seeds_with_flat_any |
| `bias_regions.csv` | mechanism, seed, arm, k | mechanism, seed, arm, k, n_bought, pooled_share, pooled_benchmark, arm0_share, arm1_share, m3_region_share |
| `summary.json`, `SUMMARY.md` | | admission status, seed set, units found, sealing state, label counts by family |
| `batches.csv` | mechanism, seed, arm, k | every adaptive batch's fit, score, flag and trust-state descriptors (no MSE) |
| `final_fits.csv` | mechanism, seed, arm, budget, estimator | each final fit's status, timing, CMGP and trust state (no MSE) |
| `trust_shares.csv`, `frozen_overlap.csv`, `bias_region_cells.csv`, `runtime.csv` | (see the header) | descriptive summaries of the above and of the unit timings (no MSE) |
| `best_of_three.csv` | mechanism, arm, budget | per-seed best of TSR, PureRCT and PureObs: n_expected, n_complete, best_tsr, best_purerct, best_pureobs, n_tied |
| `pilot_flat_split.csv` | family condition, pilot_flat | Q2, S1 and S2 differences split by whether the shared pilot TSR fit is flat |

While sealed, `scores.csv`, `cells.csv`, `contrasts.csv`, `best_of_three.csv` and `pilot_flat_split.csv` hold only open rows, and `sealed/` holds files of the same names and columns with the sealed rows (plus its own `summary.json` and `SUMMARY.md`); the other files hold no MSE and are not split.

`SUMMARY.md` states the summary in these lines: `- Admission: **<pass|fail>**.`; `- Seeds: <count> (<first>-<last>).`; `- Units found: <found> of <expected>.`, or `- Units found: <found> of <expected>; missing: <mechanism>:<seed>, ….`; then `- **Sealed**: …` while sealed, or `- Not sealed: V1 temperature commit <commit>.` once lifted. The label counts are the table under the heading `## Label counts by family`: header `| Family | <label> | … |` with the labels sorted, then one row per family that has rows, in the order Q1, Q2, S1, S2, S3, S4, S5, S6, S6_descriptive, each cell the number of that file's `contrasts.csv` rows of the family whose label (or, when the label is empty, status) is that column's, 0 when none; these equal `label_counts` in the same directory's `summary.json`. The later sections (contrasts, interpretation, S4 margin, cell means, batch flags, bias-region shares, trust states, runtime, failures) restate rows of the CSV files and carry no counts to check.

Field conventions:

- `estimator` ∈ {TSR, PureRCT, GaussBeta, BMA, GaussBetaRaw, BMA_LOO, PureObs}; `v` and `beta_bar` are filled for the Gaussian β estimators, the three weights for BMA and BMA_LOO.
- PureObs is the Stage-1 CATE (`stage1_tau_eval`), one value per mechanism and seed: its rows in `scores.csv` and `cells.csv` have `arm` and `budget` empty and are always open.
- `alternative` and `reference` are `<estimator>@<arm>`, e.g. `GaussBeta@rdesign_trust_gauss`. The families are those of the protocol's analysis table, with conditions in the order mechanism (M0, M3, M7, PC), budget (64, 128), then the family's comparisons in table order:
  - Q1: GaussBeta@uniform − TSR@uniform; BMA@uniform − TSR@uniform.
  - Q2: GaussBeta@rdesign_trust_gauss − GaussBeta@rdesign; BMA@rdesign_trust_bma − BMA@rdesign.
  - S1: TSR@rdesign − TSR@uniform. S2: TSR@rdesign − TSR@rdesign_zero_offset.
  - S3: GaussBeta@rdesign_trust_gauss − GaussBeta@uniform; BMA@rdesign_trust_bma − BMA@uniform.
  - S4: GaussBeta@uniform − PureRCT@uniform; BMA@uniform − PureRCT@uniform.
  - S5: GaussBeta@rdesign_trust_gauss − TSR@rdesign; BMA@rdesign_trust_bma − TSR@rdesign.
  - S6: GaussBetaRaw@uniform − TSR@uniform; BMA_LOO@uniform − TSR@uniform.
  - S6_descriptive (no Holm, label `descriptive`): GaussBetaRaw@uniform − GaussBeta@uniform; BMA_LOO@uniform − BMA@uniform.
- `mean_alternative` and `mean_reference` are the two cells' means over every ok value (as `cells.csv` `mean_mse`), on every row. `mean_diff` and `sd_diff` (ddof = 1) are over the complete pairs (seeds where both values are ok), so on an untested row mean_alternative − mean_reference can differ from mean_diff. `relative_diff` = mean_diff / mean_reference whenever there is a pair. `ci_low`, `ci_high` are the two-sided 95% t interval and `t`, `df`, `p_raw` the paired two-sided t-test; `p_holm` is Holm within the family at α = 0.05, with p = 1 for untested, identical and unresolved conditions.
- Zero variance means that every complete-pair difference is bitwise equal: then `sd_diff` = 0 and no t is computed, and the status is identical or unresolved.
- Filled by status. tested: `t`, `df` = n_pairs − 1, `p_raw`, `ci_low`, `ci_high`. identical and unresolved: `df` = n_pairs − 1 (empty without a pair) and `p_raw` = 1. untested: `p_raw` = 1 and the `cc_*` and `adv_*` columns, each empty when its test cannot be computed; `t`, `df`, `ci_low` and `ci_high` stay empty.
- `cells.csv`: `sd_mse` with ddof = 1 (empty below two values); quantiles by NumPy's default linear interpolation.
- `status` ∈ {tested, untested, identical, unresolved, holm_sealed}; `label` ∈ {better, worse, negligible, inconclusive, identical, unresolved, untested, descriptive}, with the protocol's definitions and precedence. "Significant" means p_holm < 0.05. The ±5% band is ±0.05·mean_reference.
- `cc_*`: the complete-case test; `adv_*`: the adversarial imputation (each failed alternative value set to the largest ok MSE in the alternative's cell, each failed reference value to the smallest ok MSE in the reference's cell). Both are filled only for untested conditions.
- `s4_ci_high_bonferroni`: the upper bound of the two-sided Bonferroni-adjusted 95% interval over S4's 16 conditions (t quantile 1 − 0.05/32), on S4 rows that are not untested and have at least two pairs (with zero variance it equals mean_diff); `s4_margin` = 0.10 × mean_reference, on every S4 row whose PureRCT cell has an ok value; `s4_no_loss` = s4_ci_high_bonferroni < s4_margin where the bound exists, and false on every other S4 row. S4 rows only.
- `batch_flags.csv` counts adaptive-arm batches over seeds; `flat_only` counts flat batches that are neither exact ties nor single-arm; `n_seeds_with_flat_any` is the number of seeds with at least one flat batch on that arm (repeated on each k row).
- `bias_regions.csv`: e_t(x) = m(x, t) − μ_t(x) on the pool rows, with μ_t the noise-free trial-law mean. The pooled region is the 1,008 (row, arm) pairs with the largest |e| among the 4,032 pairs of the 2,016 rows left after the pilot; the per-arm region R_t is the 504 arm-t pairs with the largest |e_t|. For batch k of an arm (the 16 rows bought in that batch; `uniform` included), `pooled_share` is the fraction of bought pairs in the pooled region, `pooled_benchmark` = (1 − π)·q₀ + π·q₁ with π the batch's treated share and q_t the fraction of arm-t pairs in the pooled region among the rows still in that arm's pool just before the batch, `arm<t>_share` the fraction of the batch's arm-t purchases inside R_t (empty when there is none), and `m3_region_share` (M3 only) the fraction of bought pairs whose row lies in the preset's biased region.
