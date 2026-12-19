# R-Design trust addendum: offsets whose trust is updated from trial outcomes

Status: plan, harness, trust-model admission, analyzer and checker fixed before the first fit (2026-12-07). Revised before the freeze after an internal review and the user's two decisions ([Decisions](#decisions)); the same day, before any Step-2 fit, the user moved Step-2 compute from GSDS to the lab's Slurm cluster ([Code and environment](#code-and-environment)). Run completed and verified on 2026-12-07: admission and L1 passed, and none of the checker's 8,848 checks failed ([results](../results/rdesign_trust/README.md)). The adaptive arms' CATE results on M0, M3 and M7 stayed sealed until 2026-12-19. V1 recorded its R-Design temperature in commit `b70c6f7` on 2026-12-09; on 2026-12-19 a commit set `[v1] temperature_commit` to it, and the frozen analyzer and checker, rerun on the same records, released the results (8,835 checks, none failed). This study follows [Stage 0](RDESIGN_STAGE0.md), which selected it ([results](../results/rdesign_stage0/README.md)). It is separate from the adaptive v1 protocol and edits no V1 file. Its [sequencing rule](#sequencing-with-v1) kept the sealed results (the adaptive arms on M0, M3 and M7) from the V1 work until V1 had bound its temperature; every PC result was open throughout, as the rule provides.

## Question

R-Design fits an observational (OBS) outcome model once and uses its predictions as a fixed offset. A Gaussian process (GP) on the randomized (RCT) residuals then supplies both the final CATE estimate and the covariance that the R-EPIG-τ acquisition scores. The offset is never re-weighted, however strongly the trial outcomes contradict it.

Stage 0 ran the authors' code under uniform recruitment:

- **PC** (the authors' example): TSR beat both PureRCT and PureObs.
- **M0 and M7**: TSR beat PureRCT. PureObs had the lowest mean MSE; its advantage over TSR was significant except at M7, budget 128.
- **M3**: OBS is biased on a quarter of the covariate space, and TSR was not different from PureRCT.

This study asks two questions at RCT budgets 64 and 128:

- **Q1 (estimator).** On the same uniform trajectories, do two trust-updating estimators have lower target CATE MSE than the fixed-offset TSR?
- **Q2 (acquisition).** With the final estimator held fixed, does acquisition driven by a trust model do better than acquisition driven by the fixed-offset TSR? A Q2 difference belongs to the trust model's acquisition as a whole: its covariance structure and its updating together.

Both trust models judge the offset by how well it explains the revealed outcomes. CATE error itself is never observed. What each model can change is limited, and the limits are stated before the run ([What the trust models can change](#what-the-trust-models-can-change)). In particular, at M0 and M7 neither model can reach the OBS-only estimator, so those conditions mainly check for harm.

The trust models are new code in this repository. They use the authors' fitted TSR and CMGP objects, the authors' `causal_epig_tau_close_form`, and the authors' arm rule. They are baselines for trust updating, not the authors' method.

## Code and environment

The software is unchanged from Stage 0: the same authors' archive at `4a65a15`, the 13 pinned files, TabPFN 6.0.5 with the pinned TabPFN-2.5 checkpoint, GPy 1.13.2, the same package pins and the same environment asserts ([Stage 0, code and environment](RDESIGN_STAGE0.md#code-and-environment)).

- **Hardware.** Stage 0 ran on GSDS, one RTX 3090 per job. This study runs on the lab's Slurm cluster, on its `24gb` nodes: RTX A5000, the same Ampere generation and compute capability 8.6.
- **Environment.** It is rebuilt there from the same wheels under the same Python 3.12.3. Its package freeze must equal Stage 0's line for line, except the path of the local pip wheel; that wheel's SHA-256 must match.
- The authors' classes keep their default settings, as in Stage 0:
  - TSR with the TabPFN-2.5 S-learner offset and the CMGP on residuals;
  - PureRCT with the CMGP;
  - PureObs with TabPFN-2.5.
- Nothing upstream is edited. The harness, the trust models and the zero-offset wrapper are new code in this repository.
- The authors' GPy CMGP fit is one deterministic optimizer run with no restarts. GPy initializes the coregionalization weights from NumPy's global random generator, but the CMGP overwrites the two rows it uses (`cmgp.py`, lines 874–883), and the other rows never enter the likelihood. A fit therefore depends only on its inputs, although it advances the global generator. The identity checks below rely on this, and admission check R0 tests it.
- As in Stage 0, the covariates are rounded to float32 once. Every model sees the rounded values, and predictions are computed in float64 on them.
- **Direct joint prediction.** For the TSR-based acquisition models, the harness calls the residual CMGP's own `predict` on the stacked candidates and reference and adds the Stage-1 predictions, as `predict_mus` does. It does not call `predict_mus`, which also draws 200 joint samples per candidate from NumPy's global generator that no score uses, and which re-predicts the reference with TabPFN at every fit. Admission check P0 confirms that the covariance is bitwise `predict_mus`'s.
- **Stage 1 alone.** Once per mechanism and seed, the harness calls the authors' `train_tsr` on a dataset that holds the OBS sample and no acquired row.
  - The authors' code then fits Stage 1 and no residual GP (`tsr.py`, lines 273–276). The harness asserts that this fit saw no trial row.
  - Every later TSR fit passes this object as `model_last`, so the authors' code reuses its Stage-1 model and cached predictions.
  - Each acquisition and final fit gets a dataset that holds only the outcomes it may use.

## Data

The data match Stage 0, extended to a two-outcome pool. For each mechanism and seed there is:

- an OBS sample of 2,048 rows;
- a candidate pool of 2,048 rows from the trial law;
- a target reference of 512 unlabeled draws from the target law, which acquisition uses;
- a scoring sample of 2,048 target-law draws with exact CATE.

**Two-outcome pool.** As in adaptive v1, both potential outcomes of every candidate are fixed before any policy runs. They share the unit's hidden variables and additive noise and use the arm-specific loadings. A policy sees only the chosen arm's outcome, and the candidate is then retired.

- **Structural presets.** The pool is Stage 0's `rct_train`.
  - The harness replays that role's random draws in order, so the outcome at each candidate's pre-drawn fair-coin arm equals `generate_structural_problem(seed).rct_train.Y` exactly, the data path Stage 0 used.
  - The other outcome uses the same hidden variables and noise with the other arm's loadings: Y(t) = μ₀(x) + t·τ(x) + β_t(x)·h + ε, plus the arm's participation loading where the preset has one.
  - Uniform recruitment therefore has exactly the Stage-0 law.
- **PC.** `CausalICMSim` stores both potential outcomes with shared noise.
  - The pre-drawn arms come from stream 2, as in Stage 0.
  - The harness never computes or holds noise-free means. For the bias diagnostic, the analyzer and the checker rerun the authors' `CausalICM_simulation` with the same NumPy seed and keep its `Y0_nf` and `Y1_nf`. They assert that this rerun's X, Y0 and Y1 equal `CausalICMSim`'s bit for bit after the class's float32 cast.

| Mechanism | Role | Stage-0 result at budgets 64 and 128 |
|---|---|---|
| PC | Primary positive control: a biased but informative offset (the authors' example, as in Stage 0) | TSR better than PureRCT and PureObs |
| M0 | Secondary positive control: no hidden confounding (v1 structural preset) | TSR better than PureRCT; PureObs lowest, significantly below TSR |
| M7 | Secondary positive control: arm-asymmetric hidden outcome loading (v1 structural preset) | TSR better than PureRCT; PureObs lowest, significantly below TSR at budget 64 only |
| M3 | Localized bias with a clean complement (v1 structural preset) | TSR not different from PureRCT |

**Bias levels.** By Stage-0 PureObs MSE, M0, M7, M3 and PC (0.036, 0.195, 1.416 and 30.8) span an ordinal range of OBS error. They also differ in geometry, and the presets contain no series that varies bias magnitude alone. No trend across levels is claimed.

**Seeds.** The main seeds are fixture seeds 62000–62063. The smoke seed is 62999, and the fallback is 62000–62031 (see Seeds and compute). Stage-0 seeds are not reused, and seeds 70000–99999 are never used. Development runs of the code use seeds 62400, 62401 and 62500 with smaller samples; their outputs are not analysed.

**Streams.** As in Stage 0, `SeedSequence(seed, spawn_key=(0x52445330, k))`. The table is bound in the config hash.

| k | Stream |
|---:|---|
| 1 | recruitment order (uniform permutation of the pool) |
| 2 | PC pre-drawn arms |
| 3 | PC scoring covariates |
| 4 | PC target reference |
| 11 | admission: checked candidates for O1 and B2 (smoke seed) |
| 12 | L1: replacement outcomes and truths (smoke seed) |
| 13 | checker: candidates for score recomputation |

Streams 11–13 take further spawn-key entries, so that every draw has its own generator: stream 11 uses (…, 11, mechanism index, n, model index), stream 12 (…, 12, mechanism index), and stream 13 (…, 13, mechanism index, seed offset, arm index, k). The mechanism index is the mechanism's position in the config (M0, M3, M7, PC); the model index is its position in (TSR, Gaussian β, BMA, zero-offset CMGP, fixed-weight mixture); the arm index is its position in the arm table below; the seed offset is seed − 62000.

The structural presets take their OBS, pool, reference and scoring samples from `generate_structural_problem(seed)`, as in Stage 0.

## Recruitment arms

All arms share one ordered pilot: the first 32 rows of the seed's uniform permutation, each with its pre-drawn fair-coin arm. All pilot outcomes count toward the budget. After the pilot, each arm buys six batches of 16, reaching 128 labels. Budget 64 is the prefix after two batches. Before each batch an adaptive arm refits its acquisition model on every outcome it has revealed. The adaptive arms reveal the same pilot, so their first batches share one pilot fit: the TSR residual fit and the zero-offset CMGP on the 32 pilot outcomes, fitted once per mechanism and seed. The candidates are the remaining pool rows in ascending row order, the layout of the authors' `ActiveLearningDataset.pool_indices`; only the tie rule and the `uniform` arm use the uniform permutation.

| Arm | Acquisition model | Rows and arms per batch |
|---|---|---|
| `uniform` | none | the next 16 rows of the uniform permutation, each with its pre-drawn fair-coin arm |
| `rdesign` | the authors' TSR: Stage-1 TabPFN-2.5 offset (fitted once on OBS and shared by all arms of a seed), CMGP refitted on the revealed residuals | see below |
| `rdesign_zero_offset` | the zero-offset CMGP (below) | see below |
| `rdesign_trust_gauss` | Gaussian β trust model (below) | see below |
| `rdesign_trust_bma` | BMA trust model (below) | see below |

**Zero-offset CMGP.** This is V1's zero-offset idea with top-k batches.

- It is the authors' `CMGP(mode="CMGP", variational=False)` with the default RBF kernel: the constructor that both TSR and PureRCT use.
- It is fitted on the revealed rows in acquisition order, with X, T and y cast to float32, as both of those classes do.
- It receives no OBS data, no Stage-1 object and no OBS prediction, as V1's access rule requires.
- Its joint prediction on the stacked remaining pool and reference is taken in float64.
- The same construction supplies BMA's PureRCT component.

**Scores, arms and batches.** For an acquisition model, the predictive covariance of the noisy outcomes is laid out as `[candidate Y0, reference Y0, candidate Y1, reference Y1]`. The candidates are the remaining pool, and the reference is the separate 512-row target sample, as verified in Stage 0's D3.

- The authors' `causal_epig_tau_close_form` in shift mode scores each candidate under each arm, in float64. It runs at temperature 1, the authors' default, which returns the raw score.
- The arm is treated when s₁ > s₀ and control otherwise: the authors' strict rule, unchanged.
- The candidate's score is max(s₀, s₁) cast to float32, as in `repig_tau`.
- The batch is the 16 highest float32 scores. Exact ties go to the row earliest in uniform-permutation order: `np.lexsort((rank, -score))[:16]`.
  - This is the authors' top-k set whenever the 16th and 17th scores differ.
  - Under ties, the authors' order depends on the NumPy build, because the default sort is not stable. This rule fixes the order for the harness, for reruns and for the checker.
  - The 16 rows are revealed in that order. Every later fit takes its training rows in revealing order, so the order is part of the trajectory.
- Each batch record stores:
  - the float64 s₀ and s₁ of every candidate, from which the float32 scores, the arms and the batch follow;
  - the 16th and 17th scores, the number of candidates tied with the 16th, and the number within 1e-12 of it;
  - the per-arm score ranges;
  - the treated share and three flags: flat (below), exact tie (all float32 scores equal) and single arm (all 16 chosen arms equal).
- Each batch also keeps the record of the acquisition fit that preceded it:
  - for every GP fitted there (the TSR residual fit; for the zero-offset and BMA arms, the zero-offset CMGP): for each of the two kernels, the RBF variance, the lengthscales, and W and κ of the two outputs used; both noise variances; the GPy log likelihood; and the optimizer status;
  - for the Gaussian β arm (centered form): m̄, b, c, z², v̂, β̄ and Var(β);
  - for the BMA arm: OffsetOnly's σ̂²₀, σ̂²₁ and ℓ, every ℓₖ and wₖ, and ℓ_TSR − ℓ_OffsetOnly and ℓ_TSR − ℓ_PureRCT;
  - for both trust arms: the rows and arms of the frozen-trust batch (see Descriptive).

**Flat batches.** A batch is flat when its float32 scores span at most 1e-12 or its largest per-arm score is below 1e-10.

- Stage 0 met this on the M3 replay pool, where the residual GP had collapsed after the pilot and every candidate had the same scores. Each score then depended mainly on its arm's fitted noise variance. Control's variance was lower (2.0 against 2.8), so the strict rule sent the whole batch to control.
- When the float32 scores are exactly tied, the tie rule picks the rows: the next 16 in uniform order. A flat batch without exact ties is still chosen by score, and its arms follow s₁ > s₀ candidate by candidate.
- Collapse looks common at M0, M3 and M7. After the pilot alone, Stage-0 TSR matched PureObs's CATE MSE within 1e-4 relative, the sign of a collapsed residual GP, in 13, 14 and 10 of 64 seeds respectively. It never did at PC.
- Flat batches are the authors' acquisition as written and stay in every analysis.

**Top-k, not softmax.** Top-k is the authors' default selection.

- A temperature-1 softmax is almost uniform on these pools: in Stage 0 the maximum-to-minimum probability ratio was 1.00–1.02.
- Any other temperature would be a new tuning choice.
- V1's `rdesign` and `rdesign_zero_offset` sample batches by softmax, so results here do not transfer to V1's arms of the same names.

**Separable estimator and acquisition.** Each final estimator below is fitted on every arm's trajectory. Changing the arm changes only which outcomes are revealed.

## Trust models

Both models use the revealed outcomes y at training inputs (xᵢ, tᵢ) and the Stage-1 offset m(x, t), the TabPFN-2.5 prediction for arm t. The residuals are η = y − m, computed in float32 as the authors' TSR does. The authors' TSR supplies, at each fit:

- K, the fitted CMGP kernel;
- A = K + D on the training inputs, where D holds the per-arm noise variances plus GPy's 1e-8 jitter;
- the TSR predictive mean (on the outcome scale: m plus the residual mean) and covariance.

### Gaussian β, with the prior scale re-learned at each fit

- **Model.** y(x, t) = m̄ + β·(m(x, t) − m̄) + δ(x, t) + ε, with β ~ N(1, v). Here δ has the authors' CMGP prior with the hyperparameters of the TSR residual fit at that batch.
  - m̄ is the mean of the Stage-1 predictions on the OBS sample over both arms: 4,096 values, averaged in float64. It is fixed once per mechanism and seed, before any trial outcome.
  - This centers the handoff's model y = β·m + δ + ε, so that β scales the offset's shape and not its level ([Decisions](#decisions), D2). The basis function is h(x, t) = m(x, t) − m̄.
  - The prior mean of y is m(x, t), as in TSR. Integrating β out adds v·h(x, t)·h(x′, t′) to the kernel.
- **Uncentered form (secondary).** The handoff's form, h = m, uses the same formulas. It is computed only as a secondary final estimator on `uniform` trajectories (see Final estimators); no arm uses it.
- **Prior scale.** With c = hᵀA⁻¹h and b = hᵀA⁻¹η over the training inputs, the log marginal likelihood of η as a function of v is −½ log(1 + v·c) − ½ (ηᵀA⁻¹η − v·b²/(1 + v·c)) + const. Its maximizer is

  v̂ = max(0, (b² − c) / c²).

  - v̂ > 0 exactly when z² = b²/c > 1.
  - If β = 1 and the hyperparameters are held fixed, b ~ N(0, c), so z² ~ χ²₁ and v̂ > 0 in about 32% of fits.
  - A single batch's β̄ ≠ 1 is therefore not by itself evidence that the offset is wrong.
  - In computation, b = hᵀα with GPy's stored α = A⁻¹η, and c uses GPy's stored Cholesky factor of A. If c is not positive and finite, v̂ = 0.
- **Posterior.** Following Rasmussen and Williams (2006, GPML), §2.7, eqs. 2.39–2.41, with one basis function h; the marginal likelihood is eq. 2.43.
  - β | y ~ N(β̄, v̂/(1 + v̂·c)), with β̄ = 1 + v̂·b/(1 + v̂·c).
  - For test inputs, let r = h* − K*ᵀA⁻¹h, with K* from the fitted kernel.
  - The predictive mean is the TSR mean plus (β̄ − 1)·r.
  - The predictive covariance is the TSR covariance plus r·rᵀ·v̂/(1 + v̂·c).
- **Estimator.** τ̂_β(x) = τ̂_TSR(x) + (β̄ − 1)·(r(x, 1) − r(x, 0)).
- **Fixed TSR is the special case v̂ = 0.** There the harness returns TSR's mean, covariance, scores and τ̂ unchanged, so they are bitwise TSR's.
- **Variant run.** With v and the CMGP hyperparameters both fixed, the posterior covariance would not depend on y.
  - `rdesign` already reacts to y through the hyperparameters that TSR re-learns by ML-II at every fit.
  - This model also re-learns v̂ from y at every fit.
  - The CMGP hyperparameters and v are not optimized jointly, because that would change the authors' fit.
- **Level dependence.** In the uncentered form, β multiplies the whole offset, so the model depends on where zero sits on the outcome scale; TSR does not.
  - Adding the same constant to every outcome and to m leaves η and τ̂_TSR unchanged, but changes c, b, v̂, β̄ and τ̂_β of the uncentered form.
  - The same shift leaves h = m − m̄ and η, and so every quantity of the centered form, unchanged.
  - The secondary comparison of the two forms on `uniform` trajectories shows how much the level mattered.

### Bayesian model averaging (BMA)

- **Models.** Three models:
  1. **TSR**: the fixed offset plus the residual CMGP.
  2. **PureRCT**: the CMGP on raw trial outcomes. For acquisition this is the zero-offset CMGP. In final fits it is the authors' PureRCT, whose internal CMGP is the same model (check Z0).
  3. **OffsetOnly**: y = m(x, t) + ε with per-arm noise variance σ̂²ₜ, the maximum-likelihood value within the CMGP's noise bounds: the mean squared residual η² in arm t, clipped to [1e-6, 1e2].
- **Weights.** wₖ ∝ exp(ℓₖ) under a uniform model prior, computed as exp(ℓₖ − maxⱼ ℓⱼ) normalized. ℓₖ is the maximized (plug-in, ML-II) log marginal likelihood of the revealed outcomes y on the raw outcome scale.
  - For TSR it is the GPy log likelihood of the residual fit; shifting by m leaves the density of y unchanged.
  - For PureRCT it is its GPy log likelihood.
  - For OffsetOnly it is Σᵢ log N(ηᵢ; 0, σ̂²_{tᵢ}), with the float32 residuals η that TSR fits.
  - The authors' CMGP does not standardize outcomes, so the three are comparable. The harness asserts this.
  - These weights measure how well each model explains the outcomes, not how accurate its CATE is (see below).
- **Estimator.** τ̂_BMA(x) = Σₖ wₖ·τ̂ₖ(x), where τ̂_OffsetOnly is the Stage-1 CATE.
- **Leave-one-out weights (secondary).** A second BMA estimator, BMA-LOO, weights the same three final fits by their closed-form leave-one-out log predictive densities (GPML §5.4.2, eqs. 5.10–5.12) instead of ℓₖ. It is computed only on `uniform` trajectories (see Final estimators); no arm uses it.
  - For a GP with fitted hyperparameters, log p(yᵢ | y₋ᵢ) = −½ log(2π σ²₍ᵢ₎) − (yᵢ − μ₍ᵢ₎)²/(2σ²₍ᵢ₎), with μ₍ᵢ₎ = yᵢ − [A⁻¹y]ᵢ/[A⁻¹]ᵢᵢ and σ²₍ᵢ₎ = 1/[A⁻¹]ᵢᵢ. TSR applies it to η; PureRCT to y.
  - The GPs keep their ML-II hyperparameters, so OffsetOnly keeps its σ̂²ₜ. It has no latent function, and its leave-one-out density equals ℓ_OffsetOnly.
  - Each outcome is scored by a model conditioned on the others, so a residual GP that the evidence admits but that does not predict held-out outcomes loses weight. The nesting bound below does not hold for these weights, so weight can move to OffsetOnly.
  - The leave-one-out density does not measure CATE accuracy either.
- **Acquisition covariance.** This is the moment-matched Gaussian of the mixture over the joint layout: mean μ̄ = Σₖ wₖ·μₖ and covariance Σₖ wₖ·(Cₖ + (μₖ − μ̄)(μₖ − μ̄)ᵀ).
  - For TSR, C is the authors' predictive covariance of noisy outcomes, as `repig_tau` receives it.
  - For the zero-offset CMGP, C is its float64 predictive covariance on the same layout.
  - For OffsetOnly, C is diag(σ̂²ₜ).
  - Every μₖ is on the outcome scale.
  - The between-model term depends on the observed outcomes, so the weights act on acquisition.
- **Caveat.** Plug-in evidence ignores the hyperparameters' own uncertainty. The weights are reported per batch.

### What the trust models can change

- **Gaussian β** rescales the centered offset along one direction and equals TSR whenever v̂ = 0. δ keeps TSR's hyperparameters, although its posterior mean changes, because it now fits η − (β̄ − 1)·h.
- **BMA can move weight freely to PureRCT, but to OffsetOnly only up to about parity with TSR.**
  - The authors' CMGP bounds every kernel parameter to [1e-3, 1e3] and the noise to [1e-6, 1e2] (`cmgp.py`, lines 693–701). OffsetOnly's σ̂²ₜ is clipped to the same noise bounds.
  - Within those bounds the residual GP can shrink to a prior variance of about 2e-6. There TSR's log likelihood equals OffsetOnly's to within ε = n·1e-6 / minₜ σ̂²ₜ nats.
  - Hence ℓ_TSR ≥ ℓ_OffsetOnly − ε, and w_OffsetOnly ≤ w_TSR·e^ε, whenever GPy's optimum is at least that good. BMA-LOO is not bound this way.
  - Since τ̂_BMA − τ̂_TSR = −w_OffsetOnly·(τ̂_TSR − τ̂_OffsetOnly) + w_PureRCT·(τ̂_PureRCT − τ̂_TSR), the OffsetOnly weight removes at most about half of TSR's residual correction, and only when ℓ_TSR − ℓ_OffsetOnly is small. The PureRCT weight moves τ̂ toward τ̂_PureRCT instead.
- **Consequence at M0 and M7.**
  - In Stage 0, TSR's extra error over PureObs there came from the residual GP. Neither model can reach PureObs. BMA's OffsetOnly weight can remove at most about half of TSR's residual correction, when ℓ_TSR − ℓ_OffsetOnly is small, which can happen before the residual GP collapses. Gaussian β changes τ̂ only through (β̄ − 1)·(r(x, 1) − r(x, 0)), which can help or hurt.
  - These conditions therefore mainly check for harm. A null result there is expected, and it is not evidence against trust updating in general.
  - BMA can also move toward PureRCT, whose Stage-0 MSE there was 2.3–27 times PureObs's. At budget 64, Stage-0 evidence favoured PureRCT, or came within 2 nats of it, in 8 (M0) and 15 (M7) of 64 seeds.
- **Outcome evidence is not CATE accuracy.** At PC, budget 64, PureRCT had the higher evidence in 23 of 64 Stage-0 seeds, although TSR had the lower CATE MSE in 61. Forecasts for BMA − TSR on uniform trajectories come from Stage-0 likelihoods and MSEs. They treat BMA as a TSR–PureRCT mixture and assume a within-seed cosine of 0 to 0.9 between the two models' error vectors, which Stage 0 did not record:
  - PC-64: +0.47 to +0.61 (t 3.9 to 5.1), likely "worse";
  - M7-64: +0.08 to +0.12 (t 2.6 to 3.3);
  - M3-64: −0.06 to −0.22 (t −1.7 to −5.4), uncertain. Averaging could improve on TSR here, although evidence picked the lower-MSE model in only 39% of seeds.
  - At budget 128, the evidence favoured TSR over PureRCT in every M0 and PC seed.

## Final estimators

Every arm's trajectory gets four estimators at budgets 64 and 128:

- fixed TSR (the authors');
- PureRCT (the authors');
- Gaussian β trust (centered);
- BMA trust.

`uniform` trajectories also get two secondary estimators at both budgets:

- Gaussian β in the handoff's uncentered form (h = m);
- BMA-LOO.

The trust estimators reuse that budget's TSR and PureRCT fits. In BMA and BMA-LOO, τ̂_TSR and τ̂_PureRCT are those two estimators' predictions. τ̂_OffsetOnly is the Stage-1 CATE. Stage 0 found it identical to the authors' PureObs fitted on the same OBS sample in every unit, so PureObs is not refitted: its descriptive MSE is the Stage-1 CATE's, one value per mechanism and seed. Each final fit uses only its prefix data. All estimators are scored by target CATE MSE on the scoring sample, as in Stage 0.

Every final fit stores what the checker needs to rebuild the trust estimators:

- the component CATE predictions on the scoring rows;
- the weights, β̄ and r(x, 1) − r(x, 0) for each Gaussian β form computed;
- the CMGP hyperparameters, as in the acquisition-fit record, with their log likelihoods, OffsetOnly's σ̂²₀ and σ̂²₁, and on `uniform` the three leave-one-out densities.

Once per mechanism and seed, the harness also stores m(x, t) on the pool, reference, scoring and OBS rows, and m̄.

## Analysis

The quantity is the seed-paired difference in target CATE MSE, alternative minus reference, also reported relative to the reference cell's mean. The tests are two-sided paired t-tests over the seeds, with Holm at 0.05 within each family.

| Family | Comparison | Conditions |
|---|---|---:|
| **Q1 (primary)** | Gaussian β − TSR and BMA − TSR, both on `uniform` trajectories | 2 × 4 mechanisms × 2 budgets = 16 |
| **Q2 (primary)** | `rdesign_trust_gauss` − `rdesign` with the Gaussian β estimator; `rdesign_trust_bma` − `rdesign` with the BMA estimator | 16 |
| S1 | `rdesign` − `uniform` with TSR (the authors' acquisition at small budgets) | 8 |
| S2 | `rdesign` − `rdesign_zero_offset` with TSR (the offset inside acquisition) | 8 |
| S3 | each trust arm − `uniform`, both with that arm's trust estimator (trust acquisition against uniform, estimator fixed) | 16 |
| S4 | each trust estimator − PureRCT on `uniform` (difference from RCT-only) | 16 |
| S5 | each trust arm with its trust estimator − `rdesign` with TSR (complete procedures) | 16 |
| S6 | uncentered Gaussian β − TSR and BMA-LOO − TSR, both on `uniform` (the secondary estimators) | 16 |

Next to S6 the report gives, descriptively, uncentered − centered Gaussian β and BMA-LOO − BMA on `uniform`, with the per-fit trust states of all four.

**Labels.**

- "better" and "worse": Holm-significant, negative or positive, with the 95% CI not inside ±5% of the reference cell's mean MSE.
- "negligible": Holm-significant, with the 95% CI inside ±5% of the reference cell's mean MSE, the smallest effect of interest.
- "inconclusive": not significant. It is reported with its 95% CI and never read as evidence of no effect.
- "identical (no activation)": every paired difference is exactly zero because v̂ = 0 at every relevant fit. For Q1 and S6 the relevant fit is the final fit at that budget on `uniform`, in the form compared. For Q2 the relevant fits are the `rdesign_trust_gauss` acquisition fits before that budget, and for S5 those fits plus the final fit. The condition stays in Holm with p = 1.
- "unresolved": zero paired variance for any other reason (p = 1).
- "untested": the condition has a missing or failed pair. It stays in Holm with p = 1.
- Precedence, highest first: untested, identical, unresolved, negligible, better or worse, inconclusive.

**S4 no-loss margin.** "No loss relative to RCT-only" is concluded for an S4 condition only when the upper bound of its Bonferroni-adjusted 95% CI (over S4's 16 conditions) lies below 10% of PureRCT's mean MSE in that cell.

**Precision.** For a paired t-test with 80% power at Holm's first step (α = 0.05/16), the minimum detectable effect (MDE) is about 0.49·sd_diff with 64 seeds and 0.72·sd_diff with 32 (×1.47). Stage-0 proxies give these forecasts:

- **BMA − TSR (Q1).** With the evidence-selection proxy, sd_diff at budget 64 is 0.13, 0.31, 0.45 and 1.07 (M0, M3, M7, PC). The MDE is then about 0.06, 0.15, 0.22 and 0.53, or 24%, 14%, 64% and 49% of TSR's mean MSE.
- **Gaussian β − TSR (Q1).** Stage 0 offers no proxy, because it never computed v̂. The differences are zero-inflated (v̂ = 0 in about 68% of fits when the offset is right), which makes the paired t-test conservative. No MDE is forecast.
- **Q2.** Assuming a within-seed correlation of 0.5 between trajectories, TSR's per-seed spread gives an MDE of about 0.17, 0.24, 0.20 and 0.30 at budget 64, and 0.11, 0.20, 0.11 and 0.12 at budget 128.

**Failed pairs.** For an "untested" condition the report adds two sensitivity analyses, which do not change its label:

- the complete-case paired test;
- an adversarial imputation that sets each failed alternative value to the largest MSE seen in the alternative's cell, and each failed reference value to the smallest MSE seen in the reference's cell. The alternative is the side named first in the family table.

**Descriptive.**

- every estimator × arm cell: means, quartiles and failures;
- the per-seed best of TSR, PureRCT and PureObs;
- the trust state per batch and per final fit:
  - Gaussian β: v̂, z², β̄ and its variance, b and c;
  - BMA: wₖ, ℓₖ, Δ_OffsetOnly = ℓ_TSR − ℓ_OffsetOnly and Δ_PureRCT = ℓ_TSR − ℓ_PureRCT;
  - shares of seeds with v̂ > 0 (final fit, and any acquisition fit for Q2) and of seeds whose evidence favours PureRCT;
  - fits with Δ_OffsetOnly < −ε (an optimizer shortfall), and TSR fits with a kernel parameter at its lower bound (within relative 1e-3 of 1e-3);
- per arm and batch: the treated share, the three flags, the ties and near-ties at the 16th score, the per-arm score ranges and the acquisition model's fitted noise variances;
- counts of flat, exact-tie and single-arm batches by mechanism, arm and batch index; the number of flat batches with neither of the other two flags; and the number of seeds with at least one flat batch;
- Q2, S1 and S2 cells split by whether the shared pilot TSR fit is flat. This covariate is fixed before the arms diverge;
- the frozen-trust overlap: at each batch, each trust arm also scores the remaining pool with its trust state frozen at the pilot fit (v̂, or the weights in the mixture covariance), and the report gives how many of the 16 rows and arms agree;
- the bias-region shares (below);
- runtime.

**Bias regions (diagnostic only).** No policy sees them. Only the analyzer and the checker compute the noise-free means and the regions, after the run; the harness never holds them.

- **Offset error.** Per seed, eₜ(x) = m(x, t) − μₜ(x), where μₜ(x) is the noise-free mean of the trial outcome under arm t:
  - for the structural presets, the trial-law means from `structural_truth_at`;
  - for PC, the simulator's `Y0_nf` and `Y1_nf` (see Data).
- **Pooled region.** The top quartile of |eₜ(x)| over all 4,032 (candidate, arm) pairs of the pool after the pilot.
  - The report gives, per arm and batch, the share of bought (row, arm) pairs inside it.
  - Next to it stands the arm-mix benchmark (1 − π)·q₀ + π·q₁. Here π is the batch's treated share, and qₜ is the fraction of arm-t pairs inside the region among the rows of that arm's remaining pool just before the batch.
  - Uniform recruitment has expectation 0.25.
- **Per-arm regions.** Rₜ is the top quartile of |eₜ| among arm-t pairs. The report gives the share of each arm's purchases inside Rₜ, which is 0.25 in expectation under uniform recruitment.
- **M3.** The report also gives the share of bought pairs inside the preset's structural biased region, where its localized geometry is active.
- **M0.** The OBS model is unbiased, so the region reflects only the offset's estimation error.

**Interpretation.**

- **Scope of the claims.** The two primary families are this study's prespecified claims about these synthetic mechanisms and fresh fixture seeds. The mechanisms were chosen from Stage 0. Secondary and descriptive results are exploratory, including S6, whose two estimators were added after Stage 0's forecasts and before the first fit.
- **Positive controls.** PC is the primary positive control. M0 and M7, where Stage-0 TSR also beat PureRCT, are secondary ones.
  - A trust model that updates usefully must show no loss at PC against TSR (Q1) or against `rdesign` (Q2). This is the pass condition, not a forecast: the Stage-0 forecast for BMA at PC, budget 64, is "worse".
  - An M3 "better" for a trust estimator or arm (any family whose alternative is a trust estimator or a trust arm) counts as useful trust updating only if the same contrast at PC, in the same family and budget, is not "worse". PC's point estimate and CI are reported with it.
  - A non-significant loss at PC is not evidence of no loss.
  - A "worse" at PC, M0 or M7, in a family that compares a trust estimator or arm with the fixed offset (Q1, Q2, S5 and S6), is reported as discarding a useful offset.
- **Stated in advance.** At M0 and M7 these trust models mainly check for harm ([What the trust models can change](#what-the-trust-models-can-change)).
- **Flat batches.** Their counts are reported next to S1, S2 and Q2.
  - A difference in those families may act through the strict arm rule. On the Stage-0 M3 pool that rule sent a whole exactly tied batch to the lower-noise arm. In general the arms of a flat batch are read from its recorded flags and treated share.
  - The trust arms leave the flat regime when v̂ > 0, or when the mixture is not dominated by a collapsed TSR.
- **Q2.** A Q2 difference is attributed to the trust model's acquisition as a whole, not to updating alone. The frozen-trust overlap shows how much updating changed each batch.

## Sequencing with V1

V1 has not yet fixed its R-Design temperature, and top-k is the zero-temperature limit of V1's softmax rule. Until V1's execution manifest records that temperature, some results stay sealed.

- **What is sealed.** Every CATE MSE, and anything computed from it, for the four adaptive arms on M0, M3 and M7. This covers S1, S2, S3, Q2 and S5 there, every adaptive-arm estimator cell and per-seed record there, and their Holm results. The trust arms are included because they can coincide with `rdesign`: the Gaussian β arm's trajectory is bitwise `rdesign`'s whenever v̂ = 0 at all its acquisition fits, and BMA comes close when w_TSR ≈ 1.
- **What sealing means.** The analyzer and the checker write these results to a separate file, which is not opened or reported, to the user or to the V1 work, until the temperature is bound. Holm results of a family with sealed conditions are released together, when the seal lifts.
- **What stays open.** Q1, S4, S6 and every PC result, and diagnostics that use no CATE MSE: treated shares, the batch flags and tie counts, score ranges, fitted noise variances, trust states, bias-region shares and timing. V1's own preflight rule allows such diagnostics.
- **Rules.**
  - No V1 setting may be chosen from these results.
  - The frozen config leaves `[v1] temperature_commit` empty, so the seal holds by default.
  - When V1 binds the temperature, a later commit sets that one value to the binding V1 commit. It is the only config value that may change after the freeze.
  - The analyzer and the checker then accept a unit's config hash only if it equals the hash of the edited config with that value emptied again. The analysis outputs name the commit.
  - If V1 binds the temperature before this study's analysis runs, nothing is sealed.

## Trust-model admission (before the main run)

Admission runs in the smoke job at seed 62999 on the `uniform` trajectory of PC, M3 and M7, at two points: after the pilot (n = 32) and after batch 2 (n = 64).

- **Degenerate points.** Degeneracy is judged per mechanism, point and acquisition model, on that model's own scores: a model whose largest per-arm score is below 1e-8 is degenerate there. Only that model's score comparisons move to a later fit on the same trajectory: n = 48 for the first point, and n = 80, 96 or 112 for the second. Checks that use no scores stay at the original point. Score comparisons that stay degenerate are labelled inconclusive; for the fixed-weight mixture, B2 is then inconclusive too.
- **PC must be conclusive** at both points. M3 and M7 may stay inconclusive and are reported as such.
- **Tolerances** are relative to the largest magnitude compared. No absolute floor sits above the score scale.
- **Conditioning.** As in Stage 0, a comparison against an independent recomputation (G1, G2, B1, B2) is labelled inconclusive, not failed, when the training matrix it factors has condition number above 1e6. At PC an inconclusive check fails admission.
- **Failure.** Any failure blocks the study: the blocker is recorded, and we stop and report.
  - An error raised in a check, an admission fit or an L1 run is recorded as that item's failure. If the fits at a point raise, that mechanism's later points are not attempted.
  - Only an infrastructure fault leaves no admission record; admission is then rerun.
- **Record.** Admission writes `OUT/admission/admission.json` with `arrays.npz` and `l1.npz` beside it, once ([record layout](RDESIGN_TRUST_RECORDS.md)). Its arrays keep what the checker needs to re-derive every verdict:
  - for G0 and B0, whose criteria are bitwise, the compared scores and τ̂, and SHA-256 digests of the compared means and covariances;
  - the fit record and training set of every point fitted, including the later fits of a degenerate model;
  - the scores of degenerate attempts.

| Check | Criterion |
|---|---|
| R0 | Refitting the same data after a different global NumPy state gives bitwise the same hyperparameters, log likelihood and predictions, for the TSR residual fit and the zero-offset CMGP. The hyperparameters compared are those that enter the likelihood; the coregionalization rows that GPy draws at random and never uses are excluded. |
| P0 | The TSR joint covariance from the harness's direct prediction equals `predict_mus`'s bitwise on the same candidates and reference; the joint means agree within relative 1e-6 (`predict_mus` re-predicts the reference with TabPFN). |
| G0 | At v = 0 the Gaussian β mean, covariance and scores are bitwise TSR's, and its τ̂ is bitwise TSR's float32 τ̂ converted to float64, in both forms. |
| G1 | At a fixed v > 0, and at v̂ when it is positive, the mean, covariance and τ̂ equal the direct posterior under prior mean m and kernel K + v·h·hᵀ, in both forms. That posterior is computed from the fitted hyperparameters by Stage 0's independent LCM code (relative 1e-8). |
| G2 | On a grid over v, the log marginal likelihood from a Cholesky factor of A + v·h·hᵀ on η equals the closed form (relative 1e-10), in both forms. No grid value exceeds the value at v̂ by more than 1e-9. |
| B0 | One-hot weights return that model's mean, covariance and scores bitwise (TSR; zero-offset CMGP). OffsetOnly-only weights give all-zero scores. μ_TSR equals m plus the residual mean. |
| B1 | Each ℓₖ, recomputed by Cholesky from the fitted hyperparameters and the regenerated outcomes, agrees with GPy (relative 1e-8). OffsetOnly's σ̂²ₜ and ℓ are recomputed by separate code from the regenerated outcomes and the stored m. At n = 64, the leave-one-out densities are recomputed the same way (relative 1e-8). |
| B2 | At fixed weights (0.5, 0.3, 0.2), the mixture mean, the covariance blocks the closed form reads and the scores on the checked candidates match an independent computation. That computation starts from separately recomputed Cₖ and μₖ, including diag(σ̂²ₜ) and the between-model term (relative 1e-8). |
| Z0 | The zero-offset CMGP matches the authors' PureRCT CMGP (`regressor.model`, float64 `predict`) fitted on the same rows in the same order: means and covariances within relative 1e-10. |
| O1 | For every acquisition model (TSR, Gaussian β, BMA, zero-offset CMGP) and for B2's fixed-weight mixture, the authors' closed-form scores equal Stage 0's scalar Gaussian oracle on the checked candidates: the model's 16 chosen rows plus 48 drawn from stream 11 (Stage 0's D3 selection; oracle agreement within relative 1e-8, as in D2, without its 1e-12 absolute floor). B2 uses the mixture's checked candidates. |
| L1 | Information flow (below). |

**L1, information flow.** At seed 62999 the harness reruns the pilot fit and the first two batches of every adaptive arm, on all four mechanisms, in a world where:

- (a) every unrevealed potential outcome, and the other potential outcome of every revealed row, is replaced by fresh draws from stream 12 (ten times a standard normal, in float32); the (row, arm) pairs that the real trajectory revealed keep their outcomes;
- (b) the scoring sample and its truth are replaced (covariates uniform on [−2, 2], truths standard normal, from the same stream);
- (c) for the zero-offset arm, the OBS outcomes are replaced (ten times a standard normal), and the Stage-1 object is replaced by a sentinel whose every attribute access raises;
- (d) for the other arms, the Stage-1 predictions on the scoring rows and the Stage-1 CATE there are replaced by objects that raise on any use. Acquisition never reads the scoring sample, and these predictions were made before (b).

The rerun uses the same process and the same thread settings; apart from (d), the other arms keep the shared Stage-1 object. The perturbed world refits at the pilot instead of using the shared pilot fit, so L1 also covers that refit. Rows, arms and the float64 per-arm scores must be bitwise identical. An error in either world, a sentinel's included, fails L1 for that arm. L1's record keeps the rows, arms and per-arm scores of both worlds.

## Seeds and compute

- **Smoke.** Seed 62999 runs the admission checks and L1, then all 20 trajectories (4 mechanisms × 5 arms), sequentially on one GPU. The admission arrays are kept. Smoke trajectory records keep status and timing only.
- **Smoke rule.**
  - A failed admission check, a failed L1 or a failed smoke fit blocks the study.
  - A missing smoke record is an infrastructure failure, and the smoke is rerun.
  - The seed decision is written once, before any main fit.
- **Fallback rule.** If the mean smoke time per mechanism (all five arms) exceeds 1,200 s, the main run uses 62000–62031. Every MDE then grows by about 1.47.
- **Size.** 64 seeds × 4 mechanisms × 5 arms = 1,280 trajectories.
  - Batch 1 of every adaptive arm uses the shared pilot fit. Each adaptive arm then refits its acquisition model before each of batches 2–6. The BMA arm fits both TSR and the zero-offset CMGP each time.
  - Each trajectory and budget gets 2 CMGP fits (TSR and PureRCT) with their scoring predictions, shared by all four estimators.
  - The Stage-1 fit is shared across arms within a seed and mechanism.
- **Estimate.** The authors' full-covariance prediction dominates: about 6.6 s at 4,096 outputs, and 8–10 s at about 5,000.
  - A unit makes 27 acquisition predictions at about 5,000 outputs (2 shared pilot fits; then 5 refits each for `rdesign`, `rdesign_zero_offset` and the Gaussian β arm, and 10 for the BMA arm) and 20 final-fit predictions at 4,096 outputs (TSR and PureRCT at two budgets on five arms).
  - With the Stage-1 fit, the GP fits and the scoring, that is about 8–10 minutes per seed and mechanism for all five arms with one worker, or 34–43 worker-hours.
  - The run uses Slurm arrays on the lab cluster's `24gb` nodes, with four single-threaded workers per RTX A5000 (24 GB), within the cluster's per-user limits on GPUs, jobs and CPUs. A Stage-0 worker peaked at 1.1 GB of GPU memory, and a Stage-0 task with two workers at 3.6 GB of host memory.
  - The 1,200 s fallback threshold is about twice this estimate. The estimate comes from Stage 0's hardware; the smoke measures the lab's.

## Checks

An independent checker imports neither the harness nor the analyzer, and shares no new two-outcome or trust code with them. It fails on any disagreement between a record and its re-derivation. A failed admission is a result, not a checker failure.

- **Binding.** As in Stage 0, the config, scripts and code id are the same in every record, the upstream and checkpoint hashes hold, and CUDA is used. The V1 temperature commit is checked when one is recorded.
- **Data.** It regenerates the pools and samples from the seeds and the stream table.
  - **Structural presets.** It rebuilds both potential outcomes with its own assembly of the outcome equation.
    - It replays the role's random draws in order: covariates, latent severity, hidden variables, participation, arm, noise. It reuses only unchanged package primitives.
    - The outcome at the pre-drawn arm must equal `generate_structural_problem(seed).rct_train.Y` exactly.
    - Y(1) − Y(0) must equal τ(x) + (β₁ − β₀)(x)·h within 1e-12, plus the participation-loading difference where active.
  - **PC.** It regenerates through the pinned `CausalICM.py`.
    - |(y₁ − y₀) − τ| must lie within a few float32 ulp of max(|y₀|, |y₁|).
    - The outcome at the pre-drawn arm must equal the authors' `get_trial_outcome`.
- **Trajectories.** For every batch it re-derives, from the stored float64 per-arm scores, the float32 scores, the arms and the 16 rows under the frozen tie rule. It then re-derives the revealed outcomes from the regenerated pool, the three flags, the tie counts and the treated shares.
- **Trust state.** For every acquisition and final fit it rebuilds the training set from the trajectory and the regenerated outcomes, with float32 X, T, η and y as the authors' code computes them.
  - It builds A with its own LCM code from the stored hyperparameters.
  - It recomputes m̄ from the stored OBS predictions, then b, c, β̄ for each Gaussian β form computed, ℓ_TSR, ℓ_PureRCT, ℓ_OffsetOnly and wₖ, and on `uniform` the leave-one-out densities and BMA-LOO weights, at relative 1e-8. It recomputes v̂ and Var(β) at the propagated absolute tolerance 1e-8·(4b² + 3c)/c².
  - Comparisons are inconclusive above condition number 1e6. The activation indicator v̂ > 0 is inconclusive when |z² − 1| < 1e-6.
- **Estimates.** It rebuilds r(x, 1) − r(x, 0) for each form from the stored hyperparameters and the float32-rounded covariates, and compares it with the stored value at relative 1e-8. It then recomputes every trust estimator from its own r and the stored components, weights and β̄, and computes every MSE from them.
- **Scores (subset).** For seeds 62000–62003, at every batch of every adaptive arm, it rebuilds the acquisition covariance for 8 candidates from stream 13 and the reference. It recomputes their per-arm scores (relative 1e-8; inconclusive in flat batches).
- **Analysis.** It recomputes every MSE, the tests, Holm values and labels, S4's no-loss margin, the bias-region shares and the flat counts. It also checks that sealed results went only to the sealed file.
- **Smoke and seeds.** It re-derives the admission verdict, L1, every smoke trajectory's status, the mean time per mechanism against 1,200 s and the resulting seed set. It verifies that the main records use exactly that set.
- **Admission.** It re-derives R0–O1 from the stored records and arrays:
  - G0, B0 and P0's covariance criterion from the stored digests and scores;
  - R0 from the two fits' CMGP records and predictions;
  - Z0 from the two CMGP records, the full joint means and a covariance block;
  - G2 against the stored grid values.
  It re-derives every conditioning label from its own condition numbers and checks that every recorded error failed its item. For L1 it also regenerates the stream-12 draws and checks them against the digests of the perturbed world's inputs.

## Runs and failures

Stage 0's rules carry over:

- a method failure is kept as evidence and falls under the p = 1 rule;
- an infrastructure failure leaves no analysed record and is rerun with the same code.

These rules are new:

- **Finiteness.** Every component mean and covariance, b, c, v̂, ℓₖ, wₖ and every per-arm score must be finite. The authors' closed form silently sets a log term to zero when its denominator is not positive, NaN included. The harness therefore checks the closed form's inputs first, and counts such terms per batch.
- **Acquisition failure.** A failure in the acquisition fit before batch k is a method failure. It ends that arm's trajectory, with no fallback.
  - Prefixes completed before it stay eligible: budget 64 when k ≥ 3.
  - Every estimator at a later budget on that arm is a failure.
- **Shared pilot failure.** A method failure in the shared pilot fit ends, before batch 1, every arm whose acquisition model uses the failed component. The other arms continue.
  - A TSR failure ends `rdesign`, `rdesign_trust_gauss` and `rdesign_trust_bma`.
  - A zero-offset CMGP failure ends `rdesign_zero_offset` and `rdesign_trust_bma`.
- **Estimator failure.** A non-finite prediction is a failure of that estimator at that budget and arm. BMA fails when any component fails; its weights are never renormalized over the survivors. BMA-LOO fails when BMA's components fail or its own computation fails; its failure does not fail BMA.
- **Rerun unit.** An infrastructure fault reruns the whole (mechanism, seed) unit, all five arms, on the same code. The arms thus keep their shared Stage-1 fit.
- **No CUDA.** A job without CUDA must stop with exit code 3 before writing anything; it never writes a "skipped" record. This rule comes from Stage 0's first replay.
- **Unrecorded failure.** An error outside the recorded steps, such as a failure of the Stage-1 fit, writes no unit record; the job continues with its other units and exits with status 1. Such a unit is neither analysed nor rerun: the study stops, and we report to the user.

## Decisions

The user decided two questions about the handoff's trust models on 2026-12-07, after the first draft and before any Step-2 fit.

- **D1, BMA weights.** The primary BMA keeps the handoff's weights, plug-in marginal likelihood on the raw outcome scale, and drives `rdesign_trust_bma`. Stage-0 data forecast two limits: the evidence tracks outcome fit rather than CATE accuracy (likely "worse" at PC, budget 64), and OffsetOnly cannot outweigh TSR at M0 and M7. A second estimator, BMA-LOO, weighted by the closed-form leave-one-out density, is added on `uniform` trajectories (S6). It needs no new trajectory. Neither criterion measures CATE accuracy, so neither is expected to remove the PC risk.
- **D2, Gaussian β level.** The handoff's form scales the whole offset, β·m, so v̂ and β̄ depend on where zero sits on the outcome scale. The arm and the primary estimator use the centered form y = m̄ + β·(m − m̄) + δ + ε, a deviation from the handoff's formula. The handoff's uncentered form is added as a secondary estimator on `uniform` trajectories (S6). v = 0 gives TSR exactly in both forms.

## Scope

- The mechanisms are synthetic and were inspected in Stage 0; fresh seeds address sampling within them. M0, M7 and M3 give an ordinal range of OBS error, not a graded series.
- The trust models are simple Bayesian baselines:
  - a single global scale on the centered offset (the uncentered form, which depends on the offset's level, is secondary);
  - a three-model average weighted by outcome evidence, which need not track CATE accuracy and cannot let OffsetOnly outweigh TSR (its leave-one-out variant is secondary).
- They are not the only ways to update trust, and they are not the authors' method.
- `rdesign` and `rdesign_zero_offset` use top-k batches, so their results do not transfer to V1's softmax arms.
- Out of scope:
  - the optional budget of 512;
  - the authors' joint GP (UMT), which would need its own timing check first;
  - a bandit over algorithms, which is deferred: at budget 128 there are only six batch decisions.
