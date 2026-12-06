# R-Design Stage 0: official-code preflight

Status: plan, analyzer and checker fixed before the first fit (2026-12-06). Run completed and verified on 2026-12-07: admission passed and a positive control was found ([results](../results/rdesign_stage0/README.md)). This study is **preflight/exploratory, not confirmatory**. It uses fixture seeds only.

## Question

R-Design (Gao et al., [arXiv 2603.03785](https://arxiv.org/abs/2603.03785)) fits an observational (OBS) outcome model once and uses it as a fixed offset. A trial-side Gaussian process then models the residuals of the randomized (RCT) outcomes. Stage 0 uses the authors' own code to ask one question: is there a mechanism and a small RCT budget where this fixed-offset TSR has lower target CATE MSE than the same Gaussian process fitted to the RCT outcomes alone (PureRCT)? A later study of offsets whose trust is updated from the data needs such a setting as a positive control.

Stage 0 also carries out the R-Design admission that the adaptive v1 protocol requires. It replays the authors' example and compares our adapter's R-EPIG-τ scores and arm choices with the source. It also checks those scores against separate Gaussian covariance calculations on a known fixture and on fitted models.

## Code and environment

- **Authors' code.** [ErdunGAO/R-Design](https://github.com/ErdunGAO/R-Design/tree/4a65a15d4d5a4751bb136ffd9835587ef58e1159) at commit `4a65a15d4d5a4751bb136ffd9835587ef58e1159`, from an archived checkout outside this package (`git archive` SHA-256 `3109eca1892bc3b62dfc6cd3351b44fe26e59a2c5aae7c8c00adef1fba78673a`).
  - [`scripts/rdesign_upstream.py`](../scripts/rdesign_upstream.py) pins the SHA-256 of 13 files: the 11 it loads, and `run_example.sh` and `src/application/main.py`, which define the replayed example.
  - It compiles the needed classes from their source, so unused learners are never imported.
- **Models.** The authors' classes with their default settings:
  - **TSR**: `TSR` with `obs_model_name="tabpfn"`, `trial_model_name="cmgp"` and `kernel_type="rbf"`.
    - Stage 1 is the TabPFN-2.5 S-learner on the OBS sample. It is fitted once and reused at later budgets, as the authors' `train_tsr` does.
    - Stage 2 is the GPy CMGP, refitted on the residuals at each budget.
  - **PureRCT**: `PureRCT` with `rct_regressor="cmgp"`.
  - **PureObs**: `PureObs` with `obs_model_name="tabpfn"`.
  - The CMGP runs exactly as written, including its output count, initialization and parameter bounds.
- **Environment on GSDS.**
  - Python 3.12, with the authors' `requirements.txt` pins for the packages these classes import: numpy 1.26.4, scipy 1.12.0, pandas 2.2.3, scikit-learn 1.7.2, GPy 1.13.2, gpytorch 1.14, torch 2.3.1+cu121 and tabpfn 6.0.5. GPy loads its matplotlib plotting backend on import; matplotlib comes, as in the authors' environment, through their seaborn 0.13.2 pin.
  - pip resolves the remaining dependencies, and the run records the freeze.
  - TabPFN loads only `tabpfn-v2.5-regressor-v2.5_default.ckpt` (SHA-256 `6e0308b7e5f3a8325b798b96d986b2b282c3608b1cda6e2991425a2a261d40b8`) from a run-local cache. It runs offline with telemetry disabled and keeps its state file in the run directory, on one RTX 3090 per job.
  - The environment job asserts Python 3.12, CUDA 12.1, and the 1e-8 training-diagonal jitter of GPy's exact inference, which the replay's recomputed covariance assumes.

## Data

For each mechanism and seed:

- an OBS sample of 2,048 rows;
- a candidate pool of 2,048 rows from the trial law, each with a pre-drawn Bernoulli(0.5) arm;
- a scoring sample of 2,048 draws from the target law, with exact CATE;
- a target reference of 512 unlabeled draws, used only by the replay.

| Mechanism | Source |
|---|---|
| M0, M3, M7 | The v1 structural presets: `make_structural_config` with `n_obs=2048`, `n_rct_train=2048`, `n_rct_tune=32`, `n_rct_test=64`, `n_eval=2048`, `n_target_reference=512`. The pool is `rct_train`. Its pre-drawn fair-coin arms and realized outcomes have the law that v1's two-outcome pool gives under uniform recruitment. |
| PC (positive control) | The authors' released example: `CausalICMSim` as in `run_example.sh` (general mode, `dim_input=6`, `beta0=beta1=-1`, no covariate shift), with 2,048 trial and 2,048 OBS rows and `seed` set to the fixture seed. Arms come from a Stage-0 stream. The scoring covariates are uniform on [-2, 2]^6, with the authors' effect τ(x) = 1 + 2 sin(2πx₁) + 0.5 cos(πx₂). |

Stage-0 streams are `SeedSequence(seed, spawn_key=(0x52445330, k))`:

| k | Stream |
|---:|---|
| 1 | recruitment order |
| 2 | PC arms |
| 3 | PC scoring covariates |
| 4 | PC target reference |
| 9 | replay D2: checked candidates (smoke seed) |
| 10 | replay D3: checked candidates (smoke seed) |

The D3 example softmax batch draws from `numpy.random.RandomState(61999)`.

## Recruitment and fitting

Recruitment is uniform: a seeded permutation of the pool. The first 32 rows are the pilot, and budgets 32, 64 and 128 are prefixes of one order. Each fit receives the OBS sample and the revealed prefix through the authors' `ActiveLearningDataset`. The harness ([`scripts/rdesign_stage0_run.py`](../scripts/rdesign_stage0_run.py)) keeps unrevealed outcomes out of that interface and records one charge per reveal.

Predictions on the scoring sample follow the authors' `compute_pehe`:

- **TSR**: Stage-1 τ̂ plus Stage-2 τ̂.
- **PureRCT and PureObs**: τ̂ of their models.

All three models are scored on the same scoring sample. Upstream `PureObs.compute_pehe` scores on the trial candidates, whereas TSR and PureRCT score on OBS-test covariates. On the two cross-check seeds, the harness also calls the authors' `compute_pehe` on the scoring sample for every fit.

## Seeds

- The fixture seeds are 61000–61063 (64 seeds).
- The smoke seed is 61999. Its records keep fit status, timing and whether each cross-check is finite. They hold no prediction, metric or likelihood.
- **Smoke gate.** `rdesign_stage0_run.py decide-seeds` reads the smoke records before any main-seed fit.
  - A missing smoke record is an infrastructure failure: the smoke is rerun.
  - A failed smoke fit or a non-finite cross-check blocks the study. The gate writes `smoke/gate_blocked.json` and no seed decision. We stop and report. A retry needs a new commit and a new run directory, recorded as a deviation.
  - Otherwise the fallback rule decides the seeds, once.
- **Fallback rule.** If the mean smoke unit time over the four mechanisms exceeds 900 s, the study uses the first 32 seeds. The checker re-derives the gate and the rule.
- Seeds 70000–99999 are never used.

## Analysis

[`scripts/analyze_rdesign_stage0.py`](../scripts/analyze_rdesign_stage0.py) runs the analysis.

- **Estimand.** Target CATE MSE on the scoring sample.
- **Primary family.** The seed-paired difference TSR − PureRCT at M0, M3, M7 and PC, at budgets 64 and 128, giving eight conditions.
  - Two-sided paired t-tests, Holm at 0.05 within the eight.
  - A missing or failed pair keeps its condition in Holm with p = 1 and the label "untested", and its mean is conditional.
  - Zero paired variance gives p = 1 and the label "unresolved".
  - A significant negative difference is "better"; a significant positive one is "worse".
- **Secondary families** (eight conditions each, each with its own Holm): TSR − PureObs and PureRCT − PureObs.
- **Descriptive.** Budget 32, means, quartiles, failures, runtime, and the largest difference between the PureObs and TSR Stage-1 CATE on the scoring sample (`descriptives.csv`).
- The analyzer refuses unit records written under a different config.

## Decision rule (fixed)

1. If admission fails, record the blocker and report it. Every R-Design-based plan depends on admission.
2. Otherwise, if any primary condition is "better", write the trust addendum protocol with that setting as its positive control.
3. Otherwise, report before any trust study. The options are to move the positive control to the paper's DGP family, or to study trust updating inside Causal-ICM.

## Admission replay

[`scripts/rdesign_stage0_replay.py`](../scripts/rdesign_stage0_replay.py) runs the replay.

- **Source.** The authors' `active_learner`, compiled unchanged and instrumented from outside.
- **Adapter.** It sees only:
  - the pool covariates;
  - the OBS sample;
  - a reference sample;
  - the revealed history.

  It refits TSR through the authors' classes and scores the remaining pool with their `repig_tau`.

| Part | What it replays | Pass criterion |
|---|---|---|
| A | `run_example.sh` (OBS 100, pool 1,000, warm start 10, step 5, 20 acquisitions, CMGP offset, top-k, seed 2025), all 19 adaptive rounds | Same candidates. Per-arm scores within 1e-12 and repig scores within 1e-12. No arm disagreement beyond ties within 1e-12. Same batch rows and arms unless the top-k boundary ties within 1e-12. Identical Stage-1 cache. |
| B | The softmax branch (`use_probabilistic_sampling=True`, `use_gumbel=False`, batch 16) at temperatures 1 (3 rounds) and 0.5 (2 rounds) | As A, with the temperature transform. Each batch is redrawn from the captured RNG state on the float32 scores. |
| C | Part A with `obs_model_name="tabpfn"` (TabPFN-2.5, CUDA), 3 rounds. The adapter reuses the source's Stage 1. | As A (diagnostic). The refit difference of Stage 1 is recorded. |
| D1 | The known analytic covariance (4 candidates, 3 references) | Upstream per-arm scores match the scalar Gaussian oracle within 1e-8 relative, repig scores are their arm maxima, and arms are [1, 0, 0, 0]. |
| D2 | Part A rounds 1, 10 and 19 (top 10 plus 20 candidates drawn from stream 9) | The oracle on the source covariance matches within 1e-8 relative. The posterior covariance recomputed from the fitted hyperparameters is within 1e-6 relative, and its scores within 1e-3 relative (diagnostic; inconclusive when the training kernel's condition number exceeds 1e6 or a noise variance is below 1e-5). |
| D3 | V1 settings on M3 and PC (seed 61999): TabPFN-2.5 offset, shared 32-row pilot, remaining pool, separate 512-row target reference (top 16 plus 48 candidates drawn from stream 10) | Oracle and recomputed covariance as in D2, reference separate, pilot removed, 32 charges, CUDA (diagnostic). An example softmax batch of 16 is recorded. |

- **Admission** = A ∧ B ∧ D1 ∧ D2 (oracle).
- **V1 settings in the record.** The record states which V1 settings were verified:
  - the TabPFN-2.5 offset, by C and D3;
  - the separate target reference, by D3;
  - softmax batches of 16, by B.

  Two are not verified:
  - the shared pilot inside the authors' loop, which enters only through the adapter;
  - the main-run temperature. The record gives the softmax concentration on the D3 pools at temperatures 1 and 0.5.

## Checks

[`scripts/verify_rdesign_stage0.py`](../scripts/verify_rdesign_stage0.py) imports neither the harness, the replay nor the analyzer; from `rdesign_upstream.py` it takes only the pinned hashes. It fails when a record disagrees with what it re-derives. A failed admission or a failed diagnostic is a result, not a checker failure.

- **Binding.** The config, the five Stage-0 scripts and the code id equal those recorded by every unit, every smoke record and the replay. The pinned upstream hashes and checkpoint hold, and every TabPFN fit ran on CUDA.
- **Smoke gate and seeds.** The gate and the seed-count rule are re-derived. The smoke records hold no prediction or metric.
- **Units.** The unit matrix is complete. The recruitment order, arms, scoring truth, and scoring and reference samples are regenerated from the seeds, as are the structural OBS and pool samples. Every MSE is recomputed from the retained predictions. The authors' `compute_pehe` agrees within 1e-5 relative on the cross-check seeds. The Stage-1 difference is recomputed.
- **Analysis.** `scores.csv`, `descriptives.csv`, the paired tests, Holm values and labels are recomputed with its own code, and the decision follows the re-derived admission.
- **Replay.** Every round of A, B and C is re-derived from the stored per-arm scores: the transform, the scores, the arm choices, the top-k batch or the softmax batch redrawn from the stored RNG state, and the Stage-1 cache. The D1, D2 and D3 oracles are recomputed by explicit 2×2 projections, on the documented fixture and on the stored covariance blocks. The checked candidates are regenerated from streams 9 and 10. D3's candidates must be the pool without the regenerated pilot, and its reference and scoring samples are regenerated. Each part's pass, the admission and the V1-settings flags are re-derived and compared with the records.
- **Taken from the records.** Device strings, reveal charges, unit times, PC's OBS and pool samples (drawn by the authors' simulator), the covariance blocks the replay extracted, and the recomputed-covariance diagnostics of D2 and D3.

## Runs and failures

The jobs are in [`results/rdesign_stage0/evidence/jobs/`](../results/rdesign_stage0/evidence/jobs/). Each takes the full 40-character commit SHA as `CODE_ID`. The transfer creates `code/code-<commit>.tar`, `jobs/` and `logs/` in the run directory. They run in this order:

1. environment and tests;
2. smoke, then the seed decision, in one job;
3. replay and main array, independent of each other;
4. analysis and checker.

The results directory receives the compact records.

- **Method failures.** An exception from the authors' code, or a non-finite prediction, is kept as evidence and falls under the p = 1 rule. In the replay, a method error in C or D3 is recorded as a failed diagnostic.
- **Infrastructure failures.** These are CUDA, cuBLAS or cuDNN errors, running out of memory, operating-system or file-system errors, and a CUDA context that fails a synchronize check. They leave no record: the worker stops with exit code 3, and the unit, or the whole replay, is rerun with the same code before any analysis.
- **Reruns.** A unit that has a record is never rerun. A main-array rerun uses the same task count and is submitted only after the earlier array has left the queue.

## Revisions and errata

- **Environment (2026-12-06, before any fit).** The first environment job (953069, commit `c6f2bd6`) installed every pin and then stopped at its import check. GPy loads its matplotlib plotting backend when imported, and none of the listed pins installed matplotlib. The authors' environment gets matplotlib through its `seaborn==0.13.2` pin, which the job now installs. `rdesign_upstream.py` also records the matplotlib version with the other packages. The rerun uses the same run directory: it completes the partly built environment, and the first commit's unpacked snapshot is left unused.

- **Runs (2026-12-07, before the analysis).** The first replay (953242) and main array (953243) ran on two nodes where torch could not initialize CUDA. The main workers stopped at the CUDA guard before any unit. The replay wrote C and D3 as skipped, through a branch kept for CPU tests. Under the infrastructure rule above, a replay without CUDA is an infrastructure failure. Its records were moved out of the run's output, unread by the analysis, and both jobs were rerun with commit `3c909a4`, adding those two nodes to the excluded list. The main array used `N_TASKS=8`, `PER_GPU=2` and a three-hour limit per task. The rerun replay's C and D3 ran on CUDA. Job list: [`results/rdesign_stage0/evidence/JOBS.txt`](../results/rdesign_stage0/evidence/JOBS.txt).

## Scope

Stage 0 compares fixed estimators under uniform recruitment on four synthetic mechanisms that were inspected during benchmark development. It does not compare acquisition rules (the v1 protocol's job), and it does not test trust updating. It supplies no confirmatory evidence.
