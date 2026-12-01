# Weak overlap and arm-specific noise in recruitment

All four policies share the same candidate pool, fair-coin randomized pilot, outcome budgets and final RCT ridge T-learner. The first four pilot outcomes count toward the budget and are reserved for tuning. Each shorter budget is a prefix of the longer acquisition history.

- **Uniform** draws remaining candidates without replacement and assigns arms with independent fair coins.
- **OBS overlap** prioritizes candidates with a low estimated OBS density for either arm relative to the target density. A three-class classifier uses OBS covariates and arm labels and a separate outcome-free target covariate sample. The score uses no outcome values. Arms are assigned with fair coins. It is a benchmark-specific score. Budgeted Active uses a related propensity-extremity component alongside uncertainty and domain discrepancy. [Gao et al., §3 and Appendix C.1](https://arxiv.org/html/2602.22021v1#S3)
- **MacKay** applies the joint acquisition rule evaluated by Cha and Lee. It selects the candidate and arm with the highest arm-specific GP posterior variance. RBF lengthscale and observation noise variance are fixed at 1. This comparison uses the benchmark's covariate scale and shared randomized pilot. [ABC3, §5](https://arxiv.org/html/2412.11104v1#S5) · [Authors' implementation](https://github.com/AIML-K/ActiveBayesianCausal/blob/b5476d3e93bbafec42c928067d05b60ae59f7a8d/src/agent.py)
- **MacKay with randomized arms** uses the same candidate criterion and assigns the selected candidate with a fair coin. The comparison includes changes to later recruits as the new assignments alter their acquisition scores.

M12 and M13 preserve M0's target CATE and have no hidden treatment confounding. Both retain positive population probabilities. The first stresses treatment overlap and the second stresses OBS sampling coverage. [Westreich and Cole](https://pmc.ncbi.nlm.nih.gov/articles/PMC2877454/) · [Dahabreh et al.](https://doi.org/10.1111/biom.13009)

- **M12** drops M0's 0.01 propensity floor and multiplies its observed treatment logit by 10. The resulting logit before numerical clipping is `4 X1 - 2 X2`, with variance 20 under the canonical target. About 30.4% of the target has an OBS propensity below 0.01 or above 0.99.
- **M13** suppresses OBS sampling in a region holding 30% of the target. Acceptance is `expit(-8)` inside the region and `expit(8)` outside. This yields about 0.29 inside rows per 2,000 OBS draws in expectation. The trial pool samples the region at its target prevalence.
- **M0 noise pair** shares candidate and target covariates, latent variables, noise draws and mean functions. Only the trial candidates' residual variance changes. It is 1 in the control case and switches between 0.25 and 1.75 by arm and the sign of the first covariate in the second case. Under the symmetric M0 design, each arm still has population-average residual variance 1. All four acquisition rules ignore outcomes, so their query and assignment histories match across the pair. The records include counts by arm and sign.

The evaluator reports overall CATE MSE on a separate scoring sample. For M12 and M13 it also reports counts and errors inside and outside each region. Region membership used for scoring is evaluator-only. The existing subject-only runner can also use these two scenarios with [`adaptive_support.toml`](../configs/adaptive_support.toml). Its region IDs are `deficient_support` for the M12 propensity tails and `obs_absent` for M13's low-coverage region. An empty side has zero evaluation rows and null scores. Resume validates the regional counts, finite scores, and agreement with the whole-target MSE before aggregation.

The library's [`JointRecruitmentSession`](../src/obs_rct_benchmark/joint_recruitment.py) accepts a fixed candidate matrix and one modeled potential outcome per candidate and arm. `reveal(indices, arms)` buys exactly the specified outcomes and `randomize(indices, rng=...)` buys outcomes after independent fair-coin assignment. Both retire queried candidates. A view carries the purchased observations, assignment flags and optional outcome-free target covariates. A sample containing any policy-selected arm has no known randomization propensity.

## Development check

![Two heat matrices of CATE MSE for four recruitment rules and four scenarios at budgets 24 and 32 on one development seed](../results/adaptive_followup/heatmap.svg)

The [32 smoke records](../results/adaptive_followup/smoke.json) use seed 91000, OBS size 128, a 64-candidate pool, 64 evaluation rows and a shared 12-outcome pilot. Each cell shows one CATE MSE with the final estimator held fixed. This single-seed execution check supports no ranking or uncertainty estimate.

With the `baselines` extra installed, generate a fresh set of records:

```sh
python -m obs_rct_benchmark.adaptive_followup --seed 91000 --output adaptive-followup-smoke.json
```

With the `analysis` extra installed, render the archived records:

```sh
python scripts/render_adaptive_followup.py results/adaptive_followup/smoke.json adaptive-followup-heatmap.svg
```

Two runs in the recorded environment produced identical JSON (Python 3.12.3, NumPy 1.26.4, SciPy 1.15.3 and scikit-learn 1.5.2). An environment with scikit-learn 1.7.2 reversed two OBS-overlap recruits in M12 at budget 32, changing their assignments and CATE MSE. The archived JSON SHA-256 is `2a6e669e741832610c5ea3d38e26ffdaddda125e82304bf10fd2179f2cad7390`.
