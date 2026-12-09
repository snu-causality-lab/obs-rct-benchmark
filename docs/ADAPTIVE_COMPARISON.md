# Comparing adaptive trial recruitment

The comparison buys one outcome per candidate, in the assigned arm, and retires
that candidate from a shared pool. The ordered, independently randomized pilot
is identical across policies. Every pilot outcome is charged. The initial tuning
rows within that pilot are available for acquisition and excluded from final
training. Multiple budgets are prefixes of a single trajectory. A checkpoint
inside a batch reveals only its paid prefix. The remaining batch decisions are
kept, and the policy next updates after the entire batch has been purchased.

Policies receive pool covariates, paid trial outcomes and a separate outcome-free
target reference. Policies that use observational data receive the inputs named
below. Scoring covariates and ground truth stay with the evaluator. Final
estimators start from the corresponding training and tuning prefix. Fit records
report CATE MSE and root PEHE. Acquisition records identify purchases, arm counts
by sign of the first covariate, assignment type and acquisition time. The known
probability is 0.5 for evaluator-randomized rows and absent for policy-chosen arms.
An acquisition failure has its own status and preserves successful earlier
prefixes. A failed fit has its own status at that estimator and budget.

## Acquisition policies

| IDs | Rule | Arm assignment after pilot |
| --- | --- | --- |
| `uniform`, `geometry`, `outcome_residual` | Uniform order, distance from pilot, and squared pilot pseudo-outcome disagreement with observational ridge CATE | Fair coin |
| `obs_overlap` | Low estimated OBS treatment support relative to the independent target reference, using OBS covariates and arms | Fair coin |
| `mackay`, `mackay_subject` | Greatest posterior variance from a fixed per-arm GP in the benchmark's covariate units | Joint and fair coin, respectively |
| `abc3`, `abc3_subject`, `abc3_paper` | Integrated pointwise CATE variance reduction over the original pool using pool-standardized covariates and fixed independent RBF GPs. The first two use the authors' code denominator. The third adds the prospective noise from the paper's equation (1). | Joint, fair coin, and joint, respectively |
| `budgeted_active` | Linear Appendix D acquisition with rank-transformed leverage, domain discrepancy and OBS propensity extremity. It fits its domain classifier against the remaining pool each round. The OBS inputs are covariates and arms. | Fair coin |
| `leverage` | Fixed-budget sampling without replacement with ridge leverage on the standardized pool and additive uniform mass, based on the leverage idea in SCTE | Fair coin |
| `ace`, `ace_e` | Variance reduction for target ATE using fixed independent GPs and uniform weights on the separate target reference. ACE-E averages arm utilities at propensity 0.5. | Joint and fair coin, respectively |
| `mu_bald`, `tau_bald`, `rho_bald`, `mu_rho_bald` | RCT adaptations of Causal-BALD using a coupled GP with unit RBF and noise and cross-arm prior correlation 0.5 | Fair coin for `tau_bald`, joint for the other three |
| `rdesign`, `rdesign_zero_offset` | Pinned R-EPIG-τ with a TabPFN-2.5 offset and a CMGP on trial residuals, or the same CMGP and criterion on trial outcomes with zero offset. Only the former sees OBS data during acquisition. | Recommend the higher-scoring arm, then sample a batch without replacement by native softmax |

ABC3 uses the [authors' code at `b5476d3`](https://github.com/AIML-K/ActiveBayesianCausal/tree/b5476d3e93bbafec42c928067d05b60ae59f7a8d) for its acquisition convention, including integration over the original pool and deterministic tie handling. The optional `abc3_gp` final estimator fits the authors' separate normalized GP regressors to the paid training prefix. [ABC3 paper](https://arxiv.org/html/2412.11104v1)

Budgeted Active uses the [published linear acquisition](https://proceedings.mlr.press/v306/gao26z.html) with standardized covariates, specified logistic models and evaluator randomization. Its industrial neural procedures require their own recipes. The leverage policy is a fixed-outcome-budget adaptation of [Scaling Up Experimental Design for CATE Estimation](https://arxiv.org/abs/2210.06594). ACE's rule targets an integrated mean, whereas the benchmark's primary metric averages pointwise squared CATE error. The BALD variants here are adaptations for prospective purchases in a selectable RCT arm. [ACE](https://arxiv.org/html/2306.07480#S3) · [Causal-BALD](https://arxiv.org/abs/2111.02275)

R-Design uses the authors' R-EPIG-τ and TSR/CMGP definitions from a separate
source tree, with consumed files verified against revision
`4a65a15d4d5a4751bb136ffd9835587ef58e1159`. The common pilot and independent
target reference supply the acquisition model's data. The final `rdesign_tsr`
recipe refits from the training prefix using the real OBS offset for every
comparison that requests it. The zero-offset recruitment object never receives
OBS outcomes or a cached offset. The committed setting uses the pinned CLI's
default temperature 1, with a softmax over raw R-EPIG scores. Effective candidate counts, score and probability
extrema, and recommended and selected arm counts are logged per batch. [R-Design paper](https://arxiv.org/html/2603.03785v1) · [Pinned source](https://github.com/ErdunGAO/R-Design/tree/4a65a15d4d5a4751bb136ffd9835587ef58e1159) · [Stage 0 admission](https://github.com/snu-causality-lab/obs-rct-benchmark/blob/26c0cb80a36ad1278d335648d4abadb779b1dd5f/results/rdesign_stage0/README.md)

## Running the comparison

With the benchmark and its `baselines` extra installed, run the CPU fixture:

```sh
python -m obs_rct_benchmark.adaptive_comparison \
  --config configs/adaptive_comparison_smoke.toml --output adaptive-smoke.json
```

The author-code fixture uses the separate pinned R-Design source, native CMGP
dependencies, CUDA PyTorch, and TabPFN 6.0.5. Set `HF_HUB_OFFLINE=1` and
`TABPFN_DISABLE_TELEMETRY=1`. Set `TABPFN_STATE_DIR` to a writable run directory
and `TABPFN_MODEL_CACHE_DIR` to a directory containing the single v2.5 regressor
checkpoint named in the adapter. Its SHA-256 is checked against the committed
settings before fitting. Give each invocation a new work directory and output.

```sh
python -m obs_rct_benchmark.adaptive_comparison \
  --config configs/adaptive_comparison_rdesign_smoke.toml \
  --rdesign-upstream path/to/R-Design --rdesign-workdir native-fixture-work \
  --output rdesign-smoke.json
python scripts/replay_abc3_acquisition.py path/to/ActiveBayesianCausal
```

Both fixture configurations use seed 92001. They check execution, budget
accounting and scoring. The [V1 comparison configuration](../configs/adaptive_comparison_v1.toml)
expresses the prespecified 4,608 trajectories and 47,616 final fits. For a
single-case, single-seed shard, use `--case` and `--seed` to select a configured
case and seed. Reports record the resolved selection, configuration hash and
source and runtime identities.

V1 combines author R-Design on TabPFN 6.0.5 and the common
`tsr_tabpfn_v25` recipe on TabPFN 10.0.0. Launch the runner from the author
environment and set `--tsr-python` to the Python executable in the separate
10.0.0 environment. Set `OBS_RCT_TABPFN_WEIGHTS_DIR` for that recipe and
`CORNET_SOURCE` to the clean pinned CorNet checkout. The common estimator
process receives the purchased training and tuning rows, OBS training data and
prediction covariates. The runner checks the child's source and checkpoint hashes
and the child's runtime version. Run both environments on a CUDA node.

After all terminal shards are present, analyze them with
`python -m obs_rct_benchmark.adaptive_v1_analysis --config configs/adaptive_comparison_v1.toml --runs shards/*.json --output analysis.json`.
The analyzer authenticates the requested scope, statuses and shard identities
before reading the MSEs. It recomputes MSE from retained predictions and truth,
pairs seeds, and applies Holm separately to each of the 26 comparisons. Recheck
the paired analysis on independent fixture data with
`python scripts/verify_adaptive_v1_analysis.py`.

The Slurm campaign assigns one case and seed to each shard. The runner's
`--status-output` produces a score-free receipt with the scope, terminal
statuses, provenance and result-file hash. The campaign validates this receipt
before admitting a shard for analysis. Failed acquisitions and final fits
remain part of the requested matrix. Run `adaptive_v1_analysis` on the single
accepted result file for each shard when coverage is complete.

Scale preflight uses developer seeds and reports resource and completion
diagnostics. The fixture seed sets are disjoint from the V1 seeds. The
development matrices include additional policies and data-generating mechanisms
beyond the six policies in the V1 configuration.
