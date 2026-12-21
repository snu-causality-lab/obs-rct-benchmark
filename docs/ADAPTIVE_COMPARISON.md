# Adaptive trial recruitment at fixed outcome budgets

Adaptive v1 compares ABC3 and R-Design with uniform recruitment at equal numbers of revealed trial outcomes. It holds the final estimator fixed to test recruitment and changes the estimator along with recruitment to compare complete procedures. Two component contrasts compare ABC3's selected arms with fair-coin assignment and R-Design's observational offset with zero offset during acquisition. [Results](../results/adaptive_v1/SCIENTIFIC_RESULT.md) · [Frozen configuration](../configs/adaptive_comparison_v1.toml)

## Study design

The [structural mechanisms M0–M11](COVERAGE.md#structural-mechanisms) each use seeds 90000–90063. Within a case and seed, all six policies share 2,048 observational rows, a fixed pool of 2,048 trial candidates, 512 separate unlabeled target draws for acquisition and an independent target scoring sample of 2,048 draws. The evaluator fixes both potential outcomes in advance, reveals the selected arm's outcome and retires the candidate.

All policies start with the same ordered 32-person pilot with independent fair-coin assignment. The pilot counts toward the 128- and 512-outcome budgets, which are prefixes of one path. The first 16 pilot observations are available for acquisition and reserved for final-estimator tuning, leaving 112 or 496 training rows. A checkpoint inside a batch reveals its paid prefix. The policy retains the remaining batch decisions and updates after the full batch. Final fits use their own prefix and see the scoring covariates only for prediction.

| Policy | Candidate rule after the pilot | Arm assignment |
| --- | --- | --- |
| `uniform` | Uniform permutation of remaining candidates | Fair coin |
| `geometry` | Fixed order, farthest from the nearest pilot point in standardized pool covariates first | Fair coin |
| `abc3` | One candidate–arm pair maximizing integrated reduction in pointwise CATE posterior variance over the original pool | Selected by the policy |
| `abc3_subject` | Same scores, with each candidate ranked by its best arm score | Fair coin |
| `rdesign` | Batch of 16 drawn without replacement by softmax over each candidate’s higher arm score at temperature 1. R-EPIG-τ uses a TabPFN-2.5 observational offset and a CMGP on trial residuals | Higher-scoring arm |
| `rdesign_zero_offset` | Same criterion and batch rule using trial outcomes with a zero offset | Higher-scoring arm |

ABC3 uses fixed independent RBF Gaussian processes (GPs) in standardized pool covariates and follows the authors' denominator and tie handling. With fixed GP hyperparameters, the posterior variance depends on acquired locations and their assigned arms. An arm coin flip can change which GP conditions on a location and so change later recruitment. [ABC3 paper](https://arxiv.org/html/2412.11104v1) · [Pinned author code](https://github.com/AIML-K/ActiveBayesianCausal/tree/b5476d3e93bbafec42c928067d05b60ae59f7a8d)

R-Design calls the authors' R-EPIG-τ and TSR/CMGP definitions from a separate source tree. The zero-offset acquisition uses trial outcomes and outcome-free covariates. The author-code final estimator `rdesign_tsr` uses the real observational offset after each acquisition policy. [R-Design paper](https://arxiv.org/html/2603.03785v1) · [Pinned author code](https://github.com/ErdunGAO/R-Design/tree/4a65a15d4d5a4751bb136ffd9835587ef58e1159) · [Adapter replay](https://github.com/snu-causality-lab/obs-rct-benchmark/blob/26c0cb80a36ad1278d335648d4abadb779b1dd5f/results/rdesign_stage0/README.md)

The four common final estimators are RCT ridge, RCT ExtraTrees, raw CorNet and the benchmark's `tsr_tabpfn_v25`. The author-code recipes are `abc3_gp` after uniform, ABC3 and randomized-arm ABC3, and `rdesign_tsr` after uniform and both R-Design policies. Uniform also runs `rct_selected`, which chooses among ridge and ExtraTrees T- and DR-learners by five-fold, treatment-stratified out-of-fold loss with known randomization probabilities. It uses only the trial training rows for selection and refits the chosen candidate on all of those rows. Each common recipe uses the same settings and fit seed across policies within a case, seed and budget. The evaluator records propensity 0.5 for independently randomized rows and leaves propensity unspecified for policy-chosen arms.

| Comparison | Alternatives and reference | Count |
| --- | --- | ---: |
| Common estimator | Each of five alternatives against uniform, for each of the four common final estimators | 20 |
| Author estimator | ABC3 against uniform with `abc3_gp`, and R-Design against uniform with `rdesign_tsr` | 2 |
| Complete procedure | ABC3 with `abc3_gp` and R-Design with `rdesign_tsr`, each against uniform with `rct_selected` | 2 |
| Policy component | ABC3 against `abc3_subject` with `abc3_gp`, and R-Design against `rdesign_zero_offset` with `rdesign_tsr` | 2 |

CATE MSE averages squared differences between the predictions and the mechanism's true conditional treatment effect at the target scoring covariates. Paired differences use the same data seed in both procedures. Two-sided paired t-tests over 64 seeds use Holm at 0.05 within each comparison across its 22 M0–M10 conditions. Incomplete pairs leave the condition untested with p = 1 for Holm. M11 has heavy-tailed outcome noise with no finite fourth moment and uses paired medians and quartiles. Acquisition diagnostics report label use, arm counts, covariate balance and runtime.

## Reproduce V1

Use the [frozen producer](https://github.com/snu-causality-lab/obs-rct-benchmark/tree/732cb676358e09a83be77e4214dde56f0b7b6472) for numerical reproduction. Install the benchmark in both environments. The author environment needs its baseline and CorNet dependencies, GPy and a separately obtained R-Design checkout at `4a65a15`. Set `CORNET_SOURCE` to a [clean CorNet checkout at `38b9c37`](https://github.com/tobhatt/CorNet/tree/38b9c37d5a86bc87950945d6ddb1ceb5354a45ba). Obtain the [Prior Labs v2.5 regressor checkpoint](https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/main/tabpfn-v2.5-regressor-v2.5_default.ckpt) for both workers and verify SHA-256 `6e0308b7e5f3a8325b798b96d986b2b282c3608b1cda6e2991425a2a261d40b8`.

| Runtime | Author environment | Common TSR worker |
| --- | --- | --- |
| Python | 3.12.3 | 3.12.3 |
| TabPFN | 6.0.5 | 10.0.0 |
| PyTorch | 2.3.1+cu121 | 2.15.0 |
| NumPy / SciPy / scikit-learn | 1.26.4 / 1.12.0 / 1.7.2 | 2.5.4 / 1.18.1 / 1.9.1 |
| GPy / paramz | 1.13.2 / 0.9.6 | — |

Create two Python 3.12 environments on a CUDA node and use the versions in the table. After installing the recorded PyTorch build, install the checkout in the author environment with `pip install -e ".[baselines,cornet,causal-icm]" tabpfn==6.0.5` and in the common worker with `pip install -e ".[baselines]" tabpfn==10.0.0`, keeping the pinned SciPy, NumPy and scikit-learn versions in each. From the frozen checkout, use one task per case and seed. Substitute your environments, source checkouts and weights for the example directories. Place only the named `.ckpt` file in the author checkpoint directory. Give each task its own writable output, native work and TabPFN state directories.

```sh
mkdir -p shards/M0-90000/tabpfn-state
export HF_HUB_OFFLINE=1 TABPFN_DISABLE_TELEMETRY=1
export TABPFN_MODEL_CACHE_DIR="$PWD/weights"
export OBS_RCT_TABPFN_WEIGHTS_DIR="$PWD/weights"
export TABPFN_STATE_DIR="$PWD/shards/M0-90000/tabpfn-state"
export CORNET_SOURCE="$PWD/upstreams/CorNet"

rdesign-env/bin/python -m obs_rct_benchmark.adaptive_comparison \
  --config configs/adaptive_comparison_v1.toml --case M0 --seed 90000 \
  --rdesign-upstream upstreams/R-Design --rdesign-workdir shards/M0-90000/native \
  --tsr-python common-env/bin/python --output shards/M0-90000/result.json \
  --status-output shards/M0-90000/status.json
```

The score-free status file records scope, terminal outcomes, source and runtime identities, and a digest of its result file. Verify these records and digests for one accepted result per case and seed before aggregation. With all 768 results in the layout above:

```sh
rdesign-env/bin/python -m obs_rct_benchmark.adaptive_v1_analysis \
  --config configs/adaptive_comparison_v1.toml \
  --runs shards/*/result.json --output adaptive-v1-analysis.json
rdesign-env/bin/python scripts/verify_adaptive_v1_analysis.py
```

The production analyzer checks the full fit matrix and recomputes MSE from predictions and target effects. The second command checks pairing, Holm decisions and shard ingestion with independent fixture data. For the completed run, independent verification checked the retained predictions, true CATE vectors, terminal records and recomputed comparisons. The [published packet](../results/adaptive_v1/SCIENTIFIC_RESULT.md#coverage-and-reproduction) gives the verification record and data for checking the primary statistics without rerunning the models.

## Development recipes

Run the CPU fixture with the `baselines` extra installed:

```sh
python -m obs_rct_benchmark.adaptive_comparison \
  --config configs/adaptive_comparison_smoke.toml --output adaptive-smoke.json
```

The [R-Design fixture](../configs/adaptive_comparison_rdesign_smoke.toml) uses the separate author environment. The [ABC3 replay script](../scripts/replay_abc3_acquisition.py) compares scores and selections against a separate pinned checkout. Fixture seeds are disjoint from V1. The [reference recruitment study](ADAPTIVE.md) and [overlap and noise follow-up](ADAPTIVE_FOLLOWUP.md) each use their own estimators and budgets.

| Other implemented policy IDs | Criterion |
| --- | --- |
| `outcome_residual` | Disagreement between pilot pseudo-outcomes and observational ridge CATE |
| `obs_overlap` | Low estimated observational treatment support relative to the target reference |
| `mackay`, `mackay_subject` | Maximum arm-specific GP posterior variance with selected arms or fair-coin assignment |
| `abc3_paper` | ABC3 with prospective observation noise in the denominator from the paper |
| `budgeted_active` | Linear Appendix D rule combining ranked leverage, domain discrepancy and observational propensity extremity |
| `leverage` | Ridge leverage with additive uniform mass and a fixed outcome budget |
| `ace`, `ace_e` | Variance reduction for target ATE with selected arms or fair-coin assignment |
| `mu_bald`, `tau_bald`, `rho_bald`, `mu_rho_bald` | Trial-acquisition adaptations of Causal-BALD with a coupled GP and cross-arm prior correlation 0.5 |

[Budgeted Active](https://proceedings.mlr.press/v306/gao26z.html) · [Leverage sampling for CATE](https://arxiv.org/abs/2210.06594) · [ACE](https://arxiv.org/html/2306.07480#S3) · [Causal-BALD](https://arxiv.org/abs/2111.02275)
