# OBS–RCT Benchmark

The OBS–RCT Benchmark evaluates conditional average treatment effect (CATE) estimates from observational data (OBS) and randomized controlled trials (RCTs). Compare estimators at fixed sample sizes, estimate the contribution of OBS data to a given learner, or compare recruitment policies at a fixed number of revealed trial outcomes.

The package provides 31 synthetic presets with known target effects, 28 static recipes including controls, and a separate sequential recruitment track. Each study records the permitted inputs, coverage, paired results and reproduction instructions.

[Study results](results/README.md) · [How to interpret the comparisons](docs/REPORT.md) · [December 25 technical report (PDF)](https://github.com/snu-causality-lab/obs-rct-benchmark/releases/download/report-2026-12-25/obsrct_benchmark_icml.pdf) · [Quick start](#quick-start)

## What is implemented

### Methods

A recipe is a method with fixed settings. Run `obs-rct-benchmark list-methods` to list the 28 static recipes, including variants and controls.

| Method | Paper | Data used | Code | Results |
| --- | --- | --- | --- | --- |
| T-learner and DR-learner, each with Ridge or ExtraTrees | Standard baselines | RCT only, OBS only, or both pooled naively (T-learner); RCT only (DR-learner) | This package | [v1 core](results/v1_core/SCIENTIFIC_RESULT.md), figure below |
| RCT-only selector (`rct_selected`) | Propensity-normalized R-loss, based on Nie and Wager (2021) | RCT only | Selects one of four baseline learners by arm-stratified cross-validation | [Selector and evaluation](docs/REPORT.md#what-the-trial-only-selector-measures) |
| CorNet, with standardized inputs and with raw inputs (`cornet_raw`) | Hatt et al. (2022) | OBS and RCT | Authors' code at a pinned commit, cloned separately | [v1 core](results/v1_core/SCIENTIFIC_RESULT.md), figure below |
| DataFusionPPI | Jung and Yang (2026) | OBS and RCT | Authors' package at a pinned revision | [v1 core](results/v1_core/SCIENTIFIC_RESULT.md), figure below |
| Integrative R-learner, linear and quadratic bases | Wu and Yang (2022) | OBS and RCT | Authors' R code at a pinned commit | [Wave 2](results/v1_wave2/SCIENTIFIC_RESULT.md), [native panel](results/native_panel/SCIENTIFIC_RESULT.md) |
| Causal-ICM with borrowing fixed at ρ = 0.5 or selected by the paper's cross-validation, plus two source-restricted controls | Dimitriou et al. (2026) | OBS and RCT | Authors' code, hash-verified. The selected-ρ recipe follows the paper and the authors' tuning notebooks | [Wave 2](results/v1_wave2/SCIENTIFIC_RESULT.md), [selected-ρ addendum](results/v1_icm_selected/SCIENTIFIC_RESULT.md), [native panel](results/native_panel/SCIENTIFIC_RESULT.md), [GP experiment](results/gp_source_pilot/SCIENTIFIC_RESULT.md) |
| Honest causal forest | Athey, Tibshirani and Wager (2019) | RCT only | `grf` 2.6.1, pinned | [Wave 2](results/v1_wave2/SCIENTIFIC_RESULT.md), [native panel](results/native_panel/SCIENTIFIC_RESULT.md) |
| Two-stage residual (TSR) estimator and source-restricted controls | Gao et al. (2026) | OBS and RCT | Static reimplementation with a TabPFN offset and GP on trial residuals | [TSR study](results/tsr_study/SCIENTIFIC_RESULT.md), [wave 2](results/v1_wave2/SCIENTIFIC_RESULT.md) |

Optional recipes need more than the core install: R and pinned upstream code for Integrative R and the causal forest, the authors' code for Causal-ICM, and the `tsr` extra with a TabPFN checkpoint for TSR (GPU recommended). See [native settings](docs/V03_ADAPTERS.md), [installing upstream code](#public-upstream-methods) and the [TSR packet](results/tsr_study/README.md).

### Recruitment policies

[Adaptive v1](docs/ADAPTIVE_COMPARISON.md) compares uniform recruitment, Geometry, ABC3, ABC3 with randomized arms, R-Design and R-Design with zero offset during acquisition. ABC3 uses Gaussian-process variance reduction. R-Design uses the authors' acquisition score and two-stage residual estimator from pinned source. The [reference recruitment study](docs/ADAPTIVE.md) randomizes treatment throughout. The [overlap and noise check](docs/ADAPTIVE_FOLLOWUP.md) adds weak support and arm-specific noise scenarios.

### Scenarios

| Group | Presets | What varies |
| --- | --- | --- |
| Paper-based designs | 8 translations and 1 explicit extension from six papers | Each paper's own simulation, with adaptations stated |
| Structural mechanisms | M0–M11 | M0 has no hidden confounding. M1–M11 add hidden treatment selection of different shapes, effect complexity, study participation and source shift |
| Paired variants | C01–C10 | One stated change to a structural mechanism, other components kept |
| Recruitment follow-up | M12, M13 and the M0 noise pair | Weak OBS treatment overlap, weak OBS covariate coverage, or trial residual variance by arm and region |
| Empirical covariates | Your own IHDP NPZ/CSV or ACIC2016 CSV files | Hide selected covariates and generate new OBS/RCT samples with exact finite-population targets |
| Marginal sensitivity model | Constant Γ or a user-defined Γ(X) | Hidden treatment selection, controlled separately from outcomes and source shifts |

The six papers are CorNet, Experimental Grounding, the Integrative R-learner, Elastic Integrative analysis, power likelihood and CVCI. For four of them (Experimental Grounding, Elastic Integrative, power likelihood and CVCI) only the simulation design is included, not the estimator. The Integrative R-learner normal-target extension deliberately evaluates outside the Uniform[-1,1] trial support; the original paper and code use a Uniform[-1,1] test population. Variants of one source are not counted as independent papers. See the [paper cards](docs/PAPER_DGPS.md), [scenario descriptions](docs/COVERAGE.md) and [extraction notes](docs/DGP_EXTRACTION.md).

## Results at a glance

### Which estimator should I use?

The [static comparison](docs/REPORT.md#static-comparisons) uses OBS samples of 512 or 2,048 and trial training samples of 128 or 512. Each condition pairs 64 seeds. The figure shows two of the four budget pairs from the [core study](results/v1_core/SCIENTIFIC_RESULT.md). Each cell divides mean CATE MSE by the trial-only selector's mean in the same condition. Dots mark significant differences after Holm correction within each recipe. M11 is reported descriptively.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/v1_core_relative_mse_dark.svg">
  <img alt="Heatmap of each recipe's mean CATE MSE relative to rct_selected, an RCT-only learner chosen from trial data, for all 31 presets at two budgets, with dots marking Holm-significant differences" src="docs/figures/v1_core_relative_mse_light.svg">
</picture>

With 128 trial training rows, raw-input CorNet has significantly lower error than the selector in 51 of 60 conditions. In a descriptive comparison using the same CorNet fits, the mean is lower than the selector's in 56 of 60 conditions and lower than the trial-only causal forest's in 26 of 60. The difference is concentrated in the structural mechanisms and their paired variants. [Comparison by design group and trial size](docs/REPORT.md#sensitivity-to-the-trial-only-reference)

### How much do observational outcomes help?

Adding OBS data to the Causal-ICM GP improves its error in 109 of 120 conditions after correction against the same GP trained on the trial alone. Across the same 120 conditions, the combined fit improves on the trial-only selector in 38. The GP comparison measures the effect of OBS access, and the selector comparison measures the performance of the complete analysis. [Matched comparisons](docs/REPORT.md#adding-observational-data) · [Borrowing strength selected by cross-validation](results/v1_icm_selected/SCIENTIFIC_RESULT.md)

### When does performance change?

The [stress study](results/stress_cornet/SCIENTIFIC_RESULT.md) varies assumptions from the CorNet paper over eight experiments. As an effect modifier loses its signal in OBS outcomes, CorNet's mean MSE relative to the selector rises from 0.54 to 0.91 at RCT 128. The last two levels are unresolved. At RCT 512 the ratio rises from 0.99 to 2.10. The effect modifier remains in the covariates supplied to the estimator. [Stress addendum with the wave 2 recipes](results/stress_wave2/SCIENTIFIC_RESULT.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/stress_cornet_dark.svg">
  <img alt="Small multiples: for eight assumption dials and two trial sizes, each recipe's mean CATE MSE relative to rct_selected across four levels" src="docs/figures/stress_cornet_light.svg">
</picture>

## Who should enter the trial next?

The [adaptive v1 study](results/adaptive_v1/SCIENTIFIC_RESULT.md) starts six policies with the same 32-person randomized pilot. Each has 128 or 512 outcomes to spend, including the pilot. Changing the final estimator can change the answer.

| Comparison against uniform recruitment | Lower CATE MSE | Higher | Unresolved |
| --- | ---: | ---: | ---: |
| R-Design with the authors' TSR vs the trial-only selector | 4 | 7 | 11 |
| R-Design with the authors' TSR on both sides | 0 | 2 | 20 |
| ABC3 with per-arm GPs vs the trial-only selector | 0 | 7 | 15 |
| ABC3 with per-arm GPs on both sides | 1 | 2 | 19 |
| Geometry with ridge T-learners on both sides | 7 | 0 | 15 |
| Geometry with ExtraTrees T-learners on both sides | 0 | 0 | 22 |

Each row covers 11 synthetic mechanisms at two budgets, with 64 paired seeds per condition and a separate Holm correction across the 22 tests. At budget 128 in M0, changing the estimator from the selector to TSR under uniform recruitment reduces mean MSE by 0.355. Switching to R-Design with TSR fixed adds 0.106, for a complete difference of −0.249. The policy change is unresolved after correction. [Paired differences and standard errors](docs/REPORT.md#separating-the-changes-in-policy-and-estimator)

![All 26 paired comparisons of CATE mean squared error at budgets 128 and 512. Downward teal triangles indicate lower error, upward orange triangles higher error and gray cells unresolved comparisons.](docs/figures/adaptive_v1.svg)

The IDs identify rows in [the comparison data](results/adaptive_v1/comparisons.json). ABC3 coin randomizes treatment. R-Design zero removes the OBS offset during acquisition. The common TSR uses the benchmark implementation. M11 has separate [descriptive summaries](results/adaptive_v1/SCIENTIFIC_RESULT.md#m11). See the [design](docs/ADAPTIVE_COMPARISON.md) and [matrix renderer](scripts/render_adaptive_matrix.py).

A [uniform-recruitment check](results/rdesign_stage0/README.md) and a [study of updating the OBS offset](results/rdesign_trust/README.md) use different seeds and budgets. The latter takes top-ranked batches, while adaptive v1 samples by softmax. Their results are reported separately.

## Quick start

Python 3.11 or newer is required. The core uses NumPy; the baseline extra adds scikit-learn.

```bash
git clone https://github.com/snu-causality-lab/obs-rct-benchmark.git
cd obs-rct-benchmark
python -m pip install -e '.[baselines,test]'
obs-rct-benchmark list-methods
obs-rct-benchmark run --config configs/quickstart.toml --output outputs/quickstart
```

The runner writes per-replicate records, a machine-readable summary and a Markdown report. `--resume` checks that the configuration is unchanged and skips finished records; changed configurations and duplicate IDs are rejected. Failures or incomplete coverage produce a nonzero exit and remain visible.

For execution coverage across all 31 presets:

```bash
obs-rct-benchmark run --config configs/smoke.toml --output outputs/catalog-smoke
```

The full test suite and release checks are separate from these small examples:

```bash
python -m pytest
python scripts/check_release.py
```

Quickstart uses two designs and two seeds; catalog smoke uses all 31 designs and the same two seeds. Both use OBS 120, RCT training 60, tuning 30, test 30 and evaluation 128 rows per design/seed. These bounded examples check execution, not method rankings. See [verification scopes](docs/VERIFICATION.md) and [stored examples](results/README.md#original-alpha-execution-examples).

## Read the results

Use the [results index](results/README.md) to find a study's target population, coverage, failures and reproduction instructions. The [verification guide](docs/VERIFICATION.md) describes the computational checks for each study. All reported mechanisms were inspected during development. Fresh seeds measure sampling variation within those designs.

## More on the scenarios

The [empirical-data interface](docs/DATASETS.md#local-file-adapters) reads separately obtained files and defines new semi-synthetic OBS/RCT problems; it does not preserve the source experiment's treatment assignments or noisy outcomes. The [Γ/Γ(X) factory](docs/SENSITIVITY.md) preserves a specified marginal propensity and checks the sensitivity bound at evaluated covariates. Configuration files support constant and logistic Γ profiles; the Python API accepts pointwise callbacks. The factory implements one configurable construction within the marginal sensitivity model.

## Choose an evaluation track

- **Static estimation:** compare fixed observed-data recipes across named conditions and OBS/RCT sample budgets. Optional condition labels let one DGP appear at several budgets without changing its sampling seed. Reports show each condition's scores, paired differences, eligible intervals and failures. See the [protocol](docs/PROTOCOL.md) and [budget-grid example](docs/EXTENDING.md).
- **Sequential recruitment.** Reveal a common pilot and choose additional subjects from an outcome-hidden trial pool. Every acquired outcome is charged. The [reference study](docs/ADAPTIVE.md) fixes randomization. [Adaptive v1](docs/ADAPTIVE_COMPARISON.md) also evaluates policies that choose subjects and arms jointly.

## Learn with notebooks

Start with the [executed notebook tutorials](notebooks/README.md). They combine editable controls, explanations, plots and small checks:

1. [First comparison](notebooks/01_first_comparison.ipynb): generate OBS/RCT samples, compare fixed baselines and interpret CATE/region errors.
2. [Gamma and assumptions](notebooks/02_gamma_and_assumptions.ipynb): separate hidden treatment selection, outcome loadings and source shifts.
3. [Empirical covariates](notebooks/03_empirical_covariates.ipynb): understand masking, coarsening and displayed-X targets; optionally connect your IHDP/ACIC files.
4. [Custom methods and reproducibility](notebooks/04_custom_method_and_reproducibility.ipynb): add an estimator, read paired comparisons, preserve failures and resume runs.
5. [Multi-source identification](notebooks/05_multisource_identification.ipynb): enumerate a counterexample where complementary RCT covariates do not identify joint CATE. This is a mathematical tutorial; the package's current source contract is unchanged.

Install `python -m pip install -e '.[baselines,notebooks]'` for JupyterLab and execution dependencies. The default notebooks use synthetic data and include stored outputs; no external dataset or official method checkout is needed. Their small runs are teaching examples, not method-ranking evidence.

## Public upstream methods

DataFusionPPI is optional and installed from the revision recorded in [sources.lock.toml](sources.lock.toml):

```bash
python -m pip install -e '.[datafusionppi]'
```

The CorNet adapter uses a separate, clean checkout because upstream code is not bundled:

```bash
python -m pip install -e '.[cornet]'
git clone https://github.com/tobhatt/CorNet.git _upstreams/CorNet
git -C _upstreams/CorNet checkout 38b9c37d5a86bc87950945d6ddb1ceb5354a45ba
export CORNET_SOURCE="$PWD/_upstreams/CorNet"
obs-rct-benchmark run --config configs/official_smoke.toml --output outputs/official-smoke
```

The official smoke configuration uses reduced CorNet training epochs to verify integration. Default adapter settings use 500 source epochs and 200 correction epochs, a three-layer width-25 representation, full-batch SGD and optional OBS-fitted standardization. CorNet fits the representation on OBS and the released armwise correction on RCT training data. DataFusionPPI uses its own three-way rotated splits within the RCT training sample. These fixed recipes do not consume the separate RCT tuning sample. The [protocol](docs/PROTOCOL.md) describes sample use and optimization.

The RCT-only forest uses a separately built, pinned `grf` installation, known trial assignment probabilities and native outcome nuisances. Its [installation and build-record instructions](docs/CAUSAL_FOREST.md#source-installation-and-runtime-binding) preserve a pristine upstream checkout and bind the selected source, installed package and runtime evidence. Upstream code is not bundled.

The benchmark's MIT license covers its original code. External sources retain their own terms; public availability alone is not a redistribution license. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Evaluation contract

`TrainingView` separates OBS training, RCT training, RCT tuning and permitted outcome-free target covariates. The [GP source controls](docs/GP_SOURCE_PILOT.md) and [RCT-only forest](docs/CAUSAL_FOREST.md) use narrower included-sample-only entries. `eval_X` is for prediction only; preprocessing, density estimation and adaptation use permitted training data or a separate `target_reference`. Latent confounders, evaluation outcomes and effect truth remain evaluator-owned. The interface helps prevent accidental leakage; it is not a security sandbox.

Supported generators supply an independent target-covariate sample when `n_target_reference>0`; the default is none. `rct_test` is reserved for evaluator factual diagnostics. CATE scoring uses `eval_tau` at `eval_X`, without RCT test outcomes. Methods within a scenario/seed receive identical permitted samples. See the [protocol](docs/PROTOCOL.md) and [extension guide](docs/EXTENDING.md) for role, prediction and failure contracts.

CATE MSE is `mean((prediction - target_cate)**2)`; per-replicate root-PEHE is its square root. Paired comparisons use shared replicate seeds and retain failed/missing cases. Generic Student-t uncertainty requires complete pairs, at least two seed blocks and [metric-specific permission](docs/INFERENCE.md) in every contributing condition. Under Student-t(3) outcome noise, mean-MSE uncertainty is not reported; root-PEHE has a separate policy. Native, external and custom recipes need explicit assumptions. Permission does not establish finite variance or reliable small-sample coverage; frozen studies retain their own analysis rules.

Paper translations, constructed stresses and empirical-covariate designs answer different questions. Empirical targets condition on displayed covariates; dropping a covariate need not create residual confounding in a finite empirical distribution. A common Γ treatment-selection bound can coexist with different outcome loadings and source shifts. The [dataset contract](docs/DATASETS.md#local-file-adapters) and [sensitivity model](docs/SENSITIVITY.md) state these distinctions.

## Add a method or DGP

Use the public package from a separate research repository and implement `fit_predict(training, eval_X, *, seed)`. The [custom-method example](examples/run_custom_method.py) and [extension guide](docs/EXTENDING.md) show the interface. The benchmark does not need access to that research repository.

Contributions should include source attribution, explicit adaptations and checks of the target and information contract. See [CONTRIBUTING.md](CONTRIBUTING.md). Cite this software using [CITATION.cff](CITATION.cff), and cite the original papers for the designs or methods used.

## References

These research sources have different roles in the benchmark. A translated DGP does not imply that the paper's estimator is implemented.

| Paper | DGP translation | Method adapter |
| --- | --- | --- |
| Hatt et al. (2022), [Combining Observational and Randomized Data for Estimating Heterogeneous Treatment Effects](https://arxiv.org/abs/2202.12891v1) | CorNet simulation | Optional official CorNet |
| Kallus, Puli and Shalit (2018), [Removing Hidden Confounding by Experimental Grounding](https://arxiv.org/abs/1810.11646v1) | Experimental Grounding simulation | Not included |
| Wu and Yang (2022), [Integrative R-learner of heterogeneous treatment effects combining experimental and observational studies](https://proceedings.mlr.press/v177/wu22a.html) | Two translations and an explicit target extension | Optional native linear/quadratic recipes |
| Yang et al. (2022), [Elastic Integrative Analysis of Randomized Trial and Real-World Data for Treatment Heterogeneity Estimation](https://arxiv.org/abs/2005.10579v3) | Elastic Integrative simulation | Not included |
| Lin, Tarp and Evans (2025), [Combining experimental and observational data through a power likelihood](https://academic.oup.com/biometrics/article/81/1/ujaf008/8016472) | Paper and supplement variants | Not included |
| Yang et al. (2025), [Cross-Validated Causal Inference: a Modern Method to Combine Experimental and Observational Data](https://arxiv.org/abs/2511.00727v1) | CVCI linear simulation | Not included |
| Jung and Yang (2026), [Prediction-Powered Data Fusion for Treatment Effect Estimation](https://arxiv.org/abs/2610.12332v2) | Not included | Optional official DataFusionPPI |
| Dimitriou et al. (2026), [Causal-ICM](https://proceedings.mlr.press/v323/dimitriou26a.html) | No source-paper DGP translation; a separate [controlled GP experiment](results/gp_source_pilot/README.md) is available | Optional native GP recipes with fixed or selected rho, and source controls |
| Athey, Tibshirani and Wager (2019), [Generalized Random Forests](https://arxiv.org/abs/1610.01271) | Not included | Optional RCT-only honest `grf` recipe |
| Gao et al. (2026), [Observationally Informed Adaptive Causal Experimental Design](https://arxiv.org/abs/2603.03785v1) (R-Design) | Uses structural benchmark mechanisms in adaptive v1 | Static TSR reimplementation and a separate adapter for author-code acquisition and TSR |
| Cha and Lee (2024), [ABC3: Active Bayesian Causal Inference with Cohn Criteria in Randomized Experiments](https://arxiv.org/abs/2412.11104v1) (ABC3) | Uses structural benchmark mechanisms in adaptive v1 | Variance-reduction recruitment checked against the authors' code |
| Hollmann et al. (2025), [Accurate predictions on small data with a tabular foundation model](https://doi.org/10.1038/s41586-024-08328-6) (TabPFN v2) | Not included | OBS prediction model in TSR |
| Nie and Wager (2021), [Quasi-oracle estimation of heterogeneous treatment effects](https://doi.org/10.1093/biomet/asaa076) | Not included | Basis of the selection score in `rct_selected`; not a fusion method |

For empirical benchmark provenance, see Hill (2011), [Bayesian Nonparametric Modeling for Causal Inference](https://doi.org/10.1198/jcgs.2010.08162), and Dorie et al. (2019), [Automated versus Do-It-Yourself Methods for Causal Inference: Lessons Learned from a Data Analysis Competition](https://doi.org/10.1214/18-STS667). [Dataset sources and terms](docs/DATASETS.md) distinguish the original IHDP archive, semi-synthetic IHDP releases and the ACIC2016 package. No dataset is bundled with this repository.

For benchmark-design background, Curth, Svensson, Weatherall and van der Schaar (2021), [Really Doing Great at Estimating CATE? A Critical Look at ML Benchmarking Practices in Treatment Effect Estimation](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/2a79ea27c279e471f4d180b08d62b00a-Abstract-round2.html), examines how semi-synthetic assumptions and evaluation metrics affect CATE comparisons.
