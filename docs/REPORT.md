# Reading the OBS–RCT benchmark

The benchmark measures conditional average treatment effect (CATE) error at a declared target population. The comparison depends on the decision an analyst faces.

| Decision | Comparison |
| --- | --- |
| Can observational outcomes improve this estimator? | Fit the same model with and without observational (OBS) data. Keep the trial outcomes fixed. |
| Which analysis should I use? | Compare complete procedures with the trial-only alternatives available to the analyst. |
| Which trial outcome should I collect next? | Hold the final estimator and outcome budget fixed. Compare rules for choosing participants and assigning treatments. |

The [December 25 technical report](https://github.com/snu-causality-lab/obs-rct-benchmark/releases/download/report-2026-12-25/obsrct_benchmark_icml.pdf) is an AI-generated draft with 10 main-text pages and 70 pages in total. It has not undergone peer review. The [release](https://github.com/snu-causality-lab/obs-rct-benchmark/releases/tag/report-2026-12-25) carries the [document and evidence identities](https://github.com/snu-causality-lab/obs-rct-benchmark/blob/report-2026-12-25/docs/report_provenance.json). Section and page numbers below refer to that PDF. The [results index](../results/README.md) includes the separate studies and their reproduction instructions.

## Static comparisons

Section 6 and Appendix E cover the [core study](../results/v1_core/SCIENTIFIC_RESULT.md), [wave 2](../results/v1_wave2/SCIENTIFIC_RESULT.md) and the [borrowing-selection addendum](../results/v1_icm_selected/SCIENTIFIC_RESULT.md). The program runs 27 recipes, including the reference, on a grid of 31 designs and four budget pairs. Tests pair the same 64 seeds and use Holm correction within each recipe. Failed conditions stay untested. Trial sizes of 128 and 512 count fitting rows. The 32 reserved tuning rows go unused.

### What the trial-only selector measures

`rct_selected` selects one of four trial-only learners by five-fold, arm-stratified out-of-fold residual loss, then refits it on all trial fitting rows. The loss divides squared residuals by the known randomization variance, `e(X)(1 − e(X))`. For fixed predictions and a fixed outcome nuisance, the expected loss difference on an independent randomized draw equals the difference in trial-population CATE MSE. Arm-stratified folding makes validation assignments dependent on the training split, so that identity does not justify conditional unbiasedness of the implemented selection scores. The evaluator measures the refitted learner's CATE error on separate target draws. Six presets have a target population that differs from the trial's, and C08 changes the conditional effect itself. [Selector implementation](../src/obs_rct_benchmark/methods.py)

### Sensitivity to the trial-only reference

CorNet with raw inputs has significantly lower error than the selector in 51 of 60 conditions at RCT 128, with zero significant increases. At RCT 512 the counts are 37 and seven. The trial-only causal forest itself improves on the selector in 38 of 60 distinct trial conditions across the two sizes.

To see how the choice of reference matters, compare the **same CorNet means** with the selector and the forest. Each count below is the number of conditions where CorNet has lower mean CATE MSE across 64 seeds. The ratios are medians of the condition-level CorNet-to-reference mean MSE ratios.

| Trial fitting rows | Designs | Conditions | Lower vs selector | Lower vs forest | Ratio vs selector | Ratio vs forest |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | All | 60 | 56 | 26 | 0.59 | 1.10 |
| 128 | Structural | 22 | 20 | 6 | 0.58 | 1.17 |
| 128 | Paired variants | 20 | 20 | 4 | 0.59 | 1.16 |
| 128 | From papers | 18 | 16 | 16 | 0.58 | 0.29 |
| 512 | All | 60 | 42 | 29 | 0.74 | 1.03 |
| 512 | Structural | 22 | 16 | 7 | 0.76 | 1.30 |
| 512 | Paired variants | 20 | 18 | 6 | 0.67 | 1.16 |
| 512 | From papers | 18 | 8 | 16 | 1.21 | 0.24 |

This post hoc comparison uses no significance thresholds. Join the core `cornet_raw` and `rct_selected` rows with wave 2's `native_r` rows for `rct_causal_forest` and `rct_selected` by the full `scenario` key, which includes both sample sizes. The selector means agree across studies. Omit M11, retain the two OBS sizes and tabulate by trial size and design group. Both OBS sizes share the trial-only scores, so the counts describe the grid. [Core condition means](../results/v1_core/condition_scores.csv) · [Wave 2 condition means](../results/v1_wave2/condition_scores.csv)

### Adding observational data

At fixed borrowing strength, Causal-ICM with OBS significantly improves on its own trial-only GP in 109 of 120 conditions. Against the four-candidate selector, it improves in 38 of the same 120 conditions. Benchmarked two-stage residual estimation (TSR) is worse than its trial-only GP in 44 to 48 conditions across three TabPFN releases. These matched controls exclude OBS data from fitting and hyperparameter estimation. [Wave 2 results](../results/v1_wave2/SCIENTIFIC_RESULT.md)

The [CorNet stress study](../results/stress_cornet/SCIENTIFIC_RESULT.md) reduces an effect modifier's signal in OBS outcomes at fixed bias variance. The covariate remains available to the model. CorNet's error ratio to the selector moves from 0.54 to 0.91 with 128 trial rows and is unresolved at the two strongest levels. With 512 rows it rises from 0.99 to 2.10 and is significantly higher from level 1 onward. The study measures prediction error. What information the fitted representation preserves remains an open question.

## Adaptive recruitment

Section 7, Figure 4 on page 9 and Appendix J report six policies with a common randomized 32-person pilot. Budgets of 128 and 512 count all revealed outcomes, including 16 reserved for tuning. The two budgets are prefixes of one path. Each row uses Holm correction across 11 mechanisms and two budgets. M11 is summarized separately by quartiles. [Study results](../results/adaptive_v1/SCIENTIFIC_RESULT.md) · [Design and reproduction](ADAPTIVE_COMPARISON.md)

![Paired policy comparisons over 22 conditions. Downward and upward triangles show significantly lower and higher error. Gray cells are unresolved.](figures/adaptive_v1.svg)

With its own final estimator, R-Design has four significant improvements and seven increases against uniform recruitment with `rct_selected`. With TSR fixed, it has two increases and zero significant improvements. ABC3 with its per-arm GPs has one improvement when the same GPs are used under uniform recruitment. The complete ABC3 procedure has seven increases and zero significant improvements against the selector. Geometry has seven improvements with ridge and 22 unresolved comparisons with ExtraTrees.

### Separating the changes in policy and estimator

For each seed, write `L(p,f)` for the MSE with adaptive policy `p` and its estimator `f`, `u` for uniform recruitment with randomized treatment and `s` for the selector. The complete difference `L(p,f) − L(u,s)` is the sum of the policy change `L(p,f) − L(u,f)` and the estimator change `L(u,f) − L(u,s)`. This comparison switches estimators on the uniform path, then switches policies with that estimator fixed.

| Procedure | Mechanism | Budget | Complete change | Policy change | Estimator change |
| --- | --- | ---: | ---: | ---: | ---: |
| R-Design with TSR | M0 | 128 | −0.249 (0.064) | +0.106 (0.052) | −0.355 (0.037) |
| R-Design with TSR | M1 | 128 | −0.204 (0.036) | +0.009 (0.030) | −0.212 (0.028) |
| R-Design with TSR | M7 | 128 | −0.219 (0.044) | −0.030 (0.036) | −0.190 (0.037) |
| R-Design with TSR | M0 | 512 | −0.119 (0.011) | −0.007 (0.005) | −0.111 (0.010) |
| ABC3 with per-arm GPs | M5 | 128 | +0.034 (0.052) | −0.186 (0.057) | +0.219 (0.049) |

Uniform recruitment with TSR already lowers mean error in all four conditions where the complete R-Design procedure significantly improves. In M5 at budget 128, ABC3's policy improves with the GP fixed, while replacing the selector with the GP under uniform recruitment raises mean error. The table gives paired means with Monte Carlo standard errors in parentheses. The estimator column is post hoc. The original tests cover the complete and policy columns.

To reproduce the estimator column, subtract comparison 21 from 23 for R-Design or 20 from 22 for ABC3 inside each case, budget and seed. The IDs are zero-based. Average the 64 differences and divide their sample standard deviation by √64 for the standard error. The same calculation applies to all 44 combinations of procedure, mechanism and budget for M0–M10. [Comparison definitions](../results/adaptive_v1/comparisons.json) · [128-outcome pairs](../results/adaptive_v1/paired_deltas_128.csv) · [512-outcome pairs](../results/adaptive_v1/paired_deltas_512.csv)

Appendix J.3 covers the separate [uniform model check](../results/rdesign_stage0/README.md) and [offset study](../results/rdesign_trust/README.md) at budgets 64 and 128. The latter uses top-ranked batches. Adaptive v1 uses softmax sampling. The [overlap and noise follow-up](ADAPTIVE_FOLLOWUP.md) is an implementation check on one seed.

## Reproduction and scope

Each [study packet](../results/README.md) records the population, budget, permitted inputs, code, seeds and analysis rule. The five earlier studies in Section 8 and Appendices F–I use their own comparisons. To render the adaptive matrix from the stored decisions, run the following from the repository root with the analysis extra installed.

~~~sh
python scripts/render_adaptive_matrix.py --svg outputs/adaptive_v1.svg --manuscript-dir outputs/adaptive_assets
~~~

All benchmark mechanisms were inspected during development. Fresh seeds measure sampling variation within those mechanisms. Sequential acquisition assumes immediate outcomes and charges only revealed trial outcomes. AI agents conducted the studies, and the [verification guide](VERIFICATION.md) describes the scope of independent computational checks.
