# Adaptive recruitment at equal trial-outcome budgets

We compare estimates of conditional average treatment effects (CATEs) using mean squared error (MSE) in the target population. Against uniform recruitment with the trial-only learner `rct_selected`, the complete R-Design procedure had significantly lower error in four of 22 primary conditions and higher error in seven. The complete ABC3 procedure had higher error in seven and unresolved differences in fifteen. Holding each author's estimator fixed, adaptive recruitment produced one significant improvement for ABC3 and none for R-Design.

The study uses 64 seeds in each of 12 [synthetic mechanisms, M0–M11](../../docs/COVERAGE.md#structural-mechanisms). Within a case and seed, the six policies share the observational data, candidate pool, randomized 32-person pilot and target scoring sample. Budgets of 128 and 512 revealed outcomes include the pilot and are prefixes of one recruitment path. The 16 reserved pilot outcomes leave 112 or 496 fitting rows. Policies can use an independent outcome-free target reference for acquisition. The [design and run instructions](../../docs/ADAPTIVE_COMPARISON.md) specify the six policies, final estimators and data access.

## Complete procedures

The reference is uniform recruitment with `rct_selected`, which selects an estimator using trial data. Each row compares a recruitment policy and its author's final estimator with that reference. An entry lists cases with lower or higher CATE MSE after two-sided paired t-tests over the 64 seeds and Holm correction at 0.05 within each comparison's 22 M0–M10 conditions. The remaining cases are unresolved.

| Procedure | Outcome budget | Lower MSE | Higher MSE | Unresolved |
| --- | ---: | --- | --- | ---: |
| ABC3 with its per-arm GP | 128 | — | M1, M8, M9 | 8 |
| ABC3 with its per-arm GP | 512 | — | M1, M2, M8, M9 | 7 |
| R-Design with author-code TSR | 128 | M0, M1, M7 | M3, M4, M6, M8 | 4 |
| R-Design with author-code TSR | 512 | M0 | M2, M3, M4 | 7 |

At budget 128 in M0, the complete R-Design procedure reduces mean MSE by 0.249. With uniform recruitment, switching from the selector to TSR lowers the mean by 0.355. Changing the policy with TSR fixed then raises the mean by 0.106. That policy difference is unresolved. The decomposition uses the original paired seeds. [Examples, Monte Carlo standard errors and reproduction](../../docs/REPORT.md#separating-the-changes-in-policy-and-estimator)

## Holding the final estimator fixed

With the same per-arm Gaussian processes (GPs) in both procedures, ABC3 improves in M5 at 128 outcomes and has two significant increases at 512. In M5 at 128, the GP under uniform recruitment has mean MSE 0.219 higher than the selector, and changing the policy with the GP fixed cuts it by 0.186. With the same author-code two-stage residual estimator (TSR), R-Design versus uniform had unresolved differences in all 11 conditions at 128 outcomes and two higher-MSE conditions at 512. Geometry with the common ridge T-learner had seven lower-MSE conditions across the two budgets and zero higher-MSE conditions. Both component comparisons were unresolved in all 22 conditions. They compare ABC3's arm selection with fair-coin assignment and R-Design's observational offset with zero offset during acquisition.

The [full comparisons](comparisons.json) give condition-level results for all 26 comparisons and diagnostics for all six recruitment policies. Every policy and budget had both arms represented in all 768 prefixes. The arm totals and covariate balance statistics describe the acquired samples.

## M11

For M11, heavy-tailed outcome noise has no finite fourth moment, so the packet reports medians and quartiles only. Differences use the alternative's MSE minus the reference's MSE. The table gives the complete-procedure contrasts over 64 paired seeds.

| Procedure | Outcome budget | First quartile | Median | Third quartile |
| --- | ---: | ---: | ---: | ---: |
| ABC3 with its per-arm GP | 128 | −0.0142 | 0.3068 | 0.6446 |
| ABC3 with its per-arm GP | 512 | −0.0730 | 0.0109 | 0.1451 |
| R-Design with author-code TSR | 128 | −0.5587 | −0.1744 | 0.2275 |
| R-Design with author-code TSR | 512 | −0.2700 | −0.1466 | −0.0367 |

The comparisons describe synthetic mechanisms inspected during benchmark development. They assume immediate outcome availability and charge the outcomes revealed.

## Coverage and reproduction

All 768 shards, 4,608 recruitment paths, 9,216 budget prefixes and 47,616 fits completed. Four interrupted attempts were retried under the same task settings. Independent checks matched all shard receipts before aggregation, recomputed every CATE MSE, checked all 36,608 primary paired differences and verified the decisions and M11 summaries.

- [Comparisons and acquisition diagnostics](comparisons.json) gives aggregate estimates, adjusted p-values, coverage and descriptive results.
- [128-outcome differences](paired_deltas_128.csv) and [512-outcome differences](paired_deltas_512.csv) give one value per primary comparison, case and seed. The zero-based comparison index identifies an entry in `comparisons.json`.
- [Producer and verification record](provenance.json) identifies the exact producer, configuration, retained analysis and verification. Model fits can be regenerated with the [recorded recipe](../../docs/ADAPTIVE_COMPARISON.md#reproduce-v1).
