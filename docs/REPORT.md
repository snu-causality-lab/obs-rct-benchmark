# AI-generated technical report

[Read the PDF](https://github.com/snu-causality-lab/obs-rct-benchmark/releases/download/report-2026-12-25/obsrct_benchmark_icml.pdf) · [Report snapshot](https://github.com/snu-causality-lab/obs-rct-benchmark/releases/tag/report-2026-12-25) · [Document and evidence identities](report_provenance.json)

The December 25, 2026 edition has **10 main-text pages and 70 pages in total**. This AI-generated research draft has no assigned human author list and has not undergone peer review. The [November edition](https://github.com/snu-causality-lab/obs-rct-benchmark/releases/tag/report-2026-11-17) remains available.

## Adaptive recruitment (Section 7, Appendix J)

**Does choosing the next participant improve the final estimate?** Figure 4 on page 9 separates the performance of each complete procedure from the effect of recruitment with the final estimator fixed. The [study](../results/adaptive_v1/SCIENTIFIC_RESULT.md) charges every outcome, including the shared randomized pilot. The two budgets are prefixes of one path.

![26 comparisons by mechanism and outcome budget. A downward triangle favors the indicated policy, an upward triangle favors the reference and gray is unresolved.](figures/adaptive_v1.svg)

- R-Design with the authors’ TSR has four significant decreases and seven increases in target CATE MSE against uniform recruitment with the trial-only selector. With TSR fixed, the same recruitment policy has two increases and no significant decrease.
- ABC3 has seven increases and no significant decrease against that selector. With its per-arm GPs fixed it has one decrease and two increases.
- Geometry has seven decreases and no significant increase with ridge regression. All 22 comparisons with ExtraTrees are unresolved.

Each row uses Holm correction over its own 22 conditions at budgets 128 and 512. The [design guide](ADAPTIVE_COMPARISON.md) defines the six policies and the references. Tables 39–41 on pages 68–69 give examples with different references, arm balance and M11 quartiles. Heavy-tailed M11 has no hypothesis tests. The [renderer](../scripts/render_adaptive_matrix.py) reads the [published decisions](../results/adaptive_v1/comparisons.json) without refitting. Run it from the repository root with the analysis extra installed.

~~~sh
python scripts/render_adaptive_matrix.py --svg outputs/adaptive_v1.svg --manuscript-dir outputs/adaptive_assets
~~~

Table 42 on page 70 gives the [uniform model check](../results/rdesign_stage0/README.md) and [offset study](../results/rdesign_trust/README.md). They use separate fixture seeds and budgets of 64 and 128. The latter uses top-ranked batches. Its results cannot be pooled with softmax recruitment in adaptive v1. The [overlap and noise check](ADAPTIVE_FOLLOWUP.md) uses one seed for implementation checks only.

## Static comparisons (Section 6, Appendix E)

The program compares 27 registered recipes on a 124-condition grid. The reference, `rct_selected`, uses out-of-fold trial loss to choose a trial-only learner. Tests pair 64 fresh seeds within each comparison and apply Holm correction within each recipe. A failed condition stays untested. Each wave's plan, analyzer and checker were committed before its first fit.

| Study | Executed scope | Readout |
| --- | --- | --- |
| [v1 core study](../results/v1_core/SCIENTIFIC_RESULT.md) | 12 recipes × 124 conditions × 64 seeds; 94,962 of 94,976 fits | CorNet with raw inputs better in 88 of 120 conditions and worse in 7; DataFusionPPI better in 14 of 116 and worse in 43 |
| [Wave 2](../results/v1_wave2/SCIENTIFIC_RESULT.md) | Integrative R, causal forest, Causal-ICM and TSR in four environments; 182,336 of 182,528 fits | Linear Integrative R better in 62 and worse in 8; OBS helps Causal-ICM's GP in 109 of 120; TSR worse in 80 to 86; the RCT-only forest beats the reference in 38 of 60 |
| [Selected-ρ addendum](../results/v1_icm_selected/SCIENTIFIC_RESULT.md) | Causal-ICM with the paper's borrowing selection, core grid and stress dials; 60,160 of 60,160 fits | ρ ≥ 0.9 in 82% of core and 92% of stress fits. Against ρ = 0.5: 32 better and 17 worse of 120 core conditions (16 and 14 with the smaller trial), 35 and 2 of 64 stress conditions |
| [Stress study 1](../results/stress_cornet/SCIENTIFIC_RESULT.md) and [addendum](../results/stress_wave2/SCIENTIFIC_RESULT.md) | Eight dials from CorNet's stated assumptions × four levels × two trial sizes × 64 seeds; 143,360 fits | A hidden effect modifier undoes CorNet; linear Integrative R holds (46 better, 1 worse of 64), but a shifted target reverses it with the smaller trial |
| [TSR study](../results/tsr_study/SCIENTIFIC_RESULT.md) | Reimplemented TSR and controls × 124 conditions × 64 seeds | 4 wins and 49 losses against its own RCT-only GP |
| [Paper-reported values](../results/reported_values/README.md) | CorNet Figure 3 and Integrative R Tables 1–2, rerun with the authors' code | The adapters agree with the released code, CorNet's once input standardization is off; the released code does not reproduce CorNet's published values from 236 OBS rows upward |

The reference is realistic, not strong: in the median preset it has 1.3 times the error of its best candidate. Beating it is competitiveness at equal trial labels; only the matched Causal-ICM and TSR contrasts isolate what OBS adds.

## Earlier studies (Section 8, Appendices F–I)

The five October studies keep their numbers, assets and inference: the [full catalog](../results/catalog_study/SCIENTIFIC_RESULT.md), the [controlled GP experiment](../results/gp_source_pilot/SCIENTIFIC_RESULT.md), the [native/default panel](../results/native_panel/SCIENTIFIC_RESULT.md), the [matched-M2 comparison](../results/reference_study/SCIENTIFIC_RESULT.md) and [charged recruitment](../results/adaptive_reference/SCIENTIFIC_RESULT.md). The catalog withheld all 472 joint decisions after 21 failures; the v1 core study reruns its grid on fresh seeds.

## Limits

The synthetic mechanisms were inspected during development. Fresh seeds measure sampling variation within these designs. The static stress tests target CorNet's assumptions. The selected-ρ addendum reuses seeds whose fixed-ρ results were known. Acquisition assumes immediate outcomes and does not charge screening or compute. AI agents conducted the studies. Independent computational checks have the [documented scopes](VERIFICATION.md). Each [result packet](../results/README.md) records the evidence for its study.
