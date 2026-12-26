# Results and execution examples

Start with the [comparison guide](../docs/REPORT.md) for the static and recruitment results and the [December 25 technical report](https://github.com/snu-causality-lab/obs-rct-benchmark/releases/tag/report-2026-12-25) for the published PDF and its snapshot. Each study packet specifies the target, permitted data, producer and analysis rule.

| Study | Coverage | Question and readout |
| --- | ---: | --- |
| [Adaptive v1](adaptive_v1/SCIENTIFIC_RESULT.md) | 47,616 / 47,616 fits, 768 shards | Six policies at 128 and 512 paid outcomes. Compare complete procedures and policies with their final estimator fixed. The [paired decomposition](../docs/REPORT.md#separating-the-changes-in-policy-and-estimator) shows how estimates change when the policy and estimator are switched separately. |
| [R-Design model check](rdesign_stage0/README.md) | 1,792 / 1,792 fits | Uniform recruitment with alternative final estimators, plus an adapter replay. |
| [R-Design offset study](rdesign_trust/README.md) | 1,280 / 1,280 paths | Separate 64- and 128-outcome study of estimation and top-ranked acquisition. |
| [v1 core study](v1_core/SCIENTIFIC_RESULT.md) | 94,962 / 94,976 fits, 14 failures | Trial-only selection as a reference across a 124-condition grid. CorNet with raw inputs has lower error in 88 of 120 conditions after correction. |
| [Wave 2](v1_wave2/SCIENTIFIC_RESULT.md) | 182,336 / 182,528 fits, 192 failures | Adds Integrative R, the trial-only forest, Causal-ICM and TabPFN/TSR comparisons on the core grid. [Core vs forest sensitivity](../docs/REPORT.md#sensitivity-to-the-trial-only-reference) uses the same CorNet predictions. |
| [Selected-ρ addendum](v1_icm_selected/SCIENTIFIC_RESULT.md) | 60,160 / 60,160 fits | Causal-ICM with cross-validated borrowing on the core grid and the stress conditions. |
| [Stress study 1](stress_cornet/SCIENTIFIC_RESULT.md) | 49,152 / 49,152 fits | Twelve recipes over 64 conditions that vary assumptions from CorNet's paper. |
| [Stress addendum](stress_wave2/SCIENTIFIC_RESULT.md) | 94,208 / 94,208 fits | Wave-2 recipes on the same stress conditions and seeds. |
| [Native/default trial-CATE panel](native_panel/SCIENTIFIC_RESULT.md) | 8,350 successes / 8,448 requested; 64 failed, 31 timed out, three missing | Six inspected mechanisms × two trial budgets × eleven recipes × 64 seeds. Matched GP OBS access and complete-procedure comparisons with causal forest; all 72 joint decisions and simultaneous precision withheld. |
| [Full catalog comparison](catalog_study/SCIENTIFIC_RESULT.md) | 79,083 successful / 79,104 applicable; 21 failed, zero missing; 256 N/A | All 31 native presets × four budgets × ten recipes × 64 seeds; all 472 eligible Holm decisions withheld because four contrasts lack complete pairs |
| [Controlled GP experiment](gp_source_pilot/SCIENTIFIC_RESULT.md) | 576 / 576; zero failed or missing | Three procedures × three OBS discrepancies × two trial budgets × 32 paired seeds. Fixed native GP: OBS helps descriptive mean risk at discrepancy 0/1 and hurts at 2 versus matched RCT-only at both budgets. All six conditions and both contrasts are retained; intervals are pointwise and unadjusted. |
| [Matched-M2 comparison](reference_study/SCIENTIFIC_RESULT.md) | 3,072 / 3,072 | Four matched M2 variants × four OBS/RCT budget pairs × six recipes × 32 seeds; full official training, nonlinear RCT controls and all 64 primary contrasts with Holm adjustment |
| [TSR static study](tsr_study/SCIENTIFIC_RESULT.md) | 39,680 / 39,680 | Reimplemented two-stage residual estimator, matched RCT-only GP and OBS-only controls, and two catalog RCT-only learners × 124 catalog conditions × 64 seeds. The OBS offset lowered error significantly only where the target lies outside trial support and raised it in 49 of 120 tested conditions |
| [Recruitment comparison](adaptive_reference/SCIENTIFIC_RESULT.md) | 1,152 / 1,152 | Three mechanisms × two outcome budgets × three recruitment policies × two final estimators × 32 seeds; same-estimator policy contrasts, charged acquisition and complete deterministic replay |

Each packet uses its own seeds, targets, budgets and inference. The controlled GP experiment varies OBS discrepancy in one construction. Native C08 targets the trial population and the canonical catalog C08 targets a different population.

The [verification guide](../docs/VERIFICATION.md) covers native calls, inference rules and replay. The [recruitment follow-up](../docs/ADAPTIVE_FOLLOWUP.md#development-check) archives a separate single-seed implementation check. To reproduce a study, use the source and environment named in its packet. For example, the [native panel packet](native_panel/README.md) preserves all 132 method rows and the three missing attempts.

## Paper-reported values and author-code replays

The [reported-values packet](reported_values/README.md) records the published simulation results of CorNet (Hatt et al., 2022) and the Integrative R-learner (Wu and Yang, 2022), with each setting and notes on unclear source descriptions. Two replays rerun each paper's released code and the benchmark at the paper's settings. Seeds differ from the papers', so agreement is judged against Monte Carlo spread.

| Replay | Released code against the paper | Benchmark against the released code | Why the earlier benchmark value differs from the paper |
| --- | --- | --- | --- |
| [CorNet Figure 3](reported_values/replay_cornet_fig3/README.md) | Baselines reproduce. From OBS 236 upward, the published CorNet values are better than all ten network draws | Agrees at all 30 points with input standardization off | Mostly the default input standardization, which moves CorNet from 0.81 to 1.26 at the native panel's mechanism |
| [Integrative R Tables 1 and 2](reported_values/replay_intr_tables/README.md) | 20 of 24 R-learner values agree, including all seven integrative ones; three of the other four are in the J = 9 rows | Agrees in all seven integrative R-learner cells | Sample size: at the paper's sizes the benchmark gives 0.234, 0.134 and 0.088 against the paper's 0.23, 0.11 and 0.09 |

## Original alpha execution examples

These package `0.1.0a1` examples check small-sample execution. Each packet retains metrics/status, aggregate JSON and configuration/source/environment provenance. Raw arrays, trained models and machine-specific paths remain outside these compact examples.

| Example | Coverage | Methods | Interpretation |
| --- | ---: | --- | --- |
| [Quick start](quickstart/README.md) | 16 / 16 | Four generic ridge baselines | Two designs, two seeds |
| [Full catalog smoke](catalog_smoke/README.md) | 248 / 248 | Four generic ridge baselines | All 31 fixed designs, two seeds |
| [Official adapter smoke](official_smoke/README.md) | 12 / 12 | RCT ridge, DataFusionPPI, CorNet | Two designs, two seeds; CorNet uses 5+5 epochs |
| [Gamma factory smoke](gamma_smoke/README.md) | 16 / 16 | Four generic ridge baselines | Constant and logistic Gamma(X), two seeds |
| [Synthetic file-format smoke](empirical_fixture_smoke/README.md) | 16 / 16 | Four generic ridge baselines | Invented IHDP/ACIC-format records; [reproduction recipe](../examples/run_synthetic_file_smoke.py) |

The bundles overlap and all 308 requested cells completed. The file-format checks use invented fixtures that exercise the IHDP and ACIC interfaces.
