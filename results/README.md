# Results and execution examples

The [AI-generated technical report](../docs/REPORT.md) includes adaptive recruitment and the separate R-Design offset studies in its December 25, 2026 edition. Each study packet records its frozen producer, configuration, source/environment identities, coverage and inference.

| Study | Coverage | Question and readout |
| --- | ---: | --- |
| [Adaptive v1](adaptive_v1/SCIENTIFIC_RESULT.md) | 47,616 / 47,616 fits across 768 shards. Zero failed or missing fits. | Six recruitment policies at 128 and 512 outcomes. Against uniform recruitment with `rct_selected`, the complete R-Design procedure has lower error in 4 of 22 primary conditions and higher error in 7 after Holm correction. The complete ABC3 procedure has higher error in 7 and unresolved differences in 15. The packet also compares policies with final estimators held fixed. |
| [R-Design model check](rdesign_stage0/README.md) | 1,792 / 1,792 fits | Exploratory comparison under uniform recruitment and adapter replay. |
| [R-Design offset study](rdesign_trust/README.md) | 1,280 / 1,280 paths | Separate 64- and 128-outcome study of estimation and top-ranked acquisition. |
| [Wave 2](v1_wave2/SCIENTIFIC_RESULT.md) | 182,336 / 182,528; 192 failed, zero missing | Integrative R (linear, quadratic), the RCT-only causal forest, Causal-ICM with and without OBS, TSR and OBS-only TabPFN under TabPFN v2, v2.5 and v3, TSR's RCT-only GP, and the TSR study's recipes, on the v1 core grid and its 64 seeds in four environments. Integrative R (linear) better in 62 of 120 and worse in 8; OBS helps Causal-ICM's GP in 109 of 120; TSR worse than the reference in 80 to 86 and than its own RCT-only GP in 44 to 48; the RCT-only forest beats the reference in 38 of 60. All 192 failures are Integrative R (quadratic) on the CorNet design, where a traced seed reaches the fit deadline |
| [Selected-ρ addendum](v1_icm_selected/SCIENTIFIC_RESULT.md) | 60,160 / 60,160 after 14 job-limit reruns in each block; zero failed or missing | Causal-ICM choosing its borrowing ρ by the paper's cross-validation inside every fit, with refitted controls, on the v1 core grid (seeds 70000–70063) and the stress dials (80000–80063). It chose ρ ≥ 0.9 in 82% of core and 92% of stress fits. Against ρ = 0.5: better in 32 of 120 core conditions and worse in 17 (16 and 14 with the smaller trial), and better in 35 of 64 stress conditions and worse in 2. The refitted recipes reproduce the earlier waves exactly. The first core analysis is kept as void |
| [Stress addendum](stress_wave2/SCIENTIFIC_RESULT.md) | 94,208 / 94,208 after a slow-node rerun; zero failed or missing | The wave-2 recipes on stress study 1's 64 conditions and seeds. Integrative R (linear) better in 46 of 64 and worse in 1, still better at the strongest level of the hidden effect modifier that undid CorNet; a shifted target reverses it with the smaller trial; TSR never beats the reference at level 0. The analysis before the rerun is kept |
| [Stress study 1](stress_cornet/SCIENTIFIC_RESULT.md) | 49,152 / 49,152; zero failed or missing | Twelve wave-1 recipes on eight dials built from CorNet's stated assumptions × four levels × two trial sizes × 64 seeds. CorNet's advantage disappears (RCT 128) or reverses (RCT 512) when OBS outcomes hide an effect modifier; its other stated assumptions barely mattered; the bias-frequency dial proved ineffective |
| [v1 core study](v1_core/SCIENTIFIC_RESULT.md) | 94,962 / 94,976; 14 failed, zero missing; 256 N/A | Every catalog method on fresh seeds × 124 conditions × 12 recipes × 64 seeds, against `rct_selected`, an RCT-only learner chosen by out-of-fold error on trial data. Per-recipe Holm families; CorNet with raw inputs is better in 88 of 120 conditions and worse in 7; DataFusionPPI better in 14 of 116 and worse in 43. The reference has about 1.3 times the error of the best of its candidates |
| [Native/default trial-CATE panel](native_panel/SCIENTIFIC_RESULT.md) | 8,350 successes / 8,448 requested; 64 failed, 31 timed out, three missing | Six inspected mechanisms × two trial budgets × eleven recipes × 64 seeds. Matched GP OBS access and complete-procedure comparisons with causal forest; all 72 joint decisions and simultaneous precision withheld. |
| [Full catalog comparison](catalog_study/SCIENTIFIC_RESULT.md) | 79,083 successful / 79,104 applicable; 21 failed, zero missing; 256 N/A | All 31 native presets × four budgets × ten recipes × 64 seeds; all 472 eligible Holm decisions withheld because four contrasts lack complete pairs |
| [Controlled GP experiment](gp_source_pilot/SCIENTIFIC_RESULT.md) | 576 / 576; zero failed or missing | Three procedures × three OBS discrepancies × two trial budgets × 32 paired seeds. Fixed native GP: OBS helps descriptive mean risk at discrepancy 0/1 and hurts at 2 versus matched RCT-only at both budgets. All six conditions and both contrasts are retained; intervals are pointwise and unadjusted. |
| [Matched-M2 comparison](reference_study/SCIENTIFIC_RESULT.md) | 3,072 / 3,072 | Four matched M2 variants × four OBS/RCT budget pairs × six recipes × 32 seeds; full official training, nonlinear RCT controls and all 64 primary contrasts with Holm adjustment |
| [TSR static study](tsr_study/SCIENTIFIC_RESULT.md) | 39,680 / 39,680 | Reimplemented two-stage residual estimator, matched RCT-only GP and OBS-only controls, and two catalog RCT-only learners × 124 catalog conditions × 64 seeds. The OBS offset lowered error significantly only where the target lies outside trial support and raised it in 49 of 120 tested conditions |
| [Recruitment comparison](adaptive_reference/SCIENTIFIC_RESULT.md) | 1,152 / 1,152 | Three mechanisms × two outcome budgets × three recruitment policies × two final estimators × 32 seeds; same-estimator policy contrasts, charged acquisition and complete deterministic replay |

These are sampling replications within inspected synthetic mechanisms, not empirical-data or unseen-mechanism validation. Study-specific seed collections, targets, budgets and inference remain separate. The controlled GP's six conditions belong to one construction, not six canonical presets. Its OBS start is a prior-shrunken trial prediction, not an optimal OBS-only estimator. Native C08 uses a trial target different from canonical catalog C08.

Package **0.3.0a8** registers 28 recipes, including variants and controls; not every recipe runs in every study. [Native implementation admission](native_adapter_admission/README.md), [causal-forest admission](causal_forest_admission/README.md), [inference-policy checks](inference_policy_checks/README.md) and [panel preflight](native_panel_preflight/README.md) provide implementation/resource evidence rather than accuracy rankings. The [verification guide](../docs/VERIFICATION.md) records their exact scopes.

The [joint recruitment follow-up](../docs/ADAPTIVE_FOLLOWUP.md#development-check) archives a single-seed smoke heatmap and 32 records for the overlap and MacKay policies, uniform recruitment and randomized-arm MacKay.

Reproduce each study with its frozen source and environment. Source fingerprints prevent resuming a retained tree under different code. The native panel's three unresolved attempts stay missing; its [packet](native_panel/README.md) exposes all 132 method rows, 72 comparisons and requested per-seed identities without retrying or replacing outcomes.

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

All **308 cells** completed without failures or missing records, and completed-run resume preserved the records. The bundles overlap; they are not 308 independent scientific tasks. File fixtures use no real IHDP/ACIC data. Original numerical results and manifests remain unchanged.
