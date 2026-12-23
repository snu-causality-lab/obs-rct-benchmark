"""Hand-checked tests for the R-Design trust analyzer (docs/RDESIGN_TRUST.md, Analysis).

They need neither the authors' code nor GPy or torch. Unit records are fabricated
in tmp_path following docs/RDESIGN_TRUST_RECORDS.md, and the noise-free truth is
monkeypatched; the PC rerun of CausalICM_simulation runs only in the GSDS jobs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import analyze_rdesign_trust as analysis  # noqa: E402
from obs_rct_benchmark import structural_dgp as sd  # noqa: E402

CONFIG = ROOT / "configs" / "rdesign_trust.toml"
SEEDS = [62000, 62001, 62002, 62003]
MECH_INDEX = {"M0": 0, "M3": 1, "M7": 2, "PC": 3}
N_POOL, PILOT, SIZE, N_BATCHES, BUDGETS = 2048, 32, 16, 6, (64, 128)
BASE = {"M0": 0.3, "M3": 1.1, "M7": 0.4, "PC": 1.0}
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def small_config_text(commit: str = "") -> str:
    """The frozen config with a four-seed main set, so that a test run has complete pairs. A V1
    commit recorded after the freeze is emptied again first, as the config binding does."""
    text = re.sub(r'(?m)^temperature_commit = "[0-9a-f]{40}"$', 'temperature_commit = ""',
                  CONFIG.read_text(), count=1)
    text = text.replace("main_count = 64", "main_count = 4").replace(
        "fallback_count = 32", "fallback_count = 3")
    assert "main_count = 4" in text and 'temperature_commit = ""' in text
    return text.replace('temperature_commit = ""', f'temperature_commit = "{commit}"')


@pytest.fixture(scope="module")
def cfg():
    return analysis.load_config(CONFIG)


# ----------------------------------------------------------------------------
# statistics and labels (hand examples)
# ----------------------------------------------------------------------------

def test_holm_hand_example():
    assert analysis.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert analysis.holm([1.0, 1.0, 0.001]) == pytest.approx([1.0, 1.0, 0.003])


def table(values: dict, v=None) -> dict:
    """In-memory estimator records: values[(arm, name)] = 4 MSEs (None: failed)."""
    finals = {}
    for (arm, name), mses in values.items():
        for i, (seed, value) in enumerate(zip(SEEDS, mses)):
            rec = {"status": "failed"} if value is None else {"status": "ok", "mse": value}
            if v is not None and name in ("GaussBeta", "GaussBetaRaw"):
                rec["v"] = v[i]
            finals[("M0", seed, arm, 64, name)] = rec
    return finals


def gauss_units(batch_v: list[list[float]]) -> dict:
    """Units whose Gaussian beta arm has batch_v[i] as the v_hat of batches k = 1, 2, ..."""
    return {("M0", seed): {"record": {"trajectories": {"rdesign_trust_gauss": {
        "batches": [{"k": k, "trust": {"v": v}} for k, v in enumerate(vs, start=1)]}}}}
        for seed, vs in zip(SEEDS, batch_v)}


Q1_GAUSS, Q1_BMA = analysis.FAMILIES[0][2]
Q2_GAUSS = analysis.FAMILIES[1][2][0]
S4_GAUSS = analysis.FAMILIES[5][2][0]
S5_GAUSS = analysis.FAMILIES[6][2][0]


def row_for(cfg, comparison, finals, units=None, budget=64, family="Q1"):
    units = units if units is not None else {("M0", s): {} for s in SEEDS}
    return analysis.contrast_row(family, comparison, "M0", budget, SEEDS, units, finals, {},
                                 cfg["design"])


def test_status_rules_identical_unresolved_untested_and_precedence(cfg):
    same = [0.3, 0.4, 0.5, 0.6]
    # identical: every paired difference exactly zero and v_hat = 0 at the relevant final fit
    row = row_for(cfg, Q1_GAUSS, table({("uniform", "GaussBeta"): same, ("uniform", "TSR"): same},
                                       v=[0.0] * 4))
    assert row["status"] == "identical" and row["p_raw"] == 1.0 and row["mean_diff"] == 0.0
    assert row["df"] == 3 and row["sd_diff"] == 0.0 and "t" not in row and "ci_low" not in row
    # zero differences but v_hat > 0 at one seed: zero paired variance for another reason
    row = row_for(cfg, Q1_GAUSS, table({("uniform", "GaussBeta"): same, ("uniform", "TSR"): same},
                                       v=[0.0, 0.0, 0.2, 0.0]))
    assert row["status"] == "unresolved" and row["p_raw"] == 1.0
    # BMA has no v_hat: all-zero differences are unresolved, never identical
    row = row_for(cfg, Q1_BMA, table({("uniform", "BMA"): same, ("uniform", "TSR"): same}))
    assert row["status"] == "unresolved"
    # a constant nonzero difference (exactly representable) is unresolved
    row = row_for(cfg, Q1_GAUSS, table({("uniform", "GaussBeta"): [0.5, 0.75, 1.0, 1.25],
                                        ("uniform", "TSR"): [0.25, 0.5, 0.75, 1.0]}, v=[0.1] * 4))
    assert row["status"] == "unresolved" and row["mean_diff"] == 0.25 and row["sd_diff"] == 0.0
    assert row["df"] == 3 and "t" not in row
    # bitwise-equal differences have zero variance, also where numpy's float sd is an ulp
    # off zero (64 copies of 0.7 give about 1e-16 with numpy 2)
    constant = analysis.t_summary(np.full(64, 0.7))
    assert constant["sd"] == 0.0 and constant["mean"] == 0.7 and "t" not in constant
    # untested outranks identical: a failed pair with all other differences zero and v_hat = 0
    row = row_for(cfg, Q1_GAUSS, table({("uniform", "GaussBeta"): [0.3, 0.4, None, 0.6],
                                        ("uniform", "TSR"): same}, v=[0.0] * 4))
    assert row["status"] == "untested" and row["p_raw"] == 1.0 and row["n_pairs"] == 3
    # a missing unit is untested too
    units = {("M0", s): {} for s in SEEDS[:3]}
    finals = table({("uniform", "GaussBeta"): same, ("uniform", "TSR"): same}, v=[0.0] * 4)
    finals = {k: v for k, v in finals.items() if k[1] != SEEDS[3]}
    assert row_for(cfg, Q1_GAUSS, finals, units)["status"] == "untested"
    # an ordinary tested condition
    row = row_for(cfg, Q1_GAUSS, table({("uniform", "GaussBeta"): [0.31, 0.45, 0.47, 0.66],
                                        ("uniform", "TSR"): same}, v=[0.1] * 4))
    expected = stats.ttest_rel([0.31, 0.45, 0.47, 0.66], same)
    assert row["status"] == "tested" and row["df"] == 3
    assert row["p_raw"] == pytest.approx(expected.pvalue, rel=1e-12)
    assert row["t"] == pytest.approx(expected.statistic, rel=1e-12)


def test_identical_reads_the_relevant_acquisition_and_final_fits(cfg):
    same = [0.3, 0.4, 0.5, 0.6]
    finals = table({("rdesign_trust_gauss", "GaussBeta"): same, ("rdesign", "GaussBeta"): same,
                    ("rdesign", "TSR"): same}, v=[0.0] * 4)
    # Q2: the Gaussian beta arm's acquisition fits before budget 64 are batches 1 and 2;
    # v_hat > 0 at batch 3 does not matter there
    late = gauss_units([[0.0, 0.0, 0.5]] * 4)
    assert row_for(cfg, Q2_GAUSS, finals, late, family="Q2")["status"] == "identical"
    early = gauss_units([[0.0, 0.0]] * 3 + [[0.0, 0.4]])
    assert row_for(cfg, Q2_GAUSS, finals, early, family="Q2")["status"] == "unresolved"
    # S5 adds the final Gaussian beta fit on the arm
    assert row_for(cfg, S5_GAUSS, finals, late, family="S5")["status"] == "identical"
    finals[("M0", SEEDS[1], "rdesign_trust_gauss", 64, "GaussBeta")]["v"] = 0.3
    assert row_for(cfg, S5_GAUSS, finals, late, family="S5")["status"] == "unresolved"
    assert row_for(cfg, Q2_GAUSS, finals, late, family="Q2")["status"] == "identical"


def test_labels_and_band(cfg):
    alpha = cfg["design"]["alpha"]

    def label(p_holm, mean_diff, ci, mean_reference=1.0, status="tested"):
        return analysis.label_of({"status": status, "p_holm": p_holm, "mean_diff": mean_diff,
                                  "ci_low": ci[0], "ci_high": ci[1],
                                  "mean_reference": mean_reference}, alpha)

    assert label(0.001, -0.3, (-0.4, -0.2)) == "better"
    assert label(0.001, 0.3, (0.2, 0.4)) == "worse"
    assert label(0.001, 0.02, (0.01, 0.03)) == "negligible"        # inside +-0.05
    assert label(0.001, -0.02, (-0.05, -0.01)) == "negligible"     # the band is closed
    assert label(0.001, 0.05, (0.04, 0.06)) == "worse"             # not inside the band
    assert label(0.001, 0.05, (0.04, 0.06), mean_reference=2.0) == "negligible"
    assert label(0.05, 0.3, (-0.1, 0.7)) == "inconclusive"         # p_holm = alpha
    assert label(0.2, -0.3, (-0.9, 0.3)) == "inconclusive"
    for status in ("untested", "identical", "unresolved"):
        assert label(0.0001, 0.3, (0.2, 0.4), status=status) == status


def test_s4_bonferroni_margin(cfg):
    def s4(mean_diff, sd, status="tested", mean_reference=1.0):
        return {"family": "S4", "status": status, "n_pairs": 4, "mean_diff": mean_diff,
                "sd_diff": sd, "mean_reference": mean_reference}

    rows = [s4(0.01, 0.02), s4(0.05, 0.02), s4(0.2, 0.1, status="untested"),
            s4(0.0625, 0.0, status="unresolved"), s4(0.125, 0.0, status="unresolved")]
    rows += [s4(0.0, 1.0) for _ in range(11)]                      # S4 has 16 conditions
    analysis.add_s4(rows, 0.05)
    half = stats.t.ppf(1 - 0.05 / 32, 3) * 0.02 / 2
    assert rows[0]["s4_ci_high_bonferroni"] == pytest.approx(0.01 + half, rel=1e-12)
    assert rows[0]["s4_margin"] == pytest.approx(0.1) and rows[0]["s4_no_loss"] is True
    assert rows[1]["s4_ci_high_bonferroni"] == pytest.approx(0.05 + half, rel=1e-12)
    assert rows[1]["s4_no_loss"] is False                          # 0.1245 > 0.1
    assert "s4_ci_high_bonferroni" not in rows[2] and rows[2]["s4_no_loss"] is False
    assert rows[2]["s4_margin"] == pytest.approx(0.1)
    # a complete condition with zero variance: the bound is its mean difference
    assert rows[3]["s4_ci_high_bonferroni"] == 0.0625 and rows[3]["s4_no_loss"] is True
    assert rows[4]["s4_ci_high_bonferroni"] == 0.125 and rows[4]["s4_no_loss"] is False


def test_untested_rows_take_the_reference_cell_mean(cfg):
    """relative_diff and S4's margin use the reference cell's mean (the cells.csv mean over
    every ok value), also when a pair is missing; mean_diff stays the complete-pair mean."""
    pure = [1.0, 2.0, 3.0, 10.0]
    finals = table({("uniform", "GaussBeta"): [0.9, 1.8, 2.7, None],
                    ("uniform", "PureRCT"): pure}, v=[0.1] * 4)
    row = row_for(cfg, S4_GAUSS, finals, family="S4")
    cell = analysis.cell_row("M0", "uniform", "PureRCT", 64, pure, [True] * 4)
    assert row["status"] == "untested" and row["n_pairs"] == 3
    assert row["mean_reference"] == cell["mean_mse"] == 4.0          # not the pairs' 2.0
    assert row["mean_alternative"] == pytest.approx(1.8)
    assert row["mean_diff"] == pytest.approx(-0.2) and row["cc_mean_diff"] == row["mean_diff"]
    assert row["relative_diff"] == pytest.approx(-0.05)               # not -0.1
    analysis.add_s4([row], 0.05)
    assert row["s4_margin"] == pytest.approx(0.4) and row["s4_no_loss"] is False   # not 0.2
    assert "s4_ci_high_bonferroni" not in row
    # no complete pair: no difference, but the margin still comes from PureRCT's cell
    row = row_for(cfg, S4_GAUSS, table({("uniform", "GaussBeta"): [None] * 4,
                                        ("uniform", "PureRCT"): pure}), family="S4")
    analysis.add_s4([row], 0.05)
    assert row["n_pairs"] == 0 and row["mean_alternative"] is None and row["mean_reference"] == 4.0
    assert "mean_diff" not in row and "relative_diff" not in row
    assert row["s4_margin"] == pytest.approx(0.4) and row["s4_no_loss"] is False
    # a complete condition: the cell means are the pair means, as before
    row = row_for(cfg, S4_GAUSS, table({("uniform", "GaussBeta"): [0.9, 1.8, 2.7, 9.5],
                                        ("uniform", "PureRCT"): pure}, v=[0.1] * 4), family="S4")
    assert row["status"] == "tested" and row["mean_reference"] == 4.0
    assert row["mean_alternative"] == float(np.mean([0.9, 1.8, 2.7, 9.5]))
    assert row["relative_diff"] == row["mean_diff"] / 4.0


def test_complete_case_and_adversarial_imputation(cfg):
    finals = table({("uniform", "GaussBeta"): [1.0, None, 3.0, 2.0],
                    ("uniform", "TSR"): [0.5, 0.7, None, 0.9]}, v=[0.1] * 4)
    row = row_for(cfg, Q1_GAUSS, finals)
    assert row["status"] == "untested" and row["p_raw"] == 1.0 and row["n_pairs"] == 2
    assert row["cc_n_pairs"] == 2 and row["cc_mean_diff"] == pytest.approx(0.8)
    complete = stats.ttest_1samp([0.5, 1.1], 0.0)
    assert row["cc_p_raw"] == pytest.approx(complete.pvalue, rel=1e-12)
    # failed alternative -> its cell's largest ok MSE (3.0); failed reference -> smallest (0.5)
    imputed = [1.0 - 0.5, 3.0 - 0.7, 3.0 - 0.5, 2.0 - 0.9]
    assert row["adv_mean_diff"] == pytest.approx(np.mean(imputed))
    adversarial = stats.ttest_1samp(imputed, 0.0)
    assert row["adv_p_raw"] == pytest.approx(adversarial.pvalue, rel=1e-12)
    half = stats.t.ppf(0.975, 3) * np.std(imputed, ddof=1) / 2
    assert row["adv_ci_high"] == pytest.approx(np.mean(imputed) + half, rel=1e-12)
    assert "t" not in row and "ci_low" not in row
    # tested conditions carry no sensitivity columns
    tested = row_for(cfg, Q1_GAUSS, table({("uniform", "GaussBeta"): [1.0, 2.5, 3.0, 2.0],
                                           ("uniform", "TSR"): [0.5, 0.7, 0.6, 0.9]}, v=[0.1] * 4))
    assert not any(key.startswith(("cc_", "adv_")) for key in tested)


def test_condition_order_and_family_sizes(cfg):
    rows = analysis.contrast_rows(cfg, SEEDS, {}, {}, {})
    families = [r["family"] for r in rows]
    assert list(dict.fromkeys(families)) == ["Q1", "Q2", "S1", "S2", "S3", "S4", "S5", "S6",
                                             "S6_descriptive"]
    sizes = {f: families.count(f) for f in set(families)}
    assert sizes == {"Q1": 16, "Q2": 16, "S1": 8, "S2": 8, "S3": 16, "S4": 16, "S5": 16,
                     "S6": 16, "S6_descriptive": 16}
    q1 = [(r["mechanism"], r["budget"], r["alternative"]) for r in rows if r["family"] == "Q1"]
    assert q1[:5] == [("M0", 64, "GaussBeta@uniform"), ("M0", 64, "BMA@uniform"),
                      ("M0", 128, "GaussBeta@uniform"), ("M0", 128, "BMA@uniform"),
                      ("M3", 64, "GaussBeta@uniform")]
    assert q1[-1] == ("PC", 128, "BMA@uniform")
    s1 = [(r["mechanism"], r["budget"]) for r in rows if r["family"] == "S1"]
    assert s1 == [(m, b) for m in ("M0", "M3", "M7", "PC") for b in (64, 128)]
    assert {(r["alternative"], r["reference"]) for r in rows if r["family"] == "S5"} == {
        ("GaussBeta@rdesign_trust_gauss", "TSR@rdesign"), ("BMA@rdesign_trust_bma", "TSR@rdesign")}
    # with no units every condition is untested, kept in Holm with p = 1
    assert all(r["status"] == "untested" and r["p_raw"] == 1.0 for r in rows)
    assert all(r["label"] == ("descriptive" if r["family"] == "S6_descriptive" else "untested")
               for r in rows)
    assert analysis.SEALED_FAMILIES == ("Q2", "S1", "S2", "S3", "S5")


def test_interpretation_reads_only_trust_contrasts():
    def row(family, alt, ref, m, budget, label, mean_diff=0.2, ci=(0.1, 0.3)):
        return {"family": family, "alternative": alt, "reference": ref, "mechanism": m,
                "budget": budget, "label": label, "status": "tested", "mean_diff": mean_diff,
                "ci_low": ci[0], "ci_high": ci[1]}

    rows = [
        # S1 and S2 hold no trust estimator or arm: never read as trust updating
        row("S1", "TSR@rdesign", "TSR@uniform", "M3", 64, "better", -0.2, (-0.3, -0.1)),
        row("S1", "TSR@rdesign", "TSR@uniform", "PC", 64, "inconclusive", 0.01, (-0.1, 0.12)),
        row("S2", "TSR@rdesign", "TSR@rdesign_zero_offset", "M3", 128, "better", -0.2),
        row("S2", "TSR@rdesign", "TSR@rdesign_zero_offset", "PC", 128, "negligible", 0.001),
        row("S1", "TSR@rdesign", "TSR@uniform", "PC", 128, "worse"),
        # trust contrasts: the M3 "better" is read against PC
        row("Q1", "GaussBeta@uniform", "TSR@uniform", "M3", 64, "better", -0.3, (-0.4, -0.2)),
        row("Q1", "GaussBeta@uniform", "TSR@uniform", "PC", 64, "inconclusive", 0.1, (-0.1, 0.3)),
        row("S4", "BMA@uniform", "PureRCT@uniform", "M3", 64, "better", -0.3, (-0.4, -0.2)),
        row("S4", "BMA@uniform", "PureRCT@uniform", "PC", 64, "worse"),
        row("S3", "GaussBeta@rdesign_trust_gauss", "GaussBeta@uniform", "M3", 128, "better", -0.3,
            (-0.4, -0.2)),
        row("S3", "GaussBeta@rdesign_trust_gauss", "GaussBeta@uniform", "PC", 128, "negligible",
            0.001, (-0.002, 0.004)),
        row("S3", "GaussBeta@rdesign_trust_gauss", "GaussBeta@uniform", "PC", 64, "worse"),
        # "worse" against the fixed offset at a positive control
        row("Q1", "BMA@uniform", "TSR@uniform", "PC", 64, "worse", 0.5, (0.4, 0.6)),
        row("Q2", "GaussBeta@rdesign_trust_gauss", "GaussBeta@rdesign", "M0", 128, "worse"),
        row("S5", "BMA@rdesign_trust_bma", "TSR@rdesign", "M7", 64, "worse"),
        row("S6", "BMA_LOO@uniform", "TSR@uniform", "PC", 128, "worse"),
        row("Q1", "BMA@uniform", "TSR@uniform", "M3", 128, "worse"),          # not a control
        row("S6_descriptive", "BMA_LOO@uniform", "BMA@uniform", "PC", 64, "descriptive"),
    ]
    reading = analysis.pc_reading(rows)
    assert reading == [
        "- Q1 GaussBeta@uniform - TSR@uniform at 64: M3 better; PC inconclusive (0.1 [-0.1, 0.3]);"
        " PC is not worse, so it can count as useful trust updating (a non-significant loss at"
        " PC is not evidence of no loss)",
        "- S4 BMA@uniform - PureRCT@uniform at 64: M3 better; PC worse (0.2 [0.1, 0.3]); PC is"
        " worse, so it does not count as useful trust updating",
        "- S3 GaussBeta@rdesign_trust_gauss - GaussBeta@uniform at 128: M3 better; PC negligible"
        " (0.001 [-0.002, 0.004]); PC is not worse, so it can count as useful trust updating"]
    assert [line.split(":")[0] for line in analysis.discard_reading(rows)] == [
        "- Q1 BMA@uniform - TSR@uniform at PC, 64",
        "- Q2 GaussBeta@rdesign_trust_gauss - GaussBeta@rdesign at M0, 128",
        "- S5 BMA@rdesign_trust_bma - TSR@rdesign at M7, 64",
        "- S6 BMA_LOO@uniform - TSR@uniform at PC, 128"]
    assert analysis.discard_reading(rows)[0] == (
        "- Q1 BMA@uniform - TSR@uniform at PC, 64: worse (0.5 [0.4, 0.6]); discards a useful offset")
    text = "\n".join(analysis.interpretation_lines(rows))
    assert "S1 " not in text and "S2 " not in text


# ----------------------------------------------------------------------------
# bias regions and batch flags (hand examples)
# ----------------------------------------------------------------------------

def test_bias_region_shares_and_arm_mix_benchmark_hand_example():
    big = 9.0
    e0 = [big, big, big, big, 0.1, 0.2, 5.0, 0.3, 0.4, 0.5, 4.0, 0.6]
    e1 = [-big, big, big, big, -3.0, 0.15, 0.25, 0.35, 6.0, 0.45, 0.55, 2.0]
    e = np.array([e0, e1])
    # pilot rows 0-3 are excluded; 8 rows, 16 pairs: pooled top 4 = (8,1) 6, (6,0) 5,
    # (10,0) 4, (4,1) 3; per arm top 2: arm 0 rows 6 and 10, arm 1 rows 8 and 4
    batches = [([6, 8], [0, 0]), ([4, 11], [1, 1]), ([10, 5], [0, 1])]
    region = np.zeros(12, dtype=bool)
    region[[5, 6, 10]] = True
    rows, ties = analysis.bias_region_rows(e, [0, 1, 2, 3], batches, region)
    assert ties == 0
    assert [r["pooled_share"] for r in rows] == [0.5, 0.5, 0.5]
    # q_t over the rows still in the pool: k=1 (2/8, 2/8), k=2 (1/6, 1/6), k=3 (1/4, 0)
    assert rows[0]["pooled_benchmark"] == pytest.approx(0.25)
    assert rows[1]["pooled_benchmark"] == pytest.approx(1 / 6)
    assert rows[2]["pooled_benchmark"] == pytest.approx(0.5 * 0.25 + 0.5 * 0.0)
    assert [r["arm0_share"] for r in rows] == [0.5, None, 1.0]
    assert [r["arm1_share"] for r in rows] == [None, 0.5, 0.0]
    assert [r["m3_region_share"] for r in rows] == [0.5, 0.0, 1.0]
    assert [r["n_bought"] for r in rows] == [2, 2, 2]
    # a pilot row cannot be bought
    with pytest.raises(ValueError):
        analysis.bias_region_rows(e, [0, 1, 2, 3], [([2, 8], [0, 0])])


def test_bias_region_ties_go_to_the_earlier_pair():
    e = np.zeros((2, 6))
    e[0, 3], e[1, 3], e[0, 5] = 2.0, 1.0, 1.0
    e[0, 0], e[1, 4] = 10.0, 10.0                    # pilot rows 0 and 4 never count
    # 4 post-pilot rows, 8 pairs -> the top 2: (arm 0, row 3), then (arm 0, row 5) wins
    # its tie with (arm 1, row 3): arm 0 comes first, then the lower row
    pooled, per_arm, ties = analysis.offset_regions(e, np.array([1, 2, 3, 5]))
    assert set(zip(*np.nonzero(pooled))) == {(0, 3), (0, 5)}
    assert set(zip(*np.nonzero(per_arm))) == {(0, 3), (1, 3)}   # one row per arm
    assert ties == 1                                 # only the pooled boundary is tied


def test_batch_flags_counting(cfg):
    def batch(k, flat, tie, single):
        return {"k": k, "summary": {"flat": flat, "exact_tie": tie, "single_arm": single}}

    empty = {arm: {"batches": []} for arm in analysis.ADAPTIVE}
    units = {
        ("M3", 62000): {"record": {"trajectories": {**empty, "rdesign": {"batches": [
            batch(1, True, True, True), batch(2, True, False, False), batch(3, False, False, True)]}}}},
        ("M3", 62001): {"record": {"trajectories": {**empty, "rdesign": {"batches": [
            batch(1, True, False, True), batch(2, False, False, False)]}}}},
        ("M3", 62002): {"record": {"trajectories": {**empty, "rdesign": {"batches": [
            batch(1, False, False, False)]}}}},
    }
    rows = {(r["mechanism"], r["arm"], r["k"]): r
            for r in analysis.batch_flag_rows(cfg, SEEDS, units)}
    assert len(rows) == 4 * 4 * 6
    k1, k2, k3 = (rows[("M3", "rdesign", k)] for k in (1, 2, 3))
    assert (k1["n_batches"], k1["flat"], k1["exact_tie"], k1["single_arm"], k1["flat_only"]) == (
        3, 2, 1, 2, 0)
    assert (k2["n_batches"], k2["flat"], k2["flat_only"]) == (2, 1, 1)
    assert (k3["n_batches"], k3["flat"], k3["single_arm"]) == (1, 0, 1)
    assert {rows[("M3", "rdesign", k)]["n_seeds_with_flat_any"] for k in range(1, 7)} == {2}
    assert rows[("M3", "rdesign", 6)]["n_batches"] == 0
    assert rows[("PC", "rdesign", 1)]["n_batches"] == 0


# ----------------------------------------------------------------------------
# the structural noise-free means
# ----------------------------------------------------------------------------

def replay_draws(cfg, seed: int, n: int):
    """rct_train's draws in order (structural_dgp._draw_source, source="rct")."""
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)][1]
    X = sd._draw_covariates(rng, n, cfg, "rct")
    region, sign = sd._geometry(X, cfg)
    severity = sd._severity(region, rng.binomial(1, 0.5, size=n).astype(np.float64), cfg)
    z1 = sd._draw_hidden(rng, n, cfg.hidden_distribution)
    z2 = sd._draw_hidden(rng, n, cfg.hidden_distribution)
    scale = np.sqrt(max(0.0, 1.0 - cfg.u_predictability ** 2))
    rho = cfg.hidden_outcome_correlation
    predictable = cfg.u_predictability * sd._hidden_proxy(X, cfg)
    hidden = predictable + scale * (rho * z1 + np.sqrt(max(0.0, 1.0 - rho ** 2)) * z2)
    participation = sd._draw_participation_hidden(rng, n, cfg, source="rct")
    T = rng.binomial(1, np.full(n, cfg.rct_propensity), size=n).astype(np.float64)
    noise = sd._draw_noise(rng, X, cfg)
    return X, region, sign, severity, predictable, hidden, participation, T, noise


@pytest.mark.parametrize("name", ["M0", "M3", "M7", "C07", "C08"])
def test_structural_means_are_the_noise_free_part_of_the_outcome_equation(name):
    sizes = dict(n_obs=64, n_rct_train=96, n_rct_tune=32, n_rct_test=64, n_eval=16,
                 n_target_reference=8)
    cfg = (sd.make_structural_config(name="t", mechanism=name, **sizes) if name.startswith("M")
           else sd.make_structural_addendum_config(name="t", cell=name, **sizes))
    seed, n = 62000, 96
    X, region, sign, severity, predictable, hidden, participation, T, noise = replay_draws(
        cfg, seed, n)
    rct = sd.generate_structural_problem(cfg, seed).rct_train
    assert np.array_equal(X, rct.X) and np.array_equal(T, rct.T)
    mu = analysis.structural_trial_means(rct.X, cfg)
    t = T.astype(int)
    loading_outcome = np.where(t == 1, cfg.confounding_outcome_1, cfg.confounding_outcome_0)
    mean_severity = sd._severity(region, np.full(n, 0.5), cfg)
    residual = loading_outcome * sign * (severity * hidden - mean_severity * predictable) + noise
    if participation is not None:
        _, mean_p = sd._rct_participation_moments(cfg.rct_hidden_selection_strength,
                                                  cfg.quadrature_order)
        loading = np.where(t == 1, cfg.participation_outcome_loading_1,
                           cfg.participation_outcome_loading_0)
        residual = residual + loading * (participation - mean_p)
    # Y(T) - mu_T(x) is exactly the zero-mean part: hidden, severity, noise and participation
    assert np.allclose(rct.Y - mu[t, np.arange(n)], residual, rtol=0.0, atol=1e-10)
    if name in ("M0", "M3", "M7"):
        base_mu0, base_tau, _ = sd._target_surfaces(X, cfg, region)
        assert np.allclose(mu, np.vstack([base_mu0, base_mu0 + base_tau]), rtol=0, atol=1e-12)
    else:
        assert sd._participation_is_active(cfg)


def test_structural_noise_free_record_for_m3():
    design = {"n_obs": 64, "n_pool": 128, "n_eval": 16, "n_reference": 8}
    mechanism = {"id": "M3", "kind": "structural",
                 "parameters": {"n_rct_tune": 32, "n_rct_test": 64}}
    truth = analysis.structural_noise_free(mechanism, design, 62000)
    rct = sd.generate_structural_problem(analysis.structural_config(mechanism, design),
                                         62000).rct_train
    assert truth["X32"].dtype == np.float32 and truth["mu"].shape == (2, 128)
    arms = rct.T.astype(int)
    assert np.array_equal(truth["outcomes"][np.arange(128), arms], rct.Y.astype(np.float32))
    assert np.isnan(truth["outcomes"][np.arange(128), 1 - arms]).all()
    assert truth["region"].dtype == bool and 0 < truth["region"].sum() < 128


# ----------------------------------------------------------------------------
# fabricated run (docs/RDESIGN_TRUST_RECORDS.md) through the analyzer's main path
# ----------------------------------------------------------------------------

def hashed(*key) -> float:
    return int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:13], 16) / 16 ** 13


def world(m: str, seed: int) -> dict:
    """The pool of one unit: covariates, both outcomes, noise-free means, Stage-1 offsets."""
    rng = np.random.default_rng([MECH_INDEX[m], seed])
    X32 = rng.normal(size=(N_POOL, 3)).astype(np.float32)
    mu = rng.normal(size=(2, N_POOL))
    outcomes = (mu.T + rng.normal(size=(N_POOL, 1))).astype(np.float32)
    offset = (mu + rng.normal(scale=0.5, size=(2, N_POOL))).astype(np.float32)
    return {"X32": X32, "mu": mu, "outcomes": outcomes, "offset": offset,
            "order": rng.permutation(N_POOL).astype(np.int64),
            "pool_arms": rng.integers(0, 2, size=N_POOL).astype(np.int64),
            "region": X32[:, 0] > 0.674}


def fake_truth(cfg, mechanism, seed, upstream):
    w = world(mechanism["id"], seed)
    return {k: w[k] for k in ("X32", "mu", "outcomes", "pool_arms", "region")}


class Scenario:
    """Designed MSEs, trust states and flags; every other MSE is a distinct hashed value."""

    fail = {("PC", 62001, "rdesign_trust_bma"): 4}     # acquisition failure before batch 4
    missing = {("M7", 62003)}

    @staticmethod
    def raw(m, seed, arm, budget, name):
        return BASE[m] * (0.8 + 0.4 * hashed(m, seed, arm, budget, name)) * (
            1.0 if budget == 64 else 0.6)

    def mse(self, m, seed, arm, budget, name):
        i, raw = seed - SEEDS[0], self.raw
        if m == "M0" and arm == "uniform" and budget == 64 and name in ("TSR", "GaussBeta"):
            return (0.25, 0.3125, 0.375, 0.4375)[i]                  # dyadic: exact differences
        if m == "M0" and arm == "uniform" and budget == 64 and name == "GaussBetaRaw":
            return (0.25, 0.3125, 0.375, 0.4375)[i] + 0.125           # S6: constant difference
        if arm == "uniform" and name == "GaussBeta":
            tsr = self.mse(m, seed, arm, budget, "TSR")
            if m == "M0" or (m == "M3" and budget == 128):
                return tsr                                            # identical / unresolved
            if m == "M3" and budget == 64:
                return tsr + (-0.3, -0.31, -0.29, -0.305)[i]          # better
        if arm == "uniform" and name == "BMA" and m == "PC":
            tsr = self.mse(m, seed, arm, budget, "TSR")
            return tsr + ((0.5, 0.51, 0.49, 0.505) if budget == 64        # worse
                          else (0.001, 0.0011, 0.0009, 0.00105))[i]       # negligible
        if m == "PC" and seed == 62002 and arm == "uniform" and budget == 128 and name == "PureRCT":
            return None                                               # S4 PC 128 untested
        if m == "M0" and name == "GaussBeta" and arm in ("rdesign", "rdesign_trust_gauss"):
            return raw(m, seed, "rdesign", 64, "TSR") if budget == 64 else raw(
                m, seed, "rdesign", 128, "GaussBeta")                 # Q2 (and S5 at 64) identical
        if m == "PC" and name == "GaussBeta" and arm == "rdesign_trust_gauss" and budget == 64:
            return raw(m, seed, "rdesign", 64, "GaussBeta")           # Q2 PC 64 identical
        return raw(m, seed, arm, budget, name)

    @staticmethod
    def final_v(m, seed, arm, budget, name):
        if name == "GaussBetaRaw":
            return 0.1
        if arm == "uniform":
            if m == "M0" or (m == "M3" and budget == 128 and seed != 62002):
                return 0.0
            return 0.3 if m == "M3" and budget == 128 else 0.2
        if arm == "rdesign_trust_gauss" and m == "M0":
            return 0.0 if budget == 64 else 0.2
        return 0.1

    @staticmethod
    def batch_v(m, seed, k):
        if m == "M0" or (m == "PC" and (k <= 2 or seed != 62000)):
            return 0.0
        return 0.4 if m == "PC" else 0.05 * k

    @staticmethod
    def flags(m, seed, arm, k):
        flat = tie = single = False
        if arm == "rdesign" and m == "M3" and k == 1:
            flat = tie = single = True
        elif arm == "rdesign" and m == "M3" and k == 2:
            flat = True
        elif arm == "rdesign" and m == "M7" and k == 1 and seed == 62000:
            flat = single = True
        elif arm == "rdesign" and m == "PC" and k == 1 and seed == 62000:
            flat = tie = True
        return {"flat": flat, "exact_tie": tie, "single_arm": single}


def cmgp_record(n_train: int, lower: bool = False) -> dict:
    def icm():
        return {"rbf_variance": 1e-3 if lower else 0.8, "rbf_lengthscale": [2.0, 3.0, 4.0],
                "W": [[0.5], [0.4]], "kappa": [0.1, 0.2]}

    return {"log_likelihood": -50.0 - n_train, "num_outputs": 2, "n_train": n_train,
            "ICM0": icm(), "ICM1": icm(), "noise_variance": [1.0, 1.1],
            "optimizer": {"status": "Converged", "function_evaluations": 40, "f_opt": 50.0}}


def weights_of(logs):
    shifted = np.exp(np.asarray(logs) - max(logs))
    return (shifted / shifted.sum()).tolist()


def batch_record(sc: Scenario, m, seed, arm, k, rows, arms, spare) -> dict:
    n_train = PILOT + SIZE * (k - 1)
    fit = {}
    if arm in analysis.TSR_ARMS:
        fit["tsr"] = cmgp_record(n_train, lower=(m == "M0" and seed == 62000 and k == 1))
    if arm in ("rdesign_zero_offset", "rdesign_trust_bma"):
        fit["zero_offset"] = cmgp_record(n_train)
    rec = {"k": k, "n_train": n_train, "n_candidates": N_POOL - n_train,
           "shared_pilot_fit": k == 1, "fit": fit,
           "summary": {"score16": 0.5, "score17": 0.25, "n_tied16": 1, "n_near16": 1,
                       "s0_range": [0.0, 1.0], "s1_range": [0.0, 1.5], "largest_score": 1.5,
                       "score_span": 1.5, "treated_share": float(np.mean(arms)),
                       "candidate_treated_share": 0.5, "invalid_log_terms": [0, 0],
                       **sc.flags(m, seed, arm, k)},
           "rows": rows, "arms": arms,
           "seconds": {"fit": 2.0, "model": 0.1, "score_and_reveal": 0.3}}
    frozen = {"rows": rows if k == 1 else rows[:12] + spare,
              "arms": arms if k == 1 else [1 - arms[0]] + arms[1:12] + [0, 0, 0, 0]}
    if arm == "rdesign_trust_gauss":
        v = sc.batch_v(m, seed, k)
        rec["trust"] = {"mbar": 0.1, "b": 1.5, "c": 2.0, "z2": 1.125, "v": v,
                        "beta_bar": 1.0 if v == 0 else 1.2, "var_beta": 0.0 if v == 0 else 0.05,
                        "valid": True}
        if k >= 2:
            rec["frozen_trust"] = {"v": sc.batch_v(m, seed, 1), "var_beta": 0.0}
        rec["frozen_batch"] = frozen
    if arm == "rdesign_trust_bma":
        offset_only = -99.0 if (m == "PC" and seed == 62000 and k == 2) else -100.5
        logs = [-100.0, -99.0 if k == 3 else -101.0, offset_only]
        rec["trust"] = {"log_likelihood": dict(zip(analysis.COMPONENTS, logs)),
                        "offset_only_noise": [1.0, 1.2], "weights": weights_of(logs),
                        "delta_offset_only": logs[0] - logs[2], "delta_purerct": logs[0] - logs[1]}
        if k >= 2:
            rec["frozen_trust"] = {"weights": weights_of([-100.0, -101.0, -100.5])}
        rec["frozen_batch"] = frozen
    return rec


def final_record(sc: Scenario, m, seed, arm, budget, reached: bool) -> dict:
    names = analysis.estimators_of(arm)
    if not reached:
        return {"arm": arm, "budget": budget, "estimators": {n: {
            "status": "failed", "error": {"type": "TrajectoryEnded",
                                          "message": "trajectory ended"}} for n in names}}
    estimators = {}
    for name in names:
        value = sc.mse(m, seed, arm, budget, name)
        if value is None:
            estimators[name] = {"status": "failed", "error": {"type": "LinAlgError",
                                                              "message": "fit failed"}}
            continue
        rec = {"status": "ok", "mse": value}
        if name in ("TSR", "PureRCT"):
            rec.update(fit_seconds=3.0, predict_seconds=1.0, cmgp=cmgp_record(budget))
        elif name in ("GaussBeta", "GaussBetaRaw"):
            v = sc.final_v(m, seed, arm, budget, name)
            rec.update(centered=name == "GaussBeta", mbar=0.1, b=1.5, c=2.0, z2=1.125, v=v,
                       beta_bar=1.0 if v == 0 else 1.2, var_beta=0.0 if v == 0 else 0.05,
                       valid=True)
        elif name == "BMA":
            logs = [-100.0, -101.0, -100.5]
            rec.update(log_likelihood=dict(zip(analysis.COMPONENTS, logs)),
                       offset_only_noise=[1.0, 1.2], weights=weights_of(logs))
        else:
            loo = [-102.0, -101.0, -100.5]
            rec.update(loo=dict(zip(analysis.COMPONENTS, loo)), weights=weights_of(loo))
        estimators[name] = rec
    return {"arm": arm, "budget": budget, "estimators": estimators}


def fabricate_unit(sc: Scenario, m: str, seed: int, config_sha: str) -> tuple[dict, dict]:
    w = world(m, seed)
    order, pool_arms = w["order"], w["pool_arms"]
    pilot = order[:PILOT]
    rng = np.random.default_rng([MECH_INDEX[m], seed, 7])
    post = np.setdiff1d(np.arange(N_POOL), pilot)
    rows_u = order[: BUDGETS[-1]]
    trajectories = {"uniform": {"status": "complete", "rows": rows_u.tolist(),
                                "arms": pool_arms[rows_u].tolist(), "charges": BUDGETS[-1],
                                "batches": []}}
    for arm in analysis.ADAPTIVE:
        fail_k = sc.fail.get((m, seed, arm))
        done = N_BATCHES if fail_k is None else fail_k - 1
        chosen = rng.choice(post, size=SIZE * N_BATCHES, replace=False)
        chosen_arms = rng.integers(0, 2, size=SIZE * N_BATCHES)
        spare = [int(r) for r in post if r not in set(chosen.tolist())][:4]
        batches = [batch_record(sc, m, seed, arm, k, chosen[(k - 1) * SIZE: k * SIZE].tolist(),
                                chosen_arms[(k - 1) * SIZE: k * SIZE].tolist(), spare)
                   for k in range(1, done + 1)]
        rows = np.concatenate([pilot, chosen[: done * SIZE]])
        arms = np.concatenate([pool_arms[pilot], chosen_arms[: done * SIZE]])
        traj = {"status": "complete" if fail_k is None else "failed", "rows": rows.tolist(),
                "arms": arms.tolist(), "charges": len(rows), "batches": batches}
        if fail_k is not None:
            traj.update(failed_before_batch=fail_k,
                        error={"type": "LinAlgError", "message": "not positive definite",
                               "traceback": "..."})
        trajectories[arm] = traj
    arrays = {f"y__{arm}": w["outcomes"][t["rows"], t["arms"]].astype(np.float32)
              for arm, t in trajectories.items()}
    tau = np.random.default_rng([MECH_INDEX[m], seed, 9]).normal(size=2048)
    arrays.update(stage1_mu0_pool=w["offset"][0], stage1_mu1_pool=w["offset"][1],
                  stage1_tau_eval=(tau + 0.3).astype(np.float32), eval_tau=tau)
    finals = [final_record(sc, m, seed, arm, budget, len(trajectories[arm]["rows"]) >= budget)
              for arm in analysis.ARMS for budget in BUDGETS]
    unit = {
        "schema": analysis.UNIT_SCHEMA, "mechanism": m, "seed": seed, "smoke": False,
        "status": "complete", "mbar": 0.1, "trajectories": trajectories, "finals": finals,
        "diagnostics": {"stage1_seconds": 10.0, "shared_pilot_seconds": 6.0,
                        "arm_seconds": {arm: 20.0 + i for i, arm in enumerate(analysis.ARMS)},
                        "tabpfn": {}, "max_gpu_memory_bytes": 10 ** 9},
        "data": {"meta": {}, "n_obs": 2048, "n_pool": N_POOL, "n_eval": 2048,
                 "n_reference": 512, "d": 3, "pilot_rows": pilot.tolist(),
                 "order_sha256": analysis.array_sha256(order), "obs_sha256": "0" * 64,
                 "pool_X_sha256": analysis.array_sha256(w["X32"]),
                 "pool_arms_sha256": analysis.array_sha256(pool_arms),
                 "eval_X_sha256": "0" * 64, "eval_tau_sha256": analysis.array_sha256(tau),
                 "reference_X_sha256": "0" * 64},
        "timing": {"unit_seconds": 400.0 + seed - SEEDS[0]},
        "identity": {"harness": {"rdesign_trust_run.py": "0" * 64,
                                 "analyze_rdesign_trust.py": hashlib.sha256(
                                     analysis.SCRIPT.read_bytes()).hexdigest(),
                                 "config": config_sha},
                     "code_id": None, "upstream": {}, "tabpfn_cache": {}, "versions": {},
                     "device": {"cuda_available": True}, "host": "test", "slurm_job": None,
                     "slurm_array_task": None},
    }
    return unit, arrays


def fabricate_run(tmp_path: Path, sc: Scenario) -> tuple[Path, Path]:
    config = tmp_path / "rdesign_trust.toml"
    config.write_text(small_config_text())
    config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
    run = tmp_path / "out"
    (run / "admission").mkdir(parents=True)
    (run / "admission" / "admission.json").write_text(json.dumps({
        "schema": "rdesign_trust_admission_v1", "admission": "pass",
        "verdicts": {m: {"checks": {}, "inconclusive": [], "pass": True}
                     for m in ("PC", "M3", "M7")},
        "pc_inconclusive": [], "l1": {m: {"pass": True, "arms": {}} for m in MECH_INDEX}}))
    (run / "seed_decision.json").write_text(json.dumps({
        "status": "decided", "rule": "test", "smoke_unit_seconds": {}, "seeds": SEEDS,
        "mean_smoke_unit_seconds": 400.0}))
    for m in MECH_INDEX:
        for seed in SEEDS:
            if (m, seed) in sc.missing:
                continue
            unit, arrays = fabricate_unit(sc, m, seed, config_sha)
            folder = run / "units" / m
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"seed-{seed}.npz", **arrays)
            (folder / f"seed-{seed}.json").write_text(json.dumps(unit, allow_nan=False))
    return config, run


def read_csv(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def holm_by_hand(p: list[float]) -> list[float]:
    m, order = len(p), np.argsort(p, kind="stable")
    out, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


@pytest.fixture
def sealed_run(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "noise_free_truth", fake_truth)
    sc = Scenario()
    config, run = fabricate_run(tmp_path, sc)
    assert analysis.main(["--config", str(config), "--run", str(run),
                          "--upstream", str(tmp_path / "no-upstream")]) == 0
    return sc, config, run, run / "analysis"


def test_main_path_writes_sealed_results_only_to_sealed(sealed_run):
    sc, _, _, out = sealed_run
    sealed_dir = out / "sealed"
    assert sorted(p.name for p in sealed_dir.iterdir()) == sorted(
        ["scores.csv", "cells.csv", "contrasts.csv", "best_of_three.csv", "pilot_flat_split.csv",
         "summary.json", "SUMMARY.md"])

    def is_sealed(row):
        return row["mechanism"] in ("M0", "M3", "M7") and row["arm"] not in ("", "uniform")

    scores = read_csv(out / "scores.csv")
    assert scores and not any(is_sealed(r) for r in scores)
    sealed_scores = read_csv(sealed_dir / "scores.csv")
    assert sealed_scores and all(is_sealed(r) for r in sealed_scores)
    assert len(sealed_scores) == 11 * 4 * 2 * 4 and len(scores) == 15 + 15 * 2 * 6 + 4 * 4 * 2 * 4
    assert {r["estimator"] for r in scores if r["arm"] == ""} == {"PureObs"}
    assert all(r["budget"] == "" for r in scores if r["estimator"] == "PureObs")
    cells, sealed_cells = read_csv(out / "cells.csv"), read_csv(sealed_dir / "cells.csv")
    assert not any(is_sealed(r) for r in cells) and all(is_sealed(r) for r in sealed_cells)
    assert len(cells) + len(sealed_cells) == 4 * (1 + 6 * 2 + 4 * 4 * 2)
    best = read_csv(out / "best_of_three.csv")
    assert best and not any(is_sealed(r) for r in best)
    assert all(is_sealed(r) for r in read_csv(sealed_dir / "best_of_three.csv"))
    # every split family (Q2, S1, S2) involves an adaptive arm: only PC stays open
    assert {r["mechanism"] for r in read_csv(out / "pilot_flat_split.csv")} == {"PC"}

    # no sealed MSE, and nothing computed from one, appears in any open file; the means of
    # a uniform reference are open data and may legitimately appear in both
    def adaptive(label):
        return analysis.arm_of(label) in analysis.ADAPTIVE

    secrets = set()
    for m in ("M0", "M3", "M7"):
        for seed in SEEDS:
            if (m, seed) in sc.missing:
                continue
            for arm in analysis.ADAPTIVE:
                for budget in BUDGETS:
                    for name in analysis.PRIMARY:
                        value = sc.mse(m, seed, arm, budget, name)
                        if value is not None:
                            secrets.add(repr(float(value)))
    assert secrets <= {r["mse"] for r in sealed_scores}
    for row in sealed_cells:
        secrets.update(row[k] for k in ("mean_mse", "median_mse", "q25_mse", "q75_mse"))
    derived = ("mean_diff", "sd_diff", "relative_diff", "t", "p_raw", "p_holm", "ci_low",
               "ci_high", "cc_mean_diff", "cc_p_raw", "adv_mean_diff", "adv_p_raw")
    sealed_contrasts = read_csv(sealed_dir / "contrasts.csv")
    sealed_split = read_csv(sealed_dir / "pilot_flat_split.csv")
    for row in sealed_split + [r for r in sealed_contrasts if r["mechanism"] != "PC"]:
        assert adaptive(row["alternative"])
        secrets.add(row["mean_alternative"])
        if adaptive(row["reference"]):
            secrets.add(row["mean_reference"])
        secrets.update(row[k] for k in derived if k in row)
    # Holm values of the PC rows of those families are released with the family
    secrets.update(r["p_holm"] for r in sealed_contrasts if r["mechanism"] == "PC")
    secrets -= {"", "0.0", "-0.0", "1.0"}
    assert len(secrets) > 500
    open_text = "\n".join(p.read_text() for p in out.iterdir() if p.is_file())
    leaked = [s for s in secrets if s in open_text]
    assert not leaked, leaked[:5]
    # SUMMARY.md rounds its numbers, so check it by row instead
    summary = (out / "SUMMARY.md").read_text()
    for row in sealed_cells:
        assert f"| {row['mechanism']} | {row['arm']} | {row['estimator']} |" not in summary
    for row in sealed_contrasts:
        line = (f"| {row['family']} | {row['alternative']} | {row['reference']} | "
                f"{row['mechanism']} | {row['budget']} |")
        if row["mechanism"] == "PC":
            assert line + " " in summary and "holm_sealed" in summary
        else:
            assert line not in summary


def test_main_path_contrasts_labels_and_holm(sealed_run):
    sc, _, _, out = sealed_run
    rows = read_csv(out / "contrasts.csv")
    sealed_rows = read_csv(out / "sealed" / "contrasts.csv")
    by = {(r["family"], r["alternative"], r["mechanism"], r["budget"]): r for r in rows}
    sealed_by = {(r["family"], r["alternative"], r["mechanism"], r["budget"]): r
                 for r in sealed_rows}
    # open file: Q1, S4, S6 and S6_descriptive in full; the sealed families' PC rows only
    families = [r["family"] for r in rows]
    assert {f: families.count(f) for f in set(families)} == {
        "Q1": 16, "S4": 16, "S6": 16, "S6_descriptive": 16, "Q2": 4, "S1": 2, "S2": 2, "S3": 4,
        "S5": 4}
    for r in rows:
        if r["family"] in analysis.SEALED_FAMILIES:
            assert r["mechanism"] == "PC" and r["status"] == "holm_sealed"
            assert r["p_holm"] == "" and r["label"] == "" and r["p_raw"] != ""
    assert sorted({r["family"] for r in sealed_rows}) == sorted(analysis.SEALED_FAMILIES)
    assert len(sealed_rows) == 16 + 8 + 8 + 16 + 16
    assert all(r["p_holm"] != "" and r["label"] != "" for r in sealed_rows)
    # condition order in the sealed file
    q2 = [(r["mechanism"], r["budget"], r["alternative"]) for r in sealed_rows
          if r["family"] == "Q2"]
    assert q2 == [(m, str(b), a) for m in ("M0", "M3", "M7", "PC") for b in BUDGETS
                  for a in ("GaussBeta@rdesign_trust_gauss", "BMA@rdesign_trust_bma")]

    q1 = lambda alt, m, b: by[("Q1", f"{alt}@uniform", m, str(b))]  # noqa: E731
    assert q1("GaussBeta", "M0", 64)["label"] == "identical"
    assert (q1("GaussBeta", "M0", 64)["df"], q1("GaussBeta", "M0", 64)["t"]) == ("3", "")
    assert q1("GaussBeta", "M0", 128)["label"] == "identical"
    assert q1("GaussBeta", "M3", 64)["label"] == "better"
    assert q1("GaussBeta", "M3", 128)["label"] == "unresolved"
    assert q1("BMA", "PC", 64)["label"] == "worse"
    assert q1("BMA", "PC", 128)["label"] == "negligible"
    assert by[("S6", "GaussBetaRaw@uniform", "M0", "64")]["label"] == "unresolved"
    # the missing unit makes every M7 condition untested, with sensitivity columns
    for r in rows + sealed_rows:
        if r["mechanism"] == "M7":
            assert r["status"] in ("untested", "holm_sealed") and r["n_pairs"] == "3"
            assert r["cc_n_pairs"] == "3" and r["adv_mean_diff"] != ""
            assert r["p_raw"] == "1.0"
    # a failed estimator makes S4 at PC, budget 128, untested; no-loss is not concluded
    for alt in ("GaussBeta@uniform", "BMA@uniform"):
        r = by[("S4", alt, "PC", "128")]
        assert r["label"] == "untested" and r["s4_no_loss"] == "False"
        assert r["s4_ci_high_bonferroni"] == "" and r["s4_margin"] != ""
    assert all(r["s4_no_loss"] in ("True", "False") for r in rows if r["family"] == "S4")
    assert all(r["s4_no_loss"] == "" for r in rows if r["family"] != "S4")
    # sealed labels
    assert sealed_by[("Q2", "GaussBeta@rdesign_trust_gauss", "M0", "64")]["label"] == "identical"
    assert sealed_by[("Q2", "GaussBeta@rdesign_trust_gauss", "M0", "128")]["label"] == "identical"
    assert sealed_by[("Q2", "GaussBeta@rdesign_trust_gauss", "PC", "64")]["label"] == "identical"
    assert sealed_by[("Q2", "GaussBeta@rdesign_trust_gauss", "PC", "128")]["status"] == "tested"
    assert sealed_by[("S5", "GaussBeta@rdesign_trust_gauss", "M0", "64")]["label"] == "identical"
    assert sealed_by[("S5", "GaussBeta@rdesign_trust_gauss", "M0", "128")]["status"] == "tested"
    for family in ("Q2", "S3", "S5"):            # the BMA arm failed before batch 4 at one seed
        assert sealed_by[(family, "BMA@rdesign_trust_bma", "PC", "128")]["label"] == "untested"
        assert sealed_by[(family, "BMA@rdesign_trust_bma", "PC", "64")]["status"] == "tested"
    # Holm within each family, over sealed and open conditions together
    everything = [r for r in rows if r["family"] not in analysis.SEALED_FAMILIES] + sealed_rows
    for family, with_holm, _ in analysis.FAMILIES:
        members = [r for r in everything if r["family"] == family]
        if not with_holm:
            assert all(r["label"] == "descriptive" and r["p_holm"] == "" for r in members)
            continue
        expected = holm_by_hand([float(r["p_raw"]) for r in members])
        assert [float(r["p_holm"]) for r in members] == pytest.approx(expected, rel=1e-12)
        for r in members:
            if r["status"] == "tested":
                assert float(r["p_raw"]) == pytest.approx(
                    2 * stats.t.sf(abs(float(r["t"])), int(r["df"])), rel=1e-12)
            else:
                assert r["p_raw"] == "1.0" and r["label"] == r["status"]
    # the means are the cells' means (cells.csv), untested conditions included; relative_diff
    # and S4's margin are taken against the reference cell's mean
    cells = {(c["mechanism"], c["arm"], c["estimator"], c["budget"]): c["mean_mse"]
             for c in read_csv(out / "cells.csv") + read_csv(out / "sealed" / "cells.csv")}
    for r in rows + sealed_rows:
        for side in ("alternative", "reference"):
            name, arm = r[side].split("@")
            assert r[f"mean_{side}"] == cells[(r["mechanism"], arm, name, r["budget"])]
        if r["mean_diff"] != "":
            assert float(r["relative_diff"]) == float(r["mean_diff"]) / float(r["mean_reference"])
        if r["family"] == "S4":
            assert float(r["s4_margin"]) == 0.10 * float(r["mean_reference"])
    # the BMA arm failed at PC seed 62001: the reference cell has 4 seeds, the pairs 3
    r = sealed_by[("Q2", "BMA@rdesign_trust_bma", "PC", "128")]
    ref = [sc.mse("PC", s, "rdesign", 128, "BMA") for s in SEEDS]
    pairs = [(sc.mse("PC", s, "rdesign_trust_bma", 128, "BMA"), sc.mse("PC", s, "rdesign", 128,
                                                                       "BMA"))
             for s in SEEDS if s != 62001]
    assert float(r["mean_reference"]) == pytest.approx(np.mean(ref), rel=1e-12)
    assert float(r["mean_reference"]) != pytest.approx(np.mean([b for _, b in pairs]), rel=1e-6)
    assert float(r["relative_diff"]) == pytest.approx(
        np.mean([a - b for a, b in pairs]) / np.mean(ref), rel=1e-12)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sealing"]["sealed"] is True and summary["units_found"] == 15
    assert summary["missing_units"] == ["M7:62003"] and summary["admission"] == "pass"
    assert summary["label_counts"]["Q2"] == {"holm_sealed": 4}
    assert summary["label_counts"]["S1"] == {"holm_sealed": 2}
    assert summary["label_counts"]["Q1"]["identical"] == 2
    assert summary["failed_trajectories"]["PC"]["rdesign_trust_bma"] == 1
    sealed_summary = json.loads((out / "sealed" / "summary.json").read_text())
    assert sum(sealed_summary["label_counts"]["Q2"].values()) == 16
    # the interpretation lines: Q1's M3 "better" is read against PC, and the "worse" of BMA
    # against TSR at PC is reported as discarding a useful offset
    text = (out / "SUMMARY.md").read_text()
    assert "- Q1 GaussBeta@uniform - TSR@uniform at 64: M3 better; PC " in text
    assert "- Q1 BMA@uniform - TSR@uniform at PC, 64: worse (" in text
    assert "discards a useful offset" in text


def test_main_path_descriptives(sealed_run):
    sc, _, run, out = sealed_run
    flags = {(r["mechanism"], r["arm"], r["k"]): r for r in read_csv(out / "batch_flags.csv")}
    assert len(flags) == 4 * 4 * 6

    def counts(m, arm, k):
        r = flags[(m, arm, str(k))]
        return tuple(int(r[f]) for f in analysis.FLAG_FIELDS[3:])

    assert counts("M3", "rdesign", 1) == (4, 4, 4, 4, 0, 4)
    assert counts("M3", "rdesign", 2) == (4, 4, 0, 0, 4, 4)
    assert counts("M7", "rdesign", 1) == (3, 1, 0, 1, 0, 1)
    assert counts("PC", "rdesign", 1) == (4, 1, 1, 0, 0, 1)
    assert counts("PC", "rdesign_trust_bma", 3) == (4, 0, 0, 0, 0, 0)
    assert counts("PC", "rdesign_trust_bma", 4) == (3, 0, 0, 0, 0, 0)
    # the shared pilot TSR fit is flat at PC seed 62000 only
    split = [r for r in read_csv(out / "pilot_flat_split.csv")]
    assert {r["mechanism"] for r in split} == {"PC"}
    s1 = {r["pilot_flat"]: r for r in split if r["family"] == "S1" and r["budget"] == "64"}
    assert (s1["true"]["n_seeds"], s1["false"]["n_seeds"], s1["unknown"]["n_seeds"]) == (
        "1", "3", "0")
    sealed_split = read_csv(out / "sealed" / "pilot_flat_split.csv")
    m3 = {r["pilot_flat"]: r for r in sealed_split if r["mechanism"] == "M3"
          and r["family"] == "S1" and r["budget"] == "64"}
    assert m3["true"]["n_seeds"] == "4"
    # frozen-trust overlap: the actual batch at k = 1, 12 rows and 11 pairs later
    overlap = {(r["mechanism"], r["arm"], r["k"]): r for r in read_csv(out / "frozen_overlap.csv")}
    assert float(overlap[("M3", "rdesign_trust_bma", "1")]["mean_pairs_agree"]) == 16.0
    assert float(overlap[("M3", "rdesign_trust_bma", "2")]["mean_rows_agree"]) == 12.0
    assert float(overlap[("M3", "rdesign_trust_gauss", "5")]["mean_pairs_agree"]) == 11.0
    assert overlap[("PC", "rdesign_trust_bma", "4")]["n_batches"] == "3"
    # trust shares
    shares = {(r["mechanism"], r["arm"], r["fit"], r["index"], r["estimator"], r["quantity"]): r
              for r in read_csv(out / "trust_shares.csv")}
    key = ("M3", "uniform", "final", "128", "GaussBeta", "vhat_positive")
    assert (shares[key]["n"], shares[key]["count"]) == ("4", "1")
    key = ("PC", "rdesign_trust_gauss", "acquisition_before_budget", "64", "GaussBeta",
           "vhat_positive_any")
    assert (shares[key]["n"], shares[key]["count"]) == ("4", "0")
    key = ("PC", "rdesign_trust_gauss", "acquisition_before_budget", "128", "GaussBeta",
           "vhat_positive_any")
    assert (shares[key]["n"], shares[key]["count"]) == ("4", "1")
    key = ("PC", "rdesign_trust_bma", "acquisition", "3", "BMA", "evidence_favours_purerct")
    assert (shares[key]["n"], shares[key]["count"]) == ("4", "4")
    key = ("PC", "rdesign_trust_bma", "acquisition", "2", "BMA", "offset_only_shortfall")
    assert (shares[key]["n"], shares[key]["count"]) == ("4", "1")
    key = ("M0", "rdesign", "acquisition", "1", "TSR", "tsr_kernel_at_lower_bound")
    assert (shares[key]["n"], shares[key]["count"]) == ("4", "1")
    batches = read_csv(out / "batches.csv")
    assert len(batches) == 15 * 4 * 6 - 3
    bma = [r for r in batches if r["arm"] == "rdesign_trust_bma" and r["mechanism"] == "PC"
           and r["seed"] == "62000" and r["k"] == "2"][0]
    assert bma["offset_only_shortfall"] == "True" and float(bma["offset_only_epsilon"]) == (
        pytest.approx(48 * 1e-6))
    finals = read_csv(out / "final_fits.csv")
    assert len(finals) == 15 * 2 * (6 + 4 * 4)
    assert all(r["error_type"] == "TrajectoryEnded" for r in finals if r["mechanism"] == "PC"
               and r["seed"] == "62001" and r["arm"] == "rdesign_trust_bma" and r["budget"] == "128")
    assert len(read_csv(out / "runtime.csv")) == 15


def test_main_path_bias_regions_match_an_independent_count(sealed_run):
    _, _, run, out = sealed_run
    rows = read_csv(out / "bias_regions.csv")
    assert len(rows) == 15 * 5 * 6 - 3
    assert all(r["m3_region_share"] != "" for r in rows if r["mechanism"] == "M3")
    assert all(r["m3_region_share"] == "" for r in rows if r["mechanism"] != "M3")
    m, seed = "M3", 62001
    w = world(m, seed)
    unit = json.loads((run / "units" / m / f"seed-{seed}.json").read_text())
    pilot = set(unit["data"]["pilot_rows"])
    e = w["offset"].astype(np.float64) - w["mu"]
    pairs = sorted(((abs(e[t, r]), r, t) for r in range(N_POOL) if r not in pilot for t in (0, 1)),
                   key=lambda p: (-p[0], p[2], p[1]))      # ties: arm 0 first, then row
    pooled = {(r, t) for _, r, t in pairs[: len(pairs) // 4]}
    assert len(pooled) == 1008
    region_t = []
    for t in (0, 1):
        ranked = sorted((r for r in range(N_POOL) if r not in pilot), key=lambda r: -abs(e[t, r]))
        region_t.append(set(ranked[:504]))
    for arm in ("uniform", "rdesign_trust_gauss"):
        traj = unit["trajectories"][arm]
        remaining = set(range(N_POOL)) - pilot
        mine = [r for r in rows if r["mechanism"] == m and r["seed"] == str(seed)
                and r["arm"] == arm]
        assert [int(r["k"]) for r in mine] == list(range(1, 7))
        for k, row in enumerate(mine, start=1):
            start = PILOT + (k - 1) * SIZE
            bought = list(zip(traj["rows"][start: start + SIZE], traj["arms"][start: start + SIZE]))
            share = sum(p in pooled for p in bought) / SIZE
            pi = sum(t for _, t in bought) / SIZE
            q = [sum((r, t) in pooled for r in remaining) / len(remaining) for t in (0, 1)]
            assert float(row["pooled_share"]) == pytest.approx(share, abs=1e-15)
            assert float(row["pooled_benchmark"]) == pytest.approx((1 - pi) * q[0] + pi * q[1],
                                                                   rel=1e-12)
            for t in (0, 1):
                arm_rows = [r for r, a in bought if a == t]
                expected = sum(r in region_t[t] for r in arm_rows) / len(arm_rows) if arm_rows else None
                assert (row[f"arm{t}_share"] == "") if expected is None else (
                    float(row[f"arm{t}_share"]) == pytest.approx(expected))
            assert float(row["m3_region_share"]) == pytest.approx(
                np.mean([w["region"][r] for r, _ in bought]))
            remaining -= {r for r, _ in bought}


def test_seal_lifted_writes_everything_open(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "noise_free_truth", fake_truth)
    config, run = fabricate_run(tmp_path, Scenario())
    frozen_sha = hashlib.sha256(config.read_bytes()).hexdigest()
    # the units ran under the frozen config; recording the V1 commit lifts the seal
    config.write_text(small_config_text(COMMIT))
    args = ["--config", str(config), "--run", str(run), "--upstream", str(tmp_path / "none")]
    assert analysis.main(args) == 0
    out = run / "analysis"
    assert not (out / "sealed").exists()
    contrasts = read_csv(out / "contrasts.csv")
    assert len(contrasts) == 16 * 7 + 8 * 2
    assert all(r["status"] != "holm_sealed" and r["label"] != "" for r in contrasts)
    scores = read_csv(out / "scores.csv")
    assert any(r["mechanism"] == "M0" and r["arm"] == "rdesign" for r in scores)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sealing"] == {**summary["sealing"], "sealed": False,
                                  "temperature_commit": COMMIT}
    assert summary["identity"]["config_sha256"] == [frozen_sha]
    assert summary["identity"]["config_file_sha256"] == hashlib.sha256(
        config.read_bytes()).hexdigest() != frozen_sha
    # a stale sealed directory blocks an unsealed analysis instead of being overwritten
    (out / "sealed").mkdir()
    with pytest.raises(SystemExit):
        analysis.main(args)


def test_refuses_units_of_another_config_and_bad_commits(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "noise_free_truth", fake_truth)
    config, run = fabricate_run(tmp_path, Scenario())
    frozen_sha = hashlib.sha256(config.read_bytes()).hexdigest()
    args = ["--config", str(config), "--run", str(run), "--upstream", str(tmp_path / "none")]
    config.write_text(small_config_text().replace("alpha = 0.05", "alpha = 0.10"))
    with pytest.raises(ValueError, match="different config"):
        analysis.main(args)
    config.write_text(small_config_text("not-a-sha"))
    with pytest.raises(ValueError, match="temperature_commit"):
        analysis.main(args)
    # with a commit recorded, only the edited config with that value emptied again (the
    # frozen config) is accepted: a unit run under the edited config itself is refused
    config.write_text(small_config_text(COMMIT))
    edited_sha = hashlib.sha256(config.read_bytes()).hexdigest()
    assert analysis.accepted_config_hashes(config, COMMIT) == {frozen_sha}
    path = run / "units" / "PC" / "seed-62001.json"
    unit = json.loads(path.read_text())
    unit["identity"]["harness"]["config"] = edited_sha
    path.write_text(json.dumps(unit))
    with pytest.raises(ValueError, match=r"PC/seed-62001\.json was run with a different config "
                                         r"\(a V1 temperature commit is recorded"):
        analysis.main(args)
    # an edit beyond that value is refused: a changed comment like any other change ...
    edited = small_config_text(COMMIT)
    assert "empty while unbound" in edited
    config.write_text(edited.replace("empty while unbound", "set once bound"))
    with pytest.raises(ValueError, match=r"M0/seed-62000\.json was run with a different config"):
        analysis.main(args)
    # ... and a value that cannot be re-emptied exactly names the cause
    single = small_config_text().replace('temperature_commit = ""',
                                         f"temperature_commit = '{COMMIT}'")
    for text, cause in ((single, "found 0"),
                        (single + f'\n[extra]\ntemperature_commit = "{COMMIT}"\n', "not \\[v1\\]'s")):
        config.write_text(text)
        with pytest.raises(ValueError, match="by more than \\[v1\\] temperature_commit.*" + cause):
            analysis.main(args)
