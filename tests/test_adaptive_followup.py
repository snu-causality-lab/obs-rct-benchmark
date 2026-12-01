import math

import pytest

from obs_rct_benchmark.adaptive_followup import POLICIES, run_followup_case


SIZES = dict(n_obs=64, pool_size=48, target_size=24, eval_size=24,
             pilot_size=12, tune_size=4, budgets=(20, 24))


def by_policy(rows, policy):
    return [row for row in rows if row["policy"] == policy]


@pytest.mark.parametrize("case,region", [("M12", "deficient_support"), ("M13", "obs_absent")])
def test_weak_overlap_cases_use_a_common_charged_pilot_and_score_both_regions(case, region):
    records = run_followup_case(case, 91000, **SIZES)
    assert len(records) == len(POLICIES) * len(SIZES["budgets"])
    pilots = {(tuple(row["query_indices"][:12]), tuple(row["assigned_arms"][:12])) for row in records}
    assert len(pilots) == 1
    for row in records:
        assert len(set(row["query_indices"])) == row["budget"] == len(row["assigned_arms"])
        assert row["randomized"] == [True] * 12 + [row["policy"] != "mackay"] * (row["budget"] - 12)
        metrics = row["region_metrics"]
        assert metrics["region"] == region
        sides = (metrics["inside"], metrics["outside"])
        assert sum(side["n_eval"] for side in sides) == SIZES["eval_size"]
        weighted = sum(side["n_eval"] * side["cate_mse"] for side in sides if side["n_eval"])
        assert weighted / SIZES["eval_size"] == pytest.approx(row["metrics"]["cate_mse"])
    for policy in POLICIES:
        short, long = by_policy(records, policy)
        assert short["query_indices"] == long["query_indices"][:short["budget"]]
        assert short["assigned_arms"] == long["assigned_arms"][:short["budget"]]


def test_matched_noise_pair_preserves_outcome_blind_assignments():
    reference = run_followup_case("M0_constant_noise", 91000, **SIZES)
    shifted = run_followup_case("M0_switched_arm_noise", 91000, **SIZES)
    assert len(reference) == len(shifted)
    for a, b in zip(reference, shifted):
        for field in ("query_indices", "assigned_arms", "randomized", "arm_counts_by_sign"):
            assert a[field] == b[field]
    assert any(not math.isclose(a["metrics"]["cate_mse"], b["metrics"]["cate_mse"])
               for a, b in zip(reference, shifted))
