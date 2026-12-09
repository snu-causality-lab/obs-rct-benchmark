from dataclasses import replace

import numpy as np
import pytest

from obs_rct_benchmark import adaptive_comparison as comparison
from obs_rct_benchmark.runner import method_seed
from obs_rct_benchmark.structural_dgp import (
    generate_joint_structural_problem,
    make_structural_config,
)


def _comparison_config():
    return comparison.ComparisonConfig(
        schema_version=1,
        cases=("M0",),
        seeds=(7,),
        budgets=(5, 8, 9),
        policies=("budgeted_active", "mackay"),
        estimators=("rct_t_ridge",),
        n_obs=8,
        pool_size=10,
        target_size=4,
        eval_size=6,
        pilot_size=3,
        tune_size=1,
        batch_sizes={"budgeted_active": 4},
        policy_estimators={},
    )


@pytest.fixture
def small_problem():
    config = _comparison_config()
    dgp = make_structural_config(
        name="M0",
        mechanism="M0",
        n_obs=config.n_obs,
        n_rct_train=config.pool_size,
        n_rct_tune=4,
        n_rct_test=4,
        n_eval=config.eval_size,
        n_target_reference=config.target_size,
    )
    problem, _ = generate_joint_structural_problem(dgp, config.seeds[0])
    candidate_outcomes = 10 * np.arange(config.pool_size)[:, None] + np.array([0, 1])
    return problem, candidate_outcomes


def _run(problem, candidate_outcomes, config):
    return comparison.compare_problem(
        problem, candidate_outcomes, config=config, case=config.cases[0], seed=config.seeds[0]
    )


def test_paid_prefixes_keep_candidate_and_arm_batches_across_checkpoints(
    monkeypatch, small_problem,
):
    problem, candidate_outcomes = small_problem
    config = replace(
        _comparison_config(),
        policies=("budgeted_active", "rdesign_zero_offset"),
        batch_sizes={"budgeted_active": 4, "rdesign_zero_offset": 4},
        rdesign_settings="rdesign_v1_temperature.toml",
    )
    calls = {policy: [] for policy in config.policies}
    fits_seen = []

    def make_selector(policy, obs, reference, pool, seed, rdesign):
        assert obs is problem.obs_train
        assert reference is problem.target_reference
        np.testing.assert_array_equal(pool, problem.rct_train.X)

        def select(view, n, *, seed):
            acquired = view.revealed_indices
            assignments = view.revealed.T.astype(int)
            calls[policy].append((len(acquired), n))
            assert set(vars(view)) == {
                "pool_X", "revealed_indices", "revealed", "randomized",
                "remaining_budget", "target_reference",
            }
            assert set(vars(view.target_reference)) == {"X", "role"}
            np.testing.assert_array_equal(view.target_reference.X, reference.X)
            np.testing.assert_array_equal(view.revealed.X, pool[acquired])
            np.testing.assert_array_equal(
                view.revealed.Y, candidate_outcomes[acquired, assignments],
            )
            available = view.available_indices
            assert set(available).isdisjoint(acquired)
            rows = available[::-1][:n]
            return rows, None if policy == "budgeted_active" else np.arange(n) % 2

        return select

    def final_predict(estimator, training, eval_X, pool_X, seed, rdesign):
        np.testing.assert_array_equal(eval_X, problem.eval_X)
        np.testing.assert_array_equal(pool_X, problem.rct_train.X)
        assert set(vars(training)) == {"obs_train", "rct_train", "rct_tune", "target_reference"}
        assert training.obs_train is problem.obs_train
        fits_seen.append(training)
        return np.zeros(len(eval_X))

    monkeypatch.setattr(comparison, "_make_selector", make_selector)
    monkeypatch.setattr(comparison, "_final_predict", final_predict)
    acquisitions, fits = _run(problem, candidate_outcomes, config)

    assert [row.get("error") for row in acquisitions if row["status"] != "complete"] == []
    assert [row.get("error") for row in fits if row["status"] != "complete"] == []
    assert calls == {policy: [(3, 4), (7, 2)] for policy in config.policies}
    assert len(fits_seen) == len(acquisitions) == len(fits) == 6
    expected_post_pilot = np.random.default_rng(
        method_seed("M0", config.seeds[0], "adaptive_comparison/post_pilot_arms")
    ).integers(0, 2, size=6).tolist()
    pilot = acquisitions[0]["query_indices"][:config.pilot_size]
    pilot_arms = acquisitions[0]["assigned_arms"][:config.pilot_size]
    for acquisition, fit, training in zip(acquisitions, fits, fits_seen):
        assert acquisition["status"] == fit["status"] == "complete"
        budget = acquisition["budget"]
        rows = acquisition["query_indices"]
        assignments = acquisition["assigned_arms"]
        assert acquisition["spent"] == budget == len(set(rows))
        assert rows[:config.pilot_size] == pilot
        assert assignments[:config.pilot_size] == pilot_arms
        randomized = acquisition["policy"] == "budgeted_active"
        assert acquisition["randomized"] == (
            [True] * config.pilot_size + [randomized] * (budget - config.pilot_size)
        )
        assert acquisition["known_propensity"] == [
            0.5 if is_random else None for is_random in acquisition["randomized"]
        ]
        expected_post_arms = expected_post_pilot if randomized else [0, 1] * 3
        assert assignments[config.pilot_size:] == expected_post_arms[:budget - config.pilot_size]
        np.testing.assert_array_equal(training.rct_tune.Y, candidate_outcomes[rows, assignments][:1])
        np.testing.assert_array_equal(training.rct_train.Y, candidate_outcomes[rows, assignments][1:])
        assert fit["n_train"] == budget - config.tune_size
        assert training.rct_train.policy_assigned is not randomized
        np.testing.assert_array_equal(training.rct_tune.known_propensity, [0.5])
        assert acquisition["acquisition_rounds"] == ([0] * 3 + [1] * 4 + [2] * 2)[:budget]
        if not randomized:
            assert training.rct_train.known_propensity is None

    final_acquisitions, _ = _run(problem, candidate_outcomes, replace(config, budgets=(9,)))
    final_by_policy = {row["policy"]: row for row in final_acquisitions}
    for acquisition in acquisitions:
        final = final_by_policy[acquisition["policy"]]
        for key in ("query_indices", "assigned_arms", "randomized", "acquisition_rounds"):
            assert acquisition[key] == final[key][:acquisition["budget"]]


@pytest.mark.parametrize("failure", ["acquisition", "estimator"])
def test_late_failure_preserves_earlier_success(monkeypatch, small_problem, failure):
    problem, candidate_outcomes = small_problem
    config = replace(_comparison_config(), policies=("budgeted_active",))
    attempted = []
    planned = []

    def make_selector(*args):
        def select(view, n, *, seed):
            planned.append(len(view.revealed_indices))
            if failure == "acquisition" and len(planned) == 2:
                raise ValueError("second acquisition failed")
            return view.available_indices[:n], None
        return select

    def final_predict(estimator, training, eval_X, pool_X, seed, rdesign):
        budget = training.rct_train.n + training.rct_tune.n
        attempted.append(budget)
        if failure == "estimator" and budget == 8:
            raise ValueError("second estimator failed")
        return np.zeros(len(eval_X))

    monkeypatch.setattr(comparison, "_make_selector", make_selector)
    monkeypatch.setattr(comparison, "_final_predict", final_predict)
    acquisitions, fits = _run(problem, candidate_outcomes, config)

    assert [row["budget"] for row in acquisitions] == list(config.budgets)
    assert [row["budget"] for row in fits] == list(config.budgets)
    assert all(
        row["query_indices"][:5] == acquisitions[0]["query_indices"]
        for row in acquisitions
    )
    assert planned == [3, 7]
    assert acquisitions[0]["status"] == fits[0]["status"] == "complete"
    assert fits[0]["metrics"]["cate_mse"] == pytest.approx(np.mean(problem.eval_tau**2))
    if failure == "acquisition":
        assert attempted == [5]
        assert [row["spent"] for row in acquisitions] == [5, 7, 7]
        assert [row["status"] for row in acquisitions] == ["complete", "failed", "failed"]
        assert [row["status"] for row in fits] == ["complete", "unavailable", "unavailable"]
        assert "second acquisition failed" in acquisitions[-1]["error"]
    else:
        assert attempted == [5, 8, 9]
        assert [row["spent"] for row in acquisitions] == [5, 8, 9]
        assert [row["status"] for row in acquisitions] == ["complete"] * 3
        assert [row["status"] for row in fits] == ["complete", "failed", "complete"]
        assert "second estimator failed" in fits[1]["error"]


def test_comparison_counts_shared_and_policy_specific_estimator_rows(monkeypatch):
    config = replace(
        _comparison_config(),
        cases=("M0", "M3"),
        seeds=(7, 8),
        policy_estimators={"mackay": ("abc3_gp",)},
        retain_predictions=True,
    )

    def make_selector(*args):
        def select(view, n, *, seed):
            return view.available_indices[:n], None
        return select

    def final_predict(estimator, training, eval_X, pool_X, seed, rdesign):
        return np.zeros(len(eval_X))

    monkeypatch.setattr(comparison, "_make_selector", make_selector)
    monkeypatch.setattr(comparison, "_final_predict", final_predict)
    result = comparison.run_comparison(config)

    assert result["counts"] == {
        "trajectories_requested": 8,
        "trajectories_complete": 8,
        "acquisition_prefixes_requested": 24,
        "acquisition_prefixes_complete": 24,
        "fits_requested": 36,
        "fits_complete": 36,
    }
    assert len(result["acquisitions"]) == 24
    assert len(result["fits"]) == 36
    extra = [row for row in result["fits"] if row["estimator"] == "abc3_gp"]
    assert len(extra) == 12
    assert {row["policy"] for row in extra} == {"mackay"}
    assert all(row["prediction"] == [0.0] * config.eval_size for row in result["fits"])
    assert {
        (row["case"], row["seed"]) for row in result["eval_truth"]
    } == {("M0", 7), ("M0", 8), ("M3", 7), ("M3", 8)}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"batch_sizes": {"mackay": 2}}, "non-batched policy"),
        ({"policy_estimators": {"mackay": ("rct_t_ridge",)}}, "invalid additional estimators"),
        ({"budgets": (8, 5)}, "budgets must be distinct and increasing"),
        ({"rdesign_settings": "rdesign_v1_temperature.toml"}, "using author-code R-Design"),
        ({"eval_size": 3}, "eval_size must be at least 4"),
    ],
)
def test_comparison_config_rejects_inconsistent_settings(options, message):
    with pytest.raises(ValueError, match=message):
        replace(_comparison_config(), **options)
