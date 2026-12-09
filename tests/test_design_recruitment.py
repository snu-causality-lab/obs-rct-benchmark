import numpy as np
import pytest

from obs_rct_benchmark.design_recruitment import (
    BudgetedActiveRecruitment,
    LeverageRecruitment,
)
from obs_rct_benchmark.joint_recruitment import JointRecruitmentSession


OBS_X = np.array([[-3, 0], [-2, 1], [-1, -1], [0, 1], [1, -1], [2, 1]], dtype=float)
OBS_ARMS = np.array([0, 0, 1, 0, 1, 1])
POOL_X = np.array([[-4, 1], [-2, 1], [0, 0], [1, 1], [1, 1], [3, -2]], dtype=float)


def _budgeted_active_order(acquired, available, *, seed):
    from sklearn.linear_model import LogisticRegression

    initial = np.vstack([OBS_X, POOL_X])
    mean, scale = initial.mean(axis=0), initial.std(axis=0)
    obs = (OBS_X - mean) / scale
    remaining_pool = (POOL_X[available] - mean) / scale
    queried = (POOL_X[acquired] - mean) / scale
    reference = np.vstack([obs, queried])

    precision_inverse = np.linalg.inv(np.identity(2) + queried.T @ queried)
    leverage = np.diag(remaining_pool @ precision_inverse @ remaining_pool.T)
    domain = LogisticRegression(max_iter=500).fit(
        np.vstack([reference, remaining_pool]),
        [0] * len(reference) + [1] * len(remaining_pool),
    )
    discrepancy = domain.predict_proba(remaining_pool)[:, 1]
    propensity = LogisticRegression(max_iter=500).fit(obs, OBS_ARMS)
    imbalance = np.abs(propensity.predict_proba(remaining_pool)[:, 1].clip(0.01, 0.99) - 0.5)

    scores = np.zeros(len(available))
    for component, weight in ((leverage, 0.3), (discrepancy, 1.0), (imbalance, 0.7)):
        scores += weight * (component[:, None] >= component).mean(axis=1)
    shuffled = np.random.default_rng(seed).permutation(len(available))
    order = sorted(shuffled, key=lambda position: -scores[position])
    return available[order]


def test_budgeted_active_matches_rank_formula_at_each_acquisition():
    policy = BudgetedActiveRecruitment(OBS_X, OBS_ARMS, POOL_X, seed=4)
    outcomes = np.arange(12.0).reshape(6, 2)
    session = JointRecruitmentSession(POOL_X, outcomes, budget=5)
    draw_arms = np.random.default_rng(2)

    for batch_size in (1, 1, 3):
        view = session.view()
        selected, arms = policy.select(view, batch_size, seed=17)
        expected = _budgeted_active_order(
            view.revealed_indices, view.available_indices, seed=17
        )
        np.testing.assert_array_equal(selected, expected[:batch_size])
        assert arms is None
        session.randomize(selected, rng=draw_arms)


def test_budgeted_active_uses_acquired_covariates_without_reading_labels():
    policy = BudgetedActiveRecruitment(OBS_X, OBS_ARMS, POOL_X, seed=4)
    outcomes = np.arange(12.0).reshape(6, 2)
    selections = []
    for values, arms in ((outcomes, [0, 0]), (-outcomes, [1, 1])):
        session = JointRecruitmentSession(POOL_X, values, budget=5)
        session.reveal([1, 4], arms)
        selected, _ = policy.select(session.view(), 3, seed=17)
        selections.append(selected)

    np.testing.assert_array_equal(*selections)


def test_leverage_matches_weighted_order_and_keeps_prefix_across_rounds():
    pool = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
    policy = LeverageRecruitment(pool)
    outcomes = np.zeros((5, 2))
    whole = JointRecruitmentSession(pool, outcomes, budget=5)
    whole.reveal([1], [0])
    seed = 8
    expected_weights = pool[:, 0] ** 2 / 12.0 + 0.2
    arrivals = np.random.default_rng(seed).standard_exponential(len(pool)) / expected_weights
    expected = np.array([row for row in np.argsort(arrivals) if row != 1])

    selected, arms = policy.select(whole.view(), 4, seed=seed)
    np.testing.assert_array_equal(selected, expected)
    assert arms is None

    separate = JointRecruitmentSession(pool, outcomes, budget=5)
    separate.reveal([1], [0])
    first, _ = policy.select(separate.view(), 2, seed=seed)
    separate.randomize(first, rng=np.random.default_rng(20))
    second, _ = policy.select(separate.view(), 2, seed=seed)
    np.testing.assert_array_equal(np.concatenate((first, second)), expected)


def test_leverage_still_selects_distinct_rows_for_constant_covariates():
    pool = np.zeros((4, 2))
    session = JointRecruitmentSession(pool, np.zeros((4, 2)), budget=4)
    selected, arms = LeverageRecruitment(pool).select(session.view(), 4, seed=4)
    assert set(selected) == set(range(4))
    assert arms is None


@pytest.mark.parametrize("policy_type", [BudgetedActiveRecruitment, LeverageRecruitment])
def test_design_recruitment_rejects_excess_queries_and_a_different_pool(policy_type):
    policy = (
        BudgetedActiveRecruitment(OBS_X, OBS_ARMS, POOL_X, seed=4)
        if policy_type is BudgetedActiveRecruitment
        else LeverageRecruitment(POOL_X)
    )
    session = JointRecruitmentSession(POOL_X, np.zeros((6, 2)), budget=2)
    with pytest.raises(ValueError, match="remaining budget"):
        policy.select(session.view(), 3, seed=17)
    other = JointRecruitmentSession(POOL_X[::-1], np.zeros((6, 2)), budget=2)
    with pytest.raises(ValueError, match="match the initial candidate pool"):
        policy.select(other.view(), 2, seed=17)


def test_budgeted_active_requires_observed_examples_of_both_arms():
    with pytest.raises(ValueError, match="both OBS treatment arms"):
        BudgetedActiveRecruitment(OBS_X, np.zeros_like(OBS_ARMS), POOL_X, seed=4)
