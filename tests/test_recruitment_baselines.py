import numpy as np
import pytest

from obs_rct_benchmark.data import TargetCovariateSample
from obs_rct_benchmark.joint_recruitment import JointRecruitmentSession
from obs_rct_benchmark.recruitment_baselines import MacKayRecruitment, OverlapRecruitment


def test_overlap_prioritizes_missing_arms_and_excludes_revealed_rows():
    obs_X = np.repeat([-2.0, 2.0, 2.0], 24)[:, None]
    obs_arms = np.repeat([0, 0, 1], 24)
    target = TargetCovariateSample(np.repeat([-2.0, 0.0, 2.0], 24)[:, None])
    pool_X = [[2.0], [-2.0], [0.0], [2.0], [-2.0]]
    session = JointRecruitmentSession(pool_X, np.zeros((5, 2)), budget=3, target_reference=target)
    session.reveal([1], [0])
    policy = OverlapRecruitment(obs_X, obs_arms, target, seed=11)

    selected = policy.select(session.view(), 2, seed=12)

    assert set(selected) == {2, 4}
    np.testing.assert_array_equal(selected, policy.select(session.view(), 2, seed=12))
    with pytest.raises(ValueError, match="remaining budget"):
        policy.select(session.view(), 3, seed=12)


def test_overlap_compares_obs_arm_density_with_target_density():
    obs_X = np.repeat([-1.0, -1.0, 1.0, 1.0], 24)[:, None]
    obs_arms = np.repeat([0, 1, 0, 1], 24)
    target = TargetCovariateSample(np.repeat([-1.0, 1.0], [48, 8])[:, None])
    policy = OverlapRecruitment(obs_X, obs_arms, target, seed=3)
    session = JointRecruitmentSession([[1.0], [-1.0]], np.zeros((2, 2)), budget=1)

    np.testing.assert_array_equal(policy.select(session.view(), 1, seed=4), [1])


def test_mackay_selects_highest_arm_variance_independent_of_outcomes():
    pool_X = [[0.0], [4.0], [1.0], [2.0]]
    outcomes = np.arange(8.0).reshape(4, 2)
    policy = MacKayRecruitment()
    for values in (outcomes, -outcomes):
        session = JointRecruitmentSession(pool_X, values, budget=3)
        session.reveal([0, 1], [0, 1])

        # With one row in each arm, posterior variance increases with distance
        # to its observed row. Candidate 2 is farthest from the arm-1 row.
        assert policy.select(session.view(), seed=8) == (2, 1)


def test_mackay_initial_ties_are_seeded_and_respect_budget():
    session = JointRecruitmentSession([[0.0], [1.0]], np.zeros((2, 2)), budget=1)
    policy = MacKayRecruitment()
    selected = policy.select(session.view(), seed=17)

    assert selected == policy.select(session.view(), seed=17)
    row, arm = selected
    session.reveal([row], [arm])
    with pytest.raises(ValueError, match="remaining outcome"):
        policy.select(session.view(), seed=17)
