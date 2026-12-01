import numpy as np
import pytest

from obs_rct_benchmark.data import SourceSample, TargetCovariateSample, TrainingView
from obs_rct_benchmark.joint_recruitment import JointRecruitmentSession
from obs_rct_benchmark.methods import make_method


def test_joint_reveal_uses_only_the_requested_arm_and_charges_once():
    X = np.arange(3, dtype=float).reshape(-1, 1)
    outcomes = np.array([[10., 11.], [20., 21.], [30., 31.]])
    reference = TargetCovariateSample([[100.]])
    session = JointRecruitmentSession(X, outcomes, budget=2, target_reference=reference)
    initial = session.view()
    # Mutating the caller's array cannot change the simulated potentials.
    outcomes[2, 1] = -999.
    result = session.reveal([2, 0], [1, 0])
    assert result.T.tolist() == [1., 0.]
    assert result.Y.tolist() == [31., 10.]
    assert result.known_propensity is None
    assert session.cost == 2
    view = session.view()
    assert view.revealed_indices.tolist() == [2, 0]
    assert view.revealed.Y.tolist() == [31., 10.]
    assert view.available_indices.tolist() == [1]
    assert view.remaining_budget == 0
    assert view.target_reference.X.tolist() == [[100.]]
    assert initial.revealed is None and initial.remaining_budget == 2
    assert not hasattr(view, "potential_outcomes") and not hasattr(view, "eval_tau")
    for values in (view.pool_X, view.revealed_indices, view.randomized, view.revealed.Y):
        assert not values.flags.writeable


def test_invalid_batch_is_atomic_and_candidate_cannot_be_reused_in_other_arm():
    session = JointRecruitmentSession([[0.], [1.], [2.]], [[1., 2.], [3., 4.], [5., 6.]], budget=2)
    session.reveal([0], [0])
    for indices, arms in (([0], [1]), ([1, 2], [0, 1]), ([1, 1], [0, 1]),
                          ([3], [0]), ([1], [2]), ([1], [True]), ([1], [])):
        with pytest.raises(ValueError):
            session.reveal(indices, arms)
        assert session.cost == 1
        assert session.view().revealed_indices.tolist() == [0]
    assert session.reveal([1], [1]).Y.tolist() == [4.]


def test_unrevealed_outcomes_do_not_change_the_policy_view():
    left = JointRecruitmentSession([[0.], [1.]], [[100., 7.], [200., 300.]], budget=2)
    right = JointRecruitmentSession([[0.], [1.]], [[-100., 7.], [-200., -300.]], budget=2)
    for session in (left, right):
        session.reveal([0], [1])
    a, b = left.view(), right.view()
    np.testing.assert_array_equal(a.pool_X, b.pool_X)
    np.testing.assert_array_equal(a.available_indices, b.available_indices)
    np.testing.assert_array_equal(a.revealed.Y, b.revealed.Y)


def test_mixed_history_preserves_the_randomized_pilot_without_imputing_propensities():
    session = JointRecruitmentSession(
        [[0.], [1.], [2.], [3.]], [[10., 11.], [20., 21.], [30., 31.], [40., 41.]], budget=4,
    )
    pilot = session.randomize([0, 1], rng=np.random.default_rng(2))
    np.testing.assert_array_equal(pilot.known_propensity, [0.5, 0.5])
    np.testing.assert_array_equal(pilot.T, [1, 0])
    np.testing.assert_array_equal(pilot.Y, [11, 20])
    assert session.view().randomized.tolist() == [True, True]
    session.reveal([2, 3], [1, 0])
    view = session.view()
    assert view.randomized.tolist() == [True, True, False, False]
    assert view.revealed.known_propensity is None
    obs = SourceSample([[0.], [1.]], [0, 1], [3, 4], "obs", "obs_train")
    tune = SourceSample([[0.], [1.]], [0, 1], [3, 4], "rct", "rct_tune")
    training = TrainingView(obs, view.revealed, tune)
    for name in ("rct_dr_ridge", "rct_selected"):
        with pytest.raises(ValueError, match="randomization probabilities"):
            make_method(name).fit_predict(training, [[0.]], seed=3)
    assert np.isfinite(make_method("rct_t_ridge").fit_predict(training, [[0.]], seed=3)).all()


def test_policy_assignment_cannot_claim_a_known_propensity():
    with pytest.raises(ValueError, match="cannot declare a known propensity"):
        SourceSample([[0.]], [1], [2], "rct", "rct_train", [0.5], policy_assigned=True)


@pytest.mark.parametrize("X, outcomes, budget", [
    ([[0.]], [[1.]], 1),
    ([[0.]], [[1., 2.], [3., 4.]], 1),
    ([[0.]], [[1., np.nan]], 1),
    ([[0.]], [[1., 2.]], 2),
    ([[0.]], [[1., 2.]], True),
])
def test_rejects_malformed_potential_outcome_pools(X, outcomes, budget):
    with pytest.raises(ValueError):
        JointRecruitmentSession(X, outcomes, budget=budget)
