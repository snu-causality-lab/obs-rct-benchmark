import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from obs_rct_benchmark.data import SourceSample, TargetCovariateSample
from obs_rct_benchmark.gp_recruitment import GP_POLICIES, GPRecruitment, abc3_gp_predict
from obs_rct_benchmark.joint_recruitment import JointRecruitmentSession


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_abc3_final_prediction_matches_optimized_arm_posteriors():
    pool = np.array([[-2.0], [0.0], [2.0], [4.0], [6.0]])
    train = SourceSample(pool[[0, 1, 3, 4]], [0, 0, 1, 1], [4.0, -2.0, 7.0, 1.0],
                         "rct", "rct_train", policy_assigned=True)
    evaluation = np.array([[-2.0], [2.0], [6.0], [100.0]])
    predicted = abc3_gp_predict(train, pool, evaluation)

    # Independently fit the author recipe on the known pool transform, then
    # recover the contrast via the two-row covariance eigenvector (3, -3).
    reference_means = []
    closed_form_means = []
    for arm in (0, 1):
        rows = train.T == arm
        model = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1.0),
                                         normalize_y=True)
        model.fit((train.X[rows] - 2) / np.sqrt(8), train.Y[rows])
        reference_means.append(model.predict((evaluation - 2) / np.sqrt(8)))
        amplitude = model.kernel_.k1.k1.constant_value
        length = model.kernel_.k1.k2.length_scale
        noise = model.kernel_.k2.noise_level + model.alpha
        off_diagonal = amplitude * np.exp(-0.25 / length**2)
        weights = 3 / (amplitude + noise - off_diagonal)
        cross = amplitude * np.exp(-(evaluation - train.X[rows, 0])**2 / (16 * length**2))
        closed_form_means.append(train.Y[rows].mean() + weights * (cross[:, 0] - cross[:, 1]))

    np.testing.assert_allclose(predicted, reference_means[1] - reference_means[0], atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(predicted, closed_form_means[1] - closed_form_means[0], atol=1e-10, rtol=1e-8)


def test_abc3_final_prediction_requires_both_training_arms():
    pool = [[0.0], [1.0]]
    tune = SourceSample(pool, [0, 1], [0.0, 1.0], "rct", "rct_tune")
    with pytest.raises(ValueError, match="trial training sample"):
        abc3_gp_predict(tune, pool, pool)
    train = SourceSample(pool, [0, 0], [0.0, 1.0], "rct", "rct_train")
    with pytest.raises(ValueError, match="each arm"):
        abc3_gp_predict(train, pool, pool)


def test_abc3_matches_full_posterior_on_the_original_standardized_pool():
    pool = np.array([[-3.0, 0.0], [0.0, 20.0], [1.0, 30.0],
                     [2.0, 10.0], [5.0, 5.0]])
    session = JointRecruitmentSession(pool, np.zeros((len(pool), 2)), budget=4)
    session.reveal([0, 2, 3], [0, 1, 0])
    ids = session.view().available_indices
    x = (pool - pool.mean(axis=0)) / pool.std(axis=0)
    gram = np.array([[np.exp(-np.linalg.norm(i - j)**2 / 2) for j in x] for i in x])

    # Condition the *whole-pool* covariance before selecting candidate rows.
    # The integration includes both previously acquired and unacquired rows.
    expected = []
    expected_paper = []
    for observed in ([0, 3], [2]):
        inverse = np.linalg.inv(gram[np.ix_(observed, observed)] + np.eye(len(observed)))
        posterior = gram - gram[:, observed] @ inverse @ gram[observed]
        square_covariance_sum = (posterior[ids]**2).sum(axis=1)
        expected.append(square_covariance_sum / posterior.diagonal()[ids])
        expected_paper.append(square_covariance_sum / (posterior.diagonal()[ids] + 1.0))

    view = session.view()
    abc3 = GPRecruitment("abc3")
    np.testing.assert_allclose(abc3._scores(view, ids), expected)
    np.testing.assert_allclose(GPRecruitment("abc3_paper")._scores(view, ids), expected_paper)
    arm, column = np.unravel_index(np.argmax(expected), (2, len(ids)))
    chosen_ids, chosen_arms = abc3.select(view, 1, seed=17)
    np.testing.assert_array_equal(chosen_ids, [ids[column]])
    np.testing.assert_array_equal(chosen_arms, [arm])
    subject_only, arms = GPRecruitment("abc3_subject").select(view, 1, seed=17)
    np.testing.assert_array_equal(subject_only, chosen_ids)
    assert arms is None


def test_abc3_exact_ties_keep_arm_major_source_order_without_duplicate_candidates():
    session = JointRecruitmentSession(np.ones((3, 1)), np.zeros((3, 2)), budget=2)
    policy = GPRecruitment("abc3")
    ids, arms = policy.select(session.view(), 2, seed=9)
    np.testing.assert_array_equal(ids, [0, 1])
    np.testing.assert_array_equal(arms, [0, 0])
    session.reveal(ids, arms)
    with pytest.raises(ValueError, match="remaining budget"):
        policy.select(session.view(), 1, seed=9)


def test_ace_scores_the_reference_mean_and_ace_e_averages_the_arm_utilities():
    target = TargetCovariateSample([[-1.0], [1.0]])
    session = JointRecruitmentSession([[-1.0], [0.0], [1.0]], np.zeros((3, 2)),
                                      budget=2, target_reference=target)
    session.reveal([0], [0])
    view = session.view()
    candidates = view.available_indices
    x = np.array([0.0, 1.0])
    rbf = lambda distance: np.exp(-0.75 * distance**2)
    cross_to_pilot = rbf(x + 1)
    reference_mean = (rbf(x + 1) + rbf(x - 1)) / 2
    conditional_mean = reference_mean - cross_to_pilot * (1 + rbf(2)) / 4
    expected = np.array([conditional_mean**2 / (1 - cross_to_pilot**2 / 2), reference_mean**2])
    np.testing.assert_allclose(GPRecruitment("ace")._scores(view, candidates), expected)
    ids, arms = GPRecruitment("ace_e").select(view, 1, seed=83)
    np.testing.assert_array_equal(ids, [candidates[np.argmax(expected.mean(axis=0))]])
    assert arms is None


def test_bald_scores_use_the_conditioned_cross_arm_covariance():
    session = JointRecruitmentSession([[0.0], [0.0], [2.0]], np.zeros((3, 2)), budget=2)
    session.reveal([0], [0])
    view = session.view()
    candidate = np.array([1], dtype=np.int64)

    # Querying one noisy arm-0 label at this x subtracts (1, .5)(1, .5)^T/2
    # from the prior covariance. Thus V0=.5, V1=.875, Cov01=.25, Vtau=.875.
    np.testing.assert_allclose(GPRecruitment("mu_bald")._scores(view, candidate).ravel(), [0.5, 0.875])
    np.testing.assert_allclose(GPRecruitment("tau_bald")._scores(view, candidate).ravel(), [0.875, 0.875])
    np.testing.assert_allclose(GPRecruitment("rho_bald")._scores(view, candidate).ravel(),
                               0.5 * np.log([1.0, 1.75]))
    np.testing.assert_allclose(GPRecruitment("mu_rho_bald")._scores(view, candidate).ravel(),
                               [0.5, 0.875 * 1.75])


def test_gp_recruitment_decisions_are_outcome_blind_and_ids_remain_available():
    target = TargetCovariateSample([[-1.0], [1.0]])
    outcomes = np.arange(12.0).reshape(-1, 2)
    views = []
    for values in (outcomes, -outcomes):
        session = JointRecruitmentSession(np.arange(6.0)[:, None], values, budget=4, target_reference=target)
        session.reveal([0, 1], [0, 1])
        views.append(session.view())
    for name in GP_POLICIES:
        policy = GPRecruitment(name)
        ids, arms = policy.select(views[0], 2, seed=17)
        compared_ids, compared_arms = policy.select(views[1], 2, seed=17)
        assert len(set(ids)) == 2 and set(ids) <= set(views[0].available_indices)
        assert ids.dtype == np.int64
        np.testing.assert_array_equal(ids, compared_ids)
        if arms is None:
            assert compared_arms is None
        else:
            assert set(arms) <= {0, 1} and arms.dtype == np.int64
            np.testing.assert_array_equal(arms, compared_arms)
