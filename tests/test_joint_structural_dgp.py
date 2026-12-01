import numpy as np
import pytest

from obs_rct_benchmark import structural_dgp
from obs_rct_benchmark.structural_dgp import (
    generate_joint_structural_problem,
    generate_structural_problem,
    make_structural_addendum_config,
    make_structural_config,
)


SAMPLE_SIZES = {
    "n_obs": 6,
    "n_rct_train": 8,
    "n_rct_tune": 4,
    "n_rct_test": 4,
    "n_eval": 6,
    "n_target_reference": 4,
}


def assert_same_auxiliary_samples_and_truth(observed, expected):
    for role in ("obs_train", "rct_tune", "rct_test"):
        sample = getattr(observed, role)
        reference = getattr(expected, role)
        for field in ("X", "T", "Y", "known_propensity"):
            np.testing.assert_array_equal(
                getattr(sample, field), getattr(reference, field)
            )
    np.testing.assert_array_equal(observed.rct_train.X, expected.rct_train.X)
    np.testing.assert_array_equal(observed.rct_train.T, expected.rct_train.T)
    np.testing.assert_array_equal(
        observed.rct_train.known_propensity, expected.rct_train.known_propensity
    )
    np.testing.assert_array_equal(observed.target_reference.X, expected.target_reference.X)
    np.testing.assert_array_equal(observed.eval_X, expected.eval_X)
    np.testing.assert_array_equal(observed.eval_tau, expected.eval_tau)
    np.testing.assert_array_equal(observed.eval_region_score, expected.eval_region_score)
    assert observed.truth.definition == expected.truth.definition
    for role in ("eval", "obs_train"):
        actual_truth = getattr(observed.truth, role)
        expected_truth = getattr(expected.truth, role)
        assert actual_truth.keys() == expected_truth.keys()
        for key in actual_truth:
            np.testing.assert_array_equal(actual_truth[key], expected_truth[key])


@pytest.mark.parametrize("mechanism", ["M0", "M12", "M13", "C08"])
def test_joint_structural_problem_replays_factual_candidates(mechanism):
    if mechanism == "C08":
        cfg = make_structural_addendum_config(name=mechanism, cell=mechanism, **SAMPLE_SIZES)
    else:
        cfg = make_structural_config(name=mechanism, mechanism=mechanism, **SAMPLE_SIZES)

    original = generate_structural_problem(cfg, seed=17)
    joint, potential = generate_joint_structural_problem(cfg, seed=17)

    assert_same_auxiliary_samples_and_truth(joint, original)
    assert joint.metadata == original.metadata
    assert potential.shape == (cfg.n_rct_train, 2)
    assert not potential.flags.writeable
    assert "potential_outcomes" not in vars(joint)
    assert "potential_outcomes" not in vars(joint.training_view())
    assert "potential_outcomes" not in vars(joint.rct_train)
    np.testing.assert_array_equal(joint.rct_train.Y, original.rct_train.Y)
    np.testing.assert_array_equal(
        potential[np.arange(cfg.n_rct_train), joint.rct_train.T.astype(int)],
        original.rct_train.Y,
    )


def test_candidate_contrast_swaps_region_variances_within_each_arm(monkeypatch):
    cfg = make_structural_config(name="matched", mechanism="M0", **SAMPLE_SIZES)
    draw_covariates = structural_dgp._draw_covariates
    draw_noise = structural_dgp._draw_noise
    candidate_X = np.zeros((cfg.n_rct_train, cfg.d))
    candidate_X[:, 0] = [-2.0, -1.0, -1.0, -2.0, 2.0, 1.0, 1.0, 2.0]
    candidate_noise = np.zeros(cfg.n_rct_train)

    def fixed_candidate_covariates(rng, n, config, source):
        if source == "rct" and n == cfg.n_rct_train:
            return candidate_X.copy()
        return draw_covariates(rng, n, config, source)

    def fixed_candidate_noise(rng, X, config):
        if X.shape[0] == cfg.n_rct_train:
            return candidate_noise.copy()
        return draw_noise(rng, X, config)

    monkeypatch.setattr(structural_dgp, "_draw_covariates", fixed_candidate_covariates)
    monkeypatch.setattr(structural_dgp, "_draw_noise", fixed_candidate_noise)

    _, without_residual = generate_joint_structural_problem(cfg, seed=21)
    candidate_noise[:] = [-1.0, 1.0] * 4
    control, control_potential = generate_joint_structural_problem(cfg, seed=21)
    stress, stress_potential = generate_joint_structural_problem(
        cfg, seed=21, arm_noise_contrast=0.75
    )

    assert_same_auxiliary_samples_and_truth(stress, control)
    np.testing.assert_array_equal(stress.rct_train.X, candidate_X)
    assert stress.metadata == {**control.metadata, "candidate_arm_noise_contrast": 0.75}

    control_residual = control_potential - without_residual
    stress_residual = stress_potential - without_residual
    expected_variance = np.repeat([[1.75, 0.25], [0.25, 1.75]], repeats=4, axis=0)
    np.testing.assert_allclose(
        control_residual, np.repeat(candidate_noise[:, None], repeats=2, axis=1)
    )
    np.testing.assert_allclose(
        stress_residual, candidate_noise[:, None] * np.sqrt(expected_variance)
    )
    np.testing.assert_allclose(stress_residual[:4].var(axis=0), [1.75, 0.25])
    np.testing.assert_allclose(stress_residual[4:].var(axis=0), [0.25, 1.75])
    np.testing.assert_allclose(stress_residual.var(axis=0), [1.0, 1.0])
    np.testing.assert_array_equal(
        stress_potential[np.arange(cfg.n_rct_train), stress.rct_train.T.astype(int)],
        stress.rct_train.Y,
    )


@pytest.mark.parametrize("contrast", [-0.5, 1.0, np.inf, np.nan])
def test_candidate_contrast_rejects_invalid_variance_multiplier(contrast):
    cfg = make_structural_config(name="matched", mechanism="M0", **SAMPLE_SIZES)

    with pytest.raises(ValueError, match=r"arm_noise_contrast must be in \[0, 1\)"):
        generate_joint_structural_problem(cfg, seed=17, arm_noise_contrast=contrast)


def test_candidate_contrast_rejects_asymmetric_candidate_sampling():
    cfg = make_structural_config(
        name="shifted", mechanism="M0", rct_covariate_shift=0.5, **SAMPLE_SIZES
    )

    with pytest.raises(ValueError, match="canonical M0"):
        generate_joint_structural_problem(cfg, seed=17, arm_noise_contrast=0.5)
