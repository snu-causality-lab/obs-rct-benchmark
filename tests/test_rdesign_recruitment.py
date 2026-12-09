"""Acquisition input and sampling checks without the optional native runtime."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from obs_rct_benchmark import rdesign_recruitment as rdesign
from obs_rct_benchmark.data import SourceSample, TargetCovariateSample, TrainingView
from obs_rct_benchmark.joint_recruitment import JointRecruitmentSession


def _session(hidden_delta=0.0, *, reference=True):
    X = np.arange(8.0).reshape(-1, 1)
    potential = np.column_stack((10 * X[:, 0], 10 * X[:, 0] + 1))
    potential[[1, 2, 3, 4, 6, 7]] += hidden_delta
    session = JointRecruitmentSession(
        X, potential, budget=6,
        target_reference=TargetCovariateSample([[-30.0], [21.0]]) if reference else None,
    )
    session.reveal([5, 0], [1, 0])
    return session


@pytest.fixture
def native_recording(monkeypatch):
    events = []

    class GP:
        def __init__(self, **options):
            events.append(("CMGP", options))

        def fit(self, X, T, Y):
            events.append(("trial", X.copy(), T.copy(), Y.copy()))

        def predict(self, X):
            events.append(("predict", X.copy()))
            return {"cov_joint": np.eye(2 * len(X)), "tau_hat": np.full(len(X), 3.0)}

    class Offset:
        def predict(self, X):
            events.append(("predict_offset", X.copy()))
            return {"tau_hat": np.full(len(X), 2.0)}

    def offset(root, up, obs, pool, seed):
        events.append(("offset", obs.Y.copy(), pool.copy(), seed))
        return Offset(), {"mu0_hat": np.zeros(len(pool)), "mu1_hat": np.full(len(pool), 2.0)}

    def tsr(*, job_dir, ds_train, ds_valid, obs_model, stage1_cache, config):
        assert ds_valid is None
        assert set(ds_train.synthetic.obs_data) == {"X", "A", "Y"}
        assert not hasattr(ds_train.synthetic, "tau")
        assert not hasattr(ds_train.synthetic, "y0")
        events.append(("TSR", ds_train, config))
        gp = GP(mode="CMGP", variational=False, kernel_type="rbf")
        got = ds_train.get_acquired_data()
        gp.fit(got["X"], got["A"], got["Y"] - 2 * got["A"])
        return SimpleNamespace(trial_model=gp, obs_model=obs_model)

    def score(results, *, temperature, config):
        events.append(("score", results, temperature, config))
        n = results["n_train"]
        return np.log(np.arange(1, n + 1, dtype=np.float32)), np.arange(n, dtype=np.int32) % 2

    monkeypatch.setattr(rdesign, "load_upstream", lambda root: SimpleNamespace(
        CMGP=GP, TSR=tsr, repig_tau=score, torch=None))
    monkeypatch.setattr(rdesign, "_fit_offset", offset)
    monkeypatch.setattr(rdesign, "native_random_state", lambda *args, **kwargs: nullcontext())
    return events


def test_zero_offset_uses_only_bought_outcomes_and_native_softmax(tmp_path, native_recording):
    outcomes = []
    for hidden_delta in (0.0, 1e6):
        policy = rdesign.RDesignRecruitment(tmp_path, tmp_path, None, temperature=0.5, seed=19)
        session = _session(hidden_delta)
        ids, arms = policy.select(session.view(), 2, seed=11)
        positions = np.random.RandomState(11).choice(6, size=2, replace=False, p=np.arange(1, 7) / 21)
        np.testing.assert_array_equal(ids, np.array([1, 2, 3, 4, 6, 7])[positions])
        np.testing.assert_array_equal(arms, positions % 2)
        assert session.cost == 2
        assert policy.last_diagnostics["probability_max"] == pytest.approx(6 / 21)
        assert policy.last_diagnostics["effective_candidates"] == pytest.approx(21**2 / 91)
        assert policy.last_diagnostics["recommended_arm_counts"] == [3, 3]
        outcomes.append((ids, arms))
    np.testing.assert_array_equal(outcomes[0], outcomes[1])
    assert [entry[0] for entry in native_recording] == ["CMGP", "trial", "predict", "score"] * 2
    for _, X, T, Y in native_recording[1::4]:
        np.testing.assert_array_equal(X[:, 0], [5, 0])
        np.testing.assert_array_equal(T, [1, 0])
        np.testing.assert_array_equal(Y, [51, 0])
    for _, X in native_recording[2::4]:
        np.testing.assert_array_equal(X[:, 0], [1, 2, 3, 4, 6, 7, -30, 21])
    for _, results, temperature, config in native_recording[3::4]:
        assert temperature == 0.5 and config == {"acquisition_function": "repig_tau"}
        assert set(results) == {"cov_joint_combined", "model_name", "n_train"}


def test_offset_and_scores_are_reused_only_within_the_trajectory(tmp_path, native_recording):
    obs = SourceSample([[0], [1]], [0, 1], [200, 201], "obs", "obs_train")
    policy = rdesign.RDesignRecruitment(tmp_path, tmp_path, obs, temperature=1, seed=19)
    session = _session()

    ids, arms = policy.select(session.view(), 2, seed=71)
    repeated = policy.select(session.view(), 2, seed=71)
    np.testing.assert_array_equal((ids, arms), repeated)
    assert [event[0] for event in native_recording].count("score") == 1

    session.reveal(ids, arms)
    later_ids, _ = policy.select(session.view(), 2, seed=75)
    assert not np.isin(later_ids, [5, 0, *ids]).any()
    assert [event[0] for event in native_recording].count("offset") == 1
    assert [event[0] for event in native_recording].count("score") == 2
    fit_events = [event[1] for event in native_recording if event[0] == "TSR"]
    np.testing.assert_array_equal(fit_events[0].acquired_indices, [5, 0])
    np.testing.assert_array_equal(fit_events[1].acquired_indices, [5, 0, *ids])

    session = _session(reference=False)
    with pytest.raises(ValueError, match="separate target reference"):
        policy.select(session.view(), 2, seed=71)


def test_final_tsr_uses_training_roles_before_prediction(tmp_path, native_recording):
    obs = SourceSample([[0], [1]], [0, 1], [201, 202], "obs", "obs_train")
    rct = SourceSample([[5], [0]], [1, 0], [51, 0], "rct", "rct_train")
    tune = SourceSample([[10], [11]], [0, 1], [1001, 1002], "rct", "rct_tune")
    training = TrainingView(obs, rct, tune, TargetCovariateSample([[-42], [-41]]))
    model = rdesign.RDesignFinalEstimator(tmp_path, tmp_path)
    prediction = model.fit_predict(training, np.array([[91], [92]]), seed=77)

    np.testing.assert_array_equal(prediction, [5.0, 5.0])
    assert [entry[0] for entry in native_recording] == ["offset", "TSR", "CMGP", "trial",
                                                        "predict_offset", "predict"]
    np.testing.assert_array_equal(native_recording[3][1], [[5], [0]])
    np.testing.assert_array_equal(native_recording[4][1], [[91], [92]])


def test_invalid_access_configuration_fails_before_native_loading(tmp_path, native_recording):
    with pytest.raises(ValueError, match="finite and positive"):
        rdesign.RDesignRecruitment(tmp_path, tmp_path, temperature=0, seed=12)
    with pytest.raises(ValueError, match="obs_train"):
        rdesign.RDesignRecruitment(tmp_path, tmp_path, _session().view().revealed, temperature=1, seed=1)

    zero = rdesign.RDesignRecruitment(tmp_path, tmp_path, temperature=1, seed=1)
    with pytest.raises(ValueError, match="remaining budget"):
        zero.select(_session().view(), 5, seed=1)
    zero._offset = object()
    with pytest.raises(ValueError, match="cannot use a fitted observational offset"):
        zero.select(_session().view(), 1, seed=1)
    assert native_recording == []
