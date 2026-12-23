"""Hand-checked tests for the trust models, harness helpers and admission helpers
(docs/RDESIGN_TRUST.md). They need neither the authors' code, GPy nor a GPU: a small
NumPy LCM stands in for a fitted CMGP. The lab cluster jobs exercise the real objects.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import cho_solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import rdesign_stage0_replay as replay  # noqa: E402
import rdesign_trust_admission as admission  # noqa: E402
import rdesign_trust_models as tm  # noqa: E402
import rdesign_trust_run as harness  # noqa: E402

CONFIG = ROOT / "configs" / "rdesign_trust.toml"


class FakeView:
    """FitView's interface on a NumPy LCM (two RBF kernels, two outputs, GPy jitter)."""

    def __init__(self, rng: np.random.Generator, n: int = 14, d: int = 3):
        X = rng.uniform(-1.0, 1.0, size=(n, d))
        arms = np.r_[np.zeros(n // 2, dtype=int), np.ones(n - n // 2, dtype=int)]
        kernels = []
        for _ in range(2):
            W = rng.normal(size=(2, 1))
            kernels.append({"variance": float(rng.uniform(0.5, 1.5)),
                            "lengthscale": rng.uniform(0.5, 2.0, size=d),
                            "B": W @ W.T + np.diag(rng.uniform(0.05, 0.3, size=2))})
        self.parts = {"X": X, "o": arms, "kernels": kernels,
                      "noise": np.array([0.2, 0.35])}
        A = replay.training_kernel(self.parts)
        self.L = np.linalg.cholesky(A)
        self.Y = rng.normal(size=n)
        self.alpha = cho_solve((self.L, True), self.Y)
        self.X = np.column_stack([X, arms.astype(float)])
        self.n = n
        self.log_likelihood = (-0.5 * float(self.Y @ self.alpha)
                               - float(np.sum(np.log(np.diag(self.L))))
                               - 0.5 * n * math.log(2.0 * math.pi))
        self.A = A

    def solve(self, vector):
        return cho_solve((self.L, True), np.asarray(vector, dtype=np.float64))

    def cross(self, X_aug):
        X_aug = np.asarray(X_aug, dtype=np.float64)
        return replay.lcm_kernel(X_aug[:, :-1], X_aug[:, -1].astype(int), self.parts["X"],
                                 self.parts["o"], self.parts["kernels"])

    def inverse_diagonal(self):
        L_inv = np.linalg.inv(self.L)
        return np.einsum("ij,ij->j", L_inv, L_inv)

    def prior(self, X_aug):
        X_aug = np.asarray(X_aug, dtype=np.float64)
        o = X_aug[:, -1].astype(int)
        return replay.lcm_kernel(X_aug[:, :-1], o, X_aug[:, :-1], o, self.parts["kernels"]) \
            + np.diag(self.parts["noise"][o])


def tsr_predictive(view: FakeView, X_aug, m_test):
    cross = view.cross(X_aug)
    mean = m_test + cross @ view.alpha
    cov = view.prior(X_aug) - cross @ view.solve(cross.T)
    return mean, cov


# ----------------------------------------------------------------------------
# Gaussian beta
# ----------------------------------------------------------------------------

def test_beta_state_matches_closed_form_and_ml2_maximizer():
    rng = np.random.default_rng(1)
    view = FakeView(rng)
    h = rng.normal(size=view.n) * 3.0
    state = tm.beta_state(view, h)
    A_inv = np.linalg.inv(view.A)
    c, b = h @ A_inv @ h, h @ A_inv @ view.Y
    assert state["c"] == pytest.approx(c, rel=1e-12)
    assert state["b"] == pytest.approx(b, rel=1e-12)
    v_hat = max(0.0, (b * b - c) / (c * c))
    assert state["v"] == pytest.approx(v_hat, rel=1e-10, abs=1e-14)

    def loglik(v):
        K = view.A + v * np.outer(h, h)
        L = np.linalg.cholesky(K)
        a = cho_solve((L, True), view.Y)
        return -0.5 * view.Y @ a - np.sum(np.log(np.diag(L)))

    grid = np.linspace(0.0, max(4 * v_hat, 1.0), 201)
    assert max(loglik(v) for v in grid) <= loglik(v_hat) + 1e-10


def test_beta_state_zero_v_returns_identity_and_invalid_c_gives_zero():
    rng = np.random.default_rng(2)
    view = FakeView(rng)
    state = tm.beta_state(view, np.zeros(view.n))
    assert state == {**state, "v": 0.0, "beta_bar": 1.0, "var_beta": 0.0, "valid": False}
    assert math.isnan(state["z2"])
    fixed = tm.beta_state(view, rng.normal(size=view.n), v=0.0)
    mean, cov = rng.normal(size=4), np.eye(4)
    out_mean, out_cov = tm.beta_predictive(fixed, mean, cov, np.ones(4))
    assert out_mean is mean and out_cov is cov
    tau = np.arange(5, dtype=np.float32)
    assert np.array_equal(tm.beta_tau(fixed, tau, np.ones(5)), tau.astype(np.float64))


@pytest.mark.parametrize("v", [0.3, 2.5])
def test_rank_one_update_equals_direct_posterior_under_augmented_kernel(v):
    rng = np.random.default_rng(3)
    view = FakeView(rng)
    h_train = rng.normal(size=view.n) * 2.0
    X_test = tm.joint_inputs(rng.uniform(-1.0, 1.0, size=(5, 3)))
    m_test = rng.normal(size=len(X_test))
    h_test = rng.normal(size=len(X_test)) * 2.0
    state = tm.beta_state(view, h_train, v=v)
    mean_tsr, cov_tsr = tsr_predictive(view, X_test, m_test)
    r = tm.beta_r(view, state, h_test, X_test)
    mean, cov = tm.beta_predictive(state, mean_tsr, cov_tsr, r)
    # direct posterior: kernel K + v h h', prior mean m, noisy test outcomes
    A = view.A + v * np.outer(h_train, h_train)
    cross = view.cross(X_test) + v * np.outer(h_test, h_train)
    prior = view.prior(X_test) + v * np.outer(h_test, h_test)
    direct_mean = m_test + cross @ np.linalg.solve(A, view.Y)
    direct_cov = prior - cross @ np.linalg.solve(A, cross.T)
    assert np.allclose(mean, direct_mean, rtol=1e-10, atol=1e-12)
    assert np.allclose(cov, direct_cov, rtol=1e-10, atol=1e-12)
    # the estimator form: tau_beta = tau_TSR + (beta_bar - 1) (r(x,1) - r(x,0))
    half = len(X_test) // 2
    tau_direct = direct_mean[half:] - direct_mean[:half]
    tau_tsr = mean_tsr[half:] - mean_tsr[:half]
    tau = tm.beta_tau(state, tau_tsr, r[half:] - r[:half])
    assert np.allclose(tau, tau_direct, rtol=1e-10, atol=1e-12)


def test_centered_form_is_invariant_to_a_level_shift_and_raw_form_is_not():
    rng = np.random.default_rng(4)
    view = FakeView(rng)
    m = rng.normal(size=view.n) + 3.0
    mbar = 2.7
    shift = 5.0
    centered = tm.beta_state(view, m - mbar)
    centered_shifted = tm.beta_state(view, (m + shift) - (mbar + shift))
    assert centered_shifted["b"] == pytest.approx(centered["b"], rel=1e-12)
    assert centered_shifted["c"] == pytest.approx(centered["c"], rel=1e-12)
    raw = tm.beta_state(view, m)
    raw_shifted = tm.beta_state(view, m + shift)
    assert abs(raw_shifted["c"] - raw["c"]) > 1e-6


# ----------------------------------------------------------------------------
# BMA
# ----------------------------------------------------------------------------

def test_offset_only_state_clips_and_sums_log_densities():
    eta = np.array([0.5, -1.0, 2.0, 1e-5, -2e-5], dtype=np.float32)
    arms = np.array([0, 0, 1, 1, 1])
    state = tm.offset_only_state(eta, arms)
    e = eta.astype(np.float64)
    s0 = np.mean(e[:2] ** 2)
    s1 = np.mean(e[2:] ** 2)
    assert state["noise_variance"] == pytest.approx([s0, s1], rel=1e-12)
    expected = sum(-0.5 * math.log(2 * math.pi * s) - 0.5 * x * x / s
                   for x, s in zip(e, [s0, s0, s1, s1, s1]))
    assert state["log_likelihood"] == pytest.approx(expected, rel=1e-12)
    tiny = tm.offset_only_state(np.array([1e-5, -1e-5], dtype=np.float32), np.array([0, 1]))
    assert tiny["noise_variance"] == [1e-6, 1e-6]
    huge = tm.offset_only_state(np.array([30.0, -40.0], dtype=np.float32), np.array([0, 1]))
    assert huge["noise_variance"] == [100.0, 100.0]


def test_weights_are_a_stable_softmax_and_reject_non_finite():
    w = tm.weights_from([-1000.0, -1001.0, -1003.0])
    e = np.exp([0.0, -1.0, -3.0])
    assert w == pytest.approx(list(e / e.sum()), rel=1e-12)
    with pytest.raises(FloatingPointError):
        tm.weights_from([0.0, float("nan"), 1.0])


def test_mixture_moments_and_one_hot_shortcut():
    rng = np.random.default_rng(5)
    n = 6
    means = [rng.normal(size=n) for _ in range(3)]
    full = [np.cov(rng.normal(size=(n, 20))) for _ in range(2)]
    diag = rng.uniform(0.1, 1.0, size=n)
    w = [0.5, 0.3, 0.2]
    mean, cov = tm.mixture(w, means, full + [diag])
    mu = sum(wk * mk for wk, mk in zip(w, means))
    covs = full + [np.diag(diag)]
    expected = sum(wk * (Ck + np.outer(mk - mu, mk - mu)) for wk, Ck, mk in zip(w, covs, means))
    assert np.allclose(mean, mu, rtol=1e-13) and np.allclose(cov, expected, rtol=1e-12)
    one_mean, one_cov = tm.mixture([1.0, 0.0, 0.0], means, full + [diag])
    assert one_mean is means[0] and one_cov is full[0]
    oo_mean, oo_cov = tm.mixture([0.0, 0.0, 1.0], means, full + [diag])
    assert np.array_equal(oo_cov, np.diag(diag)) and oo_mean is means[2]


def test_loo_terms_match_explicit_leave_one_out_conditioning():
    rng = np.random.default_rng(6)
    view = FakeView(rng)
    terms = tm.loo_terms(view)
    A, y = view.A, view.Y
    for i in range(view.n):
        keep = np.arange(view.n) != i
        k = A[i, keep]
        mu = k @ np.linalg.solve(A[np.ix_(keep, keep)], y[keep])
        s2 = A[i, i] - k @ np.linalg.solve(A[np.ix_(keep, keep)], k)
        expected = -0.5 * math.log(2 * math.pi * s2) - 0.5 * (y[i] - mu) ** 2 / s2
        assert terms[i] == pytest.approx(expected, rel=1e-9)
    assert np.allclose(admission.independent_loo(view.parts, y), terms, rtol=1e-9)


# ----------------------------------------------------------------------------
# scores, batches and admission helpers
# ----------------------------------------------------------------------------

def test_choose_batch_uses_float32_scores_strict_arms_and_rank_ties():
    s0 = np.array([0.5, 0.2, 0.9, 0.9, 0.1, 0.3])
    s1 = np.array([0.5, 0.4, 0.1, 0.1, 0.1, 0.8])
    ranks = np.array([5, 4, 3, 1, 0, 2])
    chosen = tm.choose_batch([s0, s1], ranks, 3)
    assert chosen["arms"].tolist() == [0, 1, 0, 0, 0, 1]      # equal scores go to control
    assert chosen["positions"].tolist() == [3, 2, 5]           # tie at 0.9 broken by rank
    summary = tm.batch_summary([s0, s1], chosen, 3, flat_span=1e-12, flat_max=1e-10,
                               near_tie=1e-12)
    assert summary["score16"] == pytest.approx(0.8) and summary["n_tied16"] == 1
    assert not summary["flat"] and not summary["single_arm"]
    flat = tm.choose_batch([np.zeros(4), np.zeros(4)], np.array([3, 2, 1, 0]), 2)
    assert flat["positions"].tolist() == [3, 2] and flat["arms"].tolist() == [0, 0, 0, 0]
    fsum = tm.batch_summary([np.zeros(4), np.zeros(4)], flat, 2, flat_span=1e-12,
                            flat_max=1e-10, near_tie=1e-12)
    assert fsum["flat"] and fsum["exact_tie"] and fsum["single_arm"]


def test_invalid_terms_counts_non_positive_denominators():
    n_cand, n_ref = 2, 3
    cov = np.eye(2 * (n_cand + n_ref))
    assert tm.invalid_terms(cov, n_cand) == [0, 0]
    q = replay.layout_index(n_cand, n_ref, "cand", 1, 0)
    r1 = replay.layout_index(n_cand, n_ref, "ref", 1, 2)
    cov[q, r1] = cov[r1, q] = 1.5          # |Cov(y, tau)| > sqrt(Var y Var tau)
    assert tm.invalid_terms(cov, n_cand) == [0, 1]


def test_oracle_inputs_reproduce_stage0_oracle():
    rng = np.random.default_rng(7)
    n_cand, n_ref = 6, 9
    F = rng.normal(size=(2 * (n_cand + n_ref), 5))
    cov = F @ F.T + np.diag(rng.uniform(0.2, 1.0, size=len(F)))
    positions = np.array([1, 4, 5])
    inputs = admission.oracle_inputs(cov, n_cand, n_ref, positions)
    expected = replay.oracle_scores(cov, n_cand, n_ref, positions)
    rebuilt = np.empty_like(expected)
    for row in range(len(positions)):
        for arm in (0, 1):
            resid = inputs["var_tau"] - inputs["cov_y_tau"][row, arm] ** 2 / inputs["var_y"][row, arm]
            rebuilt[row, arm] = np.mean(0.5 * (np.log(inputs["var_tau"]) - np.log(resid)))
    assert np.allclose(rebuilt, expected, rtol=1e-12)


def test_layout_rows_and_checked_positions():
    rows = admission.layout_rows(4, 3, np.array([0, 2]), np.arange(3))
    assert rows.tolist() == [0, 2, 4, 5, 6, 7, 9, 11, 12, 13]
    rng = np.random.default_rng(8)
    checked = admission.checked_positions(np.array([7, 3]), 100, rng)
    assert len(checked) == 50 and {3, 7} <= set(checked.tolist())
    assert np.array_equal(checked, np.sort(checked))


def test_independent_posterior_matches_rank_one_update_on_fake_fit():
    rng = np.random.default_rng(9)
    view = FakeView(rng)
    h_train = rng.normal(size=view.n)
    X = rng.uniform(-1.0, 1.0, size=(4, 3))
    X_test, o_test = np.vstack([X, X]), np.repeat([0, 1], 4)
    m_test = rng.normal(size=8)
    h_test = rng.normal(size=8)
    v = 0.7
    mean, cov, cond = admission.independent_posterior(view.parts, view.Y, X_test, o_test, m_test,
                                                      v=v, h_train=h_train, h_test=h_test)
    state = tm.beta_state(view, h_train, v=v)
    X_aug = np.column_stack([X_test, o_test.astype(float)])
    mean_tsr, cov_tsr = tsr_predictive(view, X_aug, m_test)
    r = tm.beta_r(view, state, h_test, X_aug)
    m2, c2 = tm.beta_predictive(state, mean_tsr, cov_tsr, r)
    assert admission.rel_error(m2, mean) < 1e-10 and admission.rel_error(c2, cov) < 1e-10
    assert cond > 1.0


# ----------------------------------------------------------------------------
# configuration, streams and data
# ----------------------------------------------------------------------------

def test_config_seeds_streams_and_design():
    cfg = harness.load_config(CONFIG)
    assert cfg["_main_seeds"] == list(range(62000, 62064))
    assert cfg["_fallback_seeds"] == list(range(62000, 62032))
    assert cfg["seeds"]["smoke"] == 62999 and cfg["streams"] == harness.STREAMS
    assert cfg["design"]["pilot"] + 6 * cfg["design"]["batch"] == 128
    # Empty at the freeze; afterwards it may hold only V1's binding commit (Sequencing with V1).
    assert re.fullmatch(r"(?:[0-9a-f]{40})?", cfg["v1"]["temperature_commit"])


def test_config_rejects_forbidden_and_stage0_seeds(tmp_path):
    text = CONFIG.read_text()
    for old, new in (("main_start = 62000", "main_start = 90000"),
                     ("smoke = 62999", "smoke = 61999")):
        bad = tmp_path / "bad.toml"
        bad.write_text(text.replace(old, new))
        with pytest.raises(ValueError):
            harness.load_config(bad)


def test_streams_are_distinct_per_spawn_key():
    a = harness.stream(62999, 11, 3, 32, 0).random(4)
    b = harness.stream(62999, 11, 3, 32, 1).random(4)
    c = harness.stream(62999, 11, 3, 64, 0).random(4)
    assert not np.array_equal(a, b) and not np.array_equal(a, c)
    order = harness.uniform_order(62999, 2048)
    assert sorted(order.tolist()) == list(range(2048))


def test_structural_two_outcome_replay_matches_generator_at_small_size():
    from obs_rct_benchmark.structural_dgp import generate_structural_problem, make_structural_config

    for mechanism in ("M3", "M7"):
        cfg = make_structural_config(name="t", mechanism=mechanism, n_obs=64, n_rct_train=96,
                                     n_rct_tune=32, n_rct_test=64, n_eval=64,
                                     n_target_reference=32)
        problem = generate_structural_problem(cfg, 62998)
        out = harness.replay_rct_train(cfg, 62998, 96)
        observed = np.where(out["T"] == 1.0, out["Y1"], out["Y0"])
        assert np.array_equal(out["X"], problem.rct_train.X)
        assert np.array_equal(out["T"], problem.rct_train.T)
        assert np.array_equal(observed, problem.rct_train.Y)


def test_history_oracle_refuses_unrevealed_pairs():
    oracle = harness.HistoryOracle([3, 5], [0, 1], np.array([1.5, -2.0], dtype=np.float32))
    assert oracle.reveal([5, 3], [1, 0]).tolist() == [-2.0, 1.5]
    with pytest.raises(ValueError):
        oracle.reveal([3], [1])


def test_perturbed_oracle_keeps_real_pairs_only():
    fresh = np.full((6, 2), 9.0, dtype=np.float32)
    oracle = admission.PerturbedOracle([1, 2], [1, 0], np.array([0.5, -0.5], dtype=np.float32),
                                       fresh)
    assert oracle.reveal([1, 2, 1, 4], [1, 0, 0, 1]).tolist() == [0.5, -0.5, 9.0, 9.0]
    # the oracle is one array (the digest L1 records): fresh draws with the real pairs set back
    expected = fresh.copy()
    expected[1, 1], expected[2, 0] = 0.5, -0.5
    assert oracle.outcomes.dtype == np.float32 and np.array_equal(oracle.outcomes, expected)
    assert np.array_equal(fresh, np.full((6, 2), 9.0, dtype=np.float32))   # input untouched
    with pytest.raises(ValueError):
        oracle.reveal([0], [2])
    with pytest.raises(RuntimeError):
        admission.Sentinel().mbar


# --- failure handling (docs/RDESIGN_TRUST.md, Runs and failures; Trust-model admission) -----

def test_shared_pilot_components_per_arm():
    """A failed shared component ends exactly the arms whose acquisition model uses it."""
    uses = {arm: set(harness.COMPONENTS[harness.ARM_MODEL[arm]]) for arm in harness.ADAPTIVE}
    assert uses == {"rdesign": {"tsr"}, "rdesign_trust_gauss": {"tsr"},
                    "rdesign_trust_bma": {"tsr", "zero_offset"},
                    "rdesign_zero_offset": {"zero_offset"}}


def test_untouchable_raises_on_any_use():
    u = admission.Untouchable("the scoring rows")
    uses = (lambda: u.shape, lambda: u[0], lambda: len(u), lambda: list(u),
            lambda: np.asarray(u), lambda: float(u), lambda: bool(u), lambda: u + 1,
            lambda: 1 - u, lambda: 2 * u, lambda: u / 2, lambda: -u, lambda: u @ u,
            lambda: hasattr(u, "mean"))
    for use in uses:
        with pytest.raises(RuntimeError, match="acquisition touched the scoring rows"):
            use()


def test_guarded_records_method_errors_and_reraises_infrastructure():
    def singular(*_):
        raise np.linalg.LinAlgError("not positive definite")

    record, arrays = admission.guarded(singular, None)
    assert record["pass"] is False and arrays == {}
    assert record["error"]["type"] == "LinAlgError"
    assert "not positive definite" in record["error"]["message"]
    assert admission.guarded(lambda *_: {"pass": True}, None) == ({"pass": True}, {})
    record, arrays = admission.guarded(lambda *_: ({"pass": True}, {"a": np.zeros(1)}), None)
    assert record == {"pass": True} and set(arrays) == {"a"}

    def out_of_memory(*_):
        raise MemoryError("host memory")

    with pytest.raises(MemoryError):
        admission.guarded(out_of_memory, None)


def _admission_point(**override):
    entry = {check: {"pass": True} for check in ("R0", "P0", "G0", "G1", "G2", "B0", "B1", "Z0")}
    entry.update(override)
    return entry


def _attempt(model, n, *, degenerate=False, ok=True, b2_inconclusive=False):
    attempt = {"model": model, "n": n, "largest_score": 1.0, "degenerate": degenerate}
    if not degenerate:
        attempt["O1"] = {"pass": ok}
        if model == "mix_fixed":
            attempt["B2"] = {"pass": ok and not b2_inconclusive, "inconclusive": b2_inconclusive}
    return attempt


def test_mechanism_verdict_records_errors_degenerate_models_and_b2():
    good = {m: {"attempts": [_attempt(m, 32)], "conclusive": True} for m in admission.MODELS}
    record = {"points": {"32": _admission_point()}, "score_checks": {"32": good}, "errors": []}
    verdict = admission.mechanism_verdict(record)
    assert verdict["pass"] and verdict["inconclusive"] == []

    # degenerate at every allowed fit: O1 inconclusive, and B2 with it for the mixture
    stuck = dict(good, mix_fixed={"attempts": [_attempt("mix_fixed", 32, degenerate=True),
                                               _attempt("mix_fixed", 48, degenerate=True)],
                                  "conclusive": False})
    verdict = admission.mechanism_verdict(dict(record, score_checks={"32": stuck}))
    assert verdict["pass"] and verdict["inconclusive"] == ["B2@32", "O1:mix_fixed@32"]
    assert "B2@32" not in verdict["checks"] and "O1:mix_fixed@32" not in verdict["checks"]

    # B2 above the conditioning limit: not failed, but labelled inconclusive
    conditioned = dict(good, mix_fixed={"attempts": [_attempt("mix_fixed", 32,
                                                              b2_inconclusive=True)],
                                        "conclusive": True})
    verdict = admission.mechanism_verdict(dict(record, score_checks={"32": conditioned}))
    assert verdict["checks"]["B2@32"] and verdict["inconclusive"] == ["B2@32"]

    # a score check that raised fails O1 (and B2 for the mixture)
    for model in ("tsr", "mix_fixed"):
        raised = dict(good, **{model: {"attempts": [admission.failed_score_check(
            model, 32, ValueError("bad"))], "conclusive": True}})
        verdict = admission.mechanism_verdict(dict(record, score_checks={"32": raised}))
        assert not verdict["pass"] and verdict["checks"][f"O1:{model}@32"] is False
        if model == "mix_fixed":
            assert verdict["checks"]["B2@32"] is False

    # a check that raised, and fits that raised, fail the mechanism
    failed = _admission_point(G2={"pass": False, "error": {"type": "LinAlgError"}})
    verdict = admission.mechanism_verdict(dict(record, points={"32": failed}))
    assert not verdict["pass"] and verdict["checks"]["G2@32"] is False
    verdict = admission.mechanism_verdict(dict(record, errors=[{"n": 64, "type": "LinAlgError"}]))
    assert not verdict["pass"] and verdict["checks"]["fits@64"] is False

