"""Tiny tests of the independent R-Design trust checker, scripts/verify_rdesign_trust.py.

Nothing here needs GPy, torch or the authors' code. The checker's LCM kernel, scalar
Gaussian oracle, tie rule, statistics and trust formulas are compared with direct
definitions; three structural presets are regenerated at a tiny size; and a small synthetic
unit written with the documented record layout must pass the main-unit checks and fail when
one value is tampered with.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import special, stats

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import verify_rdesign_trust as vt  # noqa: E402

GAUSS_KEYS = ("b", "c", "z2", "v", "beta_bar", "var_beta", "valid")


def random_cmgp(rng, d):
    record = {}
    for q in (0, 1):
        record[f"ICM{q}"] = {"rbf_variance": float(rng.uniform(0.5, 2.0)),
                             "rbf_lengthscale": rng.uniform(0.5, 2.0, size=d).tolist(),
                             "W": rng.normal(size=(2, 1)).tolist(),
                             "kappa": rng.uniform(0.1, 0.5, size=2).tolist()}
    record["noise_variance"] = rng.uniform(0.05, 0.3, size=2).tolist()
    return record


def small_gp(seed=5, n=12, d=2, signal=2.0):
    """A random two-arm GP on eta; signal adds a multiple of h to eta (None: b = 0 exactly)."""
    rng = np.random.default_rng(seed)
    cmgp = random_cmgp(rng, d)
    X = rng.uniform(-2.0, 2.0, size=(n, d)).astype(np.float32).astype(np.float64)
    t = rng.permutation(np.arange(n) % 2)
    h = rng.normal(size=n)
    A = vt.GP(cmgp, X, t, np.zeros(n)).A
    eta = np.linalg.cholesky(A) @ rng.normal(size=n)
    a_h = np.linalg.solve(A, h)
    eta = eta - (a_h @ eta) / (a_h @ h) * h          # now h' A^-1 eta = 0
    if signal is not None:
        eta = eta + signal * h
    return vt.GP(cmgp, X, t, eta), h, rng


def direct_posterior(gp, h, v, Xs, ts, m_star, h_star):
    """Posterior of noisy outcomes under prior mean m and kernel K + v h h', by plain solves."""
    A2 = gp.A + v * np.outer(h, h)
    Kxs = vt.lcm_kernel(gp.cmgp, gp.X, gp.t, Xs, ts) + v * np.outer(h, h_star)
    Kss = vt.lcm_kernel(gp.cmgp, Xs, ts, Xs, ts) + v * np.outer(h_star, h_star)
    mean = m_star + Kxs.T @ np.linalg.solve(A2, gp.target)
    cov = Kss - Kxs.T @ np.linalg.solve(A2, Kxs) + np.diag(gp.noise[ts])
    return mean, cov


def assert_blocks(blocks, mean, cov, nc, rtol=1e-9, atol=1e-11):
    u = len(mean) // 2
    np.testing.assert_allclose(blocks.mean_c, np.column_stack([mean[:nc], mean[u:u + nc]]),
                               rtol=rtol, atol=atol)
    np.testing.assert_allclose(blocks.mean_r, np.column_stack([mean[nc:u], mean[u + nc:]]),
                               rtol=rtol, atol=atol)
    var_y, cov_y_tau, var_tau = vt.blocks_from_covariance(cov, nc)
    np.testing.assert_allclose(blocks.var_y, var_y, rtol=rtol, atol=atol)
    np.testing.assert_allclose(blocks.cov_y_tau, cov_y_tau, rtol=rtol, atol=atol)
    np.testing.assert_allclose(blocks.var_tau, var_tau, rtol=rtol, atol=atol)


# ----------------------------------------------------------------------------
# kernel, oracle, tie rule, statistics
# ----------------------------------------------------------------------------

def test_lcm_kernel_matches_elementwise_definition():
    rng = np.random.default_rng(1)
    d = 3
    cmgp = random_cmgp(rng, d)
    cmgp["ICM1"]["rbf_lengthscale"] = [0.8]          # one lengthscale for every dimension
    X1, X2 = rng.normal(size=(5, d)), rng.normal(size=(4, d))
    t1, t2 = rng.integers(0, 2, size=5), rng.integers(0, 2, size=4)
    K = vt.lcm_kernel(cmgp, X1, t1, X2, t2)
    for i in range(5):
        for j in range(4):
            expected = 0.0
            for q in (0, 1):
                part = cmgp[f"ICM{q}"]
                W = np.asarray(part["W"])
                ell = part["rbf_lengthscale"] * (d if len(part["rbf_lengthscale"]) == 1 else 1)
                coreg = float(W[t1[i]] @ W[t2[j]]) + (part["kappa"][t1[i]] if t1[i] == t2[j]
                                                      else 0.0)
                r2 = sum((X1[i, k] - X2[j, k]) ** 2 / ell[k] ** 2 for k in range(d))
                expected += part["rbf_variance"] * math.exp(-0.5 * r2) * coreg
            assert K[i, j] == pytest.approx(expected, rel=1e-13, abs=1e-15)
    x = np.repeat(rng.normal(size=(1, d)), 2, axis=0)
    np.testing.assert_allclose(vt.prior_at_zero(cmgp), vt.lcm_kernel(cmgp, x, [0, 1], x, [0, 1]),
                               rtol=1e-14)


def test_closed_form_oracle_matches_brute_force_projection():
    rng = np.random.default_rng(2)
    nc, nr = 4, 6
    size = 2 * (nc + nr)
    F = rng.normal(size=(size, size + 3))
    cov = F @ F.T / size + np.diag(rng.uniform(0.05, 0.3, size=size))
    var_y, cov_y_tau, var_tau = vt.blocks_from_covariance(cov, nc)
    scores = vt.oracle_scores(var_y, cov_y_tau, var_tau)
    np.testing.assert_allclose(scores, vt.oracle_by_projection(cov, nc), rtol=1e-12, atol=1e-15)
    closed, invalid = vt.closed_form_scores(var_y, cov_y_tau, var_tau)
    np.testing.assert_array_equal(closed, scores)
    assert invalid.tolist() == [0, 0]
    # A non-positive denominator Var(y) Var(tau) - Cov^2: the closed form sets the term to zero
    # and counts it; the record page's oracle has no finite value there.
    bad = var_y.copy()
    bad[0, 0] = 0.5 * float(np.min(cov_y_tau[0, 0] ** 2 / var_tau))
    closed_bad, invalid_bad = vt.closed_form_scores(bad, cov_y_tau, var_tau)
    assert invalid_bad.tolist() == [nr, 0]
    assert closed_bad[0, 0] == 0.0
    np.testing.assert_array_equal(closed_bad[1:], scores[1:])
    strict = vt.oracle_scores(bad, cov_y_tau, var_tau)
    assert np.isnan(strict[0, 0]) and strict[0, 1] == scores[0, 1]
    np.testing.assert_array_equal(strict[1:], scores[1:])


def test_tie_rule_with_exact_ties():
    order = np.array([5, 2, 7, 0, 3, 6, 1, 4])
    rank = vt.permutation_rank(order)
    assert rank.tolist() == [3, 6, 1, 4, 7, 0, 5, 2]
    candidates = np.array([0, 1, 2, 3, 4, 6, 7])          # row 5 is already revealed
    # every score tied exactly: rows earliest in the uniform permutation, arm 0 when s0 == s1
    flat = np.full(7, 0.25)
    chosen = vt.batch_from_scores(flat, flat, candidates, rank, 3)
    assert chosen["rows"].tolist() == [2, 7, 0] and chosen["arms"].tolist() == [0, 0, 0]
    # higher float32 score first, ties broken by the permutation
    s0 = np.array([0.1, 0.3, 0.3, 0.2, 0.3, 0.1, 0.0])
    s1 = np.array([0.0, 0.0, 0.3, 0.25, 0.0, 0.1, 0.4])
    chosen = vt.batch_from_scores(s0, s1, candidates, rank, 6)
    assert chosen["rows"].tolist() == [7, 2, 1, 4, 3, 0]
    assert chosen["arms"].tolist() == [1, 0, 0, 0, 1, 0]
    assert chosen["score"].dtype == np.float32
    # float64 differences below float32 resolution are ties; the arm still compares in float64
    s0 = 1.0 + 1e-12 * np.arange(7)
    chosen = vt.batch_from_scores(s0, s0 + 1e-13, candidates, rank, 3)
    assert chosen["rows"].tolist() == [2, 7, 0] and chosen["arms"].tolist() == [1, 1, 1]


def test_holm_labels_and_paired_test_on_hand_examples():
    assert vt.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert vt.holm([0.001, 0.2, 0.01, 0.04]) == pytest.approx([0.004, 0.2, 0.03, 0.08])
    assert vt.holm([1.0, 0.01, 1.0]) == pytest.approx([1.0, 0.03, 1.0])
    labels = vt.label_options
    assert labels(0.01, -0.2, (-0.3, -0.1), 1.0, 0.05) == {"better"}
    assert labels(0.01, 0.2, (0.1, 0.3), 1.0, 0.05) == {"worse"}
    assert labels(0.01, -0.02, (-0.04, -0.01), 1.0, 0.05) == {"negligible"}
    assert labels(0.2, -0.2, (-0.5, 0.1), 1.0, 0.05) == {"inconclusive"}
    assert labels(0.05, -0.2, (-0.3, -0.1), 1.0, 0.05) == {"inconclusive", "better"}
    assert labels(0.01, -0.02, (-0.05, -0.01), 1.0, 0.05) == {"negligible", "better"}
    rng = np.random.default_rng(4)
    alt, ref = rng.normal(1.0, 0.3, size=16), rng.normal(1.1, 0.3, size=16)
    out = vt.paired(alt, ref)
    res = stats.ttest_rel(alt, ref)
    assert out["t"] == pytest.approx(res.statistic, rel=1e-12)
    assert out["p"] == pytest.approx(res.pvalue, rel=1e-10)
    d = alt - ref
    se = np.std(d, ddof=1) / 4.0
    low, high = stats.t.interval(0.95, 15, loc=np.mean(d), scale=se)
    assert out["ci"] == pytest.approx((low, high), rel=1e-12)
    assert out["ci_high_bonf"] == pytest.approx(np.mean(d) + stats.t.ppf(1 - 0.05 / 32, 15) * se,
                                                rel=1e-12)
    same = vt.paired([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert same["all_zero"] and same["zero_variance"] and same["p"] is None


# ----------------------------------------------------------------------------
# trust formulas on a small random GP
# ----------------------------------------------------------------------------

def test_gaussian_beta_formulas_on_a_small_gp():
    gp, h, _ = small_gp()
    n = len(h)
    A, eta = gp.A, gp.target
    K = vt.lcm_kernel(gp.cmgp, gp.X, gp.t, gp.X, gp.t)
    np.testing.assert_array_equal(A, K + np.diag(gp.noise[gp.t] + 1e-8))
    assert gp.loglik == pytest.approx(stats.multivariate_normal(np.zeros(n), A).logpdf(eta),
                                      rel=1e-11)
    trust = vt.gauss_trust(gp, h)
    c, b = float(h @ np.linalg.solve(A, h)), float(h @ np.linalg.solve(A, eta))
    assert trust["c"] == pytest.approx(c, rel=1e-12)
    assert trust["b"] == pytest.approx(b, rel=1e-11)
    assert trust["z2"] == pytest.approx(b * b / c, rel=1e-11)
    v = (b * b - c) / (c * c)
    assert v > 0 and trust["v"] == pytest.approx(v, rel=1e-10)
    A2 = A + v * np.outer(h, h)
    assert trust["beta_bar"] - 1.0 == pytest.approx(v * h @ np.linalg.solve(A2, eta), rel=1e-10)
    assert trust["var_beta"] == pytest.approx(v - v * v * h @ np.linalg.solve(A2, h), rel=1e-10)
    # v-hat maximizes the likelihood of eta under A + v h h'; the closed form holds on a grid
    best, _, _ = vt.rank_one_loglik(gp, h, v)
    for g in np.concatenate([np.linspace(0.0, 3.0 * v, 13), v * np.array([0.999, 1.001])]):
        value, _, _ = vt.rank_one_loglik(gp, h, g)
        direct = stats.multivariate_normal(np.zeros(n), A + g * np.outer(h, h)).logpdf(eta)
        assert value == pytest.approx(direct, rel=1e-11)
        assert vt.closed_loglik(gp, trust, g) == pytest.approx(value, rel=1e-11)
        assert value <= best + 1e-10
    # no activation: v-hat = 0, beta_bar = 1 and Var(beta) = 0 exactly
    gp0, h0, _ = small_gp(signal=None)
    none = vt.gauss_trust(gp0, h0)
    assert none["v"] == 0.0 and none["beta_bar"] == 1.0 and none["var_beta"] == 0.0


def test_gaussian_beta_record_comparison():
    gp, h, _ = small_gp()
    trust = vt.gauss_trust(gp, h)
    record = {k: trust[k] for k in GAUSS_KEYS}

    def compare(rec, mine=trust, model=gp):
        f = vt.Findings()
        vt.compare_gauss(rec, mine, model, f, "test")
        return f

    f = compare(record)
    assert not f.failed and not f.unsure
    assert compare(dict(record, v=record["v"] * (1 + 1e-4))).failed
    assert compare(dict(record, beta_bar=record["beta_bar"] + 1e-6)).failed
    assert compare(dict(record, v=0.0, beta_bar=1.0, var_beta=0.0)).failed
    # z^2 within 1e-6 of 1: a differing activation indicator is inconclusive, not failed
    gp0, h0, _ = small_gp(signal=None)
    c = float(h0 @ np.linalg.solve(gp0.A, h0))
    edge = vt.GP(gp0.cmgp, gp0.X, gp0.t, gp0.target + math.sqrt((1 + 5e-7) / c) * h0)
    near = vt.gauss_trust(edge, h0)
    assert 0.0 < near["z2"] - 1.0 < 1e-6 and near["v"] > 0
    claimed = dict({k: near[k] for k in GAUSS_KEYS}, v=0.0, beta_bar=1.0, var_beta=0.0)
    f = compare(claimed, near, edge)
    assert not f.failed and f.unsure


def test_rank_one_update_and_mixture_match_direct_posteriors():
    gp, h, rng = small_gp(seed=6)
    trust = vt.gauss_trust(gp, h)
    v = trust["v"]
    assert v > 0
    d, nc, nr = gp.X.shape[1], 3, 4
    Xc, Xr = rng.uniform(-2, 2, size=(nc, d)), rng.uniform(-2, 2, size=(nr, d))
    m_c, m_r = rng.normal(size=(nc, 2)), rng.normal(size=(nr, 2))
    h_c, h_r = rng.normal(size=(nc, 2)), rng.normal(size=(nr, 2))
    Xs, ts = np.vstack([Xc, Xr, Xc, Xr]), np.repeat([0, 1], nc + nr)

    def joint(a):
        return np.concatenate([a[0][:, 0], a[1][:, 0], a[0][:, 1], a[1][:, 1]])

    m_star, h_star = joint((m_c, m_r)), joint((h_c, h_r))
    mean, cov = direct_posterior(gp, h, v, Xs, ts, m_star, h_star)
    post = vt.rank_one_posterior(gp, h, v, Xs, ts, m_star, h_star)
    np.testing.assert_allclose(post["mean"], mean, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(post["cov"], cov, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(post["cov"] - post["cov_latent"], np.diag(gp.noise[ts]), atol=1e-12)
    # closed-form blocks: TSR (v = 0) and Gaussian beta (TSR plus r r' Var(beta))
    tsr = vt.shift_means(vt.gp_blocks(gp, Xc, Xr), m_c, m_r)
    tsr_mean, tsr_cov = direct_posterior(gp, h, 0.0, Xs, ts, m_star, h_star)
    assert_blocks(tsr, tsr_mean, tsr_cov, nc)
    gauss = vt.gauss_blocks(tsr, gp, h, h_c, h_r, trust["var_beta"], trust["beta_bar"])
    assert_blocks(gauss, mean, cov, nc)
    np.testing.assert_allclose(vt.gp_means(gp, Xr) + m_r, tsr.mean_r, rtol=1e-12, atol=1e-13)
    # moment-matched mixture of TSR, a zero-offset GP and OffsetOnly against the joint mixture
    zero = vt.GP(random_cmgp(rng, d), gp.X, gp.t, rng.normal(size=len(h)))
    zero_mean, zero_cov = direct_posterior(zero, h, 0.0, Xs, ts, np.zeros(len(ts)), h_star)
    sig, weights = [0.4, 0.7], [0.5, 0.3, 0.2]
    parts = [(tsr_mean, tsr_cov), (zero_mean, zero_cov), (m_star, np.diag(np.asarray(sig)[ts]))]
    mix_mean = sum(w * mu for w, (mu, _) in zip(weights, parts))
    mix_cov = sum(w * (C + np.outer(mu - mix_mean, mu - mix_mean))
                  for w, (mu, C) in zip(weights, parts))
    mix = vt.mixture_blocks([tsr, vt.gp_blocks(zero, Xc, Xr), vt.offset_blocks(m_c, m_r, sig)],
                            weights)
    assert_blocks(mix, mix_mean, mix_cov, nc)


def test_loo_offset_only_and_weights():
    gp, h, _ = small_gp(seed=7)
    n, A, eta = len(h), gp.A, gp.target
    loo = gp.loo()
    for i in range(n):
        keep = np.arange(n) != i
        w = np.linalg.solve(A[np.ix_(keep, keep)], A[keep, i])
        mu, var = w @ eta[keep], A[i, i] - A[i, keep] @ w
        assert loo[i] == pytest.approx(stats.norm(mu, math.sqrt(var)).logpdf(eta[i]), rel=1e-9)
    arms = gp.t
    eta32 = eta.astype(np.float32)
    e = eta32.astype(np.float64)
    sig, ll = vt.offset_only(eta32, arms)
    expected = [min(max(float(np.mean(e[arms == a] ** 2)), 1e-6), 1e2) for a in (0, 1)]
    assert sig == pytest.approx(expected, rel=1e-14)
    assert ll == pytest.approx(float(np.sum(stats.norm(0.0, np.sqrt(np.asarray(expected)[arms]))
                                            .logpdf(e))), rel=1e-12)
    clipped, _ = vt.offset_only(np.where(arms == 0, 0.0, eta32).astype(np.float32), arms)
    assert clipped[0] == 1e-6
    values = [gp.loglik, -3.0, ll]
    np.testing.assert_allclose(vt.evidence_weights(values), special.softmax(values), rtol=1e-12)


def test_oracle_agreement_and_checked_positions():
    rng = np.random.default_rng(8)
    nc, nr = 80, 5
    size = 2 * (nc + nr)
    F = rng.normal(size=(size, size))
    cov = F @ F.T / size + np.diag(rng.uniform(0.05, 0.3, size=size))
    var_y, cov_y_tau, var_tau = vt.blocks_from_covariance(cov, nc)
    scores = vt.oracle_scores(var_y, cov_y_tau, var_tau)
    top = np.argsort(scores.max(axis=1))[-vt.O1_TOP:]
    positions = vt.checked_positions(nc, vt.generator(62999, 11, 1, 32, 4), top)
    assert len(positions) == vt.O1_TOP + vt.O1_EXTRA == len(set(positions.tolist()))
    assert set(top.tolist()) <= set(positions.tolist()) and np.all(np.diff(positions) > 0)
    again = vt.checked_positions(nc, vt.generator(62999, 11, 1, 32, 4), top)
    np.testing.assert_array_equal(positions, again)
    blocks = (var_y[positions], cov_y_tau[positions], var_tau)
    raw0, raw1 = scores[:, 0].copy(), scores[:, 1].copy()
    assert vt.oracle_agreement(*blocks, raw0, raw1, positions)["pass"] is True
    bound = vt.RTOL * float(np.max(np.abs(scores[positions])))
    for factor, verdict in ((0.5, True), (1.0, None), (1.5, False), (3.0, False)):
        moved = raw0.copy()
        moved[positions[0]] += factor * bound
        assert vt.oracle_agreement(*blocks, moved, raw1, positions)["pass"] is verdict


def test_o1_fails_where_the_oracle_has_no_finite_value():
    """Finding 5: Cov^2 > Var(y) Var(tau) at a checked candidate. The record page's oracle has no
    finite value there, so O1's bound and error are not finite and O1 fails, even against
    closed-form scores that zeroed the same terms."""
    rng = np.random.default_rng(9)
    nc, nr = 6, 5
    size = 2 * (nc + nr)
    F = rng.normal(size=(size, size))
    cov = F @ F.T / size + np.diag(rng.uniform(0.05, 0.3, size=size))
    var_y, cov_y_tau, var_tau = vt.blocks_from_covariance(cov, nc)
    var_y[2, 1] = 0.5 * float(np.min(cov_y_tau[2, 1] ** 2 / var_tau))
    closed, invalid = vt.closed_form_scores(var_y, cov_y_tau, var_tau)
    assert invalid.tolist() == [0, nr]
    positions = np.arange(nc)
    result = vt.oracle_agreement(var_y, cov_y_tau, var_tau, closed[:, 0], closed[:, 1],
                                 positions)
    assert result["pass"] is False and not math.isfinite(result["max_abs_error"])
    assert not math.isfinite(result["bound"])
    # without that candidate the same closed form agrees
    keep = np.array([0, 1, 3, 4, 5])
    result = vt.oracle_agreement(var_y[keep], cov_y_tau[keep], var_tau, closed[:, 0],
                                 closed[:, 1], keep)
    assert result["pass"] is True and result["max_abs_error"] == 0.0

    # the record of an honest harness whose oracle follows the formula: bound and error null,
    # O1 failed; a record that zeroed the terms and claims a pass fails the checker
    arrays = NpzLike(x_var_y=var_y, x_cov_y_tau=cov_y_tau, x_var_tau=var_tau)

    def judged_o1(record):
        f = vt.Findings()
        value = vt.o1_record(record, arrays, "x_", closed[:, 0], closed[:, 1], positions, nr, f,
                             "tsr@64")
        return value, f.failed

    assert judged_o1({"bound": None, "max_abs_error": None, "arm_agreement": False,
                      "pass": False}) == (False, [])
    value, failed = judged_o1({"bound": 1e-9, "max_abs_error": 0.0, "arm_agreement": True,
                               "pass": True})
    assert value is False and len(failed) >= 2


# ----------------------------------------------------------------------------
# structural regeneration (no upstream needed)
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("preset", ["M0", "M3", "M7"])
def test_structural_two_outcome_regeneration_tiny(preset):
    from obs_rct_benchmark import structural_dgp as sd

    seed = 62999
    config = sd.make_structural_config(name=f"tiny_{preset}", mechanism=preset, n_obs=64,
                                       n_rct_train=64, n_eval=32, n_target_reference=16,
                                       n_rct_tune=8, n_rct_test=8)
    problem = sd.generate_structural_problem(config, seed)
    rct = problem.rct_train
    two = vt.structural_potential_outcomes(config, seed)
    np.testing.assert_array_equal(two["X"], rct.X)
    np.testing.assert_array_equal(two["T"], rct.T)
    assert set(np.unique(rct.T).tolist()) == {0.0, 1.0}
    np.testing.assert_array_equal(np.where(rct.T == 1.0, two["Y1"], two["Y0"]), rct.Y)
    assert float(np.max(np.abs(two["Y1"] - two["Y0"] - two["effect"]))) <= 1e-12
    cfg = {"design": {"n_obs": 64, "n_pool": 64, "n_eval": 32, "n_reference": 16},
           "streams": {"order": 1}}
    mechanism = {"id": preset, "kind": "structural",
                 "parameters": {"n_rct_tune": 8, "n_rct_test": 8}}
    world = vt.make_world(cfg, mechanism, seed, None)
    assert not world.findings.failed, world.findings.failed
    assert world.outcome.dtype == np.float32 and world.outcome.shape == (2, 64)
    np.testing.assert_array_equal(world.outcome[world.pool_arms, np.arange(64)],
                                  rct.Y.astype(np.float32))
    np.testing.assert_array_equal(
        world.order, np.random.default_rng(np.random.SeedSequence(
            seed, spawn_key=(0x52445330, 1))).permutation(64))
    np.testing.assert_array_equal(world.reference_X, problem.target_reference.X)
    assert world.mu_nf.shape == (2, 64) and world.region.shape == (64,)
    assert all(len(value) == 64 for value in world.digests.values())


# ----------------------------------------------------------------------------
# synthetic records: the documented layout, filled with the checker's own formulas
# ----------------------------------------------------------------------------

DIGEST_NAMES = ("order", "obs", "pool_X", "pool_arms", "eval_X", "eval_tau", "reference_X")
CODE_ID = "0123456789abcdef0123456789abcdef01234567"


class NpzLike(dict):
    """A dict that answers `.files` like an NpzFile, for arrays built before saving."""

    @property
    def files(self):
        return list(self)


def tiny_cfg(n_pool=40, seeds=(62000,)):
    return {"upstream": {"commit": vt.pins.COMMIT, "archive_sha256": vt.pins.TAR_SHA256},
            "tabpfn": {"package": "6.0.5", "checkpoint_sha256": vt.pins.CHECKPOINT_SHA256},
            "seeds": {"main_start": 62000, "main_count": len(seeds), "fallback_count": 1,
                      "smoke": 62999, "checker_score_seeds": [62000],
                      "max_mean_smoke_mechanism_seconds": 1200},
            "design": {"n_obs": 20, "n_pool": n_pool, "n_eval": 12, "n_reference": 6, "pilot": 8,
                       "batch": 4, "n_batches": 2, "budgets": [12, 16], "flat_span": 1e-12,
                       "flat_max": 1e-10, "near_tie": 1e-12, "alpha": 0.05},
            "admission": {"mechanisms": ["M0"]},
            "streams": {"order": 1, "pc_arms": 2, "pc_eval": 3, "pc_reference": 4,
                        "admission_candidates": 11, "l1": 12, "checker_candidates": 13},
            "v1": {"temperature_commit": ""},
            "mechanisms": [{"id": "M0", "kind": "structural", "parameters": {}}]}


def to_toml(cfg):
    def value(x):
        if isinstance(x, bool):
            return "true" if x else "false"
        if isinstance(x, str):
            return json.dumps(x)
        if isinstance(x, (list, tuple)):
            return "[" + ", ".join(value(v) for v in x) + "]"
        return repr(x)

    lines = []
    for key, section in cfg.items():
        if key != "mechanisms":
            lines += [f"[{key}]"] + [f"{k} = {value(v)}" for k, v in section.items()]
    for mechanism in cfg["mechanisms"]:
        lines += ["[[mechanisms]]"]
        lines += [f"{k} = {value(v)}" for k, v in mechanism.items() if k != "parameters"]
        lines += ["[mechanisms.parameters]"]
        lines += [f"{k} = {value(v)}" for k, v in mechanism["parameters"].items()]
    return "\n".join(lines) + "\n"


def hyperparameters():
    rng = np.random.default_rng(99)
    return {"tsr": random_cmgp(rng, 2), "zero_offset": random_cmgp(rng, 2)}


def synthetic_world(cfg, seed, beta_true=1.0):
    """A stand-in for a regenerated world and its Stage-1 arrays. Outcomes are beta_true times
    the Stage-1 means plus a smooth residual and noise, so beta_true > 1 activates v-hat and the
    residual GP earns BMA weight."""
    design = cfg["design"]
    rng = np.random.default_rng([seed, int(10 * beta_true)])
    n, d = design["n_pool"], 2
    order = vt.generator(seed, cfg["streams"]["order"]).permutation(n).astype(np.int64)
    mu_pool = rng.normal(size=(2, n)).astype(np.float32)
    pool_X = rng.uniform(-2, 2, size=(n, d)).astype(np.float32)
    X = pool_X.astype(np.float64)
    smooth = np.vstack([np.sin(2.0 * X[:, 0]), np.cos(1.5 * X[:, 1])])
    world = vt.World(
        mechanism="M0", seed=seed, order=order, rank=vt.permutation_rank(order), pool_X=pool_X,
        pool_arms=(rng.random(n) < 0.5).astype(np.int64),
        outcome=(beta_true * mu_pool.astype(np.float64) + smooth
                 + 0.3 * rng.normal(size=(2, n))).astype(np.float32),
        eval_X=rng.uniform(-2, 2, size=(design["n_eval"], d)),
        eval_tau=rng.normal(size=design["n_eval"]),
        reference_X=rng.uniform(-2, 2, size=(design["n_reference"], d)),
        digests={k: f"{k}-{seed}" for k in DIGEST_NAMES}, mu_nf=rng.normal(size=(2, n)),
        region=None, findings=vt.Findings())
    obs_y = np.random.default_rng([seed, 99]).normal(size=design["n_obs"]).astype(np.float32)
    world.digests.update(obs_Y=vt.digest(obs_y), obs_Y_flat=vt.digest(obs_y.ravel()))
    mu_eval = rng.normal(size=(2, design["n_eval"]))
    stage1 = {"stage1_mu0_pool": mu_pool[0], "stage1_mu1_pool": mu_pool[1],
              "stage1_mu_reference": rng.normal(size=(2, design["n_reference"])),
              "stage1_mu_eval": mu_eval,
              "stage1_tau_eval": (mu_eval[1] - mu_eval[0]).astype(np.float32),
              "stage1_mu_obs": rng.normal(size=(2, design["n_obs"]))}
    return world, stage1


def fit_record(hyper, train, kind):
    target = train.eta32 if kind == "tsr" else train.y32
    gp = vt.GP(hyper, train.X, train.arms, target.astype(np.float64))
    record = copy.deepcopy(hyper)
    record.update(log_likelihood=gp.loglik, n_train=len(target),
                  num_outputs=len(np.unique(target)))
    return record, gp


def gauss_fields(gp, train, mbar):
    trust = vt.gauss_trust(gp, train.m - mbar)
    return {k: trust[k] for k in GAUSS_KEYS}


def bma_fields(tsr, zero, train):
    sig, ll = vt.offset_only(train.eta32, train.arms)
    values = [tsr["log_likelihood"], zero["log_likelihood"], ll]
    return {"log_likelihood": {"TSR": values[0], "PureRCT": values[1], "OffsetOnly": ll},
            "offset_only_noise": sig, "weights": vt.evidence_weights(values).tolist(),
            "delta_offset_only": values[0] - values[2], "delta_purerct": values[0] - values[1]}


def data_fields(cfg, world, smoke=False):
    design = cfg["design"]
    data = {f"{k}_sha256": world.digests[k] for k in DIGEST_NAMES}
    if smoke:
        data["eval_tau_sha256"] = None
    data.update(pilot_rows=world.order[:design["pilot"]].tolist(), n_obs=design["n_obs"],
                n_pool=design["n_pool"], n_eval=design["n_eval"],
                n_reference=design["n_reference"], d=world.pool_X.shape[1])
    return data


def batch_summary(chosen, s0, s1, invalid, design):
    size = design["batch"]
    score, order = chosen["score"], chosen["order"]
    s16 = float(score[order[size - 1]])
    largest = float(max(s0.max(), s1.max()))
    span = float(score.max()) - float(score.min())
    return {"score16": s16, "score17": float(score[order[size]]),
            "n_tied16": int(np.sum(score == score[order[size - 1]])),
            "n_near16": int(np.sum(np.abs(score.astype(np.float64) - s16) <= design["near_tie"])),
            "s0_range": [float(s0.min()), float(s0.max())],
            "s1_range": [float(s1.min()), float(s1.max())], "largest_score": largest,
            "treated_share": float(np.mean(chosen["arms"])),
            "flat": bool(span <= design["flat_span"] or largest < design["flat_max"]),
            "exact_tie": bool(np.all(score == score[0])),
            "single_arm": bool(np.all(chosen["arms"] == chosen["arms"][0])),
            "score_span": span, "candidate_treated_share": float(np.mean(chosen["arm"])),
            "invalid_log_terms": [int(x) for x in invalid]}


def simulate_arm(arm, cfg, world, stage1, arrays, hyper, round_reference=True):
    design = cfg["design"]
    pilot, size = design["pilot"], design["batch"]
    rows = world.order[:pilot].tolist()
    arms = world.pool_arms[world.order[:pilot]].tolist()
    X_ref = (world.reference_X.astype(np.float32).astype(np.float64) if round_reference
             else world.reference_X)
    batches, first = [], None
    for k in range(1, design["n_batches"] + 1):
        r, a = np.asarray(rows), np.asarray(arms)
        train = vt.training_set(world, stage1, r, a, world.outcome[a, r])
        fit, gps = {}, {}
        for kind in vt.FIT_KEYS[arm]:
            fit[kind], gps[kind] = fit_record(hyper[kind], train, kind)
        candidates = np.setdiff1d(np.arange(design["n_pool"]), r)
        batch = {"k": k, "n_train": len(r), "n_candidates": len(candidates),
                 "shared_pilot_fit": k == 1, "fit": fit}
        if arm == "rdesign_trust_gauss":
            batch["trust"] = dict(gauss_fields(gps["tsr"], train, stage1.mbar), mbar=stage1.mbar)
        elif arm == "rdesign_trust_bma":
            batch["trust"] = bma_fields(fit["tsr"], fit["zero_offset"], train)
        blocks = vt.arm_blocks(arm, batch, gps, train, world.pool_X[candidates].astype(np.float64),
                               X_ref, stage1.m_pool_both(candidates), stage1.mu_reference.T,
                               stage1, vt.Findings(), k)
        scores, invalid = vt.closed_form_scores(blocks.var_y, blocks.cov_y_tau, blocks.var_tau)
        s0, s1 = scores[:, 0].copy(), scores[:, 1].copy()
        chosen = vt.batch_from_scores(s0, s1, candidates, world.rank, size)
        batch.update(rows=chosen["rows"].tolist(), arms=chosen["arms"].tolist(),
                     summary=batch_summary(chosen, s0, s1, invalid, design))
        if arm in vt.TRUST_ARMS:
            batch["frozen_batch"] = {"rows": batch["rows"], "arms": batch["arms"]}
            if k == 1:
                first = batch["trust"]
            elif arm == "rdesign_trust_gauss":
                batch["frozen_trust"] = {"v": first["v"], "var_beta": first["var_beta"]}
            else:
                batch["frozen_trust"] = {"weights": first["weights"]}
        arrays[f"s0__{arm}__{k}"], arrays[f"s1__{arm}__{k}"] = s0, s1
        rows += batch["rows"]
        arms += batch["arms"]
        batches.append(batch)
    r, a = np.asarray(rows), np.asarray(arms)
    arrays[f"y__{arm}"] = world.outcome[a, r]
    return {"status": "complete", "rows": rows, "arms": arms, "charges": len(rows),
            "batches": batches}


def simulate_finals(arm, traj, cfg, world, stage1, arrays, hyper, rng):
    finals = []
    X_eval32 = world.eval_X.astype(np.float32).astype(np.float64)
    for budget in cfg["design"]["budgets"]:
        r, a = np.asarray(traj["rows"][:budget]), np.asarray(traj["arms"][:budget])
        train = vt.training_set(world, stage1, r, a, world.outcome[a, r])
        est, taus, gps = {}, {}, {}
        for e, kind in (("TSR", "tsr"), ("PureRCT", "zero_offset")):
            record, gps[e] = fit_record(hyper[kind], train, kind)
            taus[e] = (world.eval_tau + 0.2 * rng.normal(size=world.eval_tau.size)).astype(
                np.float32)
            arrays[f"tau__{arm}__{budget}__{e}"] = taus[e]
            est[e] = {"status": "ok", "mse": vt.mse(taus[e], world.eval_tau), "cmgp": record}
        forms = [("GaussBeta", "centered", stage1.mbar)]
        if arm == "uniform":
            forms.append(("GaussBetaRaw", "raw", 0.0))
        for e, form, mbar in forms:
            rec = dict(gauss_fields(gps["TSR"], train, mbar), status="ok",
                       centered=form == "centered", mbar=mbar)
            if rec["v"] > 0:
                dr, _ = vt.delta_r(gps["TSR"], train.m - mbar, X_eval32, stage1.mu_eval - mbar)
                arrays[f"delta_r__{arm}__{budget}__{form}"] = dr
                rec["mse"] = vt.mse(taus["TSR"].astype(np.float64) + (rec["beta_bar"] - 1.0) * dr,
                                    world.eval_tau)
            else:
                rec["mse"] = est["TSR"]["mse"]
            est[e] = rec
        est["BMA"] = dict(bma_fields(est["TSR"]["cmgp"], est["PureRCT"]["cmgp"], train),
                          status="ok")
        if arm == "uniform":
            _, ll = vt.offset_only(train.eta32, train.arms)
            loo = {"TSR": float(np.sum(gps["TSR"].loo())),
                   "PureRCT": float(np.sum(gps["PureRCT"].loo())), "OffsetOnly": ll}
            est["BMA_LOO"] = {"status": "ok", "loo": loo, "weights": vt.evidence_weights(
                [loo["TSR"], loo["PureRCT"], ll]).tolist()}
        for e in ("BMA", "BMA_LOO"):
            if e in est:
                combined = np.zeros(world.eval_tau.size)
                for w, tau in zip(est[e]["weights"], (taus["TSR"], taus["PureRCT"],
                                                      stage1.tau_eval)):
                    combined = combined + w * np.asarray(tau).astype(np.float64)
                est[e]["mse"] = vt.mse(combined, world.eval_tau)
        finals.append({"arm": arm, "budget": budget, "estimators": est})
    return finals


def unit_records(cfg, world, stage1_arrays, identity=None, round_reference=True):
    """(unit JSON, unit npz arrays) of one main unit; round_reference=False scores acquisition
    on the unrounded float64 reference, which the protocol forbids."""
    design = cfg["design"]
    rng = np.random.default_rng([world.seed, 7])
    arrays = NpzLike(eval_tau=world.eval_tau, **stage1_arrays)
    stage1 = vt.stage1_from(arrays)
    hyper = hyperparameters()
    full = design["pilot"] + design["batch"] * design["n_batches"]
    rows = world.order[:full]
    trajectories = {"uniform": {"status": "complete", "rows": rows.tolist(),
                                "arms": world.pool_arms[rows].tolist(), "charges": full,
                                "batches": []}}
    arrays["y__uniform"] = world.outcome[world.pool_arms[rows], rows]
    for arm in vt.ADAPTIVE:
        trajectories[arm] = simulate_arm(arm, cfg, world, stage1, arrays, hyper, round_reference)
    finals = []
    for arm in vt.ARMS:
        finals += simulate_finals(arm, trajectories[arm], cfg, world, stage1, arrays, hyper, rng)
    unit = {"schema": vt.UNIT_SCHEMA, "status": "complete", "smoke": False,
            "mechanism": world.mechanism, "seed": world.seed, "mbar": stage1.mbar,
            "data": data_fields(cfg, world), "trajectories": trajectories, "finals": finals,
            "identity": identity or {}, "diagnostics": {"tabpfn": {"device": "cuda:0"}},
            "timing": {"unit_seconds": 100.0}}
    return json.loads(json.dumps(unit, allow_nan=False)), dict(arrays)


def run_unit(run, monkeypatch, cfg, unit, arrays, world):
    folder = run / "units" / "M0"
    folder.mkdir(parents=True)
    (folder / "seed-62000.json").write_text(json.dumps(unit, allow_nan=False))
    np.savez(folder / "seed-62000.npz", **arrays)
    monkeypatch.setattr(vt, "make_world", lambda *args: world)
    checks, store = vt.Checks(), {}
    result = vt.check_unit(cfg, run, cfg["mechanisms"][0], 0, 62000, None, checks, store)
    return checks, result


@pytest.mark.parametrize("beta_true", [1.0, 1.8])
def test_synthetic_unit_passes_and_tampering_is_caught(tmp_path, monkeypatch, beta_true):
    cfg = tiny_cfg()
    world, stage1_arrays = synthetic_world(cfg, 62000, beta_true)
    unit, arrays = unit_records(cfg, world, stage1_arrays)
    checks, result = run_unit(tmp_path / "clean", monkeypatch, cfg, unit, arrays, world)
    failed = [c for c in checks.items if not c["pass"]]
    assert not failed, failed[:3]
    assert not checks.inconclusive, checks.inconclusive[:3]
    assert {"data", "trajectory", "trust", "estimate", "score"} <= {c["kind"] for c in checks.items}
    if beta_true > 1.0:
        assert any(v > 0 for v in result["vfinal"].values())
        assert any(v > 0 for v in result["acq_v"].values())
    assert set(result["bias"]) == {(arm, k) for arm in vt.ARMS for k in (1, 2)}
    assert result["pureobs"] == pytest.approx(vt.mse(arrays["stage1_tau_eval"], world.eval_tau))

    def failures(edit, name):
        bad_unit, bad_arrays = copy.deepcopy(unit), dict(arrays)
        edit(bad_unit, bad_arrays)
        bad, _ = run_unit(tmp_path / name, monkeypatch, cfg, bad_unit, bad_arrays, world)
        return {c["check"] for c in bad.items if not c["pass"]}

    def summary(u, a):
        u["trajectories"]["rdesign"]["batches"][1]["summary"]["score16"] += 1e-3

    def beta(u, a):
        final = next(x for x in u["finals"] if x["arm"] == "uniform" and x["budget"] == 16)
        final["estimators"]["GaussBeta"]["beta_bar"] += 1e-4

    def weights(u, a):
        u["trajectories"]["rdesign_trust_bma"]["batches"][0]["trust"]["weights"][0] += 1e-6

    def outcome(u, a):
        y = a["y__rdesign_zero_offset"].copy()
        y[-1] += 1.0
        a["y__rdesign_zero_offset"] = y

    def scores(u, a):
        a["s0__rdesign__2"] = a["s0__rdesign__2"] * (1.0 + 1e-6)

    def mse(u, a):
        final = next(x for x in u["finals"] if x["arm"] == "rdesign" and x["budget"] == 12)
        final["estimators"]["BMA"]["mse"] *= 1.0 + 1e-9

    assert "trajectory: M0:62000 rdesign" in failures(summary, "summary")
    assert "trust: M0:62000 uniform@16 final fits" in failures(beta, "beta")
    assert "trust: M0:62000 rdesign_trust_bma acquisition fits" in failures(weights, "weights")
    assert "trajectory: M0:62000 rdesign_zero_offset" in failures(outcome, "outcome")
    assert "score: M0:62000 rdesign" in failures(scores, "scores")
    assert "estimate: M0:62000 rdesign@12" in failures(mse, "mse")


# ----------------------------------------------------------------------------
# analysis statuses and the seed gate
# ----------------------------------------------------------------------------

def test_contrast_statuses_holm_and_the_identical_rule():
    cfg = {"design": {"budgets": [64], "n_batches": 6, "pilot": 32, "batch": 16, "alpha": 0.05},
           "mechanisms": [{"id": "M0"}]}
    seeds = [1, 2, 3, 4, 5]
    rng = np.random.default_rng(9)
    table, store = {}, {}
    for s in seeds:
        base = 1.0 + 0.125 * s                  # dyadic, so constant differences stay exact

        def put(arm, e, value, status="ok"):
            table[("M0", s, arm, 64, e)] = ({"status": "ok", "mse": value} if status == "ok"
                                            else {"status": status, "error": {"type": "X"}})

        put("uniform", "TSR", base)
        put("uniform", "GaussBeta", base)
        put("uniform", "BMA", base - 0.2 + 0.01 * rng.normal())
        put("uniform", "GaussBetaRaw", base + 0.5)
        put("uniform", "BMA_LOO", base, "failed" if s == 3 else "ok")
        put("uniform", "PureRCT", base + 0.25)
        store[("M0", s)] = {"vfinal": {("uniform", 64, "centered"): 0.0,
                                       ("uniform", 64, "raw"): 0.7}, "acq_v": {}}

    def by_key(rows):
        return {(r["family"], r["alternative"]): r for r in rows}

    rows = by_key(vt.recompute_contrasts(cfg, table, seeds, store))
    gauss, bma = rows[("Q1", "GaussBeta@uniform")], rows[("Q1", "BMA@uniform")]
    assert gauss["status"] == "identical" and gauss["labels"] == {"identical"}
    assert gauss["p_holm"] == 1.0
    assert bma["status"] == "tested" and bma["labels"] == {"better"}
    assert bma["p_holm"] == pytest.approx(min(1.0, 2.0 * bma["test"]["p"]))
    raw, loo = rows[("S6", "GaussBetaRaw@uniform")], rows[("S6", "BMA_LOO@uniform")]
    assert raw["status"] == "unresolved" and raw["p_holm"] == 1.0
    assert loo["status"] == "untested" and loo["n_pairs"] == 4 and loo["adv"]["n"] == 5
    descriptive = rows[("S6_descriptive", "GaussBetaRaw@uniform")]
    assert descriptive["labels"] == {"descriptive"} and descriptive["p_holm"] is None
    assert rows[("Q2", "GaussBeta@rdesign_trust_gauss")]["status"] == "untested"
    # equal estimates with v-hat > 0 at a relevant fit are unresolved, not identical
    store[("M0", 2)]["vfinal"][("uniform", 64, "centered")] = 0.1
    rows = by_key(vt.recompute_contrasts(cfg, table, seeds, store))
    assert rows[("Q1", "GaussBeta@uniform")]["status"] == "unresolved"


def test_seed_rule_and_gate(tmp_path):
    cfg = {"seeds": {"main_start": 62000, "main_count": 64, "fallback_count": 32, "smoke": 62999,
                     "max_mean_smoke_mechanism_seconds": 1200},
           "mechanisms": [{"id": m} for m in ("M0", "M3", "M7", "PC")]}
    seconds = {"M0": 1000.0, "M3": 1300.0, "M7": 1100.0, "PC": 1500.0}
    decided = tmp_path / "decided"
    decided.mkdir()
    (decided / "seed_decision.json").write_text(json.dumps(
        {"status": "decided", "rule": "mean smoke unit seconds above 1200: 32 seeds",
         "smoke_unit_seconds": seconds, "mean_smoke_unit_seconds": 1225.0,
         "seeds": list(range(62000, 62032))}))
    smoke = vt.Smoke(seconds=seconds)
    checks = vt.Checks()
    assert vt.check_seeds(cfg, decided, smoke, "pass", checks) == list(range(62000, 62032))
    assert checks.ok, [c for c in checks.items if not c["pass"]]
    checks = vt.Checks()                                  # a decision despite a failed admission
    assert vt.check_seeds(cfg, decided, smoke, "fail", checks) is None
    assert not checks.ok
    blocked = tmp_path / "blocked"
    (blocked / "smoke").mkdir(parents=True)
    (blocked / "smoke" / "gate_blocked.json").write_text(json.dumps(
        {"status": "blocked", "smoke_failures": ["admission:fail"], "smoke_unit_seconds": seconds}))
    checks = vt.Checks()
    assert vt.check_seeds(cfg, blocked, smoke, "fail", checks) is None
    assert checks.ok, [c for c in checks.items if not c["pass"]]
    checks = vt.Checks()                                  # a smoke failure must be listed
    vt.check_seeds(cfg, blocked, vt.Smoke(seconds=seconds, failures=["M3:rdesign:trajectory"]),
                   "fail", checks)
    assert not checks.ok


# ----------------------------------------------------------------------------
# a whole synthetic run through main(): admission, L1, smoke, seeds, units, analysis
# ----------------------------------------------------------------------------

def sha(*arrays):
    """The records' digest written out: SHA-256 over each array's dtype string, shape string and
    C-order bytes."""
    h = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        h.update(str(array.dtype).encode() + str(array.shape).encode() + array.tobytes())
    return h.hexdigest()


def joint(c, r):
    """[candidate Y0, reference Y0, candidate Y1, reference Y1] from per-arm columns."""
    return np.concatenate([c[:, 0], r[:, 0], c[:, 1], r[:, 1]])


def joint_inputs(Xc, Xr):
    u = len(Xc) + len(Xr)
    return np.vstack([Xc, Xr, Xc, Xr]).astype(np.float64), np.repeat([0, 1], u)


def rel(pairs):
    """max |a - b| / max |b| over the arrays compared together."""
    a = np.concatenate([np.ravel(x) for x, _ in pairs]).astype(np.float64)
    b = np.concatenate([np.ravel(y) for _, y in pairs]).astype(np.float64)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def direct_loo(gp):
    """Leave-one-out log densities by conditioning on the other rows, in training order."""
    n, A, y = len(gp.target), gp.A, gp.target
    out = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        w = np.linalg.solve(A[np.ix_(keep, keep)], A[keep, i])
        out[i] = stats.norm(w @ y[keep], math.sqrt(A[i, i] - A[i, keep] @ w)).logpdf(y[i])
    return out


def gauss_update(gp, h, v, Xs, ts, m_star, h_star):
    """The Gaussian beta posterior as the harness forms it: TSR's mean and noisy covariance plus
    (beta_bar - 1) r and Var(beta) r r' (GPML eqs. 2.39-2.41), by plain solves."""
    A, eta = gp.A, gp.target
    Ks = vt.lcm_kernel(gp.cmgp, gp.X, gp.t, Xs, ts)
    Kss = vt.lcm_kernel(gp.cmgp, Xs, ts, Xs, ts)
    b, c = h @ np.linalg.solve(A, eta), h @ np.linalg.solve(A, h)
    r = h_star - Ks.T @ np.linalg.solve(A, h)
    beta_bar, var_beta = 1.0 + v * b / (1.0 + v * c), v / (1.0 + v * c)
    mean = m_star + Ks.T @ np.linalg.solve(A, eta) + (beta_bar - 1.0) * r
    cov = Kss - Ks.T @ np.linalg.solve(A, Ks) + np.diag(gp.noise[ts]) + var_beta * np.outer(r, r)
    return mean, cov


def mixture_direct(tsr, zero, sig, Xc, Xr, m_c, m_r, weights):
    """The fixed-weight mixture's joint mean and covariance from direct posteriors."""
    X, ts = joint_inputs(Xc, Xr)
    m_star, nothing = joint(m_c, m_r), np.zeros(len(tsr.target))
    parts = [direct_posterior(tsr, nothing, 0.0, X, ts, m_star, np.zeros(len(ts))),
             direct_posterior(zero, nothing, 0.0, X, ts, np.zeros(len(ts)), np.zeros(len(ts))),
             (m_star, np.diag(np.asarray(sig)[ts]))]
    mean = sum(w * mu for w, (mu, _) in zip(weights, parts))
    cov = sum(w * (C + np.outer(mu - mean, mu - mean)) for w, (mu, C) in zip(weights, parts))
    return mean, cov


def stream12(cfg, mech_index, d):
    """L1's four draws as the record page lists them."""
    design = cfg["design"]
    rng = np.random.default_rng(np.random.SeedSequence(cfg["seeds"]["smoke"],
                                                       spawn_key=(0x52445330, 12, mech_index)))
    outcomes = (rng.standard_normal((design["n_pool"], 2)) * 10).astype(np.float32)
    eval_X = rng.uniform(-2.0, 2.0, size=(design["n_eval"], d))
    eval_tau = rng.standard_normal(design["n_eval"])
    obs_y = (rng.standard_normal(design["n_obs"]) * 10).astype(np.float32)
    return outcomes, eval_X, eval_tau, obs_y


def collapse(record):
    """A CMGP record whose kernel has collapsed (signal variance 1e-14): every closed-form score
    of its model falls below the degenerate threshold 1e-8."""
    out = copy.deepcopy(record)
    for q in (0, 1):
        out[f"ICM{q}"]["rbf_variance"] = 1e-14
    return out


def model_scores(model, fit, world, stage1):
    """One acquisition model at one fit as the harness builds it (docs/RDESIGN_TRUST_RECORDS.md,
    Models): its blocks on every candidate and the reference units, and its closed-form per-arm
    scores. BMA's weights come from the fit records' log likelihoods and OffsetOnly's."""
    settings = vt.ADMISSION_SETTINGS
    train, tsr, zero, cand, tsr_rec, zero_rec = fit
    X_ref = world.reference_X.astype(np.float32).astype(np.float64)
    m_r = stage1.mu_reference.T
    Xc, m_c = world.pool_X[cand].astype(np.float64), stage1.m_pool_both(cand)
    tsr_blocks = vt.shift_means(vt.gp_blocks(tsr, Xc, X_ref), m_c, m_r)
    sig, ll = vt.offset_only(train.eta32, train.arms)
    if model == "tsr":
        blocks = tsr_blocks
    elif model == "zero_offset":
        blocks = vt.gp_blocks(zero, Xc, X_ref)
    elif model == "gauss":
        h = train.m - stage1.mbar
        trust = vt.gauss_trust(tsr, h)
        blocks = vt.gauss_blocks(tsr_blocks, tsr, h, m_c - stage1.mbar, m_r - stage1.mbar,
                                 trust["var_beta"], trust["beta_bar"])
    else:
        weights = (vt.evidence_weights([tsr_rec["log_likelihood"], zero_rec["log_likelihood"],
                                        ll]) if model == "bma" else settings["fixed_weights"])
        blocks = vt.mixture_blocks([tsr_blocks, vt.gp_blocks(zero, Xc, X_ref),
                                    vt.offset_blocks(m_c, m_r, sig)], weights)
    scores, _ = vt.closed_form_scores(blocks.var_y, blocks.cov_y_tau, blocks.var_tau)
    return blocks, scores[:, 0].copy(), scores[:, 1].copy()


def point_records(n, fit, world, stage1, arrays, pre, rng, raise_g1, purerct_shift):
    """The eight point checks at one full point, every field as the record page writes it: each
    digest that of the array it covers, each stored score the named model's."""
    settings = vt.ADMISSION_SETTINGS
    rtol, (n_p, n_u, n_t) = settings["rtol"], settings["g1_block"]
    train, tsr, zero, cand, tsr_rec, zero_rec = fit
    gpy = vt.stable_gpy_order(train.arms)
    X_ref = world.reference_X.astype(np.float32).astype(np.float64)
    m_r = stage1.mu_reference.T
    Xc = world.pool_X[cand].astype(np.float64)
    m_c = stage1.m_pool_both(cand)
    X, tx = joint_inputs(Xc, X_ref)
    zeros_n, zeros_x = np.zeros(len(train.y32)), np.zeros(len(tx))
    point = {}
    # R0's predictions: each CMGP's own predict (each output's noise, full covariance) on the
    # probe, candidate positions 0-31 then reference units 0-31 (here all 6 references); TSR's
    # is the residual CMGP's prediction of eta, without the offset. Mean (2 probe, 1).
    Xp, tp = joint_inputs(Xc[:32], X_ref[:32])
    zeros_p = np.zeros(len(tp))
    r0 = {}
    for kind, gp, rec in (("tsr", tsr, tsr_rec), ("zero_offset", zero, zero_rec)):
        mean, cov = direct_posterior(gp, zeros_n, 0.0, Xp, tp, zeros_p, zeros_p)
        for q, value in (("mean", mean.reshape(-1, 1)), ("cov", cov)):
            arrays[pre + f"R0_{kind}_first_{q}"] = value
            arrays[pre + f"R0_{kind}_second_{q}"] = value.copy()
        r0[kind] = {"first": copy.deepcopy(rec), "second": copy.deepcopy(rec),
                    "same_parameters": True, "same_log_likelihood": True,
                    "same_predictions": True, "pass": True}
    point["R0"] = dict(r0, **{"pass": True})
    # TSR's and the zero-offset CMGP's joint means and covariances on the full layout, whose
    # digests P0, G0, B0 and Z0 give
    mean_c = vt.gp_means(tsr, Xc) + m_c
    mean_r = vt.gp_means(tsr, X_ref) + m_r
    direct = joint(mean_c, mean_r)
    tsr_cov = direct_posterior(tsr, zeros_n, 0.0, X, tx, zeros_x, zeros_x)[1]
    zero_mean, zero_cov = direct_posterior(zero, zeros_n, 0.0, X, tx, zeros_x, zeros_x)
    tsr_sha = {"mean_sha256": sha(direct), "cov_sha256": sha(tsr_cov)}
    zero_sha = {"mean_sha256": sha(zero_mean), "cov_sha256": sha(zero_cov)}
    arrays[pre + "P0_mean_direct"] = direct
    arrays[pre + "P0_mean_predict_mus"] = direct * (1.0 + 1e-9)
    point["P0"] = {"cov_sha256_direct": tsr_sha["cov_sha256"],
                   "cov_sha256_predict_mus": tsr_sha["cov_sha256"], "covariance_bitwise": True,
                   "mean_max_relative_error": rel([(direct, arrays[pre + "P0_mean_predict_mus"])]),
                   "pass": True}
    scores = {model: model_scores(model, fit, world, stage1)[1:]
              for model in ("tsr", "zero_offset")}
    tau32 = rng.normal(size=8).astype(np.float32)
    arrays[pre + "G0_tau_tsr"] = tau32
    same = dict(tsr_sha, same_mean=True, same_cov=True, same_scores=True, same_tau=True,
                **{"pass": True})
    for name in ("tsr", "centered", "raw"):
        arrays[pre + f"G0_{name}_raw0"] = scores["tsr"][0].copy()
        arrays[pre + f"G0_{name}_raw1"] = scores["tsr"][1].copy()
        if name != "tsr":
            arrays[pre + f"G0_{name}_tau"] = tau32.astype(np.float64)
    point["G0"] = {"tsr": dict(tsr_sha), "centered": dict(same), "raw": dict(same), "pass": True}
    digests = {}
    for model, kind, digest in (("TSR", "tsr", tsr_sha), ("PureRCT", "zero_offset", zero_sha)):
        for q, value in zip(("raw0", "raw1"), scores[kind]):
            arrays[pre + f"B0_{model}_{q}"] = value.copy()
            arrays[pre + f"B0_{model}_model_{q}"] = value.copy()
        digests[model] = dict(digest, model_mean_sha256=digest["mean_sha256"],
                              model_cov_sha256=digest["cov_sha256"])
    digests["offset_plus_residual"] = {"rebuilt_sha256": tsr_sha["mean_sha256"],
                                       "tsr_mean_sha256": tsr_sha["mean_sha256"]}
    arrays[pre + "B0_OffsetOnly_raw0"] = np.zeros(len(cand))
    arrays[pre + "B0_OffsetOnly_raw1"] = np.zeros(len(cand))
    point["B0"] = {"TSR": True, "PureRCT": True, "OffsetOnly_zero_scores": True,
                   "tsr_mean_is_offset_plus_residual": True, "pass": True, "digests": digests}
    # G1: the harness's update against the direct posterior on G1's block and scoring rows
    P, U = np.arange(min(n_p, len(cand))), np.arange(min(n_u, len(X_ref)))
    arrays[pre + "G1_positions"], arrays[pre + "G1_reference_units"] = P, U
    Xs, ts = joint_inputs(Xc[P], X_ref[U])
    m_star = joint(m_c[P], m_r[U])
    n_tau = min(n_t, len(world.eval_X))
    Xe = world.eval_X[:n_tau].astype(np.float32).astype(np.float64)
    Xt, tt = np.vstack([Xe, Xe]), np.repeat([0, 1], n_tau)
    m_tau = np.concatenate([stage1.mu_eval[0, :n_tau], stage1.mu_eval[1, :n_tau]])
    g1, g2 = {}, {}
    for form, mbar in (("centered", stage1.mbar), ("raw", 0.0)):
        h = train.m - mbar
        arrays[pre + f"G1_h_train_{form}"] = h[gpy]
        b = float(h @ np.linalg.solve(tsr.A, tsr.target))
        c = float(h @ np.linalg.solve(tsr.A, h))
        v_hat = max(0.0, (b * b - c) / (c * c))
        for which, v in (("fixed", settings["fixed_v"]), ("vhat", v_hat)):
            if v == 0.0:
                g1[f"{form}_{which}"] = {"v": 0.0, "skipped": "v_hat = 0 (G0 covers it)"}
                continue
            mean, cov = gauss_update(tsr, h, v, Xs, ts, m_star, m_star - mbar)
            ind_mean, ind_cov = direct_posterior(tsr, h, v, Xs, ts, m_star, m_star - mbar)
            tau_all, _ = gauss_update(tsr, h, v, Xt, tt, m_tau, m_tau - mbar)
            ind_all, _ = direct_posterior(tsr, h, v, Xt, tt, m_tau, m_tau - mbar)
            tau, ind_tau = tau_all[n_tau:] - tau_all[:n_tau], ind_all[n_tau:] - ind_all[:n_tau]
            pre_g = pre + f"G1_{form}_{which}_"
            arrays[pre_g + "mean_block"], arrays[pre_g + "cov_block"] = mean, cov
            arrays[pre_g + "tau"] = tau
            errors = {"mean_relative_error": rel([(mean, ind_mean)]),
                      "cov_relative_error": rel([(cov, ind_cov)]),
                      "tau_relative_error": rel([(tau, ind_tau)])}
            g1[f"{form}_{which}"] = dict(errors, v=v, inconclusive=False,
                                         condition_number=float(np.linalg.cond(
                                             tsr.A + v * np.outer(h, h))),
                                         **{"pass": max(errors.values()) <= rtol})
        vs = sorted(set(settings["v_grid"]) | ({v_hat / 2, v_hat, 2 * v_hat} if v_hat else set()))
        grid = []
        for v in vs:
            A2 = tsr.A + v * np.outer(h, h)
            chol = float(stats.multivariate_normal(np.zeros(len(h)), A2).logpdf(tsr.target))
            closed = (tsr_rec["log_likelihood"] - 0.5 * math.log1p(v * c)
                      + 0.5 * v * b * b / (1.0 + v * c))
            grid.append({"v": v, "closed_form": closed, "cholesky": chol})
        gap = max(abs(g["closed_form"] - g["cholesky"]) / abs(g["cholesky"]) for g in grid)
        best = max(g["cholesky"] for g in grid) - grid[vs.index(v_hat)]["cholesky"]
        g2[form] = {"v_hat": v_hat, "grid": grid, "max_relative_gap": gap,
                    "best_minus_at_v_hat": best, "inconclusive": False,
                    "max_condition_number": max(float(np.linalg.cond(
                        tsr.A + v * np.outer(h, h))) for v in vs),
                    "pass": gap <= settings["g2_rtol"] and best <= settings["g2_slack"]}
    point["G1"] = ({"pass": False, "error": {"type": "LinAlgError", "message": "synthetic",
                                             "traceback": ""}}
                   if raise_g1 else dict(g1, inconclusive=False, **{"pass": True}))
    point["G2"] = dict(g2, inconclusive=False,
                       **{"pass": all(g2[form]["pass"] for form in ("centered", "raw"))})
    b1 = {"eta_regenerated": True}
    for comp, gp, rec in (("TSR", tsr, tsr_rec), ("PureRCT", zero, zero_rec)):
        independent = float(stats.multivariate_normal(np.zeros(len(gp.target)), gp.A)
                            .logpdf(gp.target))
        part = {"gpy": rec["log_likelihood"], "independent": independent,
                "relative_error": abs(rec["log_likelihood"] - independent) / abs(independent),
                "condition_number": float(np.linalg.cond(gp.A)), "inconclusive": False}
        if n == 64:
            stored = direct_loo(gp)[gpy]
            arrays[pre + f"B1_loo_{comp}"] = stored
            part["loo_relative_error"] = rel([(stored, gp.loo()[gpy])])
        part["pass"] = all(part[k] <= rtol for k in ("relative_error", "loo_relative_error")
                           if k in part)
        b1[comp] = part
    eta = train.eta32.astype(np.float64)
    noise = [min(max(float(np.mean(eta[train.arms == a] ** 2)), 1e-6), 1e2) for a in (0, 1)]
    ll = float(np.sum(stats.norm(0.0, np.sqrt(np.asarray(noise)[train.arms])).logpdf(eta)))
    sig, ll_h = vt.offset_only(train.eta32, train.arms)
    b1["OffsetOnly"] = {"noise_harness": sig, "noise_independent": noise,
                        "log_likelihood_harness": ll_h, "log_likelihood_independent": ll,
                        "pass": True}
    point["B1"] = dict(b1, inconclusive=False,
                       **{"pass": b1["TSR"]["pass"] and b1["PureRCT"]["pass"]})
    # Z0: the authors' PureRCT CMGP on the same rows (its noise scaled by 1 + purerct_shift)
    hyper = {k: v for k, v in zero_rec.items() if k.startswith("ICM") or k == "noise_variance"}
    hyper = copy.deepcopy(hyper)
    hyper["noise_variance"] = [x * (1.0 + purerct_shift) for x in hyper["noise_variance"]]
    pr_rec, purerct = fit_record(hyper, train, "zero_offset")
    full = {"zero_offset": (zero_mean, zero_cov),
            "purerct": direct_posterior(purerct, zeros_n, 0.0, X, tx, zeros_x, zeros_x)}
    block = np.concatenate([P, len(cand) + U])
    block = np.concatenate([block, len(cand) + len(X_ref) + block])
    for w, (mean, cov) in full.items():
        arrays[pre + f"Z0_{w}_mean"] = mean
        arrays[pre + f"Z0_{w}_cov_block"] = cov[np.ix_(block, block)]
    z0 = {"zero_offset": copy.deepcopy(zero_rec), "purerct": pr_rec,
          "zero_offset_cov_sha256": zero_sha["cov_sha256"],
          "purerct_cov_sha256": sha(full["purerct"][1]),
          "mean_relative_error": rel([(full["zero_offset"][0], full["purerct"][0])]),
          "cov_relative_error": rel([(full["zero_offset"][1], full["purerct"][1])])}
    z0["pass"] = max(z0["mean_relative_error"], z0["cov_relative_error"]) <= settings["z0_rtol"]
    point["Z0"] = z0
    return point


def score_records(n_fit, model, fit, blocks, raw0, raw1, world, stage1, arrays, m, mech_index,
                  cfg):
    """One non-degenerate score-check attempt from a model's blocks and closed-form scores: its
    checked candidates, O1 and, for mix_fixed, B2 against direct posteriors."""
    settings = vt.ADMISSION_SETTINGS
    rtol = settings["rtol"]
    train, tsr, zero, cand, _, _ = fit
    X_ref = world.reference_X.astype(np.float32).astype(np.float64)
    m_r = stage1.mu_reference.T
    sig, _ = vt.offset_only(train.eta32, train.arms)
    top = np.lexsort((world.rank[cand], -np.maximum(raw0, raw1).astype(np.float32)))[:16]
    rng = np.random.default_rng(np.random.SeedSequence(
        cfg["seeds"]["smoke"], spawn_key=(0x52445330, 11, mech_index, n_fit,
                                          settings["models"].index(model))))
    rest = np.setdiff1d(np.arange(len(cand)), top)
    positions = np.sort(np.concatenate([top, rng.choice(rest, size=min(48, len(rest)),
                                                        replace=False)]))
    infix = f"{m}_O1_{model}_n{n_fit}_"
    stored = {"var_y": blocks.var_y[positions], "cov_y_tau": blocks.cov_y_tau[positions],
              "var_tau": blocks.var_tau}
    arrays.update({infix + "raw0": raw0, infix + "raw1": raw1, infix + "positions": positions,
                   **{infix + k: v for k, v in stored.items()}})
    expected = vt.oracle_scores(stored["var_y"], stored["cov_y_tau"], stored["var_tau"])
    actual = np.column_stack([raw0[positions], raw1[positions]])
    bound = rtol * float(np.max(np.abs(expected)))
    error = float(np.max(np.abs(actual - expected)))
    agree = bool(np.all(((expected[:, 1] > expected[:, 0]) == (actual[:, 1] > actual[:, 0]))
                        | (np.abs(expected[:, 0] - expected[:, 1]) <= bound)))
    attempt = {"model": model, "n": n_fit, "largest_score": float(max(raw0.max(), raw1.max())),
               "degenerate": False,
               "O1": {"max_abs_error": error, "bound": bound, "arm_agreement": agree,
                      "pass": error <= bound and agree}}
    if model == "mix_fixed":
        rows = cand[positions]
        arrays[f"{m}_B2_mix_fixed_n{n_fit}_mean_block"] = joint(blocks.mean_c[positions],
                                                                 blocks.mean_r)
        mean, cov = mixture_direct(tsr, zero, sig, world.pool_X[rows].astype(np.float64), X_ref,
                                   stage1.m_pool_both(rows), m_r, settings["fixed_weights"])
        var_y, cov_y_tau, var_tau = vt.blocks_from_covariance(cov, len(rows))
        oracle = vt.oracle_scores(var_y, cov_y_tau, var_tau)
        errors = {"mean_relative_error": rel([(arrays[f"{m}_B2_mix_fixed_n{n_fit}_mean_block"],
                                               mean)]),
                  "cov_relative_error": rel([(stored["var_y"], var_y),
                                             (stored["cov_y_tau"], cov_y_tau),
                                             (stored["var_tau"], var_tau)]),
                  "score_relative_error": rel([(actual, oracle)])}
        attempt["B2"] = dict(errors, inconclusive=False,
                             condition_number=max(float(np.linalg.cond(tsr.A)),
                                                  float(np.linalg.cond(zero.A))),
                             **{"pass": max(errors.values()) <= rtol})
    return attempt


def admission_records(cfg, world, stage1_arrays, identity, raise_g1=False, g2_shift=0.0,
                      purerct_shift=0.0, collapsed=(32,), swap=None):
    """admission.json, arrays.npz and l1.npz of mechanism M0 at the smoke seed, every field as
    docs/RDESIGN_TRUST_RECORDS.md writes it. The zero-offset CMGP's kernel collapses at the
    fits in `collapsed` (collapse), so its model is honestly degenerate there: by default at
    n = 32, and its score check moves to the later fit n = 48; with (32, 48) it stays
    degenerate and the check is inconclusive. Honest failures: raise_g1, G1 raised at n = 32;
    g2_shift, the n = 64 TSR fit's GPy log likelihood off by that relative amount (G2 fails
    there); purerct_shift, the authors' PureRCT noise variances scaled by 1 + shift (Z0 fails).
    A deviation: swap = (model, n, other) stores the scores and blocks of `other` as the
    attempt of `model` at fit n."""
    design, m, mech_index = cfg["design"], "M0", 0
    settings = vt.ADMISSION_SETTINGS
    rng = np.random.default_rng(5)
    arrays = NpzLike({f"{m}_{k}": v for k, v in stage1_arrays.items() if k != "stage1_tau_eval"})
    stage1 = vt.stage1_from(arrays, f"{m}_")
    hyper = hyperparameters()
    fits, gps = {}, {}
    for n in (32, 48, 64):
        rows = world.order[:n]
        arms = world.pool_arms[rows]
        cand = np.setdiff1d(np.arange(design["n_pool"]), rows)
        train = vt.training_set(world, stage1, rows, arms, world.outcome[arms, rows])
        tsr_rec, tsr = fit_record(hyper["tsr"], train, "tsr")
        if n == 64:
            tsr_rec["log_likelihood"] *= 1.0 + g2_shift
        zero_rec, zero = fit_record(collapse(hyper["zero_offset"]) if n in collapsed
                                    else hyper["zero_offset"], train, "zero_offset")
        fits[str(n)] = {"n": n, "rows": rows.tolist(), "arms": arms.tolist(),
                        "n_candidates": len(cand), "tsr": tsr_rec, "zero_offset": zero_rec,
                        "mbar": stage1.mbar}
        gps[n] = (train, tsr, zero, cand, tsr_rec, zero_rec)
        pre = f"{m}_n{n}_"
        arrays.update({pre + "train_rows": rows, pre + "train_arms": arms,
                       pre + "train_y": world.outcome[arms, rows], pre + "cand_rows": cand})
    points = {str(n): dict(fits[str(n)], **point_records(
        n, gps[n], world, stage1, arrays, f"{m}_n{n}_", rng, raise_g1 and n == 32,
        purerct_shift)) for n in (32, 64)}
    score_checks = {}
    for n in (32, 64):
        score_checks[str(n)] = {}
        for model in settings["models"]:
            attempts = []
            for n_fit in (n, *vt.LATER_FITS[n]):
                if n_fit not in gps:
                    break
                source = swap[2] if swap is not None and swap[:2] == (model, n_fit) else model
                blocks, raw0, raw1 = model_scores(source, gps[n_fit], world, stage1)
                largest = float(max(raw0.max(), raw1.max()))
                if largest < settings["degenerate_score"]:
                    arrays[f"{m}_O1_{model}_n{n_fit}_raw0"] = raw0
                    arrays[f"{m}_O1_{model}_n{n_fit}_raw1"] = raw1
                    attempts.append({"model": model, "n": n_fit, "largest_score": largest,
                                     "degenerate": True})
                    continue
                attempts.append(score_records(n_fit, model, gps[n_fit], blocks, raw0, raw1,
                                              world, stage1, arrays, m, mech_index, cfg))
                break
            score_checks[str(n)][model] = {"attempts": attempts,
                                           "conclusive": not attempts[-1]["degenerate"]}
    l1, arms_record = NpzLike(), {}
    pilot, size = design["pilot"], design["batch"]
    outcomes, eval_X, eval_tau, obs_y = stream12(cfg, mech_index, world.pool_X.shape[1])
    for arm in vt.ADAPTIVE:
        rows = world.order[:pilot].tolist()
        arms = world.pool_arms[world.order[:pilot]].tolist()
        for k in (1, 2):
            cand = np.setdiff1d(np.arange(design["n_pool"]), rows)
            s0, s1 = rng.random(len(cand)), rng.random(len(cand))
            chosen = vt.batch_from_scores(s0, s1, cand, world.rank, size)
            for which in ("real", "world"):
                l1[f"{m}_{arm}_{which}_s0_{k}"] = s0.copy()
                l1[f"{m}_{arm}_{which}_s1_{k}"] = s1.copy()
            rows += chosen["rows"].tolist()
            arms += chosen["arms"].tolist()
        for which in ("real", "world"):
            l1[f"{m}_{arm}_{which}_rows"] = np.asarray(rows)
            l1[f"{m}_{arm}_{which}_arms"] = np.asarray(arms)
        kept = outcomes.copy()
        kept[rows, arms] = world.outcome[arms, rows]
        arms_record[arm] = {"rows": True, "arms": True, "scores": True, "pass": True,
                            "world_inputs": {"outcomes_sha256": sha(kept),
                                             "eval_X_sha256": sha(eval_X),
                                             "eval_tau_sha256": sha(eval_tau),
                                             "obs_Y_sha256": sha(obs_y)
                                             if arm == "rdesign_zero_offset"
                                             else world.digests["obs_Y"]}}
    checks, labels = {}, []
    for n in (32, 64):
        for c in vt.POINT_CHECKS:
            checks[f"{c}@{n}"] = points[str(n)][c]["pass"]
        for model, check in score_checks[str(n)].items():
            if not check["conclusive"]:
                labels += [f"O1:{model}@{n}"] + ([f"B2@{n}"] if model == "mix_fixed" else [])
                continue
            last = check["attempts"][-1]
            checks[f"O1:{model}@{n}"] = last["O1"]["pass"]
            if model == "mix_fixed":
                checks[f"B2@{n}"] = last["B2"]["pass"] or last["B2"]["inconclusive"]
    passed = all(checks.values())
    record = {"schema": vt.ADMISSION_SCHEMA, "admission": "pass" if passed else "fail",
              "verdicts": {m: {"checks": checks, "inconclusive": sorted(labels),
                               "pass": passed}},
              "pc_inconclusive": [],
              "l1": {m: {"pass": True, "arms": arms_record,
                         "perturbation": {"outcomes_sha256": sha(outcomes),
                                          "eval_X_sha256": sha(eval_X),
                                          "eval_tau_sha256": sha(eval_tau),
                                          "obs_Y_sha256": sha(obs_y)}}},
              "mechanisms": {m: {"mechanism": m, "points": points, "fits": fits,
                                 "score_checks": score_checks, "data": {},
                                 "errors": [points["32"]["G1"]["error"]] if raise_g1 else []}},
              "settings": copy.deepcopy(settings), "seconds": 1.0,
              "identity": identity}
    return json.loads(json.dumps(record, allow_nan=False)), dict(arrays), dict(l1)


def smoke_record(cfg, world, identity):
    design = cfg["design"]
    full = design["pilot"] + design["batch"] * design["n_batches"]
    finals = [{"arm": arm, "budget": budget, "estimators": {
        e: {"status": "ok", "fit_seconds": 1.0, "predict_seconds": 0.5}
        for e in (vt.UNIFORM_ESTIMATORS if arm == "uniform" else vt.BASE_ESTIMATORS)}}
        for arm in vt.ARMS for budget in design["budgets"]]
    return {"schema": vt.UNIT_SCHEMA, "status": "complete", "smoke": True, "mechanism": "M0",
            "seed": world.seed, "mbar": None, "data": data_fields(cfg, world, smoke=True),
            "trajectories": {arm: {"status": "complete", "charges": full,
                                   "n_batches": 0 if arm == "uniform" else design["n_batches"]}
                             for arm in vt.ARMS},
            "finals": finals, "timing": {"unit_seconds": 100.0}, "identity": identity,
            "diagnostics": {"stage1_seconds": 3.0, "shared_pilot_seconds": 1.5,
                            "arm_seconds": {arm: 10.0 for arm in vt.ARMS},
                            "tabpfn": {"device": "cuda:0"}, "max_gpu_memory_bytes": 1 << 20}}


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else ""
    return str(value)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([[fmt(row.get(c)) for c in header] for row in rows])


def contrast_fields(row, holm_sealed):
    """One contrasts.csv row as the record page's field conventions fill it."""
    t, n = row["test"], row["test"]["n"]
    out = {k: row[k] for k in ("family", "alternative", "reference", "mechanism", "budget",
                               "n_expected", "n_pairs")}
    out["status"] = "holm_sealed" if holm_sealed else row["status"]
    out.update(mean_alternative=row["mean_alt"], mean_reference=row["mean_ref"],
               mean_diff=t["mean_diff"], sd_diff=t["sd"])
    if n and row["mean_ref"]:
        out["relative_diff"] = t["mean_diff"] / row["mean_ref"]
    if row["status"] == "tested":
        out.update(ci_low=t["ci"][0], ci_high=t["ci"][1], t=t["t"], df=t["df"], p_raw=t["p"])
    elif row["status"] in ("identical", "unresolved"):
        out.update(df=n - 1 if n else None, p_raw=1.0)
    else:
        out["p_raw"] = 1.0
        cc, adv = row["cc"], row.get("adv")
        if cc["p"] is not None:
            out.update(cc_n_pairs=row["n_pairs"], cc_mean_diff=cc["mean_diff"],
                       cc_ci_low=cc["ci"][0], cc_ci_high=cc["ci"][1], cc_p_raw=cc["p"])
        if adv is not None and adv["p"] is not None:
            out.update(adv_mean_diff=adv["mean_diff"], adv_ci_low=adv["ci"][0],
                       adv_ci_high=adv["ci"][1], adv_p_raw=adv["p"])
    if row["family"] == "S4":
        bound = t["ci_high_bonf"] if row["status"] != "untested" and n >= 2 else None
        margin = 0.10 * row["mean_ref"] if row["mean_ref"] is not None else None
        out.update(s4_ci_high_bonferroni=bound, s4_margin=margin,
                   s4_no_loss=bound is not None and bound < margin)
    if not holm_sealed:
        if row["family"] in vt.DESCRIPTIVE_FAMILIES:
            out["label"] = "descriptive"
        else:
            out.update(p_holm=row["p_holm"], label=sorted(row["labels"])[0])
    return out


def write_analysis(cfg, run, store, seeds):
    """The analysis files as docs/RDESIGN_TRUST_RECORDS.md lays them out (a stand-in analyzer)."""
    out, sealed_dir = run / "analysis", run / "analysis" / "sealed"
    sealed_active = cfg["v1"]["temperature_commit"] == ""
    table = vt.analysis_table(store)

    def write_split(name, header, rows, involved):
        sealed = [vt.is_sealed(r["mechanism"], involved(r), sealed_active) for r in rows]
        write_csv(out / name, header, [r for r, s in zip(rows, sealed) if not s])
        if sealed_active:
            write_csv(sealed_dir / name, header, [r for r, s in zip(rows, sealed) if s])

    scores = []
    for (m, seed, arm, budget, e), rec in table.items():
        row = {"mechanism": m, "seed": seed, "arm": arm, "budget": budget, "estimator": e,
               "status": rec["status"], "mse": rec.get("mse")}
        if e.startswith("GaussBeta"):
            row.update(v=rec["v"], beta_bar=rec["beta_bar"])
        if e.startswith("BMA"):
            row.update(zip(("w_tsr", "w_purerct", "w_offset_only"), rec["weights"]))
        scores.append(row)
    scores += [{"mechanism": m, "seed": seed, "arm": "", "budget": "", "estimator": "PureObs",
                "status": "ok", "mse": unit["pureobs"]} for (m, seed), unit in store.items()]
    write_split("scores.csv", vt.SCORE_COLUMNS, scores, lambda r: [r["arm"]])
    cells = []
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        groups = [(arm, e, budget, [table[(m, s, arm, budget, e)]["mse"] for s in seeds])
                  for arm in vt.ARMS
                  for e in (vt.UNIFORM_ESTIMATORS if arm == "uniform" else vt.BASE_ESTIMATORS)
                  for budget in cfg["design"]["budgets"]]
        groups.append(("", "PureObs", "", [store[(m, s)]["pureobs"] for s in seeds]))
        for arm, e, budget, values in groups:
            stats_ = vt.cell_stats(values)
            cells.append(dict(stats_, mechanism=m, arm=arm, estimator=e, budget=budget,
                              n_expected=len(seeds), n_ok=len(values), n_failed=0,
                              n_missing=0))
    write_split("cells.csv", vt.CELL_COLUMNS, cells, lambda r: [r["arm"]])
    rows = vt.recompute_contrasts(cfg, table, seeds, store)
    sealed = {r["family"] for r in rows if vt.is_sealed(r["mechanism"], r["arms"], sealed_active)}
    open_contrasts = [contrast_fields(r, r["family"] in sealed) for r in rows
                      if not vt.is_sealed(r["mechanism"], r["arms"], sealed_active)]
    write_csv(out / "contrasts.csv", vt.CONTRAST_COLUMNS, open_contrasts)
    if sealed_active:
        write_csv(sealed_dir / "contrasts.csv", vt.CONTRAST_COLUMNS,
                  [contrast_fields(r, False) for r in rows if r["family"] in sealed])
    flags = []
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        for arm in vt.ADAPTIVE:
            any_flat = sum(any(v[0] for (a, _), v in store[(m, s)]["flags"].items() if a == arm)
                           for s in seeds)
            for k in range(1, cfg["design"]["n_batches"] + 1):
                got = [store[(m, s)]["flags"][(arm, k)] for s in seeds]
                flags.append({"mechanism": m, "arm": arm, "k": k, "n_batches": len(got),
                              "flat": sum(x[0] for x in got), "exact_tie": sum(x[1] for x in got),
                              "single_arm": sum(x[2] for x in got),
                              "flat_only": sum(x[0] and not x[1] and not x[2] for x in got),
                              "n_seeds_with_flat_any": any_flat})
    write_csv(out / "batch_flags.csv", vt.FLAG_COLUMNS, flags)
    write_csv(out / "bias_regions.csv", vt.BIAS_COLUMNS,
              [dict(row, mechanism=m, seed=seed, arm=arm, k=k)
               for (m, seed), unit in store.items() for (arm, k), row in unit["bias"].items()])
    commit = cfg["v1"]["temperature_commit"]
    (out / "summary.json").write_text(json.dumps(
        {"admission": "pass", "seeds": seeds, "units_found": len(store), "sealed": sealed_active,
         "temperature_commit": commit, "label_counts": label_counts(open_contrasts)}))
    units = [(m["id"], s) for m in cfg["mechanisms"] for s in seeds]
    missing = [f"{m}:{s}" for m, s in units if (m, s) not in store]
    sealing = ("- **Sealed**: V1's R-Design temperature commit is not recorded. Adaptive-arm "
               "results on M0, M3 and M7 stay sealed; so do the labels of Q2, S1, S2, S3 and "
               "S5.\n" if sealed_active else f"- Not sealed: V1 temperature commit {commit}.\n")
    (out / "SUMMARY.md").write_text(
        "# R-Design trust addendum (synthetic)\n\nProtocol: docs/RDESIGN_TRUST.md.\n\n"
        "- Admission: **pass**.\n"
        f"- Seeds: {len(seeds)} ({seeds[0]}-{seeds[-1]}).\n"
        f"- Units found: {len(store)} of {len(units)}"
        + (f"; missing: {', '.join(missing)}.\n" if missing else ".\n") + sealing
        + "\n" + label_table(open_contrasts)
        + "\n## Contrasts\n\nThe rows of contrasts.csv, budget by budget.\n")
    if sealed_active:
        sealed_contrasts = [contrast_fields(r, False) for r in rows if r["family"] in sealed]
        (sealed_dir / "summary.json").write_text(json.dumps(
            {"sealed": True, "temperature_commit": "",
             "label_counts": label_counts(sealed_contrasts)}))
        (sealed_dir / "SUMMARY.md").write_text(
            "# R-Design trust addendum (synthetic): SEALED results\n\n"
            + label_table(sealed_contrasts) + "\n## Contrasts of the sealed families\n")


FAMILY_ORDER = ("Q1", "Q2", "S1", "S2", "S3", "S4", "S5", "S6", "S6_descriptive")


def label_counts(contrasts):
    """{family: {label, or status when the label is empty: count}} over contrasts.csv rows."""
    counts = {}
    for row in contrasts:
        word = row.get("label") or row["status"]
        counts.setdefault(row["family"], {}).setdefault(word, 0)
        counts[row["family"]][word] += 1
    return counts


def label_table(contrasts):
    """SUMMARY.md's label counts as the record page writes them: the labels sorted, one row per
    family that has rows, in the families' order, 0 where none."""
    counts = label_counts(contrasts)
    labels = sorted({word for c in counts.values() for word in c})
    lines = ["## Label counts by family", "", "| Family | " + " | ".join(labels) + " |",
             "|---|" + "---:|" * len(labels)]
    lines += [f"| {family} | " + " | ".join(str(counts[family].get(w, 0)) for w in labels) + " |"
              for family in FAMILY_ORDER if family in counts]
    return "\n".join(lines) + "\n"


def build_run(tmp_path, monkeypatch, **variant):
    """A whole synthetic run; `variant` passes honest admission failures to admission_records,
    and a failed admission blocks the gate."""
    cfg = tiny_cfg(n_pool=128, seeds=(62000, 62001))
    run = tmp_path / "run"
    config_path = tmp_path / "rdesign_trust.toml"
    config_path.write_text(to_toml(cfg))
    assert vt.tomllib.loads(config_path.read_text()) == cfg
    scripts = {name: vt.pins.sha256_file(vt.HERE / name) for name in vt.REQUIRED_SCRIPTS}
    identity = {"harness": {"config": vt.pins.sha256_file(config_path), **scripts},
                "code_id": CODE_ID,
                "upstream": {"commit": vt.pins.COMMIT, "files": vt.pins.SOURCE_SHA256,
                             "tar_sha256": vt.pins.TAR_SHA256},
                "tabpfn_cache": {"sha256": vt.pins.CHECKPOINT_SHA256},
                "versions": {"tabpfn": "6.0.5"}, "device": {"cuda_available": True}}
    worlds = {seed: synthetic_world(cfg, seed) for seed in (62999, 62000, 62001)}
    monkeypatch.setattr(vt, "make_world", lambda cfg_, mechanism, seed, icm: worlds[seed][0])
    monkeypatch.setattr(vt.pins, "verify_source", lambda *args, **kwargs: {})
    record, arrays, l1 = admission_records(cfg, *worlds[62999], identity, **variant)
    (run / "admission").mkdir(parents=True)
    (run / "admission" / "admission.json").write_text(json.dumps(record))
    np.savez(run / "admission" / "arrays.npz", **arrays)
    np.savez(run / "admission" / "l1.npz", **l1)
    smoke = run / "smoke" / "units" / "M0"
    smoke.mkdir(parents=True)
    (smoke / "seed-62999.json").write_text(json.dumps(smoke_record(cfg, worlds[62999][0],
                                                                   identity)))
    seconds = {"M0": 100.0}
    if record["admission"] != "pass":
        (run / "smoke" / "gate_blocked.json").write_text(json.dumps(
            {"status": "blocked", "smoke_failures": ["admission:fail"],
             "smoke_unit_seconds": seconds}))
        return config_path, run
    (run / "seed_decision.json").write_text(json.dumps(
        {"status": "decided", "rule": "mean smoke unit seconds at most 1200: all seeds",
         "smoke_unit_seconds": seconds, "mean_smoke_unit_seconds": 100.0,
         "seeds": [62000, 62001]}))
    store = {}
    for seed in (62000, 62001):
        unit, unit_arrays = unit_records(cfg, *worlds[seed], identity)
        folder = run / "units" / "M0"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / f"seed-{seed}.npz", **unit_arrays)
        (folder / f"seed-{seed}.json").write_text(json.dumps(unit))
        vt.check_unit(cfg, run, cfg["mechanisms"][0], 0, seed, None, vt.Checks(), store)
    write_analysis(cfg, run, store, [62000, 62001])
    return config_path, run


def run_main(config_path, run):
    code = vt.main(["--config", str(config_path), "--run", str(run), "--upstream", str(run),
                    "--upstream-tar", str(run / "upstream.tar"), "--code-id", CODE_ID])
    report = json.loads((run / "analysis" / "verification.json").read_text())
    return code, report, {c["check"] for c in report["failed"]}


def failures(config_path, run):
    """{failed check: its details joined into one text} of one run of main()."""
    report = run_main(config_path, run)[1]
    return {c["check"]: json.dumps(c["detail"]) for c in report["failed"]}


def test_synthetic_run_passes_every_check_kind_and_catches_tampering(tmp_path, monkeypatch):
    config_path, run = build_run(tmp_path, monkeypatch)
    code, report, failed = run_main(config_path, run)
    assert code == 0 and report["pass"] and not failed, report["failed"][:3]
    assert report["n_inconclusive"] == 0, report["inconclusive"][:3]
    assert set(report["passed_by_kind"]) == {"binding", "data", "trajectory", "trust", "estimate",
                                             "score", "analysis", "sealing", "smoke", "seeds",
                                             "admission", "l1"}
    assert report["admission_re_derived"]["admission"] == "pass"
    assert report["seeds"] == [62000, 62001] and report["units_checked"] == 2
    notes = {(e["check"], e["detail"].split(":")[0]) for e in report["not_re_derived"]}
    assert notes == {("l1: M0 re-derived from l1.npz and stream 12", "L1 M0")}
    assert (run / "analysis" / "sealed" / "verification.json").exists()

    def tampered(path, edit):
        original = path.read_bytes()
        edit(path)
        try:
            return failures(config_path, run)
        finally:
            path.write_bytes(original)

    def edit_json(change):
        def edit(path):
            record = json.loads(path.read_text())
            change(record)
            path.write_text(json.dumps(record))
        return edit

    admission = run / "admission" / "admission.json"

    def g0(record):
        record["mechanisms"]["M0"]["points"]["64"]["G0"]["raw"]["same_tau"] = False

    def g1_error(record):
        record["mechanisms"]["M0"]["points"]["32"]["G1"]["error"] = {"type": "X"}

    def l1_scores(record):
        record["l1"]["M0"]["arms"]["rdesign"]["scores"] = False

    def o1(record):
        attempt = record["mechanisms"]["M0"]["score_checks"]["32"]["zero_offset"]["attempts"][0]
        attempt["degenerate"] = False

    def point(record, n):
        return record["mechanisms"]["M0"]["points"][n]

    def r0_parameters(record):                  # the refit differs, yet the flags say "same"
        point(record, "32")["R0"]["tsr"]["second"]["ICM0"]["kappa"][0] *= 1.5

    def p0_digest(record):                      # digests differ, yet covariance_bitwise is true
        point(record, "64")["P0"]["cov_sha256_predict_mus"] = "f" * 64

    def z0_error(record):                       # equal digests need a covariance error of 0
        point(record, "64")["Z0"]["cov_relative_error"] = 1e-12

    def z0_record(record):                      # PureRCT's record is not the CMGP it compared
        point(record, "32")["Z0"]["purerct"]["noise_variance"][0] *= 1.0 + 1e-3

    def offset_only(record):                    # the separate code's sigma-hat is not the checker's
        point(record, "64")["B1"]["OffsetOnly"]["noise_independent"][0] *= 1.0 + 1e-6

    def world_inputs(record):                   # the perturbed world was built from other inputs
        arm = record["l1"]["M0"]["arms"]["rdesign_trust_gauss"]
        arm["world_inputs"]["eval_X_sha256"] = "0" * 64

    def perturbation(record):                   # not stream 12's draws
        record["l1"]["M0"]["perturbation"]["eval_tau_sha256"] = "0" * 64

    adm_name, l1_name = ("admission: M0 re-derived from arrays.npz",
                         "l1: M0 re-derived from l1.npz and stream 12")
    for change in (g0, g1_error, o1, r0_parameters, p0_digest, z0_error, z0_record, offset_only):
        assert adm_name in tampered(admission, edit_json(change)), change.__name__
    for change in (l1_scores, world_inputs, perturbation):
        assert l1_name in tampered(admission, edit_json(change)), change.__name__

    def edit_npz(change):
        def edit(path):
            with np.load(path) as data:
                arrays = {k: data[k] for k in data.files}
            change(arrays)
            np.savez(path, **arrays)
        return edit

    def perturbed_infix(arrays):
        for key in [k for k in arrays if "_world_" in k]:
            arrays[key.replace("_world_", "_perturbed_")] = arrays.pop(key)

    def perturbed_score(arrays):
        arrays["M0_rdesign_world_s0_2"] = np.nextafter(arrays["M0_rdesign_world_s0_2"], 2.0)

    def g1_tau(arrays):
        tau = arrays["M0_n64_G1_centered_fixed_tau"].copy()
        i = int(np.argmax(np.abs(tau)))
        tau[i] *= 1.0 + 5e-8
        arrays["M0_n64_G1_centered_fixed_tau"] = tau

    def r0_prediction(arrays):                  # the refit's prediction differs in one ulp
        value = arrays["M0_n64_R0_zero_offset_second_mean"].copy()
        value[0] = np.nextafter(value[0], np.inf)
        arrays["M0_n64_R0_zero_offset_second_mean"] = value

    def z0_mean(arrays):                        # PureRCT's stored mean is not its CMGP's
        value = arrays["M0_n32_Z0_purerct_mean"].copy()
        value[3] *= 1.0 + 1e-7
        arrays["M0_n32_Z0_purerct_mean"] = value

    def z0_block(arrays):                       # the zero-offset block is not its CMGP's
        value = arrays["M0_n64_Z0_zero_offset_cov_block"].copy()
        value[1, 1] *= 1.0 + 1e-7
        arrays["M0_n64_Z0_zero_offset_cov_block"] = value

    arrays_path = run / "admission" / "arrays.npz"
    for change in (g1_tau, r0_prediction, z0_mean, z0_block):
        assert adm_name in tampered(arrays_path, edit_npz(change)), change.__name__

    l1_path = run / "admission" / "l1.npz"
    assert "l1: l1.npz names the perturbed world `world`" in tampered(
        l1_path, edit_npz(perturbed_infix))
    assert l1_name in tampered(l1_path, edit_npz(perturbed_score))

    # Finding 3: made-up degenerate scores at the later fit n = 48, where the zero-offset CMGP
    # rebuilt from its record is not degenerate, cannot turn O1:zero_offset@32 into an
    # inconclusive label (the honest case: test_an_honestly_degenerate_model_stays_inconclusive).
    def degenerate_throughout(arrays):
        for arm in (0, 1):
            key = f"M0_O1_zero_offset_n48_raw{arm}"
            arrays[key] = np.full(arrays[key].shape, 1e-9)
        for k in ("positions", "var_y", "cov_y_tau", "var_tau"):
            arrays.pop(f"M0_O1_zero_offset_n48_{k}")

    def labelled(record):
        check = record["mechanisms"]["M0"]["score_checks"]["32"]["zero_offset"]
        assert [a["n"] for a in check["attempts"]] == [32, 48]
        check["attempts"][1] = {"model": "zero_offset", "n": 48, "largest_score": 1e-9,
                                "degenerate": True}
        check["conclusive"] = False
        del record["verdicts"]["M0"]["checks"]["O1:zero_offset@32"]
        record["verdicts"]["M0"]["inconclusive"] = ["O1:zero_offset@32"]

    originals = {p: p.read_bytes() for p in (arrays_path, admission)}
    edit_npz(degenerate_throughout)(arrays_path)
    edit_json(labelled)(admission)
    try:
        found = failures(config_path, run)
    finally:
        for p, data in originals.items():
            p.write_bytes(data)
    assert set(found) == {adm_name}, found
    assert "zero_offset@48: stored scores are not the model's rebuilt" in found[adm_name]
    assert "degenerate True from the stored scores" in found[adm_name]

    # Finding 3: B0's model scores must be the TSR model's, not any equal pair of arrays
    def b0_random(arrays):
        rng = np.random.default_rng(3)
        for arm in (0, 1):
            value = rng.random(arrays[f"M0_n64_B0_TSR_raw{arm}"].shape)
            arrays[f"M0_n64_B0_TSR_raw{arm}"] = value
            arrays[f"M0_n64_B0_TSR_model_raw{arm}"] = value.copy()

    found = tampered(arrays_path, edit_npz(b0_random))
    assert set(found) == {adm_name}, found
    assert "point 64: B0_TSR_model_raw0 is not bitwise O1_tsr_n64_raw0" in found[adm_name]

    # Finding 3: a later fit's log likelihood is the Cholesky value of its CMGP record
    def later_loglik(record):
        record["mechanisms"]["M0"]["fits"]["48"]["tsr"]["log_likelihood"] *= 1.0 + 1e-6

    found = tampered(admission, edit_json(later_loglik))
    assert set(found) == {adm_name} and "fit n=48 tsr: log likelihood" in found[adm_name]

    # Finding 6: digests are computed from the stored arrays they cover; placeholders that
    # merely equal each other fail
    def placeholder_digests(record):
        g0 = point(record, "64")["G0"]
        for part in (g0["tsr"], g0["centered"], g0["raw"]):
            part["mean_sha256"] = "a" * 64
        b0 = point(record, "32")["B0"]["digests"]["PureRCT"]
        b0["mean_sha256"] = b0["model_mean_sha256"] = "c" * 64

    found = tampered(admission, edit_json(placeholder_digests))
    assert set(found) == {adm_name}, found
    assert "point 64: TSR's joint mean differs across" in found[adm_name]
    assert "point 32: the zero-offset CMGP's joint mean differs across" in found[adm_name]

    # Finding 7: empty arrays satisfy no bitwise or all-zero criterion
    def emptied(*patterns):
        def change(arrays):
            for key in [k for k in arrays if any(p in k for p in patterns)]:
                arrays[key] = np.zeros((0,) * arrays[key].ndim, dtype=arrays[key].dtype)
        return change

    for patterns, message in ((("M0_n32_R0_",), "R0@32 tsr: predictions of dtypes and shapes"),
                              (("M0_n64_G0_tau", "M0_n64_G0_centered_tau", "M0_n64_G0_raw_tau"),
                               "G0@64 centered: {"),
                              (("M0_n32_B0_",), "B0@32 OffsetOnly: {")):
        found = tampered(arrays_path, edit_npz(emptied(*patterns)))
        assert adm_name in found and message in found[adm_name], (patterns, found)

    # Finding 8: world_inputs.outcomes_sha256 is the replacement array the perturbed oracle
    # serves (the real trajectory's revealed pairs restored), not the raw stream-12 draw
    def raw_draw(record):
        l1 = record["l1"]["M0"]
        for arm in l1["arms"].values():
            arm["world_inputs"]["outcomes_sha256"] = l1["perturbation"]["outcomes_sha256"]

    found = tampered(admission, edit_json(raw_draw))
    assert set(found) == {l1_name} and "outcomes_sha256" in found[l1_name], found

    def contrast(path):
        lines = path.read_text().splitlines()
        header = lines[0].split(",")
        cells = lines[1].split(",")
        cells[header.index("p_holm")] = "0.5"
        path.write_text("\n".join([lines[0], ",".join(cells)] + lines[2:]) + "\n")

    def leak(path):
        sealed = (run / "analysis" / "sealed" / "scores.csv").read_text().splitlines()[1]
        path.write_text(path.read_text() + sealed + "\n")

    analysis = run / "analysis"
    assert "analysis: contrasts.csv re-derived (tests, Holm, labels, S4)" in tampered(
        analysis / "contrasts.csv", contrast)
    leaked = tampered(analysis / "scores.csv", leak)
    assert {"analysis: scores.csv re-derived",
            "sealing: no sealed result in an open file"} <= leaked.keys()


def test_synthetic_run_with_an_honest_admission_failure_passes(tmp_path, monkeypatch):
    # G1 raised at n = 32; G2 fails at n = 64 (GPy's log likelihood off by relative 3e-9, so the
    # closed form misses the Cholesky value); Z0 fails at both points (the authors' PureRCT noise
    # off by relative 2e-9, which moves the predictions by more than z0_rtol = 1e-10 but less
    # than rtol = 1e-8). The record states all three honestly and the gate is blocked.
    config_path, run = build_run(tmp_path, monkeypatch, raise_g1=True, g2_shift=3e-9,
                                 purerct_shift=2e-9)
    code, report, failed = run_main(config_path, run)
    assert code == 0 and report["pass"] and not failed, report["failed"][:3]
    assert report["n_inconclusive"] == 0, report["inconclusive"][:3]
    assert report["admission_re_derived"]["admission"] == "fail"
    assert report["seeds"] is None and report["units_checked"] == 0
    # every stored array is still the model it names: no mismatch hides behind the failures
    notes = {(e["check"], e["detail"].split(":")[0]) for e in report["not_re_derived"]}
    assert notes == {("l1: M0 re-derived from l1.npz and stream 12", "L1 M0")}
    admission = run / "admission" / "admission.json"
    honest = json.loads(admission.read_text())
    checks = honest["verdicts"]["M0"]["checks"]
    assert {k for k, v in checks.items() if not v} == {"G1@32", "G2@64", "Z0@32", "Z0@64"}
    z0 = honest["mechanisms"]["M0"]["points"]["32"]["Z0"]
    assert 1e-10 < max(z0["mean_relative_error"], z0["cov_relative_error"]) < 1e-8

    def point(record, n):
        return record["mechanisms"]["M0"]["points"][n]

    def failed_check(record, n, check):
        point(record, n)[check]["pass"] = False
        record["verdicts"]["M0"]["checks"][f"{check}@{n}"] = False

    def r0_refit_differs(record):            # the refit's kappa differs and the flags say so
        r0 = point(record, "64")["R0"]["tsr"]
        r0["second"]["ICM1"]["kappa"][1] *= 1.5
        r0.update(same_parameters=False, **{"pass": False})
        failed_check(record, "64", "R0")

    def p0_digests_differ(record):           # the covariances differ and the flag says so
        point(record, "32")["P0"].update(cov_sha256_predict_mus="f" * 64,
                                         covariance_bitwise=False)
        failed_check(record, "32", "P0")

    def offset_only_differs(record):         # the harness's sigma-hat misses the separate code's
        offset = point(record, "32")["B1"]["OffsetOnly"]
        offset["noise_harness"][1] *= 1.0 + 1e-6
        offset["pass"] = False
        failed_check(record, "32", "B1")

    def g2_grid(record):                     # one stored Cholesky value is not the checker's;
        part = point(record, "32")["G2"]["raw"]   # the gap, best and passes follow the record
        part["grid"][2]["cholesky"] *= 1.0 + 1e-6
        grid = part["grid"]
        at = [g["v"] for g in grid].index(part["v_hat"])
        part["max_relative_gap"] = max(abs(g["closed_form"] - g["cholesky"]) / abs(g["cholesky"])
                                       for g in grid)
        part["best_minus_at_v_hat"] = max(g["cholesky"] for g in grid) - grid[at]["cholesky"]
        part["pass"] = False
        failed_check(record, "32", "G2")

    def g2_hidden(record):                   # the honest G2 failure hidden: closed forms set to
        for form in ("centered", "raw"):     # the Cholesky values, so the gap is 0
            part = point(record, "64")["G2"][form]
            for g in part["grid"]:
                g["closed_form"] = g["cholesky"]
            part.update(max_relative_gap=0.0, **{"pass": part["best_minus_at_v_hat"] <= 1e-9})
        point(record, "64")["G2"]["pass"] = True
        record["verdicts"]["M0"]["checks"]["G2@64"] = True

    def z0_error(record):                    # not the error of the two CMGPs' covariances
        point(record, "64")["Z0"]["cov_relative_error"] *= 0.5

    def world_inputs(record):                # the perturbed world was built from other outcomes
        record["l1"]["M0"]["arms"]["rdesign_trust_bma"]["world_inputs"]["outcomes_sha256"] = \
            "0" * 64

    def run_with(*changes):
        record = copy.deepcopy(honest)
        for change in changes:
            change(record)
        admission.write_text(json.dumps(record))
        try:
            return run_main(config_path, run)[2]
        finally:
            admission.write_text(json.dumps(honest))

    assert not run_with(r0_refit_differs, p0_digests_differ, offset_only_differs)

    # Finding 4: the zero-offset CMGP's predictions stored as PureRCT's, its covariance digest
    # copied and both errors claimed 0, so Z0 passes at 32 (where nothing else fails). Each
    # stored side must be its own CMGP record's prediction within z0_rtol's precision, and the
    # verdict comes from the two rebuilt CMGPs.
    arrays_path = run / "admission" / "arrays.npz"
    arrays_original = arrays_path.read_bytes()

    def z0_copied(record):
        z0 = point(record, "32")["Z0"]
        z0.update(purerct_cov_sha256=z0["zero_offset_cov_sha256"], mean_relative_error=0.0,
                  cov_relative_error=0.0, **{"pass": True})
        record["verdicts"]["M0"]["checks"]["Z0@32"] = True

    with np.load(arrays_path) as data:
        stored = {k: data[k] for k in data.files}
    for q in ("mean", "cov_block"):
        stored[f"M0_n32_Z0_purerct_{q}"] = stored[f"M0_n32_Z0_zero_offset_{q}"].copy()
    np.savez(arrays_path, **stored)
    try:
        record = copy.deepcopy(honest)
        z0_copied(record)
        admission.write_text(json.dumps(record))
        found = failures(config_path, run)
    finally:
        arrays_path.write_bytes(arrays_original)
        admission.write_text(json.dumps(honest))
    assert "admission: M0 re-derived from arrays.npz" in found, found
    assert "Z0@32: recorded pass, but the stored predictions of ['purerct" in \
        found["admission: M0 re-derived from arrays.npz"]
    adm_name, l1_name = ("admission: M0 re-derived from arrays.npz",
                         "l1: M0 re-derived from l1.npz and stream 12")
    for change in (g2_grid, g2_hidden, z0_error):
        assert adm_name in run_with(change), change.__name__
    assert l1_name in run_with(world_inputs)

    # a sentinel raised in the zero-offset arm's perturbed world: L1 fails there, as recorded,
    # and l1.npz keeps only the real world's rows and arms of that arm
    def perturbed_raised(record):
        l1 = record["l1"]["M0"]
        l1["arms"]["rdesign_zero_offset"] = {
            "pass": False, "world_inputs": l1["arms"]["rdesign_zero_offset"]["world_inputs"],
            "error": {"world": "perturbed", "type": "AttributeError",
                      "message": "the Stage-1 sentinel was read", "traceback": ""}}
        l1["pass"] = False

    l1_path = run / "admission" / "l1.npz"
    l1_original = l1_path.read_bytes()

    def l1_kept(*kept):
        with np.load(l1_path) as data:
            arrays = {k: data[k] for k in data.files}
        pre = "M0_rdesign_zero_offset_"
        for k in [k for k in arrays if k.startswith(pre)]:
            if k[len(pre):] not in kept:
                del arrays[k]
        np.savez(l1_path, **arrays)

    try:
        l1_kept("real_rows", "real_arms")
        assert not run_with(perturbed_raised)
        l1_path.write_bytes(l1_original)
        l1_kept("real_rows", "real_arms", "real_s0_1", "real_s1_1")
        assert l1_name in run_with(perturbed_raised)
    finally:
        l1_path.write_bytes(l1_original)


# ----------------------------------------------------------------------------
# conditioning labels, thresholds, error lists, sealing and summaries
# ----------------------------------------------------------------------------

def test_conditioning_labels_follow_the_rebuilt_matrices():
    def label(part, kappa):
        f = vt.Findings()
        out = vt.condition_label(part, kappa, f, "G1@64 centered_fixed")
        return out, len(f.failed)

    conclusive, inconclusive = {"inconclusive": False}, {"inconclusive": True}
    assert label(dict(conclusive, condition_number=1e9), 1e9) == (True, 2)
    assert label(dict(inconclusive, condition_number=5e4), 1e5) == (False, 3)
    assert label(dict(conclusive, condition_number=10.0), 9.15e9) == (True, 2)
    assert label(dict(inconclusive, condition_number=None), math.inf) == (True, 0)  # null
    # Finding 2: the label is the checker's own (kappa > 1e6), and a recorded number agrees
    # with the rebuilt one within relative 1e-6. At M3 or M7 a failed part labelled
    # inconclusive at 1.1e6 against a rebuilt 6e5 stays conclusive (and its failure counts);
    # at PC a rebuilt 1.5e6 recorded as 9e5 and conclusive is inconclusive.
    assert label(dict(inconclusive, condition_number=1.1e6), 6e5) == (False, 2)
    assert label(dict(conclusive, condition_number=9e5), 1.5e6) == (True, 2)
    assert label(dict(inconclusive, condition_number=1.2e6), 1.5e6) == (True, 1)
    assert label(dict(conclusive, condition_number=9e5), 2.5e6) == (True, 2)
    assert label(dict(conclusive, condition_number=1e5 * (1 + 5e-7)), 1e5) == (False, 0)
    assert label(dict(conclusive, condition_number=1e5 * (1 + 2e-6)), 1e5) == (False, 1)
    assert vt.conditions_agree(2e11, 7e13) and not vt.conditions_agree(2e10, 7e13)
    # Only within float64's tolerance of the limit itself does the recorded label stand.
    assert label(dict(inconclusive, condition_number=1e6 + 0.6), 1e6 + 0.2) == (True, 0)
    assert label(dict(conclusive, condition_number=1e6 - 0.3), 1e6 + 0.2) == (False, 0)
    assert label(dict(conclusive, condition_number=1e6 + 2.5), 1e6 + 2.0)[1] == 2
    assert vt.condition_tolerance(1e6, 1e3) > vt.CONDITION_RTOL == vt.condition_tolerance(1e3)
    assert label(dict(conclusive, condition_number=3e11), 1e12)[1] == 2   # own number says no
    assert label(dict(conclusive), 40.0) == (False, 1)                    # no condition number
    assert label({"inconclusive": "no", "condition_number": 40.0}, 40.0)[1] == 2
    assert label(dict(conclusive, max_condition_number=40.0), 40.0)[1] == 1   # wrong key
    f = vt.Findings()
    assert vt.condition_label(dict(conclusive, max_condition_number=40.0), 40.0, f, "G2@32 raw",
                              key="max_condition_number") is False and not f.failed

    def judge(c, rec, mine):
        f = vt.Findings()
        vt.judge_point_check(c, 64, rec, mine, f)
        return f

    assert judge("R0", {"pass": False, "inconclusive": True}, vt.Rederived(False)).failed
    assert not judge("R0", {"pass": False}, vt.Rederived(False)).failed
    assert judge("R0", {"pass": True}, vt.Rederived(False)).failed
    f = judge("G1", {"pass": True, "inconclusive": True}, vt.Rederived(True, True))
    assert not f.failed and not f.unsure
    assert judge("G1", {"pass": True, "inconclusive": False}, vt.Rederived(True, True)).failed
    assert judge("G1", {"pass": True}, vt.Rederived(True)).failed       # label missing
    f = judge("G2", {"pass": True, "inconclusive": False}, vt.Rederived(None))
    assert not f.failed and f.unsure                                    # borderline, listed
    error = {"type": "LinAlgError", "message": "x", "traceback": ""}
    assert not judge("B1", {"pass": False, "error": error}, None).failed
    assert judge("B1", {"pass": True, "error": error}, None).failed     # an error must fail
    assert judge("B1", {"pass": False, "inconclusive": True, "error": error}, None).failed


def test_exact_thresholds_for_stored_arrays_and_a_kappa_band_for_recomputations():
    direct = np.linspace(1.0, 2.0, 7)
    assert vt.array_verdict(direct, direct * (1.0 + 0.5e-6), 1e-6) is True
    assert vt.array_verdict(direct, direct * (1.0 + 1.5e-6), 1e-6) is False   # P0 at 1.5e-6
    assert vt.threshold(1.8e-8, 1e-8) is False                              # O1 at 1.8x
    assert vt.threshold(1.0e-8, 1e-8, vt.recompute_slack(1e6, 1.0)) is None
    assert vt.threshold(1.8e-8, 1e-8, vt.recompute_slack(1e3, 1.0)) is False
    f = vt.Findings()
    vt.compare_part(True, False, f, "P0@32")
    assert f.failed
    f = vt.Findings()
    vt.compare_part(False, None, f, "G1@64 raw_fixed")
    assert not f.failed and f.unsure                  # borderline: listed, not decided
    # JSON null is a non-finite value; a bool or a string is no number at all
    assert vt.recorded_float(None) == math.inf and vt.recorded_float(True) is None
    assert vt.recorded_float("1e-9") is None and vt.recorded_float(2) == 2.0
    assert vt.recorded_pass({"a": 1e-8, "b": 0.0}, ("a", "b"), 1e-8)
    assert not vt.recorded_pass({"a": None}, ("a",), 1e-8)
    assert not vt.recorded_pass({}, ("a",), 1e-8)


def test_an_honestly_degenerate_model_stays_inconclusive(tmp_path, monkeypatch):
    """Finding 3, the honest side: the zero-offset CMGP's kernel collapses at n = 32 and at the
    later fit n = 48, so its model's own scores stay below 1e-8 and O1:zero_offset@32 is
    inconclusive. At M0 (not PC) that is no failure, and the checker agrees from the rebuilt
    models."""
    config_path, run = build_run(tmp_path, monkeypatch, collapsed=(32, 48))
    code, report, failed = run_main(config_path, run)
    assert code == 0 and not failed, report["failed"][:3]
    assert report["n_inconclusive"] == 0, report["inconclusive"][:3]
    assert report["admission_re_derived"]["admission"] == "pass"
    record = json.loads((run / "admission" / "admission.json").read_text())
    check = record["mechanisms"]["M0"]["score_checks"]["32"]["zero_offset"]
    assert [(a["n"], a["degenerate"]) for a in check["attempts"]] == [(32, True), (48, True)]
    assert check["conclusive"] is False
    assert "O1:zero_offset@32" in record["verdicts"]["M0"]["inconclusive"]


def test_scores_stored_under_another_model_fail(tmp_path, monkeypatch):
    """Finding 3: the TSR model's scores and O1 blocks stored as the zero-offset model's attempt
    at n = 64 (its checked positions and O1 fields computed from them, so O1 itself passes).
    Nothing else fails at 64, so the mismatch with the zero-offset CMGP rebuilt from its record
    fails the checker."""
    config_path, run = build_run(tmp_path, monkeypatch, swap=("zero_offset", 64, "tsr"))
    record = json.loads((run / "admission" / "admission.json").read_text())
    attempt = record["mechanisms"]["M0"]["score_checks"]["64"]["zero_offset"]["attempts"][-1]
    assert attempt["O1"]["pass"] is True and record["admission"] == "pass"
    found = failures(config_path, run)
    name = "admission: M0 re-derived from arrays.npz"
    assert name in found, found
    assert "zero_offset@64: stored scores are not the model's rebuilt" in found[name]
    assert "zero_offset@64: stored O1 blocks are not the model's rebuilt" in found[name]
    # B0's PureRCT model scores are the zero-offset model's: not bitwise the swapped O1 scores
    assert "point 64: B0_PureRCT_model_raw0 is not bitwise O1_zero_offset_n64_raw0" in found[name]


# ----------------------------------------------------------------------------
# the record page's R0 probe, G1 skip, shared arrays, Z0 sides, summaries and L1 outcomes
# ----------------------------------------------------------------------------

ADMISSION_CHECK = "admission: M0 re-derived from arrays.npz"


def changed_npz(config_path, path, change):
    """failures() with the arrays at `path` changed, then restored."""
    original = path.read_bytes()
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    change(arrays)
    np.savez(path, **arrays)
    try:
        return failures(config_path, path.parents[1])
    finally:
        path.write_bytes(original)


def changed_record(config_path, run, change):
    """failures() with admission.json changed, then restored."""
    path = run / "admission" / "admission.json"
    original = path.read_text()
    record = json.loads(original)
    change(record)
    path.write_text(json.dumps(record))
    try:
        return failures(config_path, run)
    finally:
        path.write_text(original)


def test_r0_first_predictions_are_the_fits_own_on_the_probe(tmp_path, monkeypatch):
    """R0's stored predictions are each CMGP's own predict on the probe (candidate positions
    0-31, then reference units 0-31; float64 mean (2 probe, 1) and covariance (2 probe,
    2 probe)), so the first fit's are rebuilt from its CMGP record and R0 is not listed under
    not_re_derived (test_synthetic_run_passes_every_check_kind_and_catches_tampering). The
    refit's must still equal the first's bitwise (r0_prediction there)."""
    config_path, run = build_run(tmp_path, monkeypatch)
    arrays_path = run / "admission" / "arrays.npz"
    probe = 2 * (32 + 6)                            # 32 candidates and all 6 references
    with np.load(arrays_path) as data:
        assert data["M0_n64_R0_tsr_first_mean"].shape == (probe, 1)
        assert data["M0_n64_R0_tsr_first_cov"].shape == (probe, probe)

    def scaled(arrays):                 # first and refit agree bitwise, but are not the CMGP's
        for which in ("first", "second"):
            key = f"M0_n64_R0_tsr_{which}_mean"
            arrays[key] = arrays[key] * (1.0 + 1e-6)

    def other_model(arrays):            # the zero-offset CMGP's predictions stored as TSR's
        for which in ("first", "second"):
            for q in ("mean", "cov"):
                arrays[f"M0_n32_R0_tsr_{which}_{q}"] = \
                    arrays[f"M0_n32_R0_zero_offset_{which}_{q}"].copy()

    for change, n in ((scaled, 64), (other_model, 32)):
        found = changed_npz(config_path, arrays_path, change)
        assert set(found) == {ADMISSION_CHECK}, (change.__name__, found)
        assert (f"R0@{n} tsr: the first fit's stored predictions are not its CMGP record's on "
                "the probe") in found[ADMISSION_CHECK], change.__name__

    def flat_mean(arrays):              # the mean without its column: (2 probe,), not (2 probe, 1)
        for which in ("first", "second"):
            key = f"M0_n32_R0_zero_offset_{which}_mean"
            arrays[key] = arrays[key].ravel()

    found = changed_npz(config_path, arrays_path, flat_mean)     # same_predictions then fails
    assert "R0@32 zero_offset: predictions of dtypes and shapes" in found[ADMISSION_CHECK]


def test_g1_skipped_entries_are_exactly_the_documented_record(tmp_path, monkeypatch):
    """A G1 entry whose v is 0 is exactly {v: 0.0, skipped: "v_hat = 0 (G0 covers it)"} and
    takes no part in G1's pass or label. v-hat is 0 at both points here, so the honest record
    skips both vhat entries and passes; any other skipped entry fails."""
    config_path, run = build_run(tmp_path, monkeypatch)
    record = json.loads((run / "admission" / "admission.json").read_text())
    for n in ("32", "64"):
        g1 = record["mechanisms"]["M0"]["points"][n]["G1"]
        assert g1["raw_vhat"] == g1["centered_vhat"] == vt.G1_SKIPPED
        assert g1["pass"] is True and g1["inconclusive"] is False
    assert not failures(config_path, run)
    for entry in ({"v": 0.0, "skipped": True}, {"v": 0, "skipped": "v_hat = 0 (G0 covers it)"},
                  {"v": 0.0, "skipped": "v_hat = 0"}, {"v": 0.0}):
        def change(record, entry=entry):
            record["mechanisms"]["M0"]["points"]["64"]["G1"]["raw_vhat"] = entry

        found = changed_record(config_path, run, change)
        assert set(found) == {ADMISSION_CHECK}, (entry, found)
        assert "G1@64 raw_vhat: a skipped entry is not exactly" in found[ADMISSION_CHECK], entry


def test_shared_arrays_are_equal_exactly(tmp_path, monkeypatch):
    """The arrays one point's checks share are equal exactly (docs/RDESIGN_TRUST_RECORDS.md,
    Shared arrays), even where each check passes on its own: a digest of one model's joint mean
    or covariance that differs between checks fails, and so do G0's or B0's scores that are not
    bitwise the O1 scores of that model's first attempt at the point."""
    config_path, run = build_run(tmp_path, monkeypatch)

    def g0_scores(arrays):              # G0's three TSR copies one ulp off O1's TSR scores
        for name in ("tsr", "centered", "raw"):
            key = f"M0_n64_G0_{name}_raw1"
            value = arrays[key].copy()
            value[0] = np.nextafter(value[0], np.inf)
            arrays[key] = value

    found = changed_npz(config_path, run / "admission" / "arrays.npz", g0_scores)
    assert set(found) == {ADMISSION_CHECK}, found
    assert "point 64: G0_tsr_raw1 is not bitwise O1_tsr_n64_raw1" in found[ADMISSION_CHECK]

    def tsr_cov(record):                # P0's two digests agree with each other, not with G0's
        p0 = record["mechanisms"]["M0"]["points"]["64"]["P0"]
        p0["cov_sha256_direct"] = p0["cov_sha256_predict_mus"] = "e" * 64

    def zero_offset_cov(record):        # B0's PureRCT digests agree, not with Z0's
        b0 = record["mechanisms"]["M0"]["points"]["32"]["B0"]["digests"]["PureRCT"]
        b0["cov_sha256"] = b0["model_cov_sha256"] = "d" * 64

    for change, message in ((tsr_cov, "point 64: TSR's joint covariance differs across"),
                            (zero_offset_cov, "point 32: the zero-offset CMGP's joint covariance "
                                              "differs across")):
        found = changed_record(config_path, run, change)
        assert set(found) == {ADMISSION_CHECK}, (change.__name__, found)
        assert message in found[ADMISSION_CHECK], change.__name__


def test_z0_identical_sides_are_decided_and_differing_sides_keep_the_band(tmp_path, monkeypatch):
    """When Z0's two CMGP records have equal used parameters, both sides are one computation on
    the same training inputs: the rebuilt errors are exactly 0 and the verdict is decided even
    where the two sides' rounding exceeds z0_rtol (as at an ill-conditioned fit; here the
    rounding is set to 1e-8). Records whose parameters differ keep that band: their errors
    (above z0_rtol, below 1e-8) are re-derived and borderline within it. G1 raised at n = 32
    in both runs, so the gate is blocked and no unit is needed."""
    runs = {}
    for name, shift in (("same", 0.0), ("differ", 2e-9)):
        (tmp_path / name).mkdir()
        runs[name] = build_run(tmp_path / name, monkeypatch, raise_g1=True, purerct_shift=shift)
    monkeypatch.setattr(vt, "z0_rounding", lambda gp, amplification: 1e-8)
    for name, borderline in (("same", set()), ("differ", {"Z0@32", "Z0@64"})):
        code, report, failed = run_main(*runs[name])
        assert code == 0 and not failed, (name, report["failed"][:3])
        listed = {e["detail"].split(":")[0] for e in report["inconclusive"]
                  if "re-derivation borderline" in e["detail"]}
        assert listed == borderline, (name, report["inconclusive"])


def test_label_count_tables_count_the_label_or_else_the_status():
    """SUMMARY.md's table and summary.json's label_counts count each row's label, or its status
    when the label is empty (an open row of a family with sealed conditions: holm_sealed). Only
    the table under `## Label counts by family` is read, not the contrasts table's "2/2" pairs;
    the sealed-label scan takes no holm_sealed cell for a label."""
    rows = [{"family": "Q1", "label": "inconclusive", "status": "tested"},
            {"family": "Q1", "label": "identical", "status": "identical"},
            {"family": "Q2", "label": "", "status": "holm_sealed"},
            {"family": "Q2", "label": "", "status": "holm_sealed"},
            {"family": "S6_descriptive", "label": "descriptive", "status": "tested"}]
    text = ("# Summary\n\n- Admission: **pass**.\n\n## Label counts by family\n\n"
            "| Family | descriptive | holm_sealed | identical | inconclusive |\n"
            "|---|---:|---:|---:|---:|\n"
            "| Q1 | 0 | 0 | 1 | 1 |\n| Q2 | 0 | 2 | 0 | 0 |\n| S6_descriptive | 1 | 0 | 0 | 0 |\n"
            "\n## Contrasts\n\n| Family | Mechanism | Pairs | Holm p | Status | Label |\n"
            "|---|---|---:|---:|---|---|\n| Q2 | PC | 2/2 | | holm_sealed | |\n"
            "| Q1 | PC | 2/2 | 1 | tested | inconclusive |\n")
    sealed_families = {"Q2", "S1", "S2", "S3", "S5"}
    assert vt.count_table_problems(text, rows, "SUMMARY.md") == []
    assert vt.sealed_label_lines(text, sealed_families) == []
    leaked = text.replace("| Q2 | 0 | 2 | 0 | 0 |", "| Q2 | 0 | 1 | 0 | 1 |")
    assert vt.sealed_label_lines(leaked, sealed_families) == [10]
    assert vt.count_table_problems(leaked, rows, "SUMMARY.md")
    for old, new in (("| Q2 | 0 | 2 |", "| Q2 | 0 | 3 |"),
                     ("| Q1 | 0 | 0 | 1 | 1 |\n| Q2 | 0 | 2 | 0 | 0 |",
                      "| Q2 | 0 | 2 | 0 | 0 |\n| Q1 | 0 | 0 | 1 | 1 |"),
                     ("| descriptive | holm_sealed |", "| holm_sealed | descriptive |"),
                     ("| S6_descriptive | 1 | 0 | 0 | 0 |\n", ""),
                     ("| Q1 | 0 | 0 | 1 | 1 |", "| Q1 | 0 | 0 | 1 |"),
                     ("## Label counts by family", "## Label counts")):
        assert vt.count_table_problems(text.replace(old, new), rows, "SUMMARY.md"), old
    counts = {"Q1": {"identical": 1, "inconclusive": 1}, "Q2": {"holm_sealed": 2},
              "S6_descriptive": {"descriptive": 1}}
    assert vt.label_counts_equal(counts, rows)
    assert vt.label_counts_equal(dict(counts, Q1={"identical": 1, "inconclusive": 1,
                                                  "better": 0}), rows)
    for wrong in (dict(counts, Q2={"sealed": 2}), dict(counts, Q2={}),
                  dict(counts, Q2={"holm_sealed": 2, "inconclusive": 1}),
                  dict(counts, Q1={"identical": True, "inconclusive": 1})):
        assert not vt.label_counts_equal(wrong, rows), wrong


def test_summary_lines_and_label_tables_are_read_as_documented(tmp_path, monkeypatch):
    """SUMMARY.md states its summary lines in the documented forms, once each and in order, and
    its table counts the open contrasts.csv rows; sealed/'s SUMMARY.md table and summary.json
    label_counts count the sealed rows (their details stay in the sealed report)."""
    config_path, run = build_run(tmp_path, monkeypatch)
    analysis = run / "analysis"
    md, sealed_md = analysis / "SUMMARY.md", analysis / "sealed" / "SUMMARY.md"
    sealed_json = analysis / "sealed" / "summary.json"
    originals = {p: p.read_text() for p in (md, sealed_md, sealed_json)}
    md_name = "analysis: SUMMARY.md states the summary"
    sealed_name = ("sealing: sealed/summary.json and sealed/SUMMARY.md count the sealed "
                   "contrasts.csv rows")
    text = originals[md]
    assert ("\n- Admission: **pass**.\n- Seeds: 2 (62000-62001).\n- Units found: 2 of 2.\n"
            "- **Sealed**: ") in text

    def found_with(path, new_text):
        path.write_text(new_text)
        try:
            return failures(config_path, run)
        finally:
            path.write_text(originals[path])

    def row(text, family):
        return next(line for line in text.splitlines() if line.startswith(f"| {family} | "))

    def bumped(line):                   # the row's first count, one more
        cells = line.split("|")
        cells[2] = f" {int(cells[2]) + 1} "
        return "|".join(cells)

    q1, s4 = row(text, "Q1"), row(text, "S4")
    for new_text in (text.replace(q1, bumped(q1)),
                     text.replace(q1, "\0").replace(s4, q1).replace("\0", s4),
                     text.replace("- Seeds: 2 (62000-62001).", "- Seeds: 2 (62000-62002)."),
                     text.replace("- Units found: 2 of 2.", "- Units found: 2 of 3."),
                     text.replace("- **Sealed**: ", "- Sealed: "),
                     text.replace("- Admission: **pass**.\n", "") + "- Admission: **pass**.\n",
                     text + "- Not sealed: V1 temperature commit .\n"):
        found = found_with(md, new_text)
        assert set(found) == {md_name}, found
    found = found_with(md, text.replace(q1, bumped(q1)))
    assert "SUMMARY.md: Q1 " in found[md_name] and "the rows give" in found[md_name]
    q2 = row(originals[sealed_md], "Q2")
    labels = json.loads(originals[sealed_json])
    labels["label_counts"]["Q2"][next(iter(labels["label_counts"]["Q2"]))] += 1
    for path, new_text in ((sealed_md, originals[sealed_md].replace(q2, bumped(q2))),
                           (sealed_json, json.dumps(labels))):
        found = found_with(path, new_text)
        assert set(found) == {sealed_name}, found
        assert found[sealed_name] == json.dumps(vt.SEALED_DETAIL)


def test_l1_outcomes_are_the_merged_float32_array_with_the_pilot(tmp_path, monkeypatch):
    """L1's world_inputs.outcomes_sha256 is the perturbed oracle's array: stream 12's replacement
    outcomes, (n_pool, 2) float32, with every (row, arm) pair the real trajectory revealed,
    pilot included, set back to its real float32 outcome."""
    config_path, run = build_run(tmp_path, monkeypatch)
    cfg = tiny_cfg(n_pool=128, seeds=(62000, 62001))
    world = synthetic_world(cfg, 62999)[0]
    outcomes = stream12(cfg, 0, world.pool_X.shape[1])[0]
    with np.load(run / "admission" / "l1.npz") as l1:
        rows, arms = l1["M0_rdesign_real_rows"], l1["M0_rdesign_real_arms"]

    def merged(start):
        kept = outcomes.copy()
        kept[rows[start:], arms[start:]] = world.outcome[arms[start:], rows[start:]]
        return kept

    record = json.loads((run / "admission" / "admission.json").read_text())
    inputs = record["l1"]["M0"]["arms"]["rdesign"]["world_inputs"]
    assert inputs["outcomes_sha256"] == sha(merged(0))
    name = "l1: M0 re-derived from l1.npz and stream 12"
    for value in (sha(merged(cfg["design"]["pilot"])), sha(merged(0).astype(np.float64))):
        def change(record, value=value):
            record["l1"]["M0"]["arms"]["rdesign"]["world_inputs"]["outcomes_sha256"] = value

        found = changed_record(config_path, run, change)
        assert set(found) == {name} and "outcomes_sha256" in found[name], found


def test_admission_labels_cannot_mask_a_failed_check(tmp_path, monkeypatch):
    config_path, run = build_run(tmp_path, monkeypatch)
    admission, arrays_path = run / "admission" / "admission.json", run / "admission" / "arrays.npz"
    originals = {p: p.read_bytes() for p in (admission, arrays_path)}

    def attempt(change, break_r0=False):
        record = json.loads(admission.read_text())
        if break_r0:                   # the refit predicts otherwise: R0@64 fails, as recorded
            with np.load(arrays_path) as data:
                arrays = {k: data[k] for k in data.files}
            arrays["M0_n64_R0_tsr_second_mean"] = arrays["M0_n64_R0_tsr_second_mean"] + 1e-3
            np.savez(arrays_path, **arrays)
            r0 = record["mechanisms"]["M0"]["points"]["64"]["R0"]
            r0["tsr"].update(same_predictions=False, **{"pass": False})
            r0["pass"] = False
            record["verdicts"]["M0"]["checks"]["R0@64"] = False
        change(record)
        admission.write_text(json.dumps(record))
        try:
            return run_main(config_path, run)
        finally:
            for p, data in originals.items():
                p.write_bytes(data)

    def listed_only(record):           # the verdict lists R0@64 and keeps pass true
        record["verdicts"]["M0"]["inconclusive"] = ["R0@64"]

    def point_label(record):           # R0 itself labelled inconclusive
        listed_only(record)
        record["mechanisms"]["M0"]["points"]["64"]["R0"]["inconclusive"] = True

    def g1_entries(record, **fields):
        g1 = record["mechanisms"]["M0"]["points"]["64"]["G1"]
        for entry in g1.values():
            if isinstance(entry, dict) and "condition_number" in entry:
                entry.update(fields)
        return g1

    def conclusive_at_1e12(record):    # labels that contradict their own condition numbers
        g1_entries(record, condition_number=1e12, inconclusive=False)

    def ill_conditioned(record):       # numbers and labels that no rebuilt matrix supports
        g1_entries(record, condition_number=1e12, inconclusive=True)["inconclusive"] = True
        record["verdicts"]["M0"]["inconclusive"] = ["G1@64"]

    def unlisted(record):              # a G1 label that no part carries
        record["mechanisms"]["M0"]["points"]["64"]["G1"]["inconclusive"] = True

    for change in (listed_only, point_label):
        code, report, failed = attempt(change, break_r0=True)
        assert code == 1 and "admission: M0 re-derived from arrays.npz" in failed, change.__name__
        assert report["admission_re_derived"]["admission"] == "fail"
    for change in (conclusive_at_1e12, ill_conditioned, unlisted):
        code, report, failed = attempt(change)
        assert code == 1 and "admission: M0 re-derived from arrays.npz" in failed, change.__name__


def test_an_error_in_the_errors_list_must_fail_its_item(tmp_path, monkeypatch):
    config_path, run = build_run(tmp_path, monkeypatch)
    admission = run / "admission" / "admission.json"
    record = json.loads(admission.read_text())
    record["mechanisms"]["M0"]["errors"] = [{"type": "LinAlgError", "message": "not positive "
                                             "definite", "traceback": ""}]
    admission.write_text(json.dumps(record))
    code, _, failed = run_main(config_path, run)
    assert code == 1 and "admission: M0 re-derived from arrays.npz" in failed


def test_binding_needs_every_script_and_the_admission_pins(tmp_path, monkeypatch):
    assert vt.REQUIRED_SCRIPTS == (
        "rdesign_trust_run.py", "rdesign_trust_models.py", "rdesign_trust_admission.py",
        "analyze_rdesign_trust.py", "verify_rdesign_trust.py", "rdesign_upstream.py",
        "rdesign_stage0_run.py", "rdesign_stage0_replay.py")
    config_path, run = build_run(tmp_path, monkeypatch)
    admission = run / "admission" / "admission.json"
    original = admission.read_bytes()

    def bound(change):
        record = json.loads(original)
        change(record["identity"])
        admission.write_text(json.dumps(record))
        try:
            return run_main(config_path, run)[2]
        finally:
            admission.write_bytes(original)

    def no_device_no_models(identity):
        del identity["device"]
        del identity["harness"]["rdesign_trust_models.py"]

    def extra_script(identity):        # a ninth script is not part of the binding
        identity["harness"]["rdesign_trust_extra.py"] = "0" * 64

    def other_replay(identity):        # Stage 0's replay at another version
        identity["harness"]["rdesign_stage0_replay.py"] = "0" * 64

    names = "binding: every record binds the config and the eight scripts, by name"
    assert {names,
            "binding: rdesign_trust_models.py equals the analyzed snapshot's in every record",
            "binding: checkpoint, TabPFN version and CUDA in every record"} <= bound(
                no_device_no_models)
    assert names in bound(extra_script)
    assert "binding: rdesign_stage0_replay.py equals the analyzed snapshot's in every record" \
        in bound(other_replay)

    # Finding 1: an admission record without an identity (missing, null or empty) is still
    # bound, and fails; so is one whose re-derivation raised
    keys = ("binding: every record's identity holds harness, code_id, upstream, tabpfn_cache, "
            "versions and device")

    def identity_set(value):
        record = json.loads(original)
        if value == "missing":
            del record["identity"]
        else:
            record["identity"] = value
        admission.write_text(json.dumps(record))
        try:
            return run_main(config_path, run)[2]
        finally:
            admission.write_bytes(original)

    for value in ("missing", None, {}):
        assert {names, keys, "binding: one code id in every record"} <= identity_set(value), value
    arrays = run / "admission" / "arrays.npz"
    saved = arrays.read_bytes()
    arrays.write_bytes(b"not an npz archive")
    try:
        found = identity_set("missing")
    finally:
        arrays.write_bytes(saved)
    assert {"admission: admission re-derivation completed", names, keys} <= found


def test_config_binding_empties_only_the_temperature_commit(tmp_path, monkeypatch):
    commit = "0123456789abcdef0123456789abcdef01234567"
    text = '[v1]\ntemperature_commit = ""\n\n[seeds]\nmain_start = 62000\n'
    empty = hashlib.sha256(text.encode()).hexdigest()
    filled = text.replace('temperature_commit = ""', f'temperature_commit = "{commit}"')
    assert vt.accepted_config_hash(text.encode(), "") == empty
    assert vt.accepted_config_hash(filled.encode(), commit) == empty   # one substitution
    assert vt.accepted_config_hash(filled.encode(), "") != empty       # an empty commit: as is
    assert vt.accepted_config_hash(text.encode(), commit) is None      # no such literal: refused
    edited = filled.replace("62000", "62001")                          # differs elsewhere too
    assert vt.accepted_config_hash(edited.encode(), commit) not in (None, empty)
    twice = filled + f'# temperature_commit = "{commit}"\n'         # only the first is emptied
    assert vt.accepted_config_hash(twice.encode(), commit) != hashlib.sha256(
        twice.replace(f'"{commit}"', '""').encode()).hexdigest()

    # through main(): the records bind the config with the commit emptied
    config_path, run = build_run(tmp_path, monkeypatch)
    name = ("binding: config equals the run's in every record (temperature commit emptied by "
            "one substitution)")
    original = config_path.read_text()
    assert 'temperature_commit = ""' in original
    config_path.write_text(original.replace('temperature_commit = ""',
                                            f'temperature_commit = "{commit}"', 1))
    failed = run_main(config_path, run)[2]
    assert name not in failed and not {f for f in failed if f.startswith("binding")}
    config_path.write_text(original.replace('temperature_commit = ""',
                                            f'temperature_commit = "{commit}"', 1)
                           + "\n# edited\n")
    assert name in run_main(config_path, run)[2]


def test_sealed_details_stay_out_of_the_open_report(tmp_path, monkeypatch):
    config_path, run = build_run(tmp_path, monkeypatch)
    analysis = run / "analysis"
    path = analysis / "sealed" / "contrasts.csv"
    header, rows = vt.read_csv(path)
    true_label = rows[0]["label"]
    rows[0]["label"] = "worse" if true_label != "worse" else "better"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    unit_path = run / "units" / "M0" / "seed-62000.json"
    unit = json.loads(unit_path.read_text())
    final = next(x for x in unit["finals"] if x["arm"] == "rdesign" and x["budget"] == 12)
    true_mse = final["estimators"]["BMA"]["mse"]
    final["estimators"]["BMA"]["mse"] = true_mse * (1.0 + 1e-9)
    unit_path.write_text(json.dumps(unit))
    code, report, failed = run_main(config_path, run)
    assert code == 1 and {"sealing: sealed/contrasts.csv re-derived",
                          "estimate: M0:62000 rdesign@12"} <= failed
    open_text = (analysis / "verification.json").read_text()
    for check in ("sealing: sealed/contrasts.csv re-derived", "estimate: M0:62000 rdesign@12"):
        assert next(c for c in report["failed"] if c["check"] == check)["detail"] == \
            vt.SEALED_DETAIL
    assert "not in [" not in open_text and repr(true_mse) not in open_text
    assert repr(true_mse * (1.0 + 1e-9)) not in open_text
    sealed = json.loads((analysis / "sealed" / "verification.json").read_text())
    detail = next(c for c in sealed["failed"]
                  if c["check"] == "sealing: sealed/contrasts.csv re-derived")["detail"]
    assert any(true_label in d for d in detail)


def test_summary_fields_and_sealed_leaks_are_checked(tmp_path, monkeypatch):
    config_path, run = build_run(tmp_path, monkeypatch)
    analysis = run / "analysis"
    summary, md = analysis / "summary.json", analysis / "SUMMARY.md"
    originals = {p: p.read_text() for p in (summary, md)}
    json_name = ("analysis: summary.json re-derived (admission, seeds, units, sealing, commit, "
                 "label counts)")
    md_name, label_name = ("analysis: SUMMARY.md states the summary",
                           "sealing: no sealed label in an open file")
    number_name = "sealing: no sealed result in an open file"
    assert "\n| Q1 | " in originals[md] and "Q2" in originals[md]    # counts by family, honest
    summary.write_text(json.dumps({"admission": "fail", "seeds": [1, 2, 3], "sealed": False,
                                   "labels": {"Q2": {"better": 99}}}))
    md.write_text("Q2 M0@16 BMA: better, mean diff -0.12345 (sealed result)\n")
    failed = run_main(config_path, run)[2]
    assert {json_name, md_name, label_name} <= failed
    for p, text in originals.items():
        p.write_text(text)
    sealed_mean = vt.read_csv(analysis / "sealed" / "cells.csv")[1][0]["mean_mse"]
    md.write_text(originals[md] + f"A sealed cell mean: {sealed_mean}\n")
    assert run_main(config_path, run)[2] == {number_name}

    # Finding 11: while sealed, no label of a family with sealed conditions reaches SUMMARY.md
    # (counted over the sealed conditions, or without the estimator's name) or summary.json
    # (in its keys). Counts are read from the table under "## Label counts by family" only
    # (test_summary_lines_and_label_tables_are_read_as_documented), so a count of an open
    # family stated elsewhere is no count to check
    for extra, wanted in (("Q2: inconclusive 4\nS1: better 2\n", {label_name}),
                          ("S1 at M0, budget 12: better.\n", {label_name}),
                          ("| family | better | holm_sealed |\n|---|---|---|\n| S2 | 1 | 0 |\n",
                           {label_name}),
                          ("Q1: negligible 99\n", set()),
                          ("| Q1 | GaussBeta@uniform | M0 | 12 | 2/2 | holm_sealed |\n", set()),
                          ("Q2, S1, S2, S3 and S5: better 0, worse 0 (sealed).\n", set())):
        md.write_text(originals[md] + extra)
        assert run_main(config_path, run)[2] == wanted, extra
    md.write_text(originals[md])
    for extra in ({"conditions": {"S1 TSR@rdesign - TSR@uniform M0@12": "better"}},
                  {"conditions": {"S1": {"M0": {"12": "worse"}}}},
                  {"by_family": {"S5_better": 1}}):
        summary.write_text(json.dumps(dict(json.loads(originals[summary]), **extra)))
        assert run_main(config_path, run)[2] == {label_name}, extra
    summary.write_text(originals[summary])

    # Finding 10: every file under OUT/analysis but sealed/ and this checker's own report is
    # read, wherever it lies; a file that is not text cannot be cleared
    sealed_scores = (analysis / "sealed" / "scores.csv").read_bytes()
    for name, data, wanted in (
            ("per_seed_best.csv", sealed_scores, {number_name}),
            ("descriptive/flat_split/scores_copy.csv", sealed_scores, {number_name}),
            ("per_seed_best_rounded.csv", b"mechanism,arm,budget,best\nM0,rdesign,12,TSR\n",
             {number_name}),
            ("figure.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe\x00", {number_name}),
            ("notes/labels.json", b'{"S2": {"M0": "worse"}}', {label_name}),
            ("trust_states.csv", b"mechanism,seed,arm,k,v_hat\nM0,62000,rdesign_trust_gauss,1,"
                                 b"0.25\n", set()),
            (".DS_Store", b"\x00\x00\x00\x01Bud1\x00\xff", set())):
        path = analysis / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        try:
            found = failures(config_path, run)
        finally:
            path.unlink()
        assert set(found) == wanted, (name, found)
        assert all(name in found[check] for check in wanted), (name, found)


def test_the_lifted_seal_reruns_beside_the_checkers_own_sealed_report(tmp_path, monkeypatch):
    """Finding 12: verify the sealed run, record the temperature commit, rewrite the analysis
    with every row open and remove the analyzer's sealed files. The checker's own
    sealed/verification.json from the first run stays ("sealed/ is not written", not "absent"),
    and the rerun passes."""
    config_path, run = build_run(tmp_path, monkeypatch)
    code, _, failed = run_main(config_path, run)
    sealed = run / "analysis" / "sealed"
    assert code == 0 and not failed and (sealed / "verification.json").exists()
    commit = "0123456789abcdef0123456789abcdef01234567"
    config_path.write_text(config_path.read_text().replace(
        'temperature_commit = ""', f'temperature_commit = "{commit}"', 1))
    cfg = vt.tomllib.loads(config_path.read_text())
    for path in sealed.iterdir():
        if path.name != "verification.json":
            path.unlink()
    store = {}
    for seed in (62000, 62001):
        vt.check_unit(cfg, run, cfg["mechanisms"][0], 0, seed, None, vt.Checks(), store)
    write_analysis(cfg, run, store, [62000, 62001])
    assert sorted(path.name for path in sealed.iterdir()) == ["verification.json"]
    code, report, failed = run_main(config_path, run)
    assert code == 0 and not failed, report["failed"][:3]
    assert commit in (run / "analysis" / "SUMMARY.md").read_text()
    # the open files must hold every row once the seal lifts
    scores = run / "analysis" / "scores.csv"
    lines = scores.read_text().splitlines()
    scores.write_text("\n".join(line for line in lines if ",rdesign," not in line) + "\n")
    assert "analysis: scores.csv re-derived" in run_main(config_path, run)[2]


def test_own_r_mse_is_inconclusive_when_the_fit_is_ill_conditioned():
    from types import SimpleNamespace
    for conclusive, failed, unsure in ((False, 0, 1), (True, 1, 0)):
        f = vt.Findings()
        gp = SimpleNamespace(conclusive=conclusive, condition=2.36e11 if not conclusive else 10.0)
        vt.own_r_mse(0.5 + 5.78e-7, 0.5, 5.96e-8, gp, f, "GaussBeta")
        assert (len(f.failed), len(f.unsure)) == (failed, unsure)


def text(value):
    return "" if value is None else repr(float(value))


def s4_row(alt, ref, status, labels, p_holm=1.0):
    """A re-derived S4 row from per-seed values (None: that seed's value failed)."""
    pairs = [(x, y) for x, y in zip(alt, ref) if x is not None and y is not None]
    test = vt.paired([x for x, _ in pairs], [y for _, y in pairs])
    alt_ok, ref_ok = [x for x in alt if x is not None], [y for y in ref if y is not None]
    row = {"family": "S4", "alternative": "GaussBeta@uniform", "reference": "PureRCT@uniform",
           "mechanism": "PC", "budget": 64, "n_expected": len(alt), "n_pairs": len(pairs),
           "test": test, "status": status, "p_holm": p_holm, "labels": labels,
           "mean_alt": float(np.mean(alt_ok)), "mean_ref": float(np.mean(ref_ok))}
    if status == "untested":
        row["cc"] = test
        hi, lo = max(alt_ok), min(ref_ok)
        row["adv"] = vt.paired([hi if x is None else x for x in alt],
                               [lo if y is None else y for y in ref])
    csv_row = {"family": "S4", "alternative": row["alternative"], "reference": row["reference"],
               "mechanism": "PC", "budget": "64", "n_expected": str(len(alt)),
               "n_pairs": str(len(pairs)), "status": status, "label": next(iter(labels)),
               "p_holm": text(p_holm), "mean_alternative": text(row["mean_alt"]),
               "mean_reference": text(row["mean_ref"]), "mean_diff": text(test["mean_diff"]),
               "relative_diff": text(test["mean_diff"] / row["mean_ref"]),
               "sd_diff": text(test["sd"]), "s4_margin": text(0.10 * row["mean_ref"])}
    return row, csv_row


def judged(row, csv_row, **changes):
    f = vt.Findings()
    vt.compare_contrast(row, dict(csv_row, **changes), False, f)
    return f.failed


def test_untested_s4_rows_claim_nothing():
    # seed 4: the alternative failed. The cell means are over every ok value, the differences
    # over the three complete pairs; no t, df or interval, and no S4 bound.
    row, honest = s4_row([1.0, 1.25, 1.5, None], [1.125, 1.5, 1.375, 2.0], "untested",
                         {"untested"})
    cc, adv = row["cc"], row["adv"]
    honest.update(p_raw="1.0", s4_no_loss="False", cc_n_pairs="3",
                  cc_mean_diff=text(cc["mean_diff"]), cc_ci_low=text(cc["ci"][0]),
                  cc_ci_high=text(cc["ci"][1]), cc_p_raw=text(cc["p"]),
                  adv_mean_diff=text(adv["mean_diff"]), adv_ci_low=text(adv["ci"][0]),
                  adv_ci_high=text(adv["ci"][1]), adv_p_raw=text(adv["p"]))
    assert row["mean_ref"] == 1.5                     # (1.125 + 1.5 + 1.375 + 2.0) / 4
    assert not judged(row, honest), judged(row, honest)
    for col, value in (("s4_no_loss", "True"), ("s4_ci_high_bonferroni", "-5.0"),
                       ("s4_margin", "0.5"), ("sd_diff", "123.0"), ("t", "9.0"),
                       ("ci_low", "-1.0"), ("df", "2"), ("p_raw", ""),
                       ("mean_reference", text(np.mean([1.125, 1.5, 1.375]))),
                       ("relative_diff", text(cc["mean_diff"] / np.mean([1.125, 1.5, 1.375]))),
                       ("adv_p_raw", ""), ("cc_n_pairs", "4")):
        assert judged(row, honest, **{col: value}), col

    # one complete pair: the complete-case test cannot be computed, the imputation can
    row, honest = s4_row([1.0, None, None], [1.5, 1.25, 2.0], "untested", {"untested"})
    adv = row["adv"]
    assert row["cc"]["p"] is None and adv["p"] is not None
    honest.update(p_raw="1.0", s4_no_loss="False", adv_mean_diff=text(adv["mean_diff"]),
                  adv_ci_low=text(adv["ci"][0]), adv_ci_high=text(adv["ci"][1]),
                  adv_p_raw=text(adv["p"]))
    assert honest["sd_diff"] == "0.0" and "cc_n_pairs" not in honest
    assert not judged(row, honest), judged(row, honest)
    # Finding 14: one difference is zero variance, so sd_diff = 0, not empty; a complete-case
    # test that cannot be computed leaves every cc_* column empty, cc_n_pairs and
    # cc_mean_diff included
    for col, value in (("sd_diff", ""), ("cc_n_pairs", "1"), ("cc_mean_diff", "-0.5"),
                       ("cc_p_raw", "1.0"), ("cc_ci_low", "-0.5"), ("adv_p_raw", ""),
                       ("s4_no_loss", "True"), ("s4_margin", "")):
        assert judged(row, honest, **{col: value}), col

    # the imputation cannot be computed either (both imputed differences equal -0.5): every
    # adv_* column stays empty, adv_mean_diff included
    row, honest = s4_row([1.0, None], [1.5, None], "untested", {"untested"})
    assert row["cc"]["p"] is None and row["adv"]["p"] is None
    assert row["adv"]["mean_diff"] == -0.5
    honest.update(p_raw="1.0", s4_no_loss="False")
    assert not judged(row, honest), judged(row, honest)
    for col, value in (("adv_mean_diff", "-0.5"), ("cc_mean_diff", "-0.5"), ("cc_n_pairs", "1")):
        assert judged(row, honest, **{col: value}), col


def test_zero_variance_rows_fill_df_and_p_raw_only():
    d = vt.paired([1.25, 1.5, 1.75], [1.0, 1.25, 1.5])      # every difference exactly 0.25
    assert d["zero_variance"] and d["sd"] == 0.0 and d["t"] is None and d["p"] is None
    assert d["ci_high_bonf"] == 0.25
    near = vt.paired([0.3, 0.3], [0.2, float(np.nextafter(0.2, 1.0))])
    assert not near["zero_variance"] and near["t"] is not None   # one ulp apart: a t is computed
    row, honest = s4_row([1.25, 1.5, 1.75], [1.0, 1.25, 1.5], "unresolved", {"unresolved"})
    honest.update(df="2", p_raw="1.0", s4_ci_high_bonferroni="0.25", s4_no_loss="False")
    assert honest["sd_diff"] == "0.0" and honest["s4_margin"] == text(0.125)
    assert not judged(row, honest), judged(row, honest)
    for col, value in (("t", "inf"), ("ci_low", "0.25"), ("ci_high", "0.25"), ("df", ""),
                       ("p_raw", "0.0"), ("sd_diff", ""), ("s4_ci_high_bonferroni", ""),
                       ("s4_no_loss", "True"), ("status", "tested"), ("label", "worse"),
                       ("cc_n_pairs", "3")):
        assert judged(row, honest, **{col: value}), col
    # a zero-variance row below the margin claims no loss from its bound, the mean difference
    row, honest = s4_row([1.0, 1.25, 1.5], [0.9375, 1.1875, 1.4375], "unresolved",
                         {"unresolved"})
    honest.update(df="2", p_raw="1.0", s4_ci_high_bonferroni=text(0.0625), s4_no_loss="True")
    assert not judged(row, honest), judged(row, honest)
    assert judged(row, honest, s4_no_loss="False")


def test_cells_sd_has_ddof_one_and_is_empty_below_two_values():
    assert vt.cell_stats([])["sd_mse"] is None
    one = vt.cell_stats([2.5])
    assert one["sd_mse"] is None and one["mean_mse"] == one["median_mse"] == 2.5
    three = vt.cell_stats([1.0, 2.0, 4.0])
    assert three["sd_mse"] == float(np.std([1.0, 2.0, 4.0], ddof=1))
    assert (three["q25_mse"], three["q75_mse"]) == (1.5, 3.0)    # linear interpolation


def test_smoke_finals_need_every_cell_and_estimator(tmp_path):
    cfg = tiny_cfg()
    world, _ = synthetic_world(cfg, 62999)
    record = smoke_record(cfg, world, {})
    path = tmp_path / "smoke" / "units" / "M0" / "seed-62999.json"
    path.parent.mkdir(parents=True)

    def gate(**changes):
        path.write_text(json.dumps(dict(record, **changes)))
        checks = vt.Checks()
        smoke = vt.check_smoke(cfg, tmp_path, {}, checks)
        return checks.ok, smoke

    ok, smoke = gate()
    assert ok and (smoke.failures, smoke.incomplete, smoke.missing) == ([], [], [])
    assert smoke.seconds == {"M0": 100.0}
    ok, smoke = gate(finals=[dict(x, estimators={"TSR": x["estimators"]["TSR"]})
                             for x in record["finals"]])
    assert not ok and "M0:uniform@12:PureRCT" in smoke.incomplete and not smoke.failures
    ok, smoke = gate(finals=[record["finals"][0]] * len(record["finals"]))
    assert not ok and "M0:uniform@16" in smoke.incomplete
    ok, smoke = gate(trajectories={k: v for k, v in record["trajectories"].items()
                                   if k != "rdesign"})
    assert not ok and smoke.incomplete == ["M0:rdesign"]

    # the gate's failures in the record's order: trajectories first, then estimators
    error = {"type": "LinAlgError", "message": "batch 2", "traceback": ""}
    trajectories = {arm: dict(record["trajectories"][arm]) for arm in reversed(vt.ARMS)}
    for arm in ("rdesign", "rdesign_trust_bma"):
        trajectories[arm] = {"status": "failed", "charges": 12, "n_batches": 1,
                             "failed_before_batch": 2, "error": error}
    finals = copy.deepcopy(record["finals"])
    finals[-1]["estimators"]["TSR"] = {"status": "failed", "error": error}
    finals[0]["estimators"]["BMA_LOO"] = {"status": "failed", "error": error}
    finals[0]["estimators"]["PureRCT"] = {"status": "failed", "error": error}
    ok, smoke = gate(trajectories=trajectories, finals=finals)
    assert ok and smoke.incomplete == []
    last = f"M0:{finals[-1]['arm']}@{finals[-1]['budget']}:TSR"
    assert smoke.failures == ["M0:rdesign_trust_bma:trajectory", "M0:rdesign:trajectory",
                              "M0:uniform@12:PureRCT", "M0:uniform@12:BMA_LOO", last]

    # Finding 13: no metric, trust state or array anywhere in a smoke record: the top level,
    # each final, the diagnostics, the timing and the data hold only their documented fields,
    # and failed_before_batch and error appear only where something failed
    def with_final(**fields):
        out = copy.deepcopy(record["finals"])
        out[0].update(fields)
        return out

    def with_estimator(**fields):
        out = copy.deepcopy(record["finals"])
        out[0]["estimators"]["TSR"].update(fields)
        return out

    complete = dict(record["trajectories"])
    complete["rdesign"] = dict(complete["rdesign"], failed_before_batch=2)
    for changes in ({"metrics": {"TSR": 0.123456789012345}},
                    {"finals": with_final(mse={"TSR": 0.123456789012345})},
                    {"finals": with_final(trust={"v": 0.5, "beta_bar": 1.2})},
                    {"finals": with_estimator(error={"type": "X", "message": "m"})},
                    {"finals": with_estimator(fit_seconds={"mse": 0.1})},
                    {"diagnostics": dict(record["diagnostics"], log_likelihood=-123.456)},
                    {"diagnostics": dict(record["diagnostics"],
                                         arm_seconds={"rdesign": 1.0, "mse_TSR": 0.5})},
                    {"timing": {"unit_seconds": 100.0, "mse_seconds": 0.5}},
                    {"data": dict(record["data"], eval_tau_mean=0.25)},
                    {"trajectories": complete}):
        ok, _ = gate(**changes)
        assert not ok, changes
    no_diagnostics = {k: v for k, v in record.items() if k != "diagnostics"}
    path.write_text(json.dumps(no_diagnostics))
    checks = vt.Checks()
    vt.check_smoke(cfg, tmp_path, {}, checks)
    assert not checks.ok                    # "As the main record": every field is there


def test_gate_blocked_record_names_the_re_derived_causes(tmp_path):
    cfg = {"seeds": {"main_start": 62000, "main_count": 64, "fallback_count": 32, "smoke": 62999,
                     "max_mean_smoke_mechanism_seconds": 1200},
           "mechanisms": [{"id": m} for m in ("M0", "M3", "M7", "PC")]}
    seconds = {"M0": 1000.0, "M3": 1300.0, "M7": 1100.0, "PC": 1500.0}
    (tmp_path / "smoke").mkdir()

    def blocked(record, failures, admission):
        (tmp_path / "smoke" / "gate_blocked.json").write_text(json.dumps(
            dict({"status": "blocked", "smoke_unit_seconds": seconds}, **record)))
        checks = vt.Checks()
        vt.check_seeds(cfg, tmp_path, vt.Smoke(seconds=seconds, failures=failures), admission,
                       checks)
        return checks.ok

    smoke = ["M3:rdesign:trajectory", "M3:rdesign@64:TSR", "PC:uniform@32:BMA_LOO"]
    assert blocked({"smoke_failures": smoke}, smoke, "pass")
    assert blocked({"smoke_failures": smoke + ["admission:fail"]}, smoke, "fail")
    assert not blocked({"smoke_failures": smoke}, smoke, "fail")       # admission:fail missing
    assert not blocked({"smoke_failures": ["admission:fail"] + smoke}, smoke, "fail")  # not last
    assert not blocked({"smoke_failures": smoke[::-1]}, smoke, "pass")  # another order
    assert not blocked({"smoke_failures": smoke[:2]}, smoke, "pass")    # one left out
    assert not blocked({"smoke_failures": [{"mechanism": "M3", "arm": "rdesign"}]}, smoke[:1],
                       "pass")
    assert blocked({"smoke_failures": ["admission:fail"]}, [], "fail")
    assert not blocked({"smoke_failures": ["admission"]}, [], "fail")
    assert not blocked({"smoke_failures": ["admission:fail"], "status": "decided"}, [], "fail")
    assert not blocked({"smoke_failures": ["admission:fail"], "smoke_unit_seconds": {"M0": 1.0}},
                       [], "fail")

    # a missing or incomplete smoke record, or no admission record: no decision can be checked
    for smoke_out, admission in ((vt.Smoke(seconds=seconds, missing=["PC"]), "pass"),
                                 (vt.Smoke(seconds=seconds, incomplete=["M3:rdesign@64"]), "pass"),
                                 (vt.Smoke(seconds=seconds), None)):
        checks = vt.Checks()
        assert vt.check_seeds(cfg, tmp_path, smoke_out, admission, checks) is None
        assert "seeds: smoke and admission records complete before the decision" in {
            c["check"] for c in checks.items if not c["pass"]}


def test_shared_pilot_failure_ends_exactly_the_arms_of_the_failed_component():
    error = {"type": "LinAlgError", "message": "pilot fit", "traceback": ""}

    def trajectories(failed, errors=None):
        out = {"uniform": {"status": "complete"}}
        for arm in vt.ADAPTIVE:
            out[arm] = ({"status": "failed", "failed_before_batch": 1,
                         "error": (errors or {}).get(arm, error)} if arm in failed
                        else {"status": "complete"})
        return out

    assert not vt.pilot_failure_problems(trajectories(vt.TSR_PILOT_ARMS))
    assert not vt.pilot_failure_problems(trajectories(vt.ZERO_PILOT_ARMS))
    assert not vt.pilot_failure_problems(trajectories(vt.TSR_PILOT_ARMS | vt.ZERO_PILOT_ARMS))
    assert vt.pilot_failure_problems(trajectories({"rdesign"}))          # the BMA arm went on
    assert vt.pilot_failure_problems(trajectories({"rdesign_trust_bma"}))
    other = {"type": "ValueError", "message": "another", "traceback": ""}
    assert vt.pilot_failure_problems(trajectories(vt.TSR_PILOT_ARMS, {"rdesign": other}))


def test_acquisition_scores_on_the_unrounded_reference_fail_the_subset(tmp_path, monkeypatch):
    cfg = tiny_cfg()
    world, stage1_arrays = synthetic_world(cfg, 62000)
    unit, arrays = unit_records(cfg, world, stage1_arrays, round_reference=False)
    checks, _ = run_unit(tmp_path, monkeypatch, cfg, unit, arrays, world)
    failed = {c["check"] for c in checks.items if not c["pass"]}
    assert failed and all(c.startswith("score: M0:62000 ") for c in failed), failed
