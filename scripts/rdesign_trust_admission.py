"""Trust-model admission and the information-flow test L1 (docs/RDESIGN_TRUST.md).

Runs in the smoke job at the smoke seed, before any main fit:

  R0  refits after a different global NumPy state are bitwise identical
  P0  the harness's direct joint prediction equals predict_mus's (covariance bitwise)
  G0  Gaussian beta at v = 0 is bitwise TSR (both forms)
  G1  Gaussian beta equals the direct posterior under kernel K + v h h' (both forms)
  G2  the closed-form log marginal likelihood in v equals a Cholesky one; v_hat maximizes it
  B0  one-hot BMA weights return that model; OffsetOnly-only weights give zero scores
  B1  every model log likelihood (and, at n = 64, every leave-one-out density) recomputed
  B2  the mixture at fixed weights equals an independent computation
  Z0  the zero-offset CMGP equals the authors' PureRCT CMGP
  O1  the closed-form scores of every acquisition model equal the scalar Gaussian oracle
  L1  acquisition decisions do not change when unrevealed outcomes, the scoring sample
      and (zero-offset arm) OBS outcomes and Stage 1 are replaced

The "independent" computations use Stage 0's LCM code and scalar oracle
(rdesign_stage0_replay.py), not the trust-model code. The record keeps the
arrays the independent checker needs to re-derive every criterion.
Writes OUT/admission/admission.json, OUT/admission/arrays.npz, OUT/admission/l1.npz.
Usage: python rdesign_trust_admission.py --config C --upstream U --upstream-tar T --output OUT
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_factor, cho_solve

import rdesign_stage0_replay as replay
import rdesign_stage0_run as stage0
import rdesign_trust_models as tm
import rdesign_trust_run as harness
import rdesign_upstream as ru

SCHEMA = "rdesign_trust_admission_v1"
MODELS = ("tsr", "gauss", "bma", "zero_offset", "mix_fixed")   # model index = position
SCORE_CHECKS = ("O1", "B2")
DEGENERATE = 1e-8
RTOL = 1e-8
G2_RTOL = 1e-10
G2_SLACK = 1e-9
Z0_RTOL = 1e-10
P0_MEAN_RTOL = 1e-6
CONDITION_LIMIT = 1e6
FIXED_V = 0.5
FIXED_WEIGHTS = (0.5, 0.3, 0.2)
V_GRID = (0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
G1_CANDIDATES, G1_REFERENCE, G1_EVAL = 16, 64, 256
POINTS = {32: (48,), 64: (80, 96, 112)}   # admission point -> later fits for degenerate models


def digest(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    return hashlib.sha256(str(array.dtype).encode() + str(array.shape).encode()
                          + array.tobytes()).hexdigest()


def rel_error(mine, theirs) -> float:
    """max |mine - theirs| / max |theirs|; no absolute floor."""
    mine, theirs = np.asarray(mine, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    scale = float(np.max(np.abs(theirs)))
    gap = float(np.max(np.abs(mine - theirs)))
    return gap / scale if scale > 0 else (0.0 if gap == 0 else math.inf)


# ----------------------------------------------------------------------------
# one admission point: every fit the checks need
# ----------------------------------------------------------------------------

class Point:
    """Fits and joint predictions on the uniform trajectory's first n rows."""

    def __init__(self, up, cfg, problem, stage, traj, workdir: Path, label: str):
        self.up, self.cfg, self.problem, self.stage, self.traj = up, cfg, problem, stage, traj
        self.n = len(traj.rows)
        self.rows, self.arms, self.y = traj.rows, traj.arms, traj.y
        self.cand_rows = traj.candidates()
        self.X_comb = harness.comb_inputs(problem, self.cand_rows)
        self.n_cand, self.n_ref = len(self.cand_rows), len(problem.reference_X)
        if self.n == cfg["design"]["pilot"]:   # the adaptive arms' shared first fit itself
            shared = harness.shared_pilot(up, cfg, problem, stage, traj, workdir / f"{label}-pilot")
            if shared.errors:
                raise next(iter(shared.errors.values()))
            self.tsr, self.tsr_joint = shared.tsr, shared.tsr_joint
            self.zo, self.zo_joint = shared.zo, shared.zo_joint
        else:
            self.tsr = harness.tsr_fit(up, cfg, traj.ds, stage, workdir / f"{label}-tsr")
            self.zo = harness.zero_offset_fit(up, traj, problem)
            self.tsr_joint = harness.tsr_joint(self.tsr, stage, self.cand_rows, self.X_comb)
            self.zo_joint = harness.zero_offset_joint(self.zo, self.X_comb)
        self.base = harness.offset_layout(stage, self.cand_rows)
        self.m_train = harness.offset_train(stage, self.rows, self.arms)
        self.tsr_view = tm.FitView(self.tsr.trial_model)
        self.order = self.tsr_view.check_training(problem.pool_X[self.rows], self.arms,
                                                  self.tsr.eta_trial)
        self.zo_view = tm.FitView(self.zo)
        self.zo_view.check_training(problem.pool_X[self.rows], self.arms, self.y)
        self.scorer = harness.Scorer(up, cfg["design"])
        # outcomes regenerated from the trajectory and the stored m, as the authors' TSR
        # computes them (float32), then put in GPy's training order for the checks
        cache = stage.cache
        y32 = self.y.astype(np.float32)
        self.eta_regen = np.where(self.arms == 0, y32 - cache["mu0_hat"][self.rows],
                                  y32 - cache["mu1_hat"][self.rows]).astype(np.float32)
        self.eta_gpy = self.eta_regen[self.order].astype(np.float64)
        self.y_gpy = y32[self.order].astype(np.float64)

    def h_train(self, centered: bool) -> np.ndarray:
        h = self.m_train - self.stage.mbar if centered else self.m_train
        return h[self.order]

    def h_layout(self, centered: bool) -> np.ndarray:
        return self.base - self.stage.mbar if centered else self.base

    def gauss(self, centered: bool, v=None):
        _, _, state = harness.gauss_state(self.tsr, self.stage, self.traj, self.problem,
                                          centered=centered, v=v)
        mean, cov = harness.gauss_cov(self.tsr_view, state, self.stage, self.cand_rows,
                                      self.X_comb, self.tsr_joint, centered=centered)
        return state, mean, cov

    def bma(self, weights=None):
        parts = harness.bma_parts(self.tsr, self.zo, self.stage, self.traj, self.problem)
        w = parts["weights"] if weights is None else list(weights)
        mean, cov = harness.bma_cov(parts, w, self.stage, self.cand_rows, self.tsr_joint,
                                    self.zo_joint)
        return parts, w, mean, cov

    def model_cov(self, model: str):
        if model == "tsr":
            return self.tsr_joint.mean, self.tsr_joint.cov
        if model == "zero_offset":
            return self.zo_joint.mean, self.zo_joint.cov
        if model == "gauss":
            return self.gauss(True)[1:]
        if model == "bma":
            return self.bma()[2:]
        return self.bma(FIXED_WEIGHTS)[2:]


# ----------------------------------------------------------------------------
# independent computations (Stage 0's LCM code)
# ----------------------------------------------------------------------------

def layout_rows(n_cand: int, n_ref: int, positions, ref_units) -> np.ndarray:
    """Rows of [cand Y0 (positions), ref Y0 (units), cand Y1, ref Y1] in the joint layout."""
    return np.concatenate([replay.layout_index(n_cand, n_ref, "cand", 0, positions),
                           replay.layout_index(n_cand, n_ref, "ref", 0, ref_units),
                           replay.layout_index(n_cand, n_ref, "cand", 1, positions),
                           replay.layout_index(n_cand, n_ref, "ref", 1, ref_units)])


def block_inputs(point: Point, positions, ref_units):
    X = np.vstack([point.X_comb[positions], point.X_comb[point.n_cand + np.asarray(ref_units)]])
    return np.vstack([X, X]), np.repeat([0, 1], len(X))


def independent_posterior(parts, targets, X_test, o_test, prior_mean, *, v=0.0, h_train=None,
                          h_test=None):
    """Posterior of noisy outcomes under kernel K (+ v h h'), prior mean `prior_mean`."""
    A = replay.training_kernel(parts)
    cross = replay.lcm_kernel(X_test, o_test, parts["X"], parts["o"], parts["kernels"])
    prior = replay.lcm_kernel(X_test, o_test, X_test, o_test, parts["kernels"]) + np.diag(
        parts["noise"][o_test])
    if v:
        A = A + v * np.outer(h_train, h_train)
        cross = cross + v * np.outer(h_test, h_train)
        prior = prior + v * np.outer(h_test, h_test)
    factor = cho_factor(A, lower=True)
    mean = prior_mean + cross @ cho_solve(factor, targets)
    cov = prior - cross @ cho_solve(factor, cross.T)
    return mean, cov, float(np.linalg.cond(A))


def independent_log_likelihood(parts, targets, *, v=0.0, h=None) -> tuple[float, float]:
    A = replay.training_kernel(parts)
    if v:
        A = A + v * np.outer(h, h)
    L = np.linalg.cholesky(A)
    alpha = cho_solve((L, True), targets)
    value = -0.5 * float(targets @ alpha) - float(np.sum(np.log(np.diag(L)))) \
        - 0.5 * len(targets) * math.log(2.0 * math.pi)
    return value, float(np.linalg.cond(A))


def independent_loo(parts, targets) -> np.ndarray:
    inverse = np.linalg.inv(replay.training_kernel(parts))
    d = np.diag(inverse)
    residual = (inverse @ targets) / d
    return -0.5 * (math.log(2.0 * math.pi) - np.log(d) + residual ** 2 * d)


def offset_only_independent(eta32: np.ndarray, arms: np.ndarray) -> tuple[list, float]:
    eta = eta32.astype(np.float64)
    noise, total = [], 0.0
    for arm in (0, 1):
        e = eta[arms == arm]
        s2 = min(max(float(np.dot(e, e)) / len(e), 1e-6), 1e2)
        noise.append(s2)
        total += sum(-0.5 * math.log(2.0 * math.pi * s2) - 0.5 * float(x) ** 2 / s2 for x in e)
    return noise, total


def oracle_inputs(cov: np.ndarray, n_cand: int, n_ref: int, positions) -> dict:
    """The covariance entries the closed form reads for the checked candidates.

    Computed as Stage 0's oracle_scores forms them; kept so that the checker can
    recompute the oracle without the covariance.
    """
    refs = np.arange(n_ref)
    r0 = replay.layout_index(n_cand, n_ref, "ref", 0, refs)
    r1 = replay.layout_index(n_cand, n_ref, "ref", 1, refs)
    with_contrast = cov[:, r1] - cov[:, r0]
    var_tau = with_contrast[r1, refs] - with_contrast[r0, refs]
    var_y = np.empty((len(positions), 2))
    cov_y_tau = np.empty((len(positions), 2, n_ref))
    for arm in (0, 1):
        q = replay.layout_index(n_cand, n_ref, "cand", arm, positions)
        var_y[:, arm] = cov[q, q]
        cov_y_tau[:, arm, :] = with_contrast[q]
    return {"var_y": var_y, "cov_y_tau": cov_y_tau, "var_tau": var_tau}


def oracle_agreement(raw, positions, expected) -> dict:
    actual = np.column_stack([raw[0][positions], raw[1][positions]])
    bound = RTOL * float(np.max(np.abs(expected)))
    error = float(np.max(np.abs(actual - expected)))
    tied = np.abs(expected[:, 0] - expected[:, 1]) <= bound
    arms_ok = bool(np.all((np.argmax(expected, axis=1) == (actual[:, 1] > actual[:, 0])) | tied))
    return {"max_abs_error": error, "bound": bound, "arm_agreement": arms_ok,
            "pass": bool(error <= bound and arms_ok)}


def checked_positions(chosen_positions, n_cand: int, rng: np.random.Generator) -> np.ndarray:
    """The model's 16 chosen candidates plus 48 others from stream 11, sorted."""
    chosen = np.asarray(chosen_positions, dtype=np.int64)
    rest = np.setdiff1d(np.arange(n_cand), chosen)
    extra = rng.choice(rest, size=min(48, len(rest)), replace=False)
    return np.sort(np.concatenate([chosen, extra]))


# ----------------------------------------------------------------------------
# the checks
# ----------------------------------------------------------------------------

def check_r0(point: Point, workdir: Path, label: str) -> tuple[dict, dict]:
    """Refit after a different global NumPy state: hyperparameters, likelihood, predictions."""
    out, arrays = {}, {}
    probe = np.vstack([point.X_comb[:32], point.X_comb[point.n_cand: point.n_cand + 32]])
    for name, first in (("tsr", point.tsr.trial_model), ("zero_offset", point.zo)):
        np.random.seed(20261207 if name == "tsr" else 7021262)
        np.random.standard_normal(1000)
        if name == "tsr":
            again = harness.tsr_fit(point.up, point.cfg, point.traj.ds, point.stage,
                                    workdir / f"{label}-r0").trial_model
        else:
            again = harness.zero_offset_fit(point.up, point.traj, point.problem)
        rec1, rec2 = tm.cmgp_record(first), tm.cmgp_record(again)
        p1, p2 = first.predict(probe), again.predict(probe)
        same_params = tm.used_parameters(rec1) == tm.used_parameters(rec2)
        same_ll = rec1["log_likelihood"] == rec2["log_likelihood"]
        same_pred = bool(np.array_equal(p1["mean_joint"], p2["mean_joint"])
                         and np.array_equal(p1["cov_joint"], p2["cov_joint"]))
        out[name] = {"first": rec1, "second": rec2, "same_parameters": same_params,
                     "same_log_likelihood": same_ll, "same_predictions": same_pred,
                     "pass": bool(same_params and same_ll and same_pred)}
        for tag, pred in (("first", p1), ("second", p2)):
            arrays[f"R0_{name}_{tag}_mean"] = np.asarray(pred["mean_joint"], dtype=np.float64)
            arrays[f"R0_{name}_{tag}_cov"] = np.asarray(pred["cov_joint"], dtype=np.float64)
    out["pass"] = bool(out["tsr"]["pass"] and out["zero_offset"]["pass"])
    return out, arrays


def check_p0(point: Point) -> tuple[dict, dict]:
    candidates = SimpleNamespace(x=point.problem.pool_X[point.cand_rows],
                                 indices=point.cand_rows.copy())
    reference = SimpleNamespace(x=np.asarray(point.problem.reference_X, dtype=np.float32))
    results = point.tsr.predict_mus(candidates, reference)
    cov = np.asarray(results["cov_joint_combined"], dtype=np.float64)
    mean = np.asarray(results["mean_joint_combined"], dtype=np.float64)
    same_cov = bool(np.array_equal(cov, point.tsr_joint.cov))
    mean_rel = rel_error(point.tsr_joint.mean, mean)
    record = {"cov_sha256_direct": digest(point.tsr_joint.cov), "cov_sha256_predict_mus": digest(cov),
              "covariance_bitwise": same_cov, "mean_max_relative_error": mean_rel,
              "pass": bool(same_cov and mean_rel <= P0_MEAN_RTOL)}
    return record, {"P0_mean_direct": point.tsr_joint.mean, "P0_mean_predict_mus": mean}


G0_KEYS = ("same_mean", "same_cov", "same_scores", "same_tau")


def check_g0(point: Point) -> tuple[dict, dict]:
    """v = 0 against TSR, bitwise; digests and score vectors kept for the checker."""
    out = {"tsr": {"mean_sha256": digest(point.tsr_joint.mean),
                   "cov_sha256": digest(point.tsr_joint.cov)}}
    tsr_raw = point.scorer(point.tsr_joint.cov, point.cand_rows, point.traj.rank)[0]
    tau_tsr = np.arange(8, dtype=np.float32)
    arrays = {"G0_tsr_raw0": tsr_raw[0], "G0_tsr_raw1": tsr_raw[1], "G0_tau_tsr": tau_tsr}
    for form, centered in (("centered", True), ("raw", False)):
        state, mean, cov = point.gauss(centered, v=0.0)
        raw = point.scorer(cov, point.cand_rows, point.traj.rank)[0]
        tau = tm.beta_tau(state, tau_tsr, np.ones(8))
        out[form] = {"same_mean": bool(np.array_equal(mean, point.tsr_joint.mean)),
                     "same_cov": bool(np.array_equal(cov, point.tsr_joint.cov)),
                     "same_scores": bool(np.array_equal(raw[0], tsr_raw[0])
                                         and np.array_equal(raw[1], tsr_raw[1])),
                     "same_tau": bool(np.array_equal(tau, tau_tsr.astype(np.float64))),
                     "mean_sha256": digest(mean), "cov_sha256": digest(cov)}
        out[form]["pass"] = all(out[form][k] for k in G0_KEYS)
        arrays.update({f"G0_{form}_raw0": raw[0], f"G0_{form}_raw1": raw[1],
                       f"G0_{form}_tau": tau})
    out["pass"] = bool(out["centered"]["pass"] and out["raw"]["pass"])
    return out, arrays


def check_g1(point: Point) -> tuple[dict, dict]:
    """Rank-one Gaussian beta update against the direct posterior under K + v h h'."""
    out, arrays = {}, {}
    parts = replay.gp_parts(point.tsr.trial_model)
    eta = point.eta_gpy
    positions = np.arange(G1_CANDIDATES)
    refs = np.arange(G1_REFERENCE)
    idx = layout_rows(point.n_cand, point.n_ref, positions, refs)
    X_test, o_test = block_inputs(point, positions, refs)
    X_eval_all = harness.as_float64_rows(point.problem.eval_X)   # as final_fits builds it
    X_eval = X_eval_all[:G1_EVAL]
    eval_mu = point.stage.eval_mu[:, :G1_EVAL]
    # TSR's residual mean at the first scoring rows, from GPy's alpha
    resid = [point.tsr_view.cross(tm.augment(X_eval, a)) @ point.tsr_view.alpha for a in (0, 1)]
    Xe = np.vstack([X_eval, X_eval])
    oe = np.repeat([0, 1], len(X_eval))
    passes = []
    for form, centered in (("centered", True), ("raw", False)):
        v_hat = point.gauss(centered)[0]["v"]
        shift = point.stage.mbar if centered else 0.0
        for tag, v in (("fixed", FIXED_V), ("vhat", v_hat)):
            if v == 0.0:
                out[f"{form}_{tag}"] = {"v": 0.0, "skipped": "v_hat = 0 (G0 covers it)"}
                continue
            state, mean, cov = point.gauss(centered, v=v)
            h_train = point.h_train(centered)
            h_block = point.h_layout(centered)[idx]
            m_block = point.base[idx]
            d_mean, d_cov, cond = independent_posterior(parts, eta, X_test, o_test, m_block,
                                                        v=v, h_train=h_train, h_test=h_block)
            # tau in float64 at the first scoring rows: Stage-1 CATE + residual + beta term,
            # with r(x,1) - r(x,0) from the final estimators' own code path
            delta_r = harness.eval_delta_r(point.tsr_view, state, point.stage, X_eval_all,
                                           centered)[:G1_EVAL]
            tau_mine = (eval_mu[1] - eval_mu[0]) + (resid[1] - resid[0]) \
                + (state["beta_bar"] - 1.0) * delta_r
            h_eval = np.concatenate([eval_mu[0] - shift, eval_mu[1] - shift])
            e_mean, _, _ = independent_posterior(parts, eta, Xe, oe, np.concatenate(eval_mu),
                                                 v=v, h_train=h_train, h_test=h_eval)
            tau_direct = e_mean[G1_EVAL:] - e_mean[:G1_EVAL]
            entry = {"v": v, "condition_number": cond,
                     "mean_relative_error": rel_error(mean[idx], d_mean),
                     "cov_relative_error": rel_error(cov[np.ix_(idx, idx)], d_cov),
                     "tau_relative_error": rel_error(tau_mine, tau_direct),
                     "inconclusive": bool(cond > CONDITION_LIMIT)}
            entry["pass"] = bool(max(entry["mean_relative_error"], entry["cov_relative_error"],
                                     entry["tau_relative_error"]) <= RTOL)
            out[f"{form}_{tag}"] = entry
            passes.append(entry["pass"] or entry["inconclusive"])
            key = f"G1_{form}_{tag}"
            arrays.update({f"{key}_mean_block": mean[idx], f"{key}_cov_block": cov[np.ix_(idx, idx)],
                           f"{key}_tau": tau_mine})
    arrays.update({"G1_positions": positions, "G1_reference_units": refs,
                   "G1_h_train_centered": point.h_train(True), "G1_h_train_raw": point.h_train(False)})
    out["inconclusive"] = any(v.get("inconclusive", False) for v in out.values()
                              if isinstance(v, dict))
    out["pass"] = all(passes)
    return out, arrays


def check_g2(point: Point) -> dict:
    parts = replay.gp_parts(point.tsr.trial_model)
    eta = point.eta_gpy
    out = {}
    for form, centered in (("centered", True), ("raw", False)):
        state = point.gauss(centered)[0]
        b, c, v_hat = state["b"], state["c"], state["v"]
        h = point.h_train(centered)
        grid = sorted(set(V_GRID) | ({v_hat / 2, v_hat, 2 * v_hat} if v_hat > 0 else set()))
        rows, worst, conds = [], 0.0, []
        for v in grid:
            closed = point.tsr_view.log_likelihood - 0.5 * math.log1p(v * c) \
                + 0.5 * v * b * b / (1.0 + v * c)
            chol, cond = independent_log_likelihood(parts, eta, v=v, h=h)
            rows.append({"v": v, "closed_form": closed, "cholesky": chol})
            worst = max(worst, abs(closed - chol) / abs(chol))
            conds.append(cond)
        at_hat = next(r["cholesky"] for r in rows if r["v"] == v_hat)
        best = max(r["cholesky"] for r in rows)
        out[form] = {"v_hat": v_hat, "grid": rows, "max_relative_gap": worst,
                     "best_minus_at_v_hat": best - at_hat, "max_condition_number": max(conds),
                     "inconclusive": bool(max(conds) > CONDITION_LIMIT)}
        out[form]["pass"] = bool(worst <= G2_RTOL and best - at_hat <= G2_SLACK)
    out["inconclusive"] = out["centered"]["inconclusive"] or out["raw"]["inconclusive"]
    out["pass"] = all(out[f]["pass"] or out[f]["inconclusive"] for f in ("centered", "raw"))
    return out


B0_KEYS = ("TSR", "PureRCT", "OffsetOnly_zero_scores", "tsr_mean_is_offset_plus_residual")


def check_b0(point: Point) -> tuple[dict, dict]:
    """One-hot and OffsetOnly-only weights, bitwise; digests and scores kept for the checker."""
    parts = harness.bma_parts(point.tsr, point.zo, point.stage, point.traj, point.problem)
    out, digests, arrays = {}, {}, {}
    for name, weights, joint in (("TSR", (1.0, 0.0, 0.0), point.tsr_joint),
                                 ("PureRCT", (0.0, 1.0, 0.0), point.zo_joint)):
        mean, cov = harness.bma_cov(parts, weights, point.stage, point.cand_rows,
                                    point.tsr_joint, point.zo_joint)
        mine = point.scorer(cov, point.cand_rows, point.traj.rank)[0]
        theirs = point.scorer(joint.cov, point.cand_rows, point.traj.rank)[0]
        out[name] = bool(np.array_equal(mean, joint.mean) and np.array_equal(cov, joint.cov)
                         and np.array_equal(mine[0], theirs[0])
                         and np.array_equal(mine[1], theirs[1]))
        digests[name] = {"mean_sha256": digest(mean), "cov_sha256": digest(cov),
                         "model_mean_sha256": digest(joint.mean),
                         "model_cov_sha256": digest(joint.cov)}
        arrays.update({f"B0_{name}_raw0": mine[0], f"B0_{name}_raw1": mine[1],
                       f"B0_{name}_model_raw0": theirs[0], f"B0_{name}_model_raw1": theirs[1]})
    _, cov = harness.bma_cov(parts, (0.0, 0.0, 1.0), point.stage, point.cand_rows,
                             point.tsr_joint, point.zo_joint)
    raw = point.scorer(cov, point.cand_rows, point.traj.rank)[0]
    out["OffsetOnly_zero_scores"] = bool(np.all(raw[0] == 0.0) and np.all(raw[1] == 0.0))
    arrays.update({"B0_OffsetOnly_raw0": raw[0], "B0_OffsetOnly_raw1": raw[1]})
    residual = point.tsr.trial_model.predict(point.X_comb)["mean_joint"]
    rebuilt = np.asarray(residual, dtype=np.float64).reshape(-1) + point.base
    out["tsr_mean_is_offset_plus_residual"] = bool(np.array_equal(point.tsr_joint.mean, rebuilt))
    digests["offset_plus_residual"] = {"rebuilt_sha256": digest(rebuilt),
                                       "tsr_mean_sha256": digest(point.tsr_joint.mean)}
    out["pass"] = all(out[k] for k in B0_KEYS)
    out["digests"] = digests
    return out, arrays


def check_b1(point: Point) -> tuple[dict, dict]:
    out, arrays = {}, {}
    eta = point.eta_regen
    out["eta_regenerated"] = bool(np.array_equal(eta, np.asarray(point.tsr.eta_trial)))
    targets = {"TSR": point.eta_gpy, "PureRCT": point.y_gpy}
    for name, view in (("TSR", point.tsr_view), ("PureRCT", point.zo_view)):
        parts = replay.gp_parts(view.cmgp)
        value, cond = independent_log_likelihood(parts, targets[name])
        out[name] = {"gpy": view.log_likelihood, "independent": value,
                     "relative_error": abs(view.log_likelihood - value) / abs(value),
                     "condition_number": cond, "inconclusive": bool(cond > CONDITION_LIMIT)}
        out[name]["pass"] = out[name]["relative_error"] <= RTOL
        if point.n == 64:
            mine = tm.loo_terms(view)
            theirs = independent_loo(parts, targets[name])
            out[name]["loo_relative_error"] = rel_error(mine, theirs)
            out[name]["pass"] = bool(out[name]["pass"]
                                     and out[name]["loo_relative_error"] <= RTOL)
            arrays[f"B1_loo_{name}"] = mine
    noise, total = offset_only_independent(eta, point.arms)
    harness_oo = tm.offset_only_state(point.tsr.eta_trial, point.arms)
    out["OffsetOnly"] = {"noise_harness": harness_oo["noise_variance"], "noise_independent": noise,
                         "log_likelihood_harness": harness_oo["log_likelihood"],
                         "log_likelihood_independent": total}
    out["OffsetOnly"]["pass"] = bool(
        rel_error(harness_oo["noise_variance"], noise) <= RTOL
        and abs(harness_oo["log_likelihood"] - total) <= RTOL * abs(total))
    out["inconclusive"] = out["TSR"]["inconclusive"] or out["PureRCT"]["inconclusive"]
    out["pass"] = bool(out["eta_regenerated"] and out["OffsetOnly"]["pass"] and all(
        out[k]["pass"] or out[k]["inconclusive"] for k in ("TSR", "PureRCT")))
    return out, arrays


def check_z0(point: Point, workdir: Path, label: str) -> tuple[dict, dict]:
    rct = point.up.train_purerct(ds_train=point.traj.ds, job_dir=workdir / f"{label}-z0",
                                 config=dict(point.cfg["models"]["purerct"]))
    theirs = rct.regressor.model.predict(point.X_comb)
    mean = np.asarray(theirs["mean_joint"], dtype=np.float64).reshape(-1)
    cov = np.asarray(theirs["cov_joint"], dtype=np.float64)
    record = {"zero_offset": point.zo_joint.record,
              "purerct": tm.cmgp_record(rct.regressor.model),
              "zero_offset_cov_sha256": digest(point.zo_joint.cov),
              "purerct_cov_sha256": digest(cov),
              "mean_relative_error": rel_error(point.zo_joint.mean, mean),
              "cov_relative_error": rel_error(point.zo_joint.cov, cov)}
    record["pass"] = bool(record["mean_relative_error"] <= Z0_RTOL
                          and record["cov_relative_error"] <= Z0_RTOL)
    # the full joint means and G1's block (16 candidates, 64 references) of both covariances
    idx = layout_rows(point.n_cand, point.n_ref, np.arange(G1_CANDIDATES), np.arange(G1_REFERENCE))
    arrays = {"Z0_zero_offset_mean": point.zo_joint.mean, "Z0_purerct_mean": mean,
              "Z0_zero_offset_cov_block": point.zo_joint.cov[np.ix_(idx, idx)],
              "Z0_purerct_cov_block": cov[np.ix_(idx, idx)]}
    return record, arrays


def score_checks(point: Point, model: str, mech_index: int) -> tuple[dict, dict]:
    """O1 (and B2 for mix_fixed) for one model at one point; degenerate when max score < 1e-8."""
    mean, cov = point.model_cov(model)
    raw, chosen, _ = point.scorer(cov, point.cand_rows, point.traj.rank)
    largest = float(max(np.max(raw[0]), np.max(raw[1])))
    key = f"{model}_n{point.n}"
    if largest < DEGENERATE:   # the scores are kept, so the checker can confirm the call
        return ({"model": model, "n": point.n, "largest_score": largest, "degenerate": True},
                {f"O1_{key}_raw0": raw[0], f"O1_{key}_raw1": raw[1]})
    rng = harness.stream(point.problem.seed, harness.STREAMS["admission_candidates"],
                         mech_index, point.n, MODELS.index(model))
    positions = checked_positions(chosen["positions"], point.n_cand, rng)
    inputs = oracle_inputs(cov, point.n_cand, point.n_ref, positions)
    expected = replay.oracle_scores(cov, point.n_cand, point.n_ref, positions)
    record = {"model": model, "n": point.n, "largest_score": largest, "degenerate": False,
              "O1": oracle_agreement(raw, positions, expected)}
    arrays = {f"O1_{key}_raw0": raw[0], f"O1_{key}_raw1": raw[1],
              f"O1_{key}_positions": positions, f"O1_{key}_var_y": inputs["var_y"],
              f"O1_{key}_cov_y_tau": inputs["cov_y_tau"], f"O1_{key}_var_tau": inputs["var_tau"]}
    if model == "mix_fixed":
        b2, b2_arrays = check_b2(point, positions, mean, cov, raw)
        record["B2"] = b2
        arrays.update({f"B2_{key}_{k}": v for k, v in b2_arrays.items()})
    return record, arrays


def check_b2(point: Point, positions, mean, cov, raw) -> tuple[dict, dict]:
    """The fixed-weight mixture against Stage 0's LCM posteriors, rebuilt from scratch."""
    refs = np.arange(point.n_ref)
    idx = layout_rows(point.n_cand, point.n_ref, positions, refs)
    X_test, o_test = block_inputs(point, positions, refs)
    base = point.base[idx]
    tsr_parts = replay.gp_parts(point.tsr.trial_model)
    zo_parts = replay.gp_parts(point.zo)
    mu_tsr, c_tsr, cond1 = independent_posterior(tsr_parts, point.eta_gpy, X_test, o_test, base)
    mu_zo, c_zo, cond2 = independent_posterior(zo_parts, point.y_gpy, X_test, o_test,
                                               np.zeros(len(idx)))
    noise, _ = offset_only_independent(point.eta_regen, point.arms)
    c_oo = np.diag(np.asarray(noise)[o_test])
    w = FIXED_WEIGHTS
    mu = w[0] * mu_tsr + w[1] * mu_zo + w[2] * base
    c = (w[0] * (c_tsr + np.outer(mu_tsr - mu, mu_tsr - mu))
         + w[1] * (c_zo + np.outer(mu_zo - mu, mu_zo - mu))
         + w[2] * (c_oo + np.outer(base - mu, base - mu)))
    n_pos = len(positions)
    expected = replay.oracle_scores(c, n_pos, point.n_ref, np.arange(n_pos))
    actual = np.column_stack([raw[0][positions], raw[1][positions]])
    record = {"mean_relative_error": rel_error(mean[idx], mu),
              "cov_relative_error": rel_error(cov[np.ix_(idx, idx)], c),
              "score_relative_error": rel_error(actual, expected),
              "condition_number": max(cond1, cond2),
              "inconclusive": bool(max(cond1, cond2) > CONDITION_LIMIT)}
    record["pass"] = bool(max(record["mean_relative_error"], record["cov_relative_error"],
                              record["score_relative_error"]) <= RTOL)
    return record, {"mean_block": mean[idx]}


# ----------------------------------------------------------------------------
# admission driver
# ----------------------------------------------------------------------------

def point_record(point: Point) -> dict:
    return {"n": point.n, "rows": point.rows.tolist(), "arms": point.arms.tolist(),
            "n_candidates": point.n_cand, "tsr": point.tsr_joint.record,
            "zero_offset": point.zo_joint.record, "mbar": point.stage.mbar}


def guarded(check, *args) -> tuple[dict, dict]:
    """Run one check; a method exception is a failing check with its error kept.

    Infrastructure faults are re-raised (the admission is rerun, never recorded).
    Returns (record, arrays) for checks that return a record alone too.
    """
    try:
        result = check(*args)
    except Exception as exc:
        if stage0.is_infrastructure(exc):
            raise
        return {"pass": False, "error": stage0.failure(exc)}, {}
    return result if isinstance(result, tuple) else (result, {})


def failed_score_check(model: str, n: int, exc: BaseException) -> dict:
    record = {"model": model, "n": n, "degenerate": False, "error": stage0.failure(exc),
              "O1": {"pass": False}}
    if model == "mix_fixed":
        record["B2"] = {"pass": False, "inconclusive": False}
    return record


def admit_mechanism(up, cfg, mechanism: dict, mech_index: int, workdir: Path):
    design = cfg["design"]
    seed = cfg["seeds"]["smoke"]
    problem = harness.make_problem(up, mechanism, design, seed)
    order = harness.uniform_order(seed, design["n_pool"])
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    up.set_seed(seed)
    traj = harness.Trajectory(up, "uniform", problem, rank, harness.obs_data_of(problem))
    pilot = order[: design["pilot"]]
    traj.reveal(pilot, problem.pool_arms[pilot])
    stage = harness.fit_stage1(up, cfg, problem, workdir)
    record = {"mechanism": mechanism["id"], "points": {}, "fits": {}, "score_checks": {},
              "errors": []}
    arrays: dict[str, np.ndarray] = {
        "stage1_mu0_pool": np.asarray(stage.cache["mu0_hat"]),
        "stage1_mu1_pool": np.asarray(stage.cache["mu1_hat"]),
        "stage1_mu_reference": stage.ref_mu, "stage1_mu_eval": stage.eval_mu,
        "stage1_mu_obs": stage.obs_mu}
    pending = {32: list(MODELS), 64: list(MODELS)}
    resolved = {32: {}, 64: {}}
    for n in (32, 48, 64, 80, 96, 112):
        while len(traj.rows) < n:
            start = len(traj.rows)
            rows = order[start: start + design["batch"]]
            traj.reveal(rows, problem.pool_arms[rows])
        home = 32 if n < 64 else 64
        full = n in (32, 64)
        todo = pending[home] if (full or pending[home]) else []
        if not full and not todo:
            continue
        label = f"{mechanism['id']}-n{n}"
        try:
            point = Point(up, cfg, problem, stage, traj, workdir, label)
        except Exception as exc:   # the fits themselves failed: a failing admission point
            if stage0.is_infrastructure(exc):
                raise
            record["errors"].append({"n": n, **stage0.failure(exc)})
            break
        record["fits"][str(n)] = point_record(point)
        arrays.update({f"n{n}_train_rows": point.rows, f"n{n}_train_arms": point.arms,
                       f"n{n}_train_y": point.y, f"n{n}_cand_rows": point.cand_rows})
        if full:
            entry = point_record(point)
            for name, check, extra in (("R0", check_r0, (workdir, label)), ("P0", check_p0, ()),
                                       ("G0", check_g0, ()), ("G1", check_g1, ()),
                                       ("G2", check_g2, ()), ("B0", check_b0, ()),
                                       ("B1", check_b1, ()), ("Z0", check_z0, (workdir, label))):
                entry[name], a = guarded(check, point, *extra)
                arrays.update({f"n{n}_{k}": v for k, v in a.items()})
            record["points"][str(n)] = entry
        still = []
        for model in todo:
            try:
                result, a = score_checks(point, model, mech_index)
            except Exception as exc:
                if stage0.is_infrastructure(exc):
                    raise
                result, a = failed_score_check(model, point.n, exc), {}
            arrays.update(a)
            if result["degenerate"]:
                still.append(model)
                resolved[home].setdefault(model, []).append(result)
            else:
                resolved[home][model] = resolved[home].get(model, []) + [result]
        pending[home] = still
        del point
    for home in (32, 64):
        record["score_checks"][str(home)] = {
            model: {"attempts": resolved[home].get(model, []),
                    "conclusive": model not in pending[home]} for model in MODELS}
    record["data"] = {"order_sha256": stage0.array_sha256(order),
                      "pool_X_sha256": stage0.array_sha256(problem.pool_X),
                      "reference_X_sha256": stage0.array_sha256(problem.reference_X)}
    return record, arrays


def mechanism_verdict(record: dict) -> dict:
    """Pass/fail per check; score checks: inconclusive when degenerate at every allowed fit."""
    verdict, inconclusive = {}, []
    for error in record.get("errors", []):
        verdict[f"fits@{error['n']}"] = False
    for n, entry in record["points"].items():
        for check in ("R0", "P0", "G0", "G1", "G2", "B0", "B1", "Z0"):
            verdict[f"{check}@{n}"] = bool(entry[check]["pass"])
            if entry[check].get("inconclusive"):
                inconclusive.append(f"{check}@{n}")
    for n, models in record["score_checks"].items():
        for model, result in models.items():
            if not result["conclusive"]:
                inconclusive.append(f"O1:{model}@{n}")
                if model == "mix_fixed":   # B2 checks the mixture's own candidates
                    inconclusive.append(f"B2@{n}")
                continue
            final = result["attempts"][-1]
            verdict[f"O1:{model}@{n}"] = bool(final["O1"]["pass"])
            if model == "mix_fixed":
                verdict[f"B2@{n}"] = bool(final["B2"]["pass"] or final["B2"]["inconclusive"])
                if final["B2"]["inconclusive"]:
                    inconclusive.append(f"B2@{n}")
    return {"checks": verdict, "inconclusive": sorted(inconclusive),
            "pass": all(verdict.values())}


# ----------------------------------------------------------------------------
# L1: information flow
# ----------------------------------------------------------------------------

class PerturbedOracle:
    """The perturbed world's outcomes (n_pool, 2), float32: the stream-12 draws, with each
    (row, arm) pair the real trajectory revealed set back to its real outcome."""

    def __init__(self, real_rows, real_arms, real_y, fresh: np.ndarray):
        outcomes = np.array(fresh, dtype=np.float32, copy=True)
        outcomes[np.asarray(real_rows, dtype=np.int64), np.asarray(real_arms, dtype=np.int64)] = (
            np.asarray(real_y, dtype=np.float32))
        self.outcomes = outcomes

    def reveal(self, rows, arms) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        arms = np.asarray(arms, dtype=np.int64)
        if not np.isin(arms, (0, 1)).all():
            raise ValueError("arms must be 0 or 1")
        return self.outcomes[rows, arms].copy()


class Sentinel:
    """Stands in for Stage 1 in the zero-offset arm's perturbed world: any use raises."""

    def __getattr__(self, name):
        raise RuntimeError(f"the zero-offset arm touched Stage 1 ({name})")


class Untouchable:
    """Stands in for a Stage-1 field that acquisition must not read: any use raises."""

    def __init__(self, label: str):
        object.__setattr__(self, "_label", label)

    def _touched(self, *args, **kwargs):
        raise RuntimeError(f"acquisition touched {object.__getattribute__(self, '_label')}")

    def __getattr__(self, name):
        raise RuntimeError(f"acquisition touched {object.__getattribute__(self, '_label')} "
                           f"({name})")

    __getitem__ = __len__ = __iter__ = __array__ = __float__ = __bool__ = _touched
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _touched
    __truediv__ = __rtruediv__ = __neg__ = __matmul__ = __rmatmul__ = _touched


def two_batches(up, cfg, problem, stage, rank, pilot, arm: str, workdir: Path, shared=None,
                oracle=None) -> dict:
    obs = None if arm == "rdesign_zero_offset" else harness.obs_data_of(problem)
    traj = harness.Trajectory(up, arm, problem, rank, obs, oracle=oracle)
    traj.reveal(pilot, problem.pool_arms[pilot])
    scorer = harness.Scorer(up, cfg["design"])
    frozen = {}
    for k in (1, 2):
        traj.batches.append(harness.acquisition_step(
            up, cfg, problem, stage, traj, k, scorer, workdir,
            shared if k == 1 else None, frozen))
    return {"rows": traj.rows, "arms": traj.arms, "y": traj.y,
            "s0": [traj.arrays[f"s0__{arm}__{k}"] for k in (1, 2)],
            "s1": [traj.arrays[f"s1__{arm}__{k}"] for k in (1, 2)]}


def l1_mechanism(up, cfg, mechanism: dict, mech_index: int, workdir: Path):
    design = cfg["design"]
    seed = cfg["seeds"]["smoke"]
    problem = harness.make_problem(up, mechanism, design, seed)
    order = harness.uniform_order(seed, design["n_pool"])
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    pilot = order[: design["pilot"]]
    up.set_seed(seed)
    base = harness.Trajectory(up, "uniform", problem, rank, harness.obs_data_of(problem))
    base.reveal(pilot, problem.pool_arms[pilot])
    stage = harness.fit_stage1(up, cfg, problem, workdir)
    shared = harness.shared_pilot(up, cfg, problem, stage, base, workdir / "l1-pilot")
    if shared.errors:
        raise next(iter(shared.errors.values()))

    rng = harness.stream(seed, harness.STREAMS["l1"], mech_index)
    fresh = (rng.standard_normal((design["n_pool"], 2)) * 10.0).astype(np.float32)
    fresh_eval_X = rng.uniform(-2.0, 2.0, size=problem.eval_X.shape)
    fresh_eval_tau = rng.standard_normal(len(problem.eval_tau))
    fresh_obs_Y = (rng.standard_normal(len(problem.obs_Y)) * 10.0).astype(np.float32)
    perturbation = {"outcomes_sha256": digest(fresh), "eval_X_sha256": digest(fresh_eval_X),
                    "eval_tau_sha256": digest(fresh_eval_tau), "obs_Y_sha256": digest(fresh_obs_Y)}

    # In the perturbed world Stage 1's predictions on the scoring rows are untouchable; the
    # Stage-1-only TSR fit holds no trial data and its dataset reveals nothing.
    world_stage = dataclasses.replace(
        stage, eval_mu=Untouchable("Stage-1 predictions on the scoring rows"),
        eval_tau32=Untouchable("the Stage-1 CATE on the scoring rows"))
    record, arrays = {"mechanism": mechanism["id"], "arms": {}}, {}
    for arm in harness.ADAPTIVE:
        try:
            real = two_batches(up, cfg, problem, stage, rank, pilot, arm, workdir / f"l1-{arm}",
                               shared=shared)
        except Exception as exc:
            if stage0.is_infrastructure(exc):
                raise
            record["arms"][arm] = {"pass": False, "error": {"world": "real",
                                                            **stage0.failure(exc)}}
            continue
        world = copy.copy(problem)
        world.eval_X, world.eval_tau = fresh_eval_X, fresh_eval_tau
        world.oracle = PerturbedOracle(real["rows"], real["arms"], real["y"], fresh)
        arm_stage = world_stage
        if arm == "rdesign_zero_offset":
            world.obs_Y = fresh_obs_Y
            arm_stage = Sentinel()
        # digests of what this world was built from, for the checker to regenerate stream 12
        world_inputs = {"outcomes_sha256": digest(world.oracle.outcomes),
                        "eval_X_sha256": digest(world.eval_X),
                        "eval_tau_sha256": digest(world.eval_tau),
                        "obs_Y_sha256": digest(world.obs_Y)}
        try:
            other = two_batches(up, cfg, world, arm_stage, rank, pilot, arm,
                                workdir / f"l1-{arm}-world", oracle=world.oracle)
        except Exception as exc:   # e.g. the arm read something the sentinels guard
            if stage0.is_infrastructure(exc):
                raise
            record["arms"][arm] = {"pass": False, "world_inputs": world_inputs,
                                   "error": {"world": "perturbed", **stage0.failure(exc)}}
            arrays[f"{mechanism['id']}_{arm}_real_rows"] = real["rows"]
            arrays[f"{mechanism['id']}_{arm}_real_arms"] = real["arms"]
            continue
        same = {"rows": bool(np.array_equal(real["rows"], other["rows"])),
                "arms": bool(np.array_equal(real["arms"], other["arms"])),
                "scores": bool(all(np.array_equal(a, b) for a, b in zip(
                    real["s0"] + real["s1"], other["s0"] + other["s1"])))}
        record["arms"][arm] = {**same, "pass": all(same.values()), "world_inputs": world_inputs}
        for tag, result in (("real", real), ("world", other)):
            arrays[f"{mechanism['id']}_{arm}_{tag}_rows"] = result["rows"]
            arrays[f"{mechanism['id']}_{arm}_{tag}_arms"] = result["arms"]
            for k in (1, 2):
                arrays[f"{mechanism['id']}_{arm}_{tag}_s0_{k}"] = result["s0"][k - 1]
                arrays[f"{mechanism['id']}_{arm}_{tag}_s1_{k}"] = result["s1"][k - 1]
    record["perturbation"] = perturbation
    record["pass"] = all(v["pass"] for v in record["arms"].values())
    return record, arrays


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--upstream-tar", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-id", default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args(argv)
    cfg = harness.load_config(args.config)
    out = args.output / "admission"
    if (out / "admission.json").exists():
        raise SystemExit(f"{out / 'admission.json'} exists; admission is written once")
    harness.require_cuda(args.allow_cpu)
    import torch

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    identity = harness.run_identity(args)
    up = ru.load_upstream(args.upstream)
    started = time.perf_counter()
    mechanisms = {m["id"]: m for m in cfg["mechanisms"]}
    index = {m["id"]: i for i, m in enumerate(cfg["mechanisms"])}
    records, verdicts, arrays, l1_records, l1_arrays = {}, {}, {}, {}, {}
    try:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            work = Path(tmp)
            for mid in cfg["admission"]["mechanisms"]:
                try:
                    rec, arr = admit_mechanism(up, cfg, mechanisms[mid], index[mid], work)
                    records[mid], verdicts[mid] = rec, mechanism_verdict(rec)
                except Exception as exc:   # Stage 1 or the trajectory itself failed
                    if stage0.is_infrastructure(exc):
                        raise
                    records[mid] = {"mechanism": mid, "error": stage0.failure(exc)}
                    verdicts[mid] = {"checks": {"setup": False}, "inconclusive": [],
                                     "pass": False}
                    arr = {}
                arrays.update({f"{mid}_{k}": v for k, v in arr.items()})
            for mechanism in cfg["mechanisms"]:
                try:
                    rec, arr = l1_mechanism(up, cfg, mechanism, index[mechanism["id"]], work)
                except Exception as exc:
                    if stage0.is_infrastructure(exc):
                        raise
                    rec, arr = {"mechanism": mechanism["id"], "arms": {}, "pass": False,
                                "error": stage0.failure(exc)}, {}
                l1_records[mechanism["id"]] = rec
                l1_arrays.update(arr)
    except Exception as exc:
        if stage0.is_infrastructure(exc):
            print(f"INFRASTRUCTURE in admission: {stage0.failure(exc)}", flush=True)
            return 3
        raise
    pc_inconclusive = [c for c in verdicts.get("PC", {}).get("inconclusive", [])]
    admission = {
        "schema": SCHEMA,
        "admission": "pass" if (all(v["pass"] for v in verdicts.values()) and not pc_inconclusive
                                and all(r["pass"] for r in l1_records.values())) else "fail",
        "verdicts": verdicts, "pc_inconclusive": pc_inconclusive,
        "l1": {k: {"pass": v["pass"], "arms": v["arms"],
                   **({"perturbation": v["perturbation"]} if "perturbation" in v else {}),
                   **({"error": v["error"]} if "error" in v else {})}
               for k, v in l1_records.items()},
        "mechanisms": records,
        "settings": {"degenerate_score": DEGENERATE, "rtol": RTOL, "g2_rtol": G2_RTOL,
                     "g2_slack": G2_SLACK, "z0_rtol": Z0_RTOL, "p0_mean_rtol": P0_MEAN_RTOL,
                     "condition_limit": CONDITION_LIMIT, "fixed_v": FIXED_V,
                     "fixed_weights": FIXED_WEIGHTS, "v_grid": V_GRID,
                     "g1_block": [G1_CANDIDATES, G1_REFERENCE, G1_EVAL],
                     "points": {str(k): list(v) for k, v in POINTS.items()},
                     "models": MODELS},
        "seconds": time.perf_counter() - started, "identity": identity,
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "arrays.npz", **arrays)
    np.savez_compressed(out / "l1.npz", **l1_arrays)
    (out / "admission.json").write_text(
        json.dumps(ru.jsonable(admission), indent=1, allow_nan=False) + "\n")
    print(json.dumps({"admission": admission["admission"],
                      "verdicts": {k: {"pass": v["pass"], "inconclusive": v["inconclusive"]}
                                   for k, v in verdicts.items()},
                      "l1": {k: v["pass"] for k, v in l1_records.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
