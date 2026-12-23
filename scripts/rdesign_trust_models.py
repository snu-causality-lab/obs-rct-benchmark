"""Trust models over the authors' fitted CMGP objects (docs/RDESIGN_TRUST.md, Trust models).

Everything here reads a fitted upstream CMGP through GPy's own training order,
Cholesky factor and alpha vector, so that a trust model with no activation
returns the authors' TSR quantities unchanged:

- Gaussian beta: y = mbar + beta * (m - mbar) + delta + eps (centered, the arm and
  the primary estimator) or y = beta * m + delta + eps (the handoff's uncentered
  form, a secondary estimator), with beta ~ N(1, v) and v re-learned by ML-II.
- BMA over TSR, PureRCT (zero-offset CMGP) and OffsetOnly, weighted by plug-in
  marginal likelihood (primary) or by closed-form leave-one-out densities (secondary).
- The authors' closed-form R-EPIG-tau scores, the strict arm rule and the frozen
  top-k tie rule.

The independent checker shares none of this code.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import cho_solve

NOISE_BOUNDS = (1e-6, 1e2)       # the authors' CMGP likelihood bounds (cmgp.py, lines 699-701)
LOG_2PI = math.log(2.0 * math.pi)
CLOSED_FORM_CONFIG = {"acquisition_function": "cepig_tau", "task_type": "shift"}


# ----------------------------------------------------------------------------
# fitted CMGP views
# ----------------------------------------------------------------------------

def gpy_order(arms: np.ndarray) -> np.ndarray:
    """Positions of the training rows in GPy's order: control rows, then treated, each in order."""
    arms = np.asarray(arms).reshape(-1)
    return np.concatenate([np.flatnonzero(arms == 0), np.flatnonzero(arms == 1)])


class FitView:
    """What the trust models read from one fitted upstream CMGP (GPy exact LCM)."""

    def __init__(self, cmgp):
        gp = cmgp.model
        # b, c, the LOO terms and the log likelihoods compared across BMA models are on the
        # outcomes' own scale only if GPy neither standardizes them nor adds a prior mean.
        if getattr(gp, "normalizer", None) is not None or getattr(gp, "mean_function",
                                                                  None) is not None:
            raise ValueError("the trust models need a CMGP without outcome normalizer or "
                             "mean function")
        self.cmgp = cmgp
        self.gp = gp
        self.X = np.asarray(gp.X, dtype=np.float64)              # covariates + output index
        # the targets GPy's inference conditioned on (equal to gp.Y without a normalizer)
        self.Y = np.asarray(gp.Y_normalized, dtype=np.float64).reshape(-1)
        posterior = gp.posterior
        self.L = np.asarray(posterior.woodbury_chol, dtype=np.float64)
        self.alpha = np.asarray(posterior.woodbury_vector, dtype=np.float64).reshape(-1)
        self.log_likelihood = float(gp.log_likelihood())
        self.n = len(self.Y)

    def check_training(self, X: np.ndarray, arms: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Assert that GPy holds these rows in gpy_order; return that order."""
        order = gpy_order(arms)
        X = np.asarray(X, dtype=np.float64)
        expected_X = np.column_stack([X[order], np.asarray(arms, dtype=np.float64)[order]])
        if self.X.shape != expected_X.shape or not np.array_equal(self.X, expected_X):
            raise ValueError("GPy training inputs differ from the trajectory's rows")
        expected_Y = np.asarray(targets, dtype=np.float32).astype(np.float64)[order]
        if not np.array_equal(self.Y, expected_Y):
            raise ValueError("GPy training targets differ from the trajectory's outcomes")
        return order

    def solve(self, vector: np.ndarray) -> np.ndarray:
        """A^{-1} v with GPy's factor of A = K + diag(noise) + jitter."""
        return cho_solve((self.L, True), np.asarray(vector, dtype=np.float64))

    def cross(self, X_aug: np.ndarray) -> np.ndarray:
        """K(X_aug, X_train) from the fitted LCM kernel; X_aug carries the output index."""
        return np.asarray(self.gp.kern.K(X_aug, self.X), dtype=np.float64)

    def inverse_diagonal(self) -> np.ndarray:
        """diag(A^{-1}) from GPy's factor."""
        L_inv = np.linalg.inv(self.L)
        return np.einsum("ij,ij->j", L_inv, L_inv)


def augment(X: np.ndarray, arm: int) -> np.ndarray:
    """Rows of X with the output-index column the CMGP uses for arm `arm`."""
    X = np.asarray(X, dtype=np.float64)
    return np.column_stack([X, np.full(len(X), float(arm))])


def joint_inputs(X: np.ndarray) -> np.ndarray:
    """[X with output 0; X with output 1], the layout of CMGP.predict."""
    return np.vstack([augment(X, 0), augment(X, 1)])


def cmgp_record(cmgp) -> dict:
    """Fitted hyperparameters, likelihood and optimizer status of one CMGP (the checker's input)."""
    model = cmgp.model
    kern = getattr(model.kern, "sum", model.kern)
    record = {"log_likelihood": float(model.log_likelihood()),
              "num_outputs": int(cmgp.dim_outcome), "n_train": int(model.X.shape[0])}
    for q in (0, 1):
        icm = getattr(kern, f"ICM{q}")
        W = np.asarray(icm.B.W, dtype=np.float64)
        kappa = np.asarray(icm.B.kappa, dtype=np.float64)
        record[f"ICM{q}"] = {
            "rbf_variance": float(np.asarray(icm.rbf.variance, dtype=np.float64)[0]),
            "rbf_lengthscale": [float(v) for v in np.asarray(icm.rbf.lengthscale,
                                                             dtype=np.float64)],
            "W": [[float(v) for v in row] for row in W[:2]],
            "kappa": [float(v) for v in kappa[:2]],
        }
    noise = model.mixed_noise
    record["noise_variance"] = [
        float(np.asarray(noise.Gaussian_noise_0.variance, dtype=np.float64)[0]),
        float(np.asarray(noise.Gaussian_noise_1.variance, dtype=np.float64)[0])]
    runs = getattr(model, "optimization_runs", [])
    if runs:
        run = runs[-1]
        record["optimizer"] = {"status": str(getattr(run, "status", None)),
                               "function_evaluations": getattr(run, "funct_eval", None),
                               "f_opt": None if getattr(run, "f_opt", None) is None
                               else float(run.f_opt)}
    # W rows beyond the two outputs used are GPy's random initial values: they never enter
    # the likelihood or the predictions, so they are not recorded or compared.
    return record


def used_parameters(record: dict) -> list[float]:
    """The hyperparameters that enter the likelihood, flattened in a fixed order (R0)."""
    values = []
    for q in (0, 1):
        icm = record[f"ICM{q}"]
        values += [icm["rbf_variance"], *icm["rbf_lengthscale"],
                   *[v for row in icm["W"] for v in row], *icm["kappa"]]
    return values + list(record["noise_variance"])


# ----------------------------------------------------------------------------
# Gaussian beta
# ----------------------------------------------------------------------------

def beta_state(view: FitView, h_train: np.ndarray, v: float | None = None) -> dict:
    """ML-II prior scale v (or a given v) and the posterior of beta for basis h.

    h_train is in GPy's training order. b = h' alpha with GPy's alpha = A^{-1} eta,
    c = h' A^{-1} h with GPy's factor. v_hat = max(0, (b^2 - c) / c^2).
    """
    h = np.asarray(h_train, dtype=np.float64)
    a_h = view.solve(h)
    c = float(h @ a_h)
    b = float(h @ view.alpha)
    valid = bool(np.isfinite(c) and c > 0.0 and np.isfinite(b))
    z2 = b * b / c if valid else float("nan")
    if v is None:
        v = max(0.0, (b * b - c) / (c * c)) if valid else 0.0
    v = float(v)
    if v > 0.0:
        beta_bar = 1.0 + v * b / (1.0 + v * c)
        var_beta = v / (1.0 + v * c)
    else:
        beta_bar, var_beta = 1.0, 0.0
    return {"b": b, "c": c, "z2": z2, "v": v, "beta_bar": beta_bar, "var_beta": var_beta,
            "valid": valid, "_a_h": a_h}


def beta_r(view: FitView, state: dict, h_test: np.ndarray, X_test_aug: np.ndarray) -> np.ndarray:
    """r = h* - K*' A^{-1} h at the test inputs (any layout)."""
    return np.asarray(h_test, dtype=np.float64) - view.cross(X_test_aug) @ state["_a_h"]


def beta_predictive(state: dict, mean: np.ndarray, cov: np.ndarray, r: np.ndarray):
    """Gaussian beta mean and covariance from TSR's; TSR's unchanged when v = 0."""
    if state["v"] == 0.0:
        return mean, cov
    new_mean = mean + (state["beta_bar"] - 1.0) * r
    new_cov = cov + state["var_beta"] * np.outer(r, r)
    return new_mean, new_cov


def beta_tau(state: dict, tau_tsr: np.ndarray, delta_r: np.ndarray) -> np.ndarray:
    """tau_beta = tau_TSR + (beta_bar - 1) (r(x,1) - r(x,0)); TSR's (as float64) when v = 0."""
    tau = np.asarray(tau_tsr).astype(np.float64)
    if state["v"] == 0.0:
        return tau
    return tau + (state["beta_bar"] - 1.0) * np.asarray(delta_r, dtype=np.float64)


def public(state: dict) -> dict:
    return {k: v for k, v in state.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------
# BMA
# ----------------------------------------------------------------------------

def offset_only_state(eta: np.ndarray, arms: np.ndarray) -> dict:
    """OffsetOnly: y = m + eps with per-arm ML noise in the CMGP noise bounds."""
    eta = np.asarray(eta, dtype=np.float32).astype(np.float64)
    arms = np.asarray(arms).astype(np.int64).reshape(-1)
    noise = []
    for arm in (0, 1):
        mask = arms == arm
        raw = float(np.mean(eta[mask] ** 2)) if mask.any() else float("nan")
        noise.append(float(np.clip(raw, *NOISE_BOUNDS)) if np.isfinite(raw) else NOISE_BOUNDS[1])
    per_row = np.asarray(noise)[arms]
    terms = -0.5 * (LOG_2PI + np.log(per_row) + eta ** 2 / per_row)
    return {"noise_variance": noise, "log_likelihood": float(math.fsum(terms.tolist())),
            "n": [int(np.sum(arms == 0)), int(np.sum(arms == 1))]}


def weights_from(logs: list[float]) -> list[float]:
    """w_k proportional to exp(l_k), computed as exp(l_k - max l) normalized."""
    logs = np.asarray(logs, dtype=np.float64)
    if not np.isfinite(logs).all():
        raise FloatingPointError("non-finite model log likelihood")
    shifted = np.exp(logs - logs.max())
    return [float(v) for v in shifted / shifted.sum()]


def mixture(weights, means, covs):
    """Moment-matched Gaussian of a weighted mixture; a one-hot mixture returns its component.

    covs entries may be full matrices or 1-D diagonals (OffsetOnly). Components with
    weight exactly zero are skipped.
    """
    active = [k for k, w in enumerate(weights) if w > 0.0]
    if len(active) == 1:
        k = active[0]
        cov = covs[k] if np.ndim(covs[k]) == 2 else np.diag(covs[k])
        return means[k], cov
    mean = sum(weights[k] * np.asarray(means[k], dtype=np.float64) for k in active)
    full = [k for k in active if np.ndim(covs[k]) == 2]
    cov = np.zeros((len(mean), len(mean)), dtype=np.float64)
    for k in full:
        cov += weights[k] * covs[k]
    diagonal = np.arange(len(mean))
    for k in active:
        if np.ndim(covs[k]) == 1:
            cov[diagonal, diagonal] += weights[k] * np.asarray(covs[k], dtype=np.float64)
    spread = np.column_stack([math.sqrt(weights[k]) * (np.asarray(means[k], dtype=np.float64)
                                                       - mean) for k in active])
    cov += spread @ spread.T
    return mean, cov


def loo_terms(view: FitView) -> np.ndarray:
    """Closed-form leave-one-out log predictive densities (GPML eqs. 5.10-5.12), GPy order."""
    inv_diag = view.inverse_diagonal()
    sigma2 = 1.0 / inv_diag
    residual = view.alpha / inv_diag          # y_i - mu_(i)
    return -0.5 * (LOG_2PI + np.log(sigma2) + residual ** 2 / sigma2)


# ----------------------------------------------------------------------------
# scores, arms and batches
# ----------------------------------------------------------------------------

def closed_form(up, cov: np.ndarray, n_cand: int) -> list[np.ndarray]:
    """The authors' causal_epig_tau_close_form per arm, as repig_tau calls it (temperature 1)."""
    results = {"cov_joint_combined": cov, "n_train": int(n_cand)}
    return [np.asarray(up.acquisitions.causal_epig_tau_close_form(
        results, np.full(n_cand, arm, dtype=int), pt=None, temperature=1.0,
        config=dict(CLOSED_FORM_CONFIG)), dtype=np.float64) for arm in (0, 1)]


def invalid_terms(cov: np.ndarray, n_cand: int) -> list[int]:
    """Per arm, the (candidate, reference) log terms the closed form would zero silently."""
    total = cov.shape[0]
    n_ref = total // 2 - n_cand
    diag = np.diag(cov)
    ref0, ref1 = n_cand + np.arange(n_ref), 2 * n_cand + n_ref + np.arange(n_ref)
    var_tau = diag[ref1] + diag[ref0] - 2.0 * cov[ref1, ref0]
    counts = []
    for arm in (0, 1):
        cand = arm * (n_cand + n_ref) + np.arange(n_cand)
        cross = cov[np.ix_(cand, ref1)] - cov[np.ix_(cand, ref0)]
        numerator = diag[cand][:, None] * var_tau[None, :]
        denominator = numerator - cross ** 2
        counts.append(int(np.sum(~(denominator > 0))))
    return counts


def choose_batch(raw: list[np.ndarray], ranks: np.ndarray, size: int) -> dict:
    """Float32 scores, strict arms and the frozen top-k tie rule; positions in revealing order."""
    s0, s1 = raw
    scores = np.maximum(s0, s1).astype(np.float32)
    arms = (s1 > s0).astype(np.int64)
    order = np.lexsort((np.asarray(ranks), -scores))
    return {"scores": scores, "arms": arms, "positions": order[:size], "order": order}


def batch_summary(raw: list[np.ndarray], chosen: dict, size: int, *, flat_span: float,
                  flat_max: float, near_tie: float) -> dict:
    s0, s1 = raw
    scores, order = chosen["scores"], chosen["order"]
    positions = chosen["positions"]
    s16 = float(scores[order[size - 1]])
    s17 = float(scores[order[size]]) if len(scores) > size else None
    batch_arms = chosen["arms"][positions]
    largest = float(max(np.max(s0), np.max(s1)))
    span = float(np.max(scores)) - float(np.min(scores))
    return {
        "score16": s16, "score17": s17,
        "n_tied16": int(np.sum(scores == np.float32(s16))),
        "n_near16": int(np.sum(np.abs(scores.astype(np.float64) - s16) <= near_tie)),
        "s0_range": [float(np.min(s0)), float(np.max(s0))],
        "s1_range": [float(np.min(s1)), float(np.max(s1))],
        "largest_score": largest, "score_span": span,
        "treated_share": float(np.mean(batch_arms)),
        "flat": bool(span <= flat_span or largest < flat_max),
        "exact_tie": bool(np.all(scores == scores[0])),
        "single_arm": bool(np.all(batch_arms == batch_arms[0])),
        "candidate_treated_share": float(np.mean(chosen["arms"])),
    }
