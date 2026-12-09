"""GP acquisition and final prediction for joint trial recruitment."""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike

from .adaptive import IntArray, _positive_integer, _rank
from .data import FloatArray, SourceSample
from .joint_recruitment import JointRecruitmentView
from .methods import MethodUnavailableError
from .recruitment_baselines import _unit_rbf


ABC3_POLICIES = ("abc3", "abc3_subject", "abc3_paper")
ACE_POLICIES = ("ace", "ace_e")
BALD_POLICIES = ("mu_bald", "tau_bald", "rho_bald", "mu_rho_bald")
GP_POLICIES = ABC3_POLICIES + ACE_POLICIES + BALD_POLICIES
_RANDOMIZED_ARMS = ("abc3_subject", "ace_e", "tau_bald")
_ARM_CORRELATION = np.array([[1.0, 0.5], [0.5, 1.0]])


def _pool_scaler(pool_X: ArrayLike):
    try:
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise MethodUnavailableError("install the baselines extra") from exc
    return StandardScaler().fit(pool_X)


def abc3_gp_predict(rct_train: SourceSample, pool_X: ArrayLike, eval_X: ArrayLike) -> FloatArray:
    """Fit two outcome-centered GPs from exactly the supplied trial training rows.

    The final ABC3 recipe initializes the RBF lengthscale, signal variance and
    white noise variance at 1 and optimizes them separately within each arm.
    The original pool defines the covariate transform.
    """
    if not isinstance(rct_train, SourceSample) or (rct_train.source, rct_train.role) != ("rct", "rct_train"):
        raise ValueError("ABC3 prediction requires the trial training sample")
    if len(np.unique(rct_train.T)) != 2:
        raise ValueError("ABC3 prediction requires an observed outcome in each arm")

    try:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    except ImportError as exc:
        raise MethodUnavailableError("install the baselines extra") from exc

    scaler = _pool_scaler(pool_X)
    train = scaler.transform(rct_train.X)
    evaluation = scaler.transform(eval_X)
    means = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for arm in (0, 1):
            rows = rct_train.T == arm
            gp = GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1.0), normalize_y=True,
            )
            gp.fit(train[rows], rct_train.Y[rows])
            means.append(gp.predict(evaluation))
    return means[1] - means[0]


def _pool_kernel(left: FloatArray, right: FloatArray) -> FloatArray:
    """Evaluate the unit RBF while bounding the temporary feature-distance array."""
    kernel = np.empty((len(left), len(right)))
    rows_per_block = 128
    for start in range(0, len(left), rows_per_block):
        rows = slice(start, start + rows_per_block)
        kernel[rows] = _unit_rbf(left[rows], right)
    return kernel


def _independent_arm_scores(
    pool: FloatArray, ids: IntArray, observed_ids: IntArray, observed_arms: IntArray,
    reference: FloatArray, *, policy: str,
) -> FloatArray:
    candidates = pool[ids]
    prior_cross = _pool_kernel(candidates, reference)
    scores = np.empty((2, len(ids)))
    for arm in (0, 1):
        history = pool[observed_ids[observed_arms == arm]]
        if len(history):
            kernel = _pool_kernel(history, history) + np.eye(len(history))
            cross = _pool_kernel(history, candidates)
            weights = np.linalg.solve(kernel, cross)
            posterior_cross = prior_cross - weights.T @ _pool_kernel(history, reference)
            variance = 1.0 - np.einsum("ij,ij->j", cross, weights)
        else:
            posterior_cross = prior_cross
            variance = np.ones(len(ids))

        if policy in ACE_POLICIES:
            # Song et al. Eq. (9) reduces variance of a *single* target mean.
            numerator = np.square(posterior_cross.mean(axis=1))
        else:
            # Cha and Lee integrate pointwise squared conditional covariances.
            numerator = np.einsum("ij,ij->i", posterior_cross, posterior_cross)
        if policy == "abc3_paper":
            variance = variance + 1.0  # Eq. (1) includes the new observation's noise.
        scores[arm] = numerator / variance
    return scores


def _bald_scores(
    pool: FloatArray, ids: IntArray, observed_ids: IntArray, observed_arms: IntArray, *,
    policy: str,
) -> FloatArray:
    # One separable two-output GP. Conditioning on the purchased arm updates
    # both arms and their covariance, even without a label on the other arm.
    variance = np.ones((2, len(ids)))
    covariance = np.full(len(ids), _ARM_CORRELATION[0, 1])
    if len(observed_ids):
        history = pool[observed_ids]
        kernel = _pool_kernel(history, history)
        kernel *= _ARM_CORRELATION[observed_arms[:, None], observed_arms]
        kernel += np.eye(len(history))
        history_cross = _pool_kernel(history, pool[ids])
        cross = history_cross[None, :, :] * _ARM_CORRELATION[:, observed_arms, None]
        weights = np.linalg.solve(kernel, np.concatenate(tuple(cross), axis=1))
        weights = weights.reshape(len(history), 2, len(ids)).transpose(1, 0, 2)
        variance -= np.einsum("aij,aij->aj", cross, weights)
        covariance -= np.einsum("ij,ij->j", cross[0], weights[1])

    if policy == "mu_bald":
        return variance
    contrast_variance = variance.sum(axis=0) - 2.0 * covariance
    if policy == "tau_bald":
        return np.broadcast_to(contrast_variance, variance.shape)
    ratio = contrast_variance / variance[::-1]
    if policy == "rho_bald":
        return 0.5 * np.log(ratio)
    return variance * ratio


class GPRecruitment:
    """Score the remaining candidate–arm pairs from one revealed trial history.

    All rules standardize the covariates using the original pool, then use
    unit RBF lengthscale, unit marginal prior variance, and unit observation
    noise. Fixed-kernel scores condition on covariates and assignments only.

    ``abc3`` reproduces the pinned authors' post-warmup score and tie order.
    Its reference is the full original pool, including acquired rows. The
    ``abc3_paper`` sensitivity adds prospective noise to its denominator as in
    Eq. (1). ``abc3_subject`` keeps the candidate decision and lets the
    evaluator assign a fair coin. The evaluator provides the shared pilot.

    ``ace`` applies Song et al.'s Eq. (9) with uniform weights on an independent
    target reference and the benchmark's fixed per-arm GPs. ``ace_e`` uses the
    Eq. (11) expected utility at propensity 0.5 and evaluator randomization.

    The BALD rules adapt Jesson et al.'s equations (5), (6), (8), and (9) from
    fixed observational treatments to selectable trial arms, with prior arm
    correlation 0.5. ``tau_bald`` scores the arm-invariant latent contrast and
    leaves arm assignment to the evaluator. ``rho_bald`` uses the paper's
    log-variance ratio as a ranking score, which can be negative.
    """

    def __init__(self, policy: str):
        if policy not in GP_POLICIES:
            raise ValueError(f"unknown GP recruitment policy: {policy}")
        self.policy = policy

    def _scores(self, view: JointRecruitmentView, ids: IntArray) -> FloatArray:
        scaler = _pool_scaler(view.pool_X)
        pool = scaler.transform(view.pool_X)
        observed_ids = view.revealed_indices
        arms = (np.empty(0, dtype=np.int64) if view.revealed is None
                else view.revealed.T.astype(np.int64))

        if self.policy in BALD_POLICIES:
            return _bald_scores(pool, ids, observed_ids, arms, policy=self.policy)
        reference = pool
        if self.policy in ACE_POLICIES:
            if view.target_reference is None:
                raise ValueError("ACE requires a separate target reference")
            reference = scaler.transform(view.target_reference.X)
        return _independent_arm_scores(pool, ids, observed_ids, arms, reference, policy=self.policy)

    def select(self, view: JointRecruitmentView, n: int, *, seed: int) -> tuple[IntArray, IntArray | None]:
        """Select a batch from one posterior. Call with ``n=1`` for sequential updates."""
        _positive_integer(n, "n")
        ids = view.available_indices
        if n > min(view.remaining_budget, len(ids)):
            raise ValueError("selection must fit the remaining budget and available candidates")

        scores = self._scores(view, ids)
        if not np.isfinite(scores).all():
            raise ValueError("GP recruitment priorities must be finite")
        preferred_arms = np.argmax(scores, axis=0).astype(np.int64)
        columns = np.arange(len(ids), dtype=np.int64)
        priority = scores[preferred_arms, columns]
        if self.policy in ABC3_POLICIES:
            # np.argmax on the source's (arm, candidate) array favors all arm-0
            # pairs before arm-1 pairs, then the first candidate within an arm.
            chosen = np.lexsort((ids, preferred_arms, -priority))[:n]
        else:
            if self.policy == "ace_e":
                priority = scores.mean(axis=0)
            chosen = _rank(columns, priority, n, seed)

        arms = None if self.policy in _RANDOMIZED_ARMS else preferred_arms[chosen]
        return ids[chosen], arms
