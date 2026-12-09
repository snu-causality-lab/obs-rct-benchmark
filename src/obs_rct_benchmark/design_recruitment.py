"""Covariate-based recruitment policies with evaluator-randomized treatment."""

from __future__ import annotations

from functools import partial

import numpy as np
from numpy.typing import ArrayLike

from .adaptive import IntArray, _positive_integer, _rank
from .data import FloatArray, _readonly_float
from .joint_recruitment import JointRecruitmentView
from .methods import MethodUnavailableError


def _pool_covariates(pool_X: ArrayLike) -> FloatArray:
    pool = _readonly_float(pool_X, ndim=2)
    if not pool.size:
        raise ValueError("candidate pool covariates must be nonempty")
    return pool


def _available_candidates(
    view: JointRecruitmentView, pool: FloatArray, n: int,
) -> IntArray:
    _positive_integer(n, "n")
    if not np.array_equal(view.pool_X, pool):
        raise ValueError("recruitment view must match the initial candidate pool")
    available = view.available_indices
    if n > min(view.remaining_budget, len(available)):
        raise ValueError("selection must fit the remaining budget and available candidates")
    return available


def _empirical_cdf(values: FloatArray) -> FloatArray:
    return np.searchsorted(np.sort(values), values, side="right") / len(values)


class BudgetedActiveRecruitment:
    """Linear acquisition in Gao et al. (ICML 2026), Algorithm 1 and Appendix D.

    https://proceedings.mlr.press/v306/gao26z.html

    Fit the scaler on OBS plus the initial candidate pool. Use intercept-bearing
    L2 logistic regressions with C=1 and up to 500 L-BFGS iterations. The
    acquisition score uses covariates, OBS assignments and acquired row IDs.
    """

    def __init__(
        self, obs_X: ArrayLike, obs_arms: ArrayLike, pool_X: ArrayLike, *, seed: int,
    ):
        self._pool = _pool_covariates(pool_X)
        obs = _readonly_float(obs_X, ndim=2)
        arms = np.asarray(obs_arms)
        if not obs.size or obs.shape[1] != self._pool.shape[1]:
            raise ValueError("OBS covariates must be nonempty and match the pool dimension")
        if arms.shape != (len(obs),) or not np.isin(arms, (0, 1)).all():
            raise ValueError("OBS arms must supply one binary arm per row")
        if np.unique(arms).size < 2:
            raise ValueError("Budgeted Active requires both OBS treatment arms")

        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise MethodUnavailableError(
                "Budgeted Active requires the baselines extra"
            ) from exc

        scaler = StandardScaler().fit(np.concatenate((obs, self._pool)))
        self._obs_X = scaler.transform(obs)
        self._pool_X = scaler.transform(self._pool)
        self._new_logistic = partial(
            LogisticRegression, solver="lbfgs", fit_intercept=True, C=1.0,
            max_iter=500, random_state=seed,
        )
        propensity = self._new_logistic()
        propensity.fit(self._obs_X, arms.astype(np.int64))
        obs_probability = propensity.predict_proba(self._pool_X)[:, 1].clip(0.01, 0.99)
        self._overlap_deficit = 2.0 * np.abs(obs_probability - 0.5)

    def select(
        self, view: JointRecruitmentView, n: int, *, seed: int,
    ) -> tuple[IntArray, None]:
        available = _available_candidates(view, self._pool, n)
        candidates = self._pool_X[available]
        acquired = self._pool_X[view.revealed_indices]

        information = np.eye(self._pool_X.shape[1]) + acquired.T @ acquired
        projected = np.linalg.solve(information, candidates.T)
        leverage = np.einsum("ij,ji->i", candidates, projected)

        labeled = np.concatenate((self._obs_X, acquired))
        domain_X = np.concatenate((labeled, candidates))
        domain_labels = np.repeat([0, 1], [len(labeled), len(candidates)])
        domain = self._new_logistic().fit(domain_X, domain_labels)
        discrepancy = domain.predict_proba(candidates)[:, 1]

        score = (
            0.3 * _empirical_cdf(leverage)
            + _empirical_cdf(discrepancy)
            + 0.7 * _empirical_cdf(self._overlap_deficit[available])
        )
        return _rank(available, score, n, seed), None


class LeverageRecruitment:
    """Fixed-budget recruitment inspired by Addanki et al. (NeurIPS 2022), §3.

    https://arxiv.org/abs/2210.06594

    Sample without replacement using ridge leverage on standardized pool
    covariates with ridge 1. Add total uniform weight 1 to allow every row to
    be selected. Reuse the same seed across rounds to keep a single ordering.
    """

    def __init__(self, pool_X: ArrayLike):
        self._pool = _pool_covariates(pool_X)
        scale = self._pool.std(axis=0)
        standardized = (self._pool - self._pool.mean(axis=0)) / np.where(scale > 0, scale, 1)
        left, singular_values, _ = np.linalg.svd(standardized, full_matrices=False)
        energy = singular_values**2
        self._weights = left**2 @ (energy / (1.0 + energy)) + 1.0 / len(self._pool)

    def select(
        self, view: JointRecruitmentView, n: int, *, seed: int,
    ) -> tuple[IntArray, None]:
        available = _available_candidates(view, self._pool, n)
        arrivals = np.random.default_rng(seed).standard_exponential(len(self._pool))
        priorities = -arrivals[available] / self._weights[available]
        return _rank(available, priorities, n, seed), None
