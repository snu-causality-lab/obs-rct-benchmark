"""Outcome-blind reference policies for recruiting trial candidates."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .adaptive import IntArray, _positive_integer, _rank
from .data import FloatArray, TargetCovariateSample, _readonly_float
from .joint_recruitment import JointRecruitmentView
from .methods import MethodUnavailableError


class OverlapRecruitment:
    """Recruit where the least represented OBS arm has low target-relative density."""

    def __init__(self, obs_X: ArrayLike, obs_arms: ArrayLike,
                 target_reference: TargetCovariateSample, *, seed: int):
        X = _readonly_float(obs_X, ndim=2)
        arms = np.asarray(obs_arms)
        if len(X) == 0 or X.shape[1] == 0:
            raise ValueError("OBS covariates must be nonempty")
        if arms.shape != (len(X),) or not np.isin(arms, (0, 1)).all():
            raise ValueError("OBS arms must supply one binary arm per row")
        if not isinstance(target_reference, TargetCovariateSample) or target_reference.d != X.shape[1]:
            raise ValueError("target reference must be outcome-free and match OBS covariates")
        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError as exc:
            raise MethodUnavailableError("Overlap recruitment requires the baselines extra") from exc

        labels = np.concatenate((arms.astype(np.int64), np.full(target_reference.n, 2)))
        self._classifier = RandomForestClassifier(
            n_estimators=64, max_depth=6, min_samples_leaf=5, random_state=seed, n_jobs=1,
        ).fit(np.concatenate((X, target_reference.X)), labels)
        self._target_probability_floor = 1.0 / len(labels)

    def select(self, view: JointRecruitmentView, n: int, *, seed: int) -> IntArray:
        _positive_integer(n, "n")
        ids = view.available_indices
        if n > min(view.remaining_budget, len(ids)):
            raise ValueError("selection must fit the remaining budget and available candidates")

        probabilities = np.zeros((len(ids), 3))
        probabilities[:, self._classifier.classes_] = self._classifier.predict_proba(view.pool_X[ids])
        # Class odds estimate the joint OBS covariate/arm density divided by the
        # target density up to a common sample-size factor. The floor bounds the
        # odds when the estimated target probability is zero.
        target_probability = np.maximum(probabilities[:, 2], self._target_probability_floor)
        support = probabilities[:, :2].min(axis=1) / target_probability
        return _rank(ids, -support, n, seed)


def _unit_rbf(left: FloatArray, right: FloatArray) -> FloatArray:
    delta = left[:, None, :] - right[None, :, :]
    return np.exp(-0.5 * np.einsum("ijk,ijk->ij", delta, delta))


class MacKayRecruitment:
    """Select the candidate and arm with greatest GP posterior variance, as in ABC3."""

    def select(self, view: JointRecruitmentView, *, seed: int) -> tuple[int, int]:
        ids = view.available_indices
        if view.remaining_budget < 1 or len(ids) == 0:
            raise ValueError("selection requires a remaining outcome and available candidate")

        # Both arm-specific GPs start with a unit RBF covariance, lengthscale
        # one, and unit observation noise. Constant observation noise does not
        # affect the ordering by posterior variance.
        variance = np.ones((len(ids), 2))
        if view.revealed is not None:
            candidates = view.pool_X[ids]
            for arm in (0, 1):
                observed = view.revealed.X[view.revealed.T == arm]
                if len(observed) == 0:
                    continue
                covariance = _unit_rbf(observed, observed) + np.eye(len(observed))
                cross_covariance = _unit_rbf(observed, candidates)
                weights = np.linalg.solve(covariance, cross_covariance)
                variance[:, arm] -= np.einsum("ij,ij->j", cross_covariance, weights)

        pair_ids = np.arange(variance.size, dtype=np.int64)
        index, arm = divmod(int(_rank(pair_ids, variance.ravel(), 1, seed)[0]), 2)
        return int(ids[index]), arm
