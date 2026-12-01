"""Evaluator-owned purchases of individual trial outcomes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .adaptive import IntArray, _indices, _positive_integer
from .data import FloatArray, SourceSample, TargetCovariateSample, _readonly_float


@dataclass(frozen=True)
class JointRecruitmentView:
    """Policy inputs from the evaluator. Scoring data stay outside the session."""

    pool_X: FloatArray
    revealed_indices: IntArray
    revealed: SourceSample | None
    randomized: NDArray[np.bool_]
    remaining_budget: int
    target_reference: TargetCovariateSample | None

    @property
    def available_indices(self) -> IntArray:
        available = np.ones(len(self.pool_X), dtype=bool)
        available[self.revealed_indices] = False
        rows = np.flatnonzero(available)
        rows.setflags(write=False)
        return rows


class JointRecruitmentSession:
    """Reveal one fixed potential outcome per candidate and charge one label."""

    def __init__(self, pool_X: ArrayLike, potential_outcomes: ArrayLike, *,
                 budget: int, target_reference: TargetCovariateSample | None = None):
        _positive_integer(budget, "budget")
        X = _readonly_float(pool_X, ndim=2)
        outcomes = _readonly_float(potential_outcomes, ndim=2)
        if len(X) < budget or X.shape[1] == 0:
            raise ValueError("budget must fit a nonempty trial candidate pool")
        if outcomes.shape != (len(X), 2):
            raise ValueError("potential outcomes must have one row per candidate and two arms")
        if target_reference is not None:
            if not isinstance(target_reference, TargetCovariateSample) or target_reference.d != X.shape[1]:
                raise ValueError("target reference must be outcome-free and match pool covariates")
            target_reference = TargetCovariateSample(target_reference.X)
        self._X = X
        self._outcomes = outcomes
        self._budget = budget
        self._target_reference = target_reference
        # Insertion order is the acquisition order, across both assignment types.
        self._history: dict[int, tuple[int, bool]] = {}

    @property
    def cost(self) -> int:
        return len(self._history)

    def view(self) -> JointRecruitmentView:
        ids = np.fromiter(self._history, dtype=np.int64)
        revealed = None
        randomized = np.empty(0, dtype=bool)
        if self._history:
            arms, flags = zip(*self._history.values())
            randomized = np.asarray(flags, dtype=bool)
            revealed = self._sample(ids, np.asarray(arms), policy_assigned=not all(flags))
        ids.setflags(write=False)
        randomized.setflags(write=False)
        reference = self._target_reference
        return JointRecruitmentView(
            _readonly_float(self._X, ndim=2), ids, revealed, randomized,
            self._budget - self.cost,
            None if reference is None else TargetCovariateSample(reference.X),
        )

    def reveal(self, indices: ArrayLike, arms: ArrayLike) -> SourceSample:
        """Purchase outcomes at policy-chosen arms in the given row order."""
        ids = self._query_indices(indices)
        choices = np.asarray(arms)
        if (choices.shape != ids.shape or choices.dtype.kind not in "iu"
                or not np.isin(choices, (0, 1)).all()):
            raise ValueError("queries must specify one integer arm (0 or 1) per candidate")
        return self._record(ids, choices.astype(np.int64), randomized=False)

    def randomize(self, indices: ArrayLike, *, rng: np.random.Generator) -> SourceSample:
        """Purchase outcomes after evaluator-side independent fair-coin draws."""
        ids = self._query_indices(indices)
        if not isinstance(rng, np.random.Generator):
            raise ValueError("assignment requires a NumPy random generator")
        arms = rng.integers(0, 2, size=len(ids), dtype=np.int64)
        return self._record(ids, arms, randomized=True)

    def _query_indices(self, indices: ArrayLike) -> IntArray:
        ids = _indices(indices, size=len(self._X))
        if len(ids) == 0 or self.cost + len(ids) > self._budget:
            raise ValueError("query must be nonempty and stay within the outcome budget")
        if any(int(row) in self._history for row in ids):
            raise ValueError("a trial candidate cannot be queried twice")
        return ids

    def _sample(self, indices: IntArray, arms: IntArray, *, policy_assigned: bool) -> SourceSample:
        return SourceSample(
            self._X[indices], arms, self._outcomes[indices, arms],
            "rct", "rct_train", policy_assigned=policy_assigned,
        )

    def _record(self, indices: IntArray, arms: IntArray, *, randomized: bool) -> SourceSample:
        result = self._sample(indices, arms, policy_assigned=not randomized)
        self._history.update((int(row), (int(arm), randomized)) for row, arm in zip(indices, arms))
        return result
