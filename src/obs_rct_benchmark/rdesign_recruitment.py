"""R-EPIG-τ with the authors' pinned TSR/CMGP and a separate target reference."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ._rdesign_upstream import (
    load_pfn, load_upstream, native_random_state,
    source_identity as rdesign_source_identity,
    tabpfn_identity as rdesign_tabpfn_identity,
)
from .adaptive import IntArray, _indices, _positive_integer
from .data import FloatArray, SourceSample, TrainingView
from .joint_recruitment import JointRecruitmentView


def _check_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("R-Design seed must be an integer in [0, 2**32)")


def _float32(values) -> np.ndarray:
    with np.errstate(over="raise", invalid="raise"):
        return np.array(values, dtype=np.float32, copy=True)


def _fit_offset(root: Path, up, obs: SourceSample, pool: FloatArray, seed: int):
    rdesign_tabpfn_identity()
    pfn = load_pfn(root)
    with native_random_state(up.torch, seed, cuda=True):
        model = pfn(mode="TabPFN").fit(_float32(obs.X), _float32(obs.T), _float32(obs.Y))
        if str(model.model.device) != "cuda":
            raise RuntimeError("The pinned R-Design TabPFN offset did not fit on CUDA")
        predictions = model.predict(_float32(pool))
    cache = {name: np.asarray(predictions[name]).reshape(-1) for name in ("mu0_hat", "mu1_hat")}
    if any(values.shape != (len(pool),) or not np.isfinite(values).all() for values in cache.values()):
        raise ValueError("R-Design Stage 1 must produce two finite outcome means per candidate")
    return model, cache


class _RevealedTraining:
    """The fields read by the pinned TSR's constructor."""

    def __init__(self, obs: SourceSample, pool: FloatArray, rows: IntArray, trial: SourceSample):
        self.synthetic = SimpleNamespace(x=_float32(pool), obs_data={
            "X": _float32(obs.X), "A": _float32(obs.T), "Y": _float32(obs.Y),
        })
        self.acquired_indices = rows.copy()
        self._data = {"X": _float32(trial.X), "A": _float32(trial.T), "Y": _float32(trial.Y)}

    def get_acquired_data(self):
        return self._data


def _fit_tsr(up, workdir, obs, pool, rows, trial, offset):
    model, cache = offset
    return up.TSR(job_dir=workdir, ds_train=_RevealedTraining(obs, pool, rows, trial),
                  ds_valid=None, obs_model=model, stage1_cache=cache,
                  config={"obs_model_name": "tabpfn", "trial_model_name": "cmgp", "kernel_type": "rbf"})


def _softmax_batch(scores: np.ndarray, n: int, seed: int) -> tuple[IntArray, np.ndarray]:
    # Match the native softmax branch on the scorer's float32 output. It has
    # already applied its temperature transform, which is identity at T=1.
    weights = np.exp(scores - np.max(scores))
    probabilities = weights / weights.sum()
    positions = np.random.RandomState(seed).choice(len(scores), size=n, replace=False, p=probabilities)
    return np.asarray(positions, dtype=np.int64), probabilities


class RDesignRecruitment:
    """One joint acquisition trajectory. ``obs=None`` fixes the offset at zero."""

    def __init__(self, upstream_root: str | Path, workdir: str | Path, obs: SourceSample | None = None,
                 *, temperature: float, seed: int):
        _check_seed(seed)
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("R-Design temperature must be finite and positive")
        if obs is not None and (not isinstance(obs, SourceSample)
                                or (obs.source, obs.role) != ("obs", "obs_train")):
            raise ValueError("R-Design OBS access requires an obs_train sample or None")
        self._root, self._workdir = Path(upstream_root).resolve(), Path(workdir).resolve()
        self._obs, self._temperature, self._seed = obs, float(temperature), seed
        self._pool = self._reference = self._offset = self._last_score = None
        self.last_diagnostics: dict = {}

    def select(self, view: JointRecruitmentView, n: int, *, seed: int) -> tuple[IntArray, IntArray]:
        _check_seed(seed)
        _positive_integer(n, "batch size")
        self.last_diagnostics = {}
        if not isinstance(view, JointRecruitmentView):
            raise TypeError("R-Design requires a joint recruitment view")
        trial, reference = view.revealed, view.target_reference
        if trial is None or reference is None:
            raise ValueError("R-Design requires a revealed pilot and a separate target reference")
        rows = _indices(view.revealed_indices, size=len(view.pool_X), n=trial.n)
        if not np.array_equal(view.pool_X[rows], trial.X):
            raise ValueError("R-Design revealed covariates must match the selected candidate rows")
        ids = view.available_indices
        if n > len(ids) or n > view.remaining_budget:
            raise ValueError("R-Design batch exceeds available candidates or remaining budget")

        if self._pool is None:
            self._pool, self._reference = view.pool_X.copy(), reference.X.copy()
        elif not (np.array_equal(self._pool, view.pool_X) and np.array_equal(self._reference, reference.X)):
            raise ValueError("R-Design candidate pool and target reference are fixed for one trajectory")

        if self._obs is None and self._offset is not None:
            raise ValueError("zero-offset recruitment cannot use a fitted observational offset")
        history = (rows.tobytes(), trial.T.tobytes(), trial.Y.tobytes())
        if self._last_score is None or self._last_score[0] != history:
            scores, arms = self._score(view, ids)
            self._last_score = (history, scores, arms)
        _, scores, arms = self._last_score
        positions, probabilities = _softmax_batch(scores, n, seed)
        selected_arms = arms[positions]
        self.last_diagnostics = {
            "candidates": len(ids), "temperature": self._temperature,
            "score_min": float(scores.min()), "score_max": float(scores.max()),
            "probability_min": float(probabilities.min()), "probability_max": float(probabilities.max()),
            "effective_candidates": 1 / float(np.square(probabilities.astype(np.float64)).sum()),
            "recommended_arm_counts": np.bincount(arms, minlength=2).tolist(),
            "selected_arm_counts": np.bincount(selected_arms, minlength=2).tolist(),
        }
        return ids[positions], selected_arms

    def _score(self, view: JointRecruitmentView, ids: IntArray) -> tuple[np.ndarray, IntArray]:
        trial = view.revealed
        up = load_upstream(self._root)
        if self._obs is not None and self._offset is None:
            self._offset = _fit_offset(self._root, up, self._obs, self._pool, self._seed)
        round_seed = int(np.random.SeedSequence(self._seed, spawn_key=(trial.n,)).generate_state(1)[0])
        with native_random_state(up.torch, round_seed):
            if self._obs is None:
                # With offset zero, the native CMGP's residuals are exactly Y.
                # Avoid constructing a TSR OBS dataset or acquiring an OBS model.
                gp = up.CMGP(mode="CMGP", variational=False, kernel_type="rbf")
                gp.fit(_float32(trial.X), _float32(trial.T), _float32(trial.Y))
            else:
                fit = _fit_tsr(up, self._workdir, self._obs, self._pool,
                               view.revealed_indices, trial, self._offset)
                gp = fit.trial_model
            # TSR.predict_mus uses this exact posterior and also computes means
            # and Monte Carlo draws. The closed-form native τ score uses only covariance.
            covariates = np.vstack((_float32(self._pool[ids]), _float32(self._reference))).astype(np.float64)
            covariance = np.asarray(gp.predict(covariates)["cov_joint"])
        dimension = 2 * len(covariates)
        if covariance.shape != (dimension, dimension) or not np.isfinite(covariance).all():
            raise ValueError("R-Design requires finite joint covariance over candidates and target reference")
        scores, arms = up.repig_tau(
            {"model_name": "tsr", "n_train": len(ids), "cov_joint_combined": covariance},
            temperature=self._temperature, config={"acquisition_function": "repig_tau"},
        )
        scores, arms = np.asarray(scores), np.asarray(arms)
        if (scores.shape != ids.shape or scores.dtype != np.float32 or not np.isfinite(scores).all()
                or arms.shape != ids.shape or arms.dtype.kind not in "iu"
                or not np.isin(arms, (0, 1)).all()):
            raise ValueError("R-Design requires one finite native score and integer arm per candidate")
        return scores.copy(), arms.astype(np.int64)


class RDesignFinalEstimator:
    """Native TSR final fit, independent of the recruitment model and its state."""

    def __init__(self, upstream_root: str | Path, workdir: str | Path):
        self._root, self._workdir = Path(upstream_root).resolve(), Path(workdir).resolve()

    def fit_predict(self, training: TrainingView, eval_X: FloatArray, *, seed: int) -> FloatArray:
        _check_seed(seed)
        if not isinstance(training, TrainingView):
            raise TypeError("R-Design final TSR requires a TrainingView")
        up = load_upstream(self._root)
        obs, trial = training.obs_train, training.rct_train
        offset = _fit_offset(self._root, up, obs, trial.X, seed)
        with native_random_state(up.torch, seed, cuda=True):
            fit = _fit_tsr(up, self._workdir, obs, trial.X, np.arange(trial.n), trial, offset)
            query = _float32(eval_X)
            stage1 = _float32(fit.obs_model.predict(query)["tau_hat"]).reshape(-1)
            stage2 = _float32(fit.trial_model.predict(query)["tau_hat"]).reshape(-1)
        if stage1.shape != (len(query),) or stage2.shape != stage1.shape:
            raise ValueError("R-Design final TSR must predict one effect per evaluation row")
        with np.errstate(over="raise", invalid="raise"):
            prediction = stage1 + stage2
        if not np.isfinite(prediction).all():
            raise ValueError("R-Design final TSR produced a nonfinite effect prediction")
        return prediction.astype(np.float64)
