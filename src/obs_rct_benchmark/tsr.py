"""Two-stage residual (TSR) estimator and its matched controls.

This is a reimplementation, not the authors' code. Gao et al. (2026),
"Observationally Informed Adaptive Causal Experimental Design" (arXiv:2603.03785),
pair an acquisition rule with a two-stage estimator. Only the estimator is
implemented here, as a static recipe; no acquisition is performed.

Stage 1 fits a TabPFN v2 regressor as an S-learner on OBS ``(X, T) -> Y`` and freezes
it. Stage 2 fits a two-output Gaussian process on the RCT training residuals
``Y - mu_obs(X, T)``. The prediction is ``tau_obs(x) + E[tau_residual(x)]``.

Three recipes share the same two components so that each control differs from TSR
in exactly one part:

* ``tsr_tabpfn_lmcgp``: Stage 1 offset plus the residual GP.
* ``lmcgp_rct_only``: the same GP fitted to raw RCT outcomes (no OBS).
* ``tabpfn_obs_only``: Stage 1 alone (no RCT).

Deviations from the paper are fixed here, before any benchmark result: TabPFN v2
(``tabpfn==2.0.9``) instead of TabPFN-2.5, and a linear-model-of-coregionalization GP
of our own instead of the original CMGP code. Stage 1 uses ``random_state=0`` for
every recipe and seed, and the GP fit has no random restarts, so predictions do not
depend on the runner's method seed. RCT tuning rows and target-reference covariates
are not used.

The TabPFN checkpoint can be pinned: pass ``model_sha256`` and set the environment
variable ``OBS_RCT_TABPFN_MODEL_PATH`` to the checkpoint file. The recipe refuses a
file with a different hash. Each fit records the Stage 1 device, GPU name and
checkpoint hash in ``fit_info_``, which the runner stores with the record.

Release variants (``tabpfn_release`` = ``"v2"``, ``"v2.5"`` or ``"v3"``) use the
``tabpfn==10.0.0`` package instead, with that release's default regressor settings
(``create_default_for_version``), ``random_state=0`` and a checkpoint read from the
directory in ``OBS_RCT_TABPFN_WEIGHTS_DIR``. ``model_sha256`` is required for them.
They are the recipes ``tsr_tabpfn_v2``, ``tsr_tabpfn_v25``, ``tsr_tabpfn_v3`` and the
matching ``tabpfn_*_obs_only`` controls. TabPFN-2.5 and later weights carry a
non-commercial license that the user must accept with Prior Labs.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib.metadata
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .data import SourceSample, TrainingView

FloatArray = NDArray[np.float64]
TABPFN_VERSION = "2.0.9"
MODEL_PATH_ENV = "OBS_RCT_TABPFN_MODEL_PATH"
RELEASE_TABPFN_VERSION = "10.0.0"
WEIGHTS_DIR_ENV = "OBS_RCT_TABPFN_WEIGHTS_DIR"
# release -> (tabpfn.constants.ModelVersion value, regressor checkpoint file name)
TABPFN_RELEASES = {
    "v2": ("v2", "tabpfn-v2-regressor.ckpt"),
    "v2.5": ("v2.5", "tabpfn-v2.5-regressor-v2.5_default.ckpt"),
    "v3": ("v3", "tabpfn-v3-regressor-v3_default.ckpt"),
}
STAGE1_RANDOM_STATE = 0
GP_MAXITER = 1000
_Q = 2
_JITTER = 1e-8


# --------------------------------------------------------------------------------------
# Stage 2: linear model of coregionalization over (x, arm)
#   K((x,a),(x',a')) = sum_q B_q[a,a'] exp(-0.5 sum_d (x_d - x'_d)^2 / l_qd^2)
#   B_q = w_q w_q^T + diag(kappa_q); shared Gaussian noise; ML-II with analytic gradient.
# --------------------------------------------------------------------------------------

def _unpack(theta: FloatArray, d: int):
    parts, k = [], 0
    for _ in range(_Q):
        log_ls = theta[k:k + d]; k += d
        w = theta[k:k + 2]; k += 2
        log_kap = theta[k:k + 2]; k += 2
        parts.append((log_ls, w, log_kap))
    return parts, theta[k]


def default_theta(d: int) -> FloatArray:
    theta: list[float] = []
    for ls, w in ((1.0, (0.8, 0.8)), (2.0, (0.5, -0.5))):
        theta += [float(np.log(ls))] * d + list(w) + [float(np.log(0.05))] * 2
    theta.append(float(np.log(0.3)))
    return np.asarray(theta, dtype=float)


def theta_bounds(d: int) -> list[tuple[float, float]]:
    b: list[tuple[float, float]] = []
    for _ in range(_Q):
        b += [(np.log(0.05), np.log(50.0))] * d + [(-10.0, 10.0)] * 2 + [(np.log(1e-6), np.log(10.0))] * 2
    b.append((np.log(1e-4), np.log(10.0)))
    return b


def _coreg(w: FloatArray, log_kap: FloatArray) -> FloatArray:
    return np.outer(w, w) + np.diag(np.exp(log_kap))


def _rbf(xa: FloatArray, xb: FloatArray, log_ls: FloatArray) -> FloatArray:
    ls = np.exp(log_ls)
    a, b = xa / ls, xb / ls
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.exp(-0.5 * np.maximum(sq, 0.0))


def lmc_kernel(theta: FloatArray, xa: FloatArray, ta: NDArray[np.int64],
               xb: FloatArray, tb: NDArray[np.int64]) -> FloatArray:
    parts, _ = _unpack(theta, xa.shape[1])
    K = np.zeros((len(xa), len(xb)))
    for log_ls, w, log_kap in parts:
        K += _coreg(w, log_kap)[np.ix_(ta, tb)] * _rbf(xa, xb, log_ls)
    return K


def negative_log_marginal_likelihood(theta: FloatArray, x: FloatArray, t: NDArray[np.int64],
                                     y: FloatArray, sqd: list[FloatArray]) -> tuple[float, FloatArray]:
    from scipy.linalg import cho_factor, cho_solve

    n, d = x.shape
    parts, log_noise = _unpack(theta, d)
    noise = np.exp(log_noise)
    Rs, Bs = [], []
    K = np.zeros((n, n))
    for log_ls, w, log_kap in parts:
        R = _rbf(x, x, log_ls)
        B = _coreg(w, log_kap)[np.ix_(t, t)]
        Rs.append(R)
        Bs.append(B)
        K += B * R
    K[np.diag_indices(n)] += noise + _JITTER
    try:
        cf = cho_factor(K, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return 1e10, np.zeros_like(theta)
    alpha = cho_solve(cf, y, check_finite=False)
    nll = 0.5 * y @ alpha + np.log(np.diag(cf[0])).sum() + 0.5 * n * np.log(2 * np.pi)
    W = np.outer(alpha, alpha) - cho_solve(cf, np.eye(n), check_finite=False)
    g = np.zeros_like(theta)
    k = 0
    for qi, (log_ls, w, log_kap) in enumerate(parts):
        R, B = Rs[qi], Bs[qi]
        M = W * B * R
        ls2 = np.exp(2 * log_ls)
        for dd in range(d):
            g[k + dd] = -0.5 * (M * sqd[dd]).sum() / ls2[dd]
        k += d
        WR = W * R
        for a in range(2):
            ia = (t == a).astype(float)
            E = np.outer(ia, w[t]) + np.outer(w[t], ia)
            g[k + a] = -0.5 * (WR * E).sum()
        k += 2
        kap = np.exp(log_kap)
        for a in range(2):
            ia = t == a
            g[k + a] = -0.5 * kap[a] * WR[np.ix_(ia, ia)].sum()
        k += 2
    g[k] = -0.5 * noise * np.trace(W)
    return float(nll), g


class LMCGP:
    """Two-output GP over (x, arm). Inputs are standardized with the fitted rows' own
    covariate means/scales; outcomes are standardized inside the fit."""

    def __init__(self, maxiter: int = GP_MAXITER):
        self.maxiter = maxiter

    def fit(self, X: FloatArray, T: FloatArray, Y: FloatArray) -> "LMCGP":
        from scipy.linalg import cho_solve
        from scipy.optimize import minimize

        X = np.asarray(X, dtype=float)
        self.x_mean = X.mean(0)
        sd = X.std(0)
        self.x_scale = np.where(sd > 1e-12, sd, 1.0)
        self.x = (X - self.x_mean) / self.x_scale
        self.t = np.asarray(T, dtype=int)
        y = np.asarray(Y, dtype=float)
        self.y_mean, self.y_scale = float(y.mean()), float(max(y.std(), 1e-8))
        ys = (y - self.y_mean) / self.y_scale
        self.ys = ys
        d = self.x.shape[1]
        sqd = [(self.x[:, j][:, None] - self.x[:, j][None, :]) ** 2 for j in range(d)]
        result = minimize(negative_log_marginal_likelihood, default_theta(d),
                          args=(self.x, self.t, ys, sqd), jac=True, method="L-BFGS-B",
                          bounds=theta_bounds(d), options={"maxiter": self.maxiter})
        self.theta = np.asarray(result.x, dtype=float)
        self.nlml = float(result.fun)
        self.converged = bool(result.success)
        self.iterations = int(result.nit)
        _, log_noise = _unpack(self.theta, d)
        K = lmc_kernel(self.theta, self.x, self.t, self.x, self.t)
        K[np.diag_indices(len(K))] += float(np.exp(log_noise)) + _JITTER
        L = np.linalg.cholesky(K)
        self.alpha = cho_solve((L, True), ys, check_finite=False)
        return self

    def tau_mean(self, X: FloatArray) -> FloatArray:
        xs = (np.asarray(X, dtype=float) - self.x_mean) / self.x_scale
        n = len(xs)
        k1 = lmc_kernel(self.theta, xs, np.ones(n, dtype=int), self.x, self.t)
        k0 = lmc_kernel(self.theta, xs, np.zeros(n, dtype=int), self.x, self.t)
        return self.y_scale * ((k1 - k0) @ self.alpha)


# --------------------------------------------------------------------------------------
# Stage 1: TabPFN v2 S-learner on OBS, shared across recipes within one process
# --------------------------------------------------------------------------------------

_STAGE1_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_STAGE1_CACHE_SIZE = 3  # one entry per TabPFN release run in a process


def _sample_digest(sample: SourceSample, device: str, model_sha256: str | None,
                   release: str | None = None) -> str:
    h = hashlib.sha256()
    for arr in (sample.X, sample.T, sample.Y):
        a = np.ascontiguousarray(arr, dtype=np.float64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    h.update(f"{device}|{STAGE1_RANDOM_STATE}|{TABPFN_VERSION}|{model_sha256}".encode())
    if release is not None:
        h.update(f"|release:{release}|{RELEASE_TABPFN_VERSION}".encode())
    return h.hexdigest()


_FILE_SHA256: dict[str, str] = {}


def _file_sha256(path: Path) -> str:
    key = str(path.resolve())
    if key not in _FILE_SHA256:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        _FILE_SHA256[key] = h.hexdigest()
    return _FILE_SHA256[key]


def _pinned_model_path(model_sha256: str | None) -> Path | None:
    if model_sha256 is None:
        return None
    from .methods import MethodUnavailableError

    raw = os.environ.get(MODEL_PATH_ENV)
    if not raw:
        raise MethodUnavailableError(f"model_sha256 is set; point {MODEL_PATH_ENV} to the TabPFN checkpoint")
    path = Path(raw)
    if not path.is_file():
        raise MethodUnavailableError(f"{MODEL_PATH_ENV} does not name a file")
    if _file_sha256(path) != model_sha256:
        raise MethodUnavailableError("TabPFN checkpoint SHA-256 differs from model_sha256")
    return path


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _tabpfn_regressor(device: str, model_path: Path | None = None) -> Any:
    try:
        import tabpfn
        from tabpfn import TabPFNRegressor
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        from .methods import MethodUnavailableError

        raise MethodUnavailableError("TSR recipes need the optional 'tsr' extra (tabpfn==2.0.9)") from exc
    version = getattr(tabpfn, "__version__", None) or importlib.metadata.version("tabpfn")
    if version != TABPFN_VERSION:
        from .methods import MethodUnavailableError

        raise MethodUnavailableError(f"TSR recipes require tabpfn {TABPFN_VERSION}, found {version}")
    kwargs: dict[str, Any] = {"device": device, "random_state": STAGE1_RANDOM_STATE}
    if model_path is not None:
        kwargs["model_path"] = str(model_path)
    return TabPFNRegressor(**kwargs)


def _release_regressor(release: str, device: str, model_sha256: str | None) -> Any:
    """TabPFN ``release`` with its default regressor settings under tabpfn 10.0.0."""
    from .methods import MethodUnavailableError

    if release not in TABPFN_RELEASES:
        raise ValueError(f"unknown TabPFN release: {release}")
    if model_sha256 is None:
        raise MethodUnavailableError("TabPFN release recipes require model_sha256")
    try:
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise MethodUnavailableError(f"TabPFN release recipes need tabpfn=={RELEASE_TABPFN_VERSION}") from exc
    version = importlib.metadata.version("tabpfn")
    if version != RELEASE_TABPFN_VERSION:
        raise MethodUnavailableError(f"TabPFN release recipes require tabpfn {RELEASE_TABPFN_VERSION}, found {version}")
    raw = os.environ.get(WEIGHTS_DIR_ENV)
    if not raw:
        raise MethodUnavailableError(f"point {WEIGHTS_DIR_ENV} to the directory holding the TabPFN checkpoints")
    value, filename = TABPFN_RELEASES[release]
    path = Path(raw) / filename
    if not path.is_file():
        raise MethodUnavailableError(f"{filename} is not in {WEIGHTS_DIR_ENV}")
    if _file_sha256(path) != model_sha256:
        raise MethodUnavailableError("TabPFN checkpoint SHA-256 differs from model_sha256")
    return TabPFNRegressor.create_default_for_version(
        ModelVersion(value), model_path=str(path), device=device, random_state=STAGE1_RANDOM_STATE), path


class Stage1:
    """Frozen OBS S-learner. ``mu(X, t)`` and ``tau(X)`` use one forward pass each."""

    def __init__(self, model: Any, device: str, model_sha256: str | None, package: str | None = None):
        # model_sha256 is the hash computed from the checkpoint file that was loaded, if pinned.
        self.model, self.device, self.model_sha256, self.package = model, device, model_sha256, package

    def mu(self, X: FloatArray, T: FloatArray) -> FloatArray:
        return np.asarray(self.model.predict(np.column_stack([X, T])), dtype=float)

    def tau(self, X: FloatArray) -> FloatArray:
        n = len(X)
        z = np.vstack([np.column_stack([X, np.ones(n)]), np.column_stack([X, np.zeros(n)])])
        p = np.asarray(self.model.predict(z), dtype=float)
        return p[:n] - p[n:]


def fit_stage1(obs: SourceSample, *, device: str = "auto", model_sha256: str | None = None,
               release: str | None = None) -> Stage1:
    device = _resolve_device(device)
    model_path = _pinned_model_path(model_sha256) if release is None else None
    key = _sample_digest(obs, device, model_sha256, release)
    if key in _STAGE1_CACHE:
        _STAGE1_CACHE.move_to_end(key)
        return _STAGE1_CACHE[key]
    if release is None:
        model = _tabpfn_regressor(device, model_path)
    else:
        model, model_path = _release_regressor(release, device, model_sha256)
    computed = _file_sha256(model_path) if model_path is not None else None
    model.fit(np.column_stack([obs.X, obs.T]), np.asarray(obs.Y, dtype=float))
    try:
        package = importlib.metadata.version("tabpfn")
    except importlib.metadata.PackageNotFoundError:  # only test doubles reach here without tabpfn
        package = None
    fitted = Stage1(model, device, computed, package)
    _STAGE1_CACHE[key] = fitted
    while len(_STAGE1_CACHE) > _STAGE1_CACHE_SIZE:
        _STAGE1_CACHE.popitem(last=False)
    return fitted


# --------------------------------------------------------------------------------------
# Recipes
# --------------------------------------------------------------------------------------

_COMPONENTS = {"tsr": (True, True), "rct_gp": (False, True), "obs": (True, False)}


class TwoStageResidual:
    """Static recipe: ``component`` selects TSR or one of its matched controls."""

    def __init__(self, component: str, device: str = "auto", gp_maxiter: int = GP_MAXITER,
                 model_sha256: str | None = None, tabpfn_release: str | None = None):
        if component not in _COMPONENTS:
            raise ValueError(f"unknown TSR component: {component}")
        if tabpfn_release is not None and tabpfn_release not in TABPFN_RELEASES:
            raise ValueError(f"unknown TabPFN release: {tabpfn_release}")
        if device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device must be 'auto', 'cuda' or 'cpu'")
        if int(gp_maxiter) < 1:
            raise ValueError("gp_maxiter must be positive")
        if model_sha256 is not None and (len(model_sha256) != 64 or any(c not in "0123456789abcdef" for c in model_sha256)):
            raise ValueError("model_sha256 must be a lowercase hex SHA-256")
        self.component, self.device, self.gp_maxiter = component, device, int(gp_maxiter)
        self.model_sha256 = model_sha256
        self.tabpfn_release = tabpfn_release
        self.fit_info_: dict[str, Any] = {}

    def fit_predict(self, training: TrainingView, eval_X: FloatArray, *, seed: int) -> FloatArray:
        if not isinstance(training, TrainingView):
            raise TypeError("TSR recipes require a TrainingView")
        del seed  # predictions are deterministic by construction; see module docstring
        use_obs, use_rct = _COMPONENTS[self.component]
        eval_X = np.asarray(eval_X, dtype=float)
        stage1 = gp = None
        info: dict[str, Any] = {"component": self.component}
        rct = training.rct_train
        target = np.asarray(rct.Y, dtype=float)
        if use_obs:
            stage1 = fit_stage1(training.obs_train, device=self.device, model_sha256=self.model_sha256,
                                release=self.tabpfn_release)
            info["stage1_device"] = stage1.device
            info["stage1_model_sha256"] = stage1.model_sha256
            info["stage1_tabpfn_package"] = stage1.package
            if self.tabpfn_release is not None:
                info["stage1_tabpfn_release"] = self.tabpfn_release
            if stage1.device == "cuda":
                import torch

                info["stage1_gpu"] = torch.cuda.get_device_name(0)
            if use_rct:
                target = target - stage1.mu(rct.X, rct.T)
        if use_rct:
            gp = LMCGP(maxiter=self.gp_maxiter).fit(rct.X, rct.T, target)
            info.update(gp_converged=gp.converged, gp_nlml=gp.nlml, gp_iterations=gp.iterations)
        prediction = np.zeros(len(eval_X))
        if stage1 is not None:
            prediction += stage1.tau(eval_X)
        if gp is not None:
            prediction += gp.tau_mean(eval_X)
        self.fit_info_ = info
        return np.asarray(prediction, dtype=float)


def tsr_provenance() -> dict[str, Any]:
    """Installed versions for manifest/resume identity, without importing torch/tabpfn."""
    out: dict[str, Any] = {"implementation": "obs_rct_benchmark.tsr (reimplementation; no public author code)",
                           "required_tabpfn": TABPFN_VERSION, "stage1_random_state": STAGE1_RANDOM_STATE,
                           "gp_maxiter_default": GP_MAXITER,
                           "model_path_env_set": bool(os.environ.get(MODEL_PATH_ENV)),
                           "release_tabpfn": RELEASE_TABPFN_VERSION,
                           "weights_dir_env_set": bool(os.environ.get(WEIGHTS_DIR_ENV))}
    for package in ("tabpfn", "torch", "scipy"):
        try:
            out[f"{package}_version"] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            out[f"{package}_version"] = None
    return out
