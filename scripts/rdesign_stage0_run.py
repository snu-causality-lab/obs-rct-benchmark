"""Stage-0 harness: official R-Design TSR, PureRCT and PureObs under uniform recruitment.

One unit is a (mechanism, seed) pair. The unit draws one problem, orders its
2,048-row candidate pool by a seeded uniform permutation, reveals the 32-row
pilot and then the uniform extensions to each budget, and fits the authors'
models at every prefix. Only the authors' classes fit and predict; this file
supplies data through their ``ActiveLearningDataset`` interface and scores the
predictions on a separate scoring sample. See docs/RDESIGN_STAGE0.md.

Usage (GSDS, inside the Stage-0 environment):
  python rdesign_stage0_run.py run --config C --upstream U --output OUT --smoke
  python rdesign_stage0_run.py decide-seeds --config C --output OUT
  python rdesign_stage0_run.py run --config C --upstream U --output OUT \
      --seed-decision OUT/seed_decision.json --task-index I --n-tasks T \
      --worker W --n-workers N
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import tomllib
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

import rdesign_upstream as ru

STAGE0_KEY = 0x52445330  # "RDS0": spawn key for every Stage-0 stream
STREAM_ORDER, STREAM_PC_ARMS, STREAM_PC_EVAL, STREAM_PC_REFERENCE = 1, 2, 3, 4
FORBIDDEN_SEEDS = range(70000, 100000)
MODELS = ("TSR", "PureRCT", "PureObs")
UNIT_SCHEMA = "rdesign_stage0_unit_v1"
SCRIPT_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    """Read and validate configs/rdesign_stage0.toml."""
    cfg = tomllib.loads(Path(path).read_text())
    seeds = cfg["seeds"]
    main = list(range(seeds["main_start"], seeds["main_start"] + seeds["main_count"]))
    fallback = main[: seeds["fallback_count"]]
    used = set(main) | {seeds["smoke"]} | set(cfg["design"]["crosscheck_seeds"])
    if any(seed in FORBIDDEN_SEEDS for seed in used):
        raise ValueError("Stage 0 may use fixture seeds only (not 70000-99999)")
    if seeds["smoke"] in main or not set(cfg["design"]["crosscheck_seeds"]) <= set(fallback):
        raise ValueError("smoke seed must be separate; cross-check seeds must be main seeds")
    design = cfg["design"]
    budgets = design["budgets"]
    if (budgets != sorted(set(budgets)) or budgets[0] != design["pilot"]
            or budgets[-1] > design["n_pool"]):
        raise ValueError("budgets must increase from the pilot within the pool")
    if not set(design["primary_budgets"]) <= set(budgets):
        raise ValueError("primary budgets must be scored budgets")
    ids = [m["id"] for m in cfg["mechanisms"]]
    if len(ids) != len(set(ids)) or {m["kind"] for m in cfg["mechanisms"]} - {
            "structural", "causal_icm_example"}:
        raise ValueError("mechanism ids must be unique with known kinds")
    if (cfg["upstream"]["commit"] != ru.COMMIT
            or cfg["upstream"]["archive_sha256"] != ru.TAR_SHA256
            or cfg["tabpfn"]["checkpoint_sha256"] != ru.CHECKPOINT_SHA256):
        raise ValueError("config identities differ from rdesign_upstream pins")
    cfg["_main_seeds"], cfg["_fallback_seeds"] = main, fallback
    return cfg


def stream(seed: int, key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(STAGE0_KEY, key)))


def uniform_order(seed: int, n_pool: int) -> np.ndarray:
    """Seeded uniform recruitment order; the first `pilot` rows are the pilot."""
    return stream(seed, STREAM_ORDER).permutation(n_pool).astype(np.int64)


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.dtype).encode() + str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


# ----------------------------------------------------------------------------
# problems
# ----------------------------------------------------------------------------

@dataclass
class Problem:
    mechanism: str
    seed: int
    obs_X: np.ndarray        # float32, fully observed OBS sample
    obs_A: np.ndarray        # float32
    obs_Y: np.ndarray        # float32
    pool_X: np.ndarray       # float32 candidate covariates
    pool_arms: np.ndarray    # int64 pre-drawn Bernoulli(0.5) arms
    eval_X: np.ndarray       # float64 scoring covariates (target law)
    eval_tau: np.ndarray     # float64 scoring truth; never given to a model
    reference_X: np.ndarray  # float64 unlabeled target reference (replay only)
    reveal: Callable         # (rows, arms) -> float32 outcomes of those arms
    meta: dict = field(default_factory=dict)


def structural_problem(mechanism: dict, design: dict, seed: int) -> Problem:
    from obs_rct_benchmark.structural_dgp import (
        generate_structural_problem, make_structural_config,
    )

    cfg = make_structural_config(
        name=f"rdesign_stage0_{mechanism['id']}", mechanism=mechanism["id"],
        n_obs=design["n_obs"], n_rct_train=design["n_pool"], n_eval=design["n_eval"],
        n_target_reference=design["n_reference"], **mechanism.get("parameters", {}),
    )
    problem = generate_structural_problem(cfg, seed)
    rct = problem.rct_train
    arms = rct.T.astype(np.int64)
    outcomes = np.asarray(rct.Y, dtype=np.float64)

    def reveal(rows: np.ndarray, assigned: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        if not np.array_equal(np.asarray(assigned, dtype=np.int64), arms[rows]):
            raise ValueError("requested arm differs from the pre-drawn fair coin")
        return outcomes[rows].astype(np.float32)

    return Problem(
        mechanism=mechanism["id"], seed=seed,
        obs_X=problem.obs_train.X.astype(np.float32),
        obs_A=problem.obs_train.T.astype(np.float32),
        obs_Y=problem.obs_train.Y.astype(np.float32),
        pool_X=rct.X.astype(np.float32), pool_arms=arms,
        eval_X=np.asarray(problem.eval_X, dtype=np.float64),
        eval_tau=np.asarray(problem.eval_tau, dtype=np.float64),
        reference_X=np.asarray(problem.target_reference.X, dtype=np.float64),
        reveal=reveal,
        meta={"generator": problem.metadata["generator"],
              "generator_version": problem.metadata["generator_version"],
              "config": ru.jsonable(problem.metadata["config"])},
    )


def pc_problem(up, mechanism: dict, design: dict, seed: int) -> Problem:
    """The authors' released CausalICM example (general mode), on a fixed pool."""
    p = mechanism["parameters"]
    sim = up.CausalICMSim(
        num_examples_trial=design["n_pool"], num_examples_obs=design["n_obs"],
        dim_input=p["dim_input"], n_confounders=p["n_confounders"], beta0=p["beta0"],
        beta1=p["beta1"], beta2=None, simulation_index=p["simulation_index"],
        covariate_shift=p["covariate_shift"], seed=seed,
    )
    arms = (stream(seed, STREAM_PC_ARMS).random(design["n_pool"]) < 0.5).astype(np.int64)

    def reveal(rows: np.ndarray, assigned: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        assigned = np.asarray(assigned, dtype=np.int64)
        if not np.array_equal(assigned, arms[rows]):
            raise ValueError("requested arm differs from the pre-drawn fair coin")
        return np.asarray(sim.get_trial_outcome(rows, assigned), dtype=np.float32)

    d = p["dim_input"]
    eval_X = stream(seed, STREAM_PC_EVAL).uniform(-2.0, 2.0, size=(design["n_eval"], d))
    reference_X = stream(seed, STREAM_PC_REFERENCE).uniform(
        -2.0, 2.0, size=(design["n_reference"], d))
    return Problem(
        mechanism=mechanism["id"], seed=seed,
        obs_X=np.asarray(sim.obs_data["X"], dtype=np.float32),
        obs_A=np.asarray(sim.obs_data["A"], dtype=np.float32),
        obs_Y=np.asarray(sim.obs_data["Y"], dtype=np.float32),
        pool_X=np.asarray(sim.x, dtype=np.float32), pool_arms=arms,
        eval_X=eval_X, eval_tau=np.asarray(up.compute_tau_general(eval_X), dtype=np.float64),
        reference_X=reference_X, reveal=reveal,
        meta={"generator": "CausalICMSim (upstream, general mode)", "parameters": p},
    )


def make_problem(up, mechanism: dict, design: dict, seed: int) -> Problem:
    if mechanism["kind"] == "structural":
        return structural_problem(mechanism, design, seed)
    return pc_problem(up, mechanism, design, seed)


class PoolShim:
    """The upstream ``synthetic`` interface over one fixed candidate pool.

    Unrevealed outcomes never enter this object: ``y0``, ``y1`` and ``tau``
    are NaN, and ``get_trial_outcome`` asks the problem's private reveal
    function, counting one charge per revealed row.
    """

    def __init__(self, problem: Problem):
        n = len(problem.pool_X)
        self.x = problem.pool_X
        self.y0 = np.full(n, np.nan, dtype=np.float32)
        self.y1 = np.full(n, np.nan, dtype=np.float32)
        self.tau = np.full(n, np.nan, dtype=np.float32)
        self.dim_input = int(problem.pool_X.shape[1])
        self.obs_data = {"X": problem.obs_X, "A": problem.obs_A, "Y": problem.obs_Y,
                         "tau": np.full(len(problem.obs_X), np.nan, dtype=np.float32)}
        self._reveal = problem.reveal
        self.charges = 0

    def get_trial_outcome(self, indices, A):
        indices = np.asarray(indices, dtype=np.int64)
        self.charges += len(indices)
        return self._reveal(indices, np.asarray(A, dtype=np.int64))


class EvalShim:
    """A ``ds_test`` stand-in for the upstream compute_pehe cross-check."""

    def __init__(self, X: np.ndarray, tau: np.ndarray):
        self.x = np.asarray(X, dtype=np.float32)
        self.tau = np.asarray(tau, dtype=np.float32)
        self.obs_data = {"X": self.x, "tau": self.tau}


def acquire_rows(ds, rows: np.ndarray, arms: np.ndarray) -> None:
    """Acquire dataset rows through the authors' pool-position interface."""
    rows = np.asarray(rows, dtype=np.int64)
    positions = np.searchsorted(ds.pool_indices, rows)
    if (positions.size and positions.max() >= len(ds.pool_indices)) or not np.array_equal(
            ds.pool_indices[positions], rows):
        raise ValueError("requested rows are not in the remaining pool")
    ds.acquire_with_treatment(positions, np.asarray(arms, dtype=np.int64))


# ----------------------------------------------------------------------------
# fitting
# ----------------------------------------------------------------------------

def cmgp_state(cmgp) -> dict:
    """Fitted GPy hyperparameters, likelihood and optimizer status of one CMGP."""
    try:
        model = cmgp.model
        kern = getattr(model.kern, "sum", model.kern)
        state = {"log_likelihood": float(model.log_likelihood()),
                 "num_outputs": int(cmgp.dim_outcome)}
        for q in (0, 1):
            icm = getattr(kern, f"ICM{q}")
            W = np.asarray(icm.B.W, dtype=float)
            kappa = np.asarray(icm.B.kappa, dtype=float)
            state[f"ICM{q}"] = {
                "rbf_variance": float(np.asarray(icm.rbf.variance, dtype=float)[0]),
                "rbf_lengthscale": np.asarray(icm.rbf.lengthscale, dtype=float).tolist(),
                "B": (W[:2] @ W[:2].T + np.diag(kappa[:2])).tolist(),
            }
        noise = model.mixed_noise
        state["noise_variance"] = [
            float(np.asarray(noise.Gaussian_noise_0.variance, dtype=float)[0]),
            float(np.asarray(noise.Gaussian_noise_1.variance, dtype=float)[0])]
        runs = getattr(model, "optimization_runs", [])
        if runs:
            run = runs[-1]
            state["optimizer"] = {"status": str(getattr(run, "status", None)),
                                  "function_evaluations": getattr(run, "funct_eval", None),
                                  "f_opt": getattr(run, "f_opt", None)}
        return ru.jsonable(state)
    except Exception as exc:  # diagnostics must never fail a unit
        return {"error": f"{type(exc).__name__}: {exc}"}


def tabpfn_state(pfn) -> dict:
    model = getattr(pfn, "model", None)
    return {"device": str(getattr(model, "device", None)),
            "devices_": str(getattr(model, "devices_", None)),
            "n_estimators": getattr(model, "n_estimators", None),
            "random_state": str(getattr(model, "random_state", None))}


def failure(exc: BaseException) -> dict:
    return {"type": type(exc).__name__, "message": str(exc)[:2000],
            "traceback": traceback.format_exc()[-4000:]}


class InfrastructureError(RuntimeError):
    """A GPU, memory or I/O fault: the unit gets no record and is rerun (docs, Runs and failures)."""


INFRASTRUCTURE_MARKERS = ("CUDA", "CUBLAS", "cuBLAS", "CUDNN", "cuDNN", "NCCL",
                          "device-side assert", "out of memory", "No CUDA GPUs")


def is_infrastructure(exc: BaseException) -> bool:
    """True for faults of the machine rather than the method: these are rerun, never scored."""
    try:
        import torch
    except ImportError:  # the local tests run without torch
        torch = None
    oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if isinstance(exc, (InfrastructureError, MemoryError, OSError)) or (
            oom is not None and isinstance(exc, oom)):
        return True
    if any(marker in f"{type(exc).__name__}: {exc}" for marker in INFRASTRUCTURE_MARKERS):
        return True
    if torch is not None and torch.cuda.is_available():
        try:  # a faulted CUDA context fails this probe
            torch.cuda.synchronize()
        except Exception:
            return True
    return False


def method_failure(record: dict, exc: BaseException) -> None:
    """Keep a method failure as evidence; re-raise an infrastructure fault instead."""
    if is_infrastructure(exc):
        raise InfrastructureError(f"{type(exc).__name__}: {exc}") from exc
    record.update(status="failed", error=failure(exc))


def finite_or_fail(record: dict, prediction: np.ndarray | None) -> np.ndarray | None:
    if prediction is None or not np.isfinite(prediction).all():
        record["status"] = "failed"
        record.setdefault("error", {"type": "NonFinitePrediction",
                                    "message": "missing or non-finite CATE predictions"})
        return None
    return prediction


def run_unit(up, cfg: dict, mechanism: dict, seed: int, *, smoke: bool,
             workdir: Path) -> tuple[dict, dict]:
    design = cfg["design"]
    started = time.perf_counter()
    problem = make_problem(up, mechanism, design, seed)
    order = uniform_order(seed, design["n_pool"])
    budgets = design["budgets"]
    crosscheck = smoke or seed in design["crosscheck_seeds"]
    up.set_seed(seed)

    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    shim = PoolShim(problem)
    ds = up.ActiveLearningDataset(shim)
    X_eval32 = problem.eval_X.astype(np.float32)
    eval_shim = EvalShim(problem.eval_X, np.zeros_like(problem.eval_tau) if smoke
                         else problem.eval_tau)
    arrays: dict[str, np.ndarray] = {}
    fits: list[dict] = []
    checks: list[dict] = []

    def score(record: dict, prediction: np.ndarray) -> None:
        if smoke:  # status and timing only: no prediction, metric or likelihood is kept
            record["prediction_shape"] = list(prediction.shape)
            return
        arrays[f"tau_hat__{record['model']}__{record['budget'] or 'obs'}"] = prediction
        mse = float(np.mean((prediction.astype(np.float64) - problem.eval_tau) ** 2))
        record["mse"], record["sqrt_pehe"] = mse, float(np.sqrt(mse))

    def crosscheck_pehe(record: dict, model, train_ds) -> None:
        if not crosscheck or record["status"] != "ok":
            return
        try:
            _, pehe_test = model.compute_pehe(train_ds, eval_shim, save=False)
            entry = {"model": record["model"], "budget": record["budget"],
                     "finite": bool(np.isfinite(pehe_test))}
            if not smoke:
                entry["upstream_pehe_test"] = float(pehe_test)
                entry["relative_difference"] = float(
                    abs(float(pehe_test) - record["sqrt_pehe"]) / max(record["sqrt_pehe"], 1e-12))
        except Exception as exc:
            if is_infrastructure(exc):
                raise InfrastructureError(f"{type(exc).__name__}: {exc}") from exc
            entry = {"model": record["model"], "budget": record["budget"],
                     "error": failure(exc)}
        checks.append(entry)

    # PureObs: the authors' OBS-only model, fitted once on the OBS sample.
    record = {"model": "PureObs", "budget": None, "status": "ok"}
    pureobs_tau = None
    try:
        tic = time.perf_counter()
        pureobs = up.train_pureobs(ds_train=ds, ds_valid=None, job_dir=workdir / "pureobs",
                                   config=dict(cfg["models"]["pureobs"]))
        record["fit_seconds"] = time.perf_counter() - tic
        tic = time.perf_counter()
        pureobs_tau = finite_or_fail(record, np.asarray(
            pureobs.obs_model.predict(X_eval32)["tau_hat"]).reshape(-1))
        record["predict_seconds"] = time.perf_counter() - tic
        record["tabpfn"] = tabpfn_state(pureobs.obs_model)
        if pureobs_tau is not None:
            score(record, pureobs_tau)
        crosscheck_pehe(record, pureobs, ds)
    except Exception as exc:
        method_failure(record, exc)
    fits.append(record)

    previous_tsr, stage1 = None, None
    acquired = 0
    for budget in budgets:
        rows = order[acquired:budget]
        acquire_rows(ds, rows, problem.pool_arms[rows])
        acquired = budget
        arm_counts = np.bincount(problem.pool_arms[order[:budget]], minlength=2).tolist()

        # TSR: TabPFN offset (fitted once, reused as upstream's train_tsr does) + CMGP.
        record = {"model": "TSR", "budget": budget, "status": "ok", "arm_counts": arm_counts}
        try:
            tic = time.perf_counter()
            tsr = up.train_tsr(ds_train=ds, ds_valid=None, job_dir=workdir / f"tsr-{budget}",
                               config=dict(cfg["models"]["tsr"]), model_last=previous_tsr)
            record["fit_seconds"] = time.perf_counter() - tic
            record["stage1_reused"] = previous_tsr is not None
            tic = time.perf_counter()
            if stage1 is None or stage1[0] is not tsr.obs_model:
                stage1 = (tsr.obs_model, np.asarray(
                    tsr.obs_model.predict(X_eval32)["tau_hat"], dtype=np.float32).flatten())
                if not smoke:
                    arrays["tsr_stage1_tau"] = stage1[1]
            residual = np.asarray(tsr.trial_model.predict(X_eval32)["tau_hat"],
                                  dtype=np.float32).flatten()
            prediction = finite_or_fail(record, stage1[1] + residual)
            record["predict_seconds"] = time.perf_counter() - tic
            if not smoke:
                record["cmgp"] = cmgp_state(tsr.trial_model)
            record["tabpfn"] = tabpfn_state(tsr.obs_model)
            previous_tsr = tsr
            if prediction is not None:
                score(record, prediction)
            crosscheck_pehe(record, tsr, ds)
        except Exception as exc:
            method_failure(record, exc)
        fits.append(record)

        # PureRCT: the same CMGP on raw trial outcomes.
        record = {"model": "PureRCT", "budget": budget, "status": "ok",
                  "arm_counts": arm_counts}
        try:
            tic = time.perf_counter()
            rct = up.train_purerct(ds_train=ds, job_dir=workdir / f"purerct-{budget}",
                                   config=dict(cfg["models"]["purerct"]))
            record["fit_seconds"] = time.perf_counter() - tic
            tic = time.perf_counter()
            preds = rct._predict_outcomes(problem.eval_X)
            prediction = finite_or_fail(
                record, None if preds is None else np.asarray(preds["tau_hat"]).reshape(-1))
            record["predict_seconds"] = time.perf_counter() - tic
            if not smoke:
                record["cmgp"] = cmgp_state(rct.regressor.model)
            if prediction is not None:
                score(record, prediction)
            crosscheck_pehe(record, rct, ds)
        except Exception as exc:
            method_failure(record, exc)
        fits.append(record)

    diagnostics = {"charges": shim.charges, "pehe_crosscheck": checks}
    if not smoke and pureobs_tau is not None and "tsr_stage1_tau" in arrays:
        diagnostics["pureobs_minus_tsr_stage1_max_abs"] = float(
            np.max(np.abs(pureobs_tau.astype(np.float64) - arrays["tsr_stage1_tau"])))
    if torch.cuda.is_available():
        diagnostics["max_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    arrays["acquired_rows"] = order[: budgets[-1]]
    arrays["acquired_arms"] = problem.pool_arms[order[: budgets[-1]]]
    if not smoke:
        arrays["eval_tau"] = problem.eval_tau
    unit = {
        "schema": UNIT_SCHEMA, "mechanism": mechanism["id"], "seed": seed,
        "smoke": smoke, "status": "complete", "fits": fits, "diagnostics": diagnostics,
        "data": {
            "meta": problem.meta, "n_obs": len(problem.obs_X), "n_pool": len(problem.pool_X),
            "n_eval": len(problem.eval_X), "d": int(problem.pool_X.shape[1]),
            "pilot_rows": order[: design["pilot"]].tolist(),
            "order_sha256": array_sha256(order),
            "obs_sha256": array_sha256(problem.obs_X, problem.obs_A, problem.obs_Y),
            "pool_X_sha256": array_sha256(problem.pool_X),
            "pool_arms_sha256": array_sha256(problem.pool_arms),
            "eval_X_sha256": array_sha256(problem.eval_X),
            "eval_tau_sha256": None if smoke else array_sha256(problem.eval_tau),
            "reference_X_sha256": array_sha256(problem.reference_X),
        },
        "timing": {"unit_seconds": time.perf_counter() - started},
    }
    return unit, arrays


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------

STAGE0_SCRIPTS = ("rdesign_stage0_run.py", "rdesign_upstream.py", "rdesign_stage0_replay.py",
                  "analyze_rdesign_stage0.py", "verify_rdesign_stage0.py")


def harness_identity(config_path: Path) -> dict:
    """SHA-256 of every Stage-0 script and the config, so analysis can be bound to the run."""
    identity = {name: ru.sha256_file(SCRIPT_DIR / name) for name in STAGE0_SCRIPTS}
    identity["config"] = ru.sha256_file(config_path)
    return identity


def unit_paths(root: Path, mechanism: str, seed: int) -> tuple[Path, Path]:
    folder = root / "units" / mechanism
    return folder / f"seed-{seed}.json", folder / f"seed-{seed}.npz"


def write_unit(root: Path, unit: dict, arrays: dict) -> None:
    """Write the arrays, then the JSON record that marks the unit complete (smoke: JSON only)."""
    json_path, npz_path = unit_paths(root, unit["mechanism"], unit["seed"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = f".tmp-{os.getpid()}"
    if not unit["smoke"]:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        tmp = npz_path.with_name(npz_path.name + suffix)
        tmp.write_bytes(buffer.getvalue())
        os.replace(tmp, npz_path)
    tmp = json_path.with_name(json_path.name + suffix)
    tmp.write_text(json.dumps(ru.jsonable(unit), indent=1, allow_nan=False) + "\n")
    os.replace(tmp, json_path)


def assigned_units(cfg: dict, seeds: list[int], args) -> list[tuple[dict, int]]:
    mechanisms = [m for m in cfg["mechanisms"]
                  if not args.mechanisms or m["id"] in args.mechanisms]
    units = [(m, s) for m in mechanisms for s in seeds]
    units = units[args.task_index::args.n_tasks]
    return units[args.worker::args.n_workers]


def command_run(args) -> int:
    cfg = load_config(args.config)
    if args.smoke:
        seeds, root = [cfg["seeds"]["smoke"]], args.output / "smoke"
    else:
        decision = json.loads(args.seed_decision.read_text())
        if decision.get("status") != "decided":
            raise SystemExit("seed decision is not final")
        seeds, root = decision["seeds"], args.output
        if seeds not in (cfg["_main_seeds"], cfg["_fallback_seeds"]):
            raise SystemExit("seed decision names an unplanned seed set")
    import torch

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("Stage 0 runs TabPFN-2.5 on CUDA; no GPU is visible")
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    identity = {
        "harness": harness_identity(args.config), "code_id": args.code_id,
        "upstream": ru.verify_source(args.upstream, args.upstream_tar),
        "tabpfn_cache": ru.verify_tabpfn_cache(), "versions": ru.package_versions(),
        "device": ru.device_record(), "host": os.uname().nodename,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    up = ru.load_upstream(args.upstream)
    status = 0
    for mechanism, seed in assigned_units(cfg, seeds, args):
        json_path, _ = unit_paths(root, mechanism["id"], seed)
        if json_path.exists():
            print(f"skip {mechanism['id']} {seed}: complete", flush=True)
            continue
        try:
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
                unit, arrays = run_unit(up, cfg, mechanism, seed, smoke=args.smoke,
                                        workdir=Path(tmp))
            unit["identity"] = identity
            write_unit(root, unit, arrays)
            states = {f"{f['model']}@{f['budget']}": f["status"] for f in unit["fits"]}
            print(f"done {mechanism['id']} {seed} {unit['timing']['unit_seconds']:.1f}s "
                  f"{states}", flush=True)
            del unit, arrays
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:  # no record is written; the unit is rerun
            if is_infrastructure(exc):
                # A faulted device or file system would fail every later unit of this worker.
                print(f"INFRASTRUCTURE {mechanism['id']} {seed} on {identity['host']}: "
                      f"{failure(exc)}", flush=True)
                return 3
            print(f"ERROR {mechanism['id']} {seed}: {failure(exc)}", flush=True)
            status = 1
    return status


def decide_seeds(cfg: dict, smoke_root: Path) -> dict:
    """The smoke gate, then the fixed seed-count rule (docs/RDESIGN_STAGE0.md, Seeds).

    incomplete: a smoke record is missing (infrastructure; rerun the smoke).
    blocked: a smoke fit failed or a smoke cross-check is not finite; stop and report.
    decided: mean smoke unit seconds <= the limit gives the main seeds, else the fallback.
    """
    seconds, failures, missing = {}, [], []
    for mechanism in cfg["mechanisms"]:
        path, _ = unit_paths(smoke_root, mechanism["id"], cfg["seeds"]["smoke"])
        if not path.exists():
            missing.append(mechanism["id"])
            continue
        unit = json.loads(path.read_text())
        seconds[mechanism["id"]] = unit["timing"]["unit_seconds"]
        failures += [f"{mechanism['id']}:{f['model']}@{f['budget']}"
                     for f in unit["fits"] if f["status"] != "ok"]
        failures += [f"{mechanism['id']}:pehe_crosscheck:{c['model']}@{c['budget']}"
                     for c in unit["diagnostics"]["pehe_crosscheck"] if not c.get("finite")]
    if missing:
        return {"status": "incomplete", "missing_smoke_units": missing}
    if failures:
        return {"status": "blocked", "smoke_failures": failures, "smoke_unit_seconds": seconds}
    limit = cfg["seeds"]["max_mean_smoke_unit_seconds"]
    mean = float(np.mean(list(seconds.values())))
    seeds = cfg["_main_seeds"] if mean <= limit else cfg["_fallback_seeds"]
    return {"status": "decided", "rule": f"mean smoke unit seconds <= {limit} -> "
            f"{len(cfg['_main_seeds'])} seeds, else {len(cfg['_fallback_seeds'])}",
            "smoke_unit_seconds": seconds, "mean_smoke_unit_seconds": mean,
            "seeds": seeds}


def command_decide(args) -> int:
    """Write seed_decision.json once, only when decided; a blocked gate goes to its own record."""
    cfg = load_config(args.config)
    target = args.output / "seed_decision.json"
    if target.exists():
        raise SystemExit(f"{target} already exists; the decision is made once")
    decision = decide_seeds(cfg, args.output / "smoke")
    if decision["status"] == "decided":
        target.write_text(json.dumps(decision, indent=1) + "\n")
    elif decision["status"] == "blocked":
        (args.output / "smoke" / "gate_blocked.json").write_text(
            json.dumps(decision, indent=1) + "\n")
    print(json.dumps({k: v for k, v in decision.items() if k != "seeds"}, indent=1))
    return 0 if decision["status"] == "decided" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--upstream", type=Path, required=True)
    run.add_argument("--upstream-tar", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--seed-decision", type=Path)
    run.add_argument("--mechanisms", nargs="*")
    run.add_argument("--task-index", type=int, default=0)
    run.add_argument("--n-tasks", type=int, default=1)
    run.add_argument("--worker", type=int, default=0)
    run.add_argument("--n-workers", type=int, default=1)
    run.add_argument("--code-id", default=None)
    run.add_argument("--allow-cpu", action="store_true")
    decide = sub.add_parser("decide-seeds")
    decide.add_argument("--config", type=Path, required=True)
    decide.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        if not args.smoke and args.seed_decision is None:
            parser.error("main runs need --seed-decision")
        return command_run(args)
    return command_decide(args)


if __name__ == "__main__":
    sys.exit(main())
