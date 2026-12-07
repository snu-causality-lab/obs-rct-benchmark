"""Step-2 harness: the R-Design trust addendum (docs/RDESIGN_TRUST.md).

One unit is a (mechanism, seed) pair. The unit draws one problem with a
two-outcome candidate pool, fits the authors' TabPFN-2.5 Stage-1 model once,
and runs five recruitment arms from one shared 32-row pilot to 128 labels in
six batches of 16:

  uniform               the next rows of the seeded uniform permutation, pre-drawn arms
  rdesign               the authors' TSR covariance, closed-form R-EPIG-tau, top-k
  rdesign_zero_offset   the authors' CMGP on the revealed outcomes only (no OBS access)
  rdesign_trust_gauss   TSR plus a centered Gaussian beta on the offset, v by ML-II
  rdesign_trust_bma     moment-matched mixture of TSR, zero-offset CMGP and OffsetOnly

Every arm's trajectory gets the final estimators at budgets 64 and 128: TSR,
PureRCT, centered Gaussian beta and BMA; uniform trajectories also get the
uncentered Gaussian beta and BMA-LOO. Only the authors' classes fit and
predict; trust models act on their fitted objects (rdesign_trust_models.py).

Usage (inside the Stage-0 environment; jobs in results/rdesign_trust/evidence/jobs/):
  python rdesign_trust_run.py run --config C --upstream U --output OUT --smoke
  python rdesign_trust_run.py decide-seeds --config C --output OUT
  python rdesign_trust_run.py run --config C --upstream U --output OUT \
      --seed-decision OUT/seed_decision.json --task-index I --n-tasks T --worker W --n-workers N
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import rdesign_stage0_run as stage0
import rdesign_trust_models as tm
import rdesign_upstream as ru

STUDY_KEY = 0x52445330          # the Stage-0 spawn key; Step 2 uses its own stream numbers
STREAMS = {"order": 1, "pc_arms": 2, "pc_eval": 3, "pc_reference": 4,
           "admission_candidates": 11, "l1": 12, "checker_candidates": 13}
FORBIDDEN_SEEDS = range(70000, 100000)
STAGE0_SEEDS = set(range(61000, 61064)) | {61999}
ARMS = ("uniform", "rdesign", "rdesign_zero_offset", "rdesign_trust_gauss", "rdesign_trust_bma")
ADAPTIVE = ARMS[1:]
ARM_MODEL = {"rdesign": "tsr", "rdesign_zero_offset": "zero_offset",
             "rdesign_trust_gauss": "gauss", "rdesign_trust_bma": "bma"}
UNIT_SCHEMA = "rdesign_trust_unit_v1"
SCRIPT_DIR = Path(__file__).resolve().parent
TRUST_SCRIPTS = ("rdesign_trust_run.py", "rdesign_trust_models.py", "rdesign_trust_admission.py",
                 "analyze_rdesign_trust.py", "verify_rdesign_trust.py",
                 "rdesign_upstream.py", "rdesign_stage0_run.py", "rdesign_stage0_replay.py")


class AcquisitionFailure(RuntimeError):
    """A method failure in an acquisition fit: it ends that arm's trajectory."""


# ----------------------------------------------------------------------------
# configuration and streams
# ----------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    """Read and validate configs/rdesign_trust.toml."""
    cfg = tomllib.loads(Path(path).read_text())
    seeds = cfg["seeds"]
    main = list(range(seeds["main_start"], seeds["main_start"] + seeds["main_count"]))
    fallback = main[: seeds["fallback_count"]]
    used = set(main) | {seeds["smoke"]} | set(seeds["checker_score_seeds"])
    if any(seed in FORBIDDEN_SEEDS for seed in used) or used & STAGE0_SEEDS:
        raise ValueError("Step 2 uses fresh fixture seeds only (not 70000-99999 or Stage 0's)")
    if seeds["smoke"] in main or not set(seeds["checker_score_seeds"]) <= set(fallback):
        raise ValueError("smoke seed must be separate; checker score seeds must be fallback seeds")
    design = cfg["design"]
    if design["pilot"] + design["batch"] * design["n_batches"] != design["budgets"][-1]:
        raise ValueError("pilot plus the batches must reach the last budget")
    for budget in design["budgets"]:
        if (budget - design["pilot"]) % design["batch"]:
            raise ValueError("every budget must end a batch")
    if design["budgets"][-1] + design["batch"] > design["n_pool"]:
        raise ValueError("the pool must outlast the last batch")
    if tuple(design["arms"]) != ARMS:
        raise ValueError(f"arms must be {ARMS}")
    ids = [m["id"] for m in cfg["mechanisms"]]
    if len(ids) != len(set(ids)) or {m["kind"] for m in cfg["mechanisms"]} - {
            "structural", "causal_icm_example"}:
        raise ValueError("mechanism ids must be unique with known kinds")
    if not set(cfg["admission"]["mechanisms"]) <= set(ids) or "PC" not in cfg["admission"][
            "mechanisms"]:
        raise ValueError("admission mechanisms must be configured and include PC")
    if cfg["streams"] != STREAMS:
        raise ValueError(f"stream table must be {STREAMS}")
    if (cfg["upstream"]["commit"] != ru.COMMIT
            or cfg["upstream"]["archive_sha256"] != ru.TAR_SHA256
            or cfg["tabpfn"]["checkpoint_sha256"] != ru.CHECKPOINT_SHA256):
        raise ValueError("config identities differ from rdesign_upstream pins")
    cfg["_main_seeds"], cfg["_fallback_seeds"] = main, fallback
    return cfg


def stream(seed: int, key: int, *extra: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(STUDY_KEY, key, *extra)))


def uniform_order(seed: int, n_pool: int) -> np.ndarray:
    """Seeded uniform recruitment order; its first `pilot` rows are the shared pilot."""
    return stream(seed, STREAMS["order"]).permutation(n_pool).astype(np.int64)


# ----------------------------------------------------------------------------
# problems with a two-outcome pool
# ----------------------------------------------------------------------------

class Oracle:
    """Both potential outcomes of every candidate, fixed before any policy runs.

    Only reveal() reads them, one (row, arm) at a time; policies see nothing else.
    """

    def __init__(self, outcomes: np.ndarray):
        self._outcomes = np.asarray(outcomes, dtype=np.float32)

    def reveal(self, rows, arms) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        arms = np.asarray(arms, dtype=np.int64)
        if not np.isin(arms, (0, 1)).all():
            raise ValueError("arms must be 0 or 1")
        return self._outcomes[rows, arms].copy()


@dataclass
class Problem:
    mechanism: str
    seed: int
    obs_X: np.ndarray        # float32
    obs_A: np.ndarray        # float32
    obs_Y: np.ndarray        # float32
    pool_X: np.ndarray       # float32 candidate covariates
    pool_arms: np.ndarray    # int64 pre-drawn Bernoulli(0.5) arms (uniform recruitment)
    eval_X: np.ndarray       # float64 scoring covariates (target law)
    eval_tau: np.ndarray     # float64 scoring truth; never given to a model
    reference_X: np.ndarray  # float64 unlabeled target reference (acquisition only)
    oracle: Oracle
    meta: dict = field(default_factory=dict)


def replay_rct_train(cfg, seed: int, n: int) -> dict:
    """Replay generate_structural_problem's rct_train draws in order; both outcomes.

    Mirrors structural_dgp._draw_source(source="rct"): covariates, latent severity,
    hidden draws, participation, arm, noise. Y(t) uses the arm-t loadings with the
    same hidden variables and noise, assembled in the source's order of operations.
    """
    from obs_rct_benchmark import structural_dgp as sd

    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    rng = rngs[1]
    X = sd._draw_covariates(rng, n, cfg, "rct")
    region, sign = sd._geometry(X, cfg)
    latent_severity = rng.binomial(1, 0.5, size=n).astype(np.float64)
    severity = sd._severity(region, latent_severity, cfg)
    z1 = sd._draw_hidden(rng, n, cfg.hidden_distribution)
    z2 = sd._draw_hidden(rng, n, cfg.hidden_distribution)
    hidden_scale = np.sqrt(max(0.0, 1.0 - cfg.u_predictability ** 2))
    rho = cfg.hidden_outcome_correlation
    predictable_hidden = cfg.u_predictability * sd._hidden_proxy(X, cfg)
    hidden_outcome = predictable_hidden + hidden_scale * (
        rho * z1 + np.sqrt(max(0.0, 1.0 - rho ** 2)) * z2)
    participation_hidden = sd._draw_participation_hidden(rng, n, cfg, source="rct")
    T = rng.binomial(1, np.full(n, cfg.rct_propensity), size=n).astype(np.float64)
    mu0, tau, _ = sd._target_surfaces(X, cfg, region)
    mu0_source = mu0 + np.zeros(n)
    tau_source = tau + np.zeros(n) - np.zeros(n)
    beta = (cfg.confounding_outcome_0 * severity * sign, cfg.confounding_outcome_1 * severity * sign)
    noise = sd._draw_noise(rng, X, cfg)
    loadings = (cfg.participation_outcome_loading_0, cfg.participation_outcome_loading_1)
    outcomes = []
    for arm in (0, 1):
        t = np.full(n, float(arm))
        y = mu0_source + t * tau_source + beta[arm] * hidden_outcome + noise
        if participation_hidden is not None:
            y = y + np.full(n, loadings[arm]) * participation_hidden
        outcomes.append(y)
    return {"X": X, "T": T, "Y0": outcomes[0], "Y1": outcomes[1]}


def structural_problem(mechanism: dict, design: dict, seed: int) -> Problem:
    from obs_rct_benchmark.structural_dgp import (
        generate_structural_problem, make_structural_config,
    )

    cfg = make_structural_config(
        name=f"rdesign_trust_{mechanism['id']}", mechanism=mechanism["id"],
        n_obs=design["n_obs"], n_rct_train=design["n_pool"], n_eval=design["n_eval"],
        n_target_reference=design["n_reference"], **mechanism.get("parameters", {}),
    )
    problem = generate_structural_problem(cfg, seed)
    rct = problem.rct_train
    replay = replay_rct_train(cfg, seed, design["n_pool"])
    observed = np.where(replay["T"] == 1.0, replay["Y1"], replay["Y0"])
    if not (np.array_equal(replay["X"], rct.X) and np.array_equal(replay["T"], rct.T)
            and np.array_equal(observed, rct.Y)):
        raise RuntimeError("two-outcome replay differs from generate_structural_problem")
    outcomes = np.column_stack([replay["Y0"], replay["Y1"]]).astype(np.float32)
    return Problem(
        mechanism=mechanism["id"], seed=seed,
        obs_X=problem.obs_train.X.astype(np.float32),
        obs_A=problem.obs_train.T.astype(np.float32),
        obs_Y=problem.obs_train.Y.astype(np.float32),
        pool_X=rct.X.astype(np.float32), pool_arms=rct.T.astype(np.int64),
        eval_X=np.asarray(problem.eval_X, dtype=np.float64),
        eval_tau=np.asarray(problem.eval_tau, dtype=np.float64),
        reference_X=np.asarray(problem.target_reference.X, dtype=np.float64),
        oracle=Oracle(outcomes),
        meta={"generator": problem.metadata["generator"],
              "generator_version": problem.metadata["generator_version"],
              "config": ru.jsonable(problem.metadata["config"])},
    )


def pc_problem(up, mechanism: dict, design: dict, seed: int) -> Problem:
    """The authors' released CausalICM example (general mode); CausalICMSim keeps both outcomes."""
    p = mechanism["parameters"]
    sim = up.CausalICMSim(
        num_examples_trial=design["n_pool"], num_examples_obs=design["n_obs"],
        dim_input=p["dim_input"], n_confounders=p["n_confounders"], beta0=p["beta0"],
        beta1=p["beta1"], beta2=None, simulation_index=p["simulation_index"],
        covariate_shift=p["covariate_shift"], seed=seed,
    )
    arms = (stream(seed, STREAMS["pc_arms"]).random(design["n_pool"]) < 0.5).astype(np.int64)
    outcomes = np.column_stack([sim.y0, sim.y1]).astype(np.float32)
    every = np.arange(design["n_pool"])
    if not np.array_equal(sim.get_trial_outcome(every, arms), outcomes[every, arms]):
        raise RuntimeError("CausalICMSim outcomes differ from get_trial_outcome")
    d = p["dim_input"]
    eval_X = stream(seed, STREAMS["pc_eval"]).uniform(-2.0, 2.0, size=(design["n_eval"], d))
    reference_X = stream(seed, STREAMS["pc_reference"]).uniform(
        -2.0, 2.0, size=(design["n_reference"], d))
    return Problem(
        mechanism=mechanism["id"], seed=seed,
        obs_X=np.asarray(sim.obs_data["X"], dtype=np.float32),
        obs_A=np.asarray(sim.obs_data["A"], dtype=np.float32),
        obs_Y=np.asarray(sim.obs_data["Y"], dtype=np.float32),
        pool_X=np.asarray(sim.x, dtype=np.float32), pool_arms=arms,
        eval_X=eval_X, eval_tau=np.asarray(up.compute_tau_general(eval_X), dtype=np.float64),
        reference_X=reference_X, oracle=Oracle(outcomes),
        meta={"generator": "CausalICMSim (upstream, general mode)", "parameters": p},
    )


def make_problem(up, mechanism: dict, design: dict, seed: int) -> Problem:
    if mechanism["kind"] == "structural":
        return structural_problem(mechanism, design, seed)
    return pc_problem(up, mechanism, design, seed)


class ArmPool:
    """The upstream ``synthetic`` interface for one arm: pool covariates, OBS data, an oracle.

    y0, y1 and tau are NaN; get_trial_outcome asks the oracle and counts charges.
    obs_data is None for the zero-offset arm, which never sees OBS data.
    """

    def __init__(self, pool_X: np.ndarray, obs_data: dict | None, oracle: Oracle):
        n = len(pool_X)
        self.x = pool_X
        self.y0 = np.full(n, np.nan, dtype=np.float32)
        self.y1 = np.full(n, np.nan, dtype=np.float32)
        self.tau = np.full(n, np.nan, dtype=np.float32)
        self.dim_input = int(pool_X.shape[1])
        self.obs_data = obs_data
        self._oracle = oracle
        self.charges = 0

    def get_trial_outcome(self, indices, A):
        indices = np.asarray(indices, dtype=np.int64)
        self.charges += len(indices)
        return self._oracle.reveal(indices, np.asarray(A, dtype=np.int64))


def obs_data_of(problem: Problem) -> dict:
    return {"X": problem.obs_X, "A": problem.obs_A, "Y": problem.obs_Y,
            "tau": np.full(len(problem.obs_X), np.nan, dtype=np.float32)}


class HistoryOracle:
    """Reveals only the (row, arm) pairs of a recorded history; anything else is an error.

    With an empty history it reveals nothing (the Stage-1 dataset).
    """

    def __init__(self, rows, arms, y):
        self._known = {(int(r), int(a)): np.float32(v) for r, a, v in zip(rows, arms, y)}

    def reveal(self, rows, arms) -> np.ndarray:
        try:
            return np.asarray([self._known[(int(r), int(a))] for r, a in zip(rows, arms)],
                              dtype=np.float32)
        except KeyError as exc:
            raise ValueError("an outcome outside the dataset's history was requested") from exc


def history_dataset(up, problem: Problem, rows, arms, y):
    """The authors' dataset holding exactly a trajectory prefix, with OBS data.

    Final fits and the shared pilot fit use it: it never grows and reveals nothing else.
    """
    pool = ArmPool(problem.pool_X, obs_data_of(problem), HistoryOracle(rows, arms, y))
    ds = up.ActiveLearningDataset(pool, start_indices=np.asarray(rows, dtype=np.int64),
                                  start_treatments=np.asarray(arms, dtype=np.int64))
    if not (np.array_equal(np.asarray(ds.acquired_indices_list), rows)
            and np.array_equal(np.asarray(ds.acquired_Y_list, dtype=np.float32), y)):
        raise RuntimeError("history dataset differs from the trajectory")
    return ds


# ----------------------------------------------------------------------------
# Stage 1 (fitted once per unit, shared by every arm except the zero-offset arm)
# ----------------------------------------------------------------------------
# The authors' TSR fits Stage 1 (TabPFN on the OBS sample, plus its predictions on the
# whole pool) when it is given no Stage-1 model, and fits its residual CMGP only when the
# dataset holds trial rows. Stage 1 is therefore fitted alone, on a dataset with no
# acquired row; every residual fit then reuses it through train_tsr(model_last=...).

@dataclass
class Stage1:
    obj: object
    cache: dict              # TSR's stage1_cache on the pool: mu0_hat, mu1_hat
    ref_mu: np.ndarray       # (2, n_reference) float64, as predict_mus would compute it
    eval_mu: np.ndarray      # (2, n_eval) float64
    eval_tau32: np.ndarray   # float32 Stage-1 CATE on the scoring rows (TSR's Stage-1 part)
    obs_mu: np.ndarray       # (2, n_obs) float64
    mbar: float              # mean of obs_mu (4,096 values), the centering constant
    tsr0: object             # the authors' TSR with no trial rows: Stage 1 alone, no residual
                             # model; model_last of every residual fit


def as_float64_rows(X: np.ndarray) -> np.ndarray:
    """Covariates rounded to float32 once, as every model sees them, in float64."""
    return np.asarray(X, dtype=np.float32).astype(np.float64)


def stage1_dataset(up, problem: Problem):
    """The authors' dataset with the OBS sample and no acquired row; it reveals nothing."""
    return up.ActiveLearningDataset(ArmPool(problem.pool_X, obs_data_of(problem),
                                            HistoryOracle([], [], [])))


def fit_stage1(up, cfg: dict, problem: Problem, workdir: Path) -> Stage1:
    tsr = up.train_tsr(ds_train=stage1_dataset(up, problem), ds_valid=None,
                       job_dir=workdir / "stage1", config=dict(cfg["models"]["tsr"]),
                       model_last=None)
    if tsr.trial_model is not None or len(tsr.eta_trial) != 0:
        raise RuntimeError("the Stage-1 fit saw trial data")
    obj = tsr.obs_model
    ref = obj.predict(as_float64_rows(problem.reference_X))
    ev = obj.predict(problem.eval_X.astype(np.float32))
    ob = obj.predict(problem.obs_X)
    obs_mu = np.vstack([np.asarray(ob["mu0_hat"], dtype=np.float64).reshape(-1),
                        np.asarray(ob["mu1_hat"], dtype=np.float64).reshape(-1)])
    stage = Stage1(
        obj=obj, cache=tsr.stage1_cache,
        ref_mu=np.vstack([np.asarray(ref["mu0_hat"], dtype=np.float64).reshape(-1),
                          np.asarray(ref["mu1_hat"], dtype=np.float64).reshape(-1)]),
        eval_mu=np.vstack([np.asarray(ev["mu0_hat"], dtype=np.float64).reshape(-1),
                           np.asarray(ev["mu1_hat"], dtype=np.float64).reshape(-1)]),
        eval_tau32=np.asarray(ev["tau_hat"], dtype=np.float32).reshape(-1),
        obs_mu=obs_mu, mbar=float(np.mean(obs_mu.reshape(-1))), tsr0=tsr)
    for name in ("ref_mu", "eval_mu", "obs_mu"):
        if not np.isfinite(getattr(stage, name)).all():
            raise FloatingPointError(f"non-finite Stage-1 predictions ({name})")
    return stage


def offset_train(stage: Stage1, rows: np.ndarray, arms: np.ndarray) -> np.ndarray:
    """m(x_i, t_i) at revealed rows, from TSR's Stage-1 cache, in float64."""
    mu0 = np.asarray(stage.cache["mu0_hat"], dtype=np.float64)
    mu1 = np.asarray(stage.cache["mu1_hat"], dtype=np.float64)
    return np.where(np.asarray(arms) == 0, mu0[rows], mu1[rows])


def offset_layout(stage: Stage1, cand_rows: np.ndarray) -> np.ndarray:
    """m on [candidates Y0, reference Y0, candidates Y1, reference Y1], predict_mus's base."""
    mu0 = np.asarray(stage.cache["mu0_hat"], dtype=np.float64)[cand_rows]
    mu1 = np.asarray(stage.cache["mu1_hat"], dtype=np.float64)[cand_rows]
    return np.concatenate([mu0, stage.ref_mu[0], mu1, stage.ref_mu[1]])


# ----------------------------------------------------------------------------
# trajectories and acquisition
# ----------------------------------------------------------------------------

class Trajectory:
    """One arm's revealed history, kept in revealing order through the authors' dataset."""

    def __init__(self, up, arm: str, problem: Problem, rank: np.ndarray,
                 obs_data: dict | None, oracle: Oracle | None = None):
        self.arm = arm
        self.pool = ArmPool(problem.pool_X, obs_data, oracle or problem.oracle)
        self.ds = up.ActiveLearningDataset(self.pool)
        self.rank = rank
        self.status = "running"
        self.failed_before_batch = None
        self.error = None
        self.batches: list[dict] = []
        self.arrays: dict[str, np.ndarray] = {}

    def reveal(self, rows, arms) -> None:
        stage0.acquire_rows(self.ds, np.asarray(rows, dtype=np.int64),
                            np.asarray(arms, dtype=np.int64))

    @property
    def rows(self) -> np.ndarray:
        return np.asarray(self.ds.acquired_indices_list, dtype=np.int64)

    @property
    def arms(self) -> np.ndarray:
        return np.asarray(self.ds.acquired_A_list, dtype=np.int64)

    @property
    def y(self) -> np.ndarray:
        return np.asarray(self.ds.acquired_Y_list, dtype=np.float32)

    def candidates(self) -> np.ndarray:
        return np.asarray(self.ds.pool_indices, dtype=np.int64)


def zero_offset_fit(up, traj: Trajectory, problem: Problem):
    """The authors' CMGP on the revealed rows only, in revealing order, float32 inputs."""
    rows = traj.rows
    model = up.CMGP(mode="CMGP", variational=False, kernel_type="rbf")
    model.fit(problem.pool_X[rows].astype(np.float32), traj.arms.astype(np.float32),
              traj.y.astype(np.float32))
    return model


def tsr_fit(up, cfg: dict, ds, stage: Stage1, workdir: Path):
    """The authors' TSR on a dataset's acquired rows, reusing the unit's Stage-1 fit.

    This is upstream's own reuse path, as in Stage 0: train_tsr with model_last set
    passes the Stage-1 object and its pool cache, and TSR reads m at the acquired
    rows from that cache. model_last is the Stage-1-only fit, so no residual fit
    depends on another.
    """
    tsr = up.train_tsr(ds_train=ds, ds_valid=None, job_dir=workdir,
                       config=dict(cfg["models"]["tsr"]), model_last=stage.tsr0)
    if tsr.obs_model is not stage.obj or tsr.stage1_cache is not stage.cache:
        raise RuntimeError("TSR refit did not reuse the unit's Stage-1 fit")
    return tsr


def finite(name: str, *values) -> None:
    for value in values:
        if not np.all(np.isfinite(value)):
            raise FloatingPointError(f"non-finite {name}")


@dataclass
class Joint:
    """Joint predictions of one acquisition fit on [cand Y0, ref Y0, cand Y1, ref Y1]."""
    mean: np.ndarray
    cov: np.ndarray
    record: dict


def tsr_joint(tsr, stage: Stage1, cand_rows, X_comb) -> Joint:
    pred = tsr.trial_model.predict(X_comb)
    residual = np.asarray(pred["mean_joint"], dtype=np.float64).reshape(-1)
    cov = np.asarray(pred["cov_joint"], dtype=np.float64)
    mean = residual + offset_layout(stage, cand_rows)
    finite("TSR joint prediction", mean, cov)
    return Joint(mean, cov, tm.cmgp_record(tsr.trial_model))


def zero_offset_joint(model, X_comb) -> Joint:
    pred = model.predict(X_comb)
    mean = np.asarray(pred["mean_joint"], dtype=np.float64).reshape(-1)
    cov = np.asarray(pred["cov_joint"], dtype=np.float64)
    finite("zero-offset joint prediction", mean, cov)
    return Joint(mean, cov, tm.cmgp_record(model))


def gauss_state(tsr, stage: Stage1, traj: Trajectory, problem: Problem, centered: bool,
                v: float | None = None):
    """Gaussian beta state at a TSR fit; returns (view, order, state)."""
    view = tm.FitView(tsr.trial_model)
    rows, arms = traj.rows, traj.arms
    order = view.check_training(problem.pool_X[rows], arms, tsr.eta_trial)
    m = offset_train(stage, rows, arms)
    h = (m - stage.mbar) if centered else m
    state = tm.beta_state(view, h[order], v=v)
    finite("Gaussian beta state", state["b"], state["c"], state["v"], state["beta_bar"],
           state["var_beta"])
    return view, order, state


def gauss_cov(view, state, stage: Stage1, cand_rows, X_comb, joint: Joint, centered: bool):
    if state["v"] == 0.0:
        return joint.mean, joint.cov
    base = offset_layout(stage, cand_rows)
    h_test = (base - stage.mbar) if centered else base
    r = tm.beta_r(view, state, h_test, tm.joint_inputs(X_comb))
    mean, cov = tm.beta_predictive(state, joint.mean, joint.cov, r)
    finite("Gaussian beta joint prediction", mean, cov)
    return mean, cov


def bma_parts(tsr, zo_model, stage: Stage1, traj: Trajectory, problem: Problem) -> dict:
    """Weights of TSR, PureRCT (zero-offset CMGP) and OffsetOnly at one acquisition fit."""
    rows, arms = traj.rows, traj.arms
    tsr_view = tm.FitView(tsr.trial_model)
    tsr_view.check_training(problem.pool_X[rows], arms, tsr.eta_trial)
    zo_view = tm.FitView(zo_model)
    zo_view.check_training(problem.pool_X[rows], arms, traj.y)
    offset = tm.offset_only_state(tsr.eta_trial, arms)
    logs = [tsr_view.log_likelihood, zo_view.log_likelihood, offset["log_likelihood"]]
    weights = tm.weights_from(logs)
    finite("BMA state", logs, weights, offset["noise_variance"])
    return {"log_likelihood": {"TSR": logs[0], "PureRCT": logs[1], "OffsetOnly": logs[2]},
            "offset_only_noise": offset["noise_variance"], "weights": weights,
            "delta_offset_only": logs[0] - logs[2], "delta_purerct": logs[0] - logs[1]}


def bma_cov(parts: dict, weights, stage: Stage1, cand_rows, tsr_joint_: Joint,
            zo_joint: Joint):
    n_half = len(cand_rows) + stage.ref_mu.shape[1]
    s2 = parts["offset_only_noise"]
    diag = np.concatenate([np.full(n_half, s2[0]), np.full(n_half, s2[1])])
    mean, cov = tm.mixture(list(weights), [tsr_joint_.mean, zo_joint.mean,
                                           offset_layout(stage, cand_rows)],
                           [tsr_joint_.cov, zo_joint.cov, diag])
    finite("BMA joint prediction", mean, cov)
    return mean, cov


class Scorer:
    """Scores a covariance with the authors' closed form and chooses a batch."""

    def __init__(self, up, design: dict):
        self.up = up
        self.design = design

    def __call__(self, cov: np.ndarray, cand_rows: np.ndarray, rank: np.ndarray):
        n_cand = len(cand_rows)
        invalid = tm.invalid_terms(cov, n_cand)
        raw = tm.closed_form(self.up, cov, n_cand)
        finite("per-arm scores", *raw)
        chosen = tm.choose_batch(raw, rank[cand_rows], self.design["batch"])
        summary = tm.batch_summary(raw, chosen, self.design["batch"],
                                   flat_span=self.design["flat_span"],
                                   flat_max=self.design["flat_max"],
                                   near_tie=self.design["near_tie"])
        summary["invalid_log_terms"] = invalid
        return raw, chosen, summary


@dataclass
class Shared:
    """The adaptive arms' first acquisition fit: identical data (the pilot) for every arm.

    A component that failed is None and its method failure is in `errors`; every arm
    whose acquisition model uses it ends before batch 1.
    """
    cand_rows: np.ndarray
    X_comb: np.ndarray
    tsr: object = None
    tsr_joint: Joint | None = None
    zo: object = None
    zo_joint: Joint | None = None
    errors: dict = field(default_factory=dict)


COMPONENTS = {"tsr": ("tsr",), "gauss": ("tsr",), "bma": ("tsr", "zero_offset"),
              "zero_offset": ("zero_offset",)}   # acquisition model -> shared components


def comb_inputs(problem: Problem, cand_rows: np.ndarray) -> np.ndarray:
    return np.vstack([problem.pool_X[cand_rows].astype(np.float64),
                      as_float64_rows(problem.reference_X)])


def acquisition_step(up, cfg: dict, problem: Problem, stage: Stage1 | None, traj: Trajectory,
                     k: int, scorer: Scorer, workdir: Path, shared: Shared | None,
                     frozen: dict) -> dict:
    """Fit the arm's acquisition model on its revealed rows, score, choose and reveal batch k."""
    model = ARM_MODEL[traj.arm]
    tic = time.perf_counter()
    cand_rows = traj.candidates()
    if shared is not None:
        if not np.array_equal(shared.cand_rows, cand_rows):
            raise RuntimeError("shared pilot fit used off the pilot")
        X_comb = shared.X_comb
    else:
        X_comb = comb_inputs(problem, cand_rows)
    record = {"k": k, "n_train": int(len(traj.rows)), "n_candidates": int(len(cand_rows)),
              "fit": {}, "shared_pilot_fit": shared is not None}
    tsr = tsr_j = zo = zo_j = None
    if model in ("tsr", "gauss", "bma"):
        if shared is not None:
            tsr, tsr_j = shared.tsr, shared.tsr_joint
        else:
            tsr = tsr_fit(up, cfg, traj.ds, stage, workdir / f"{traj.arm}-acq{k}")
            tsr_j = tsr_joint(tsr, stage, cand_rows, X_comb)
        record["fit"]["tsr"] = tsr_j.record
    if model in ("zero_offset", "bma"):
        if shared is not None:
            zo, zo_j = shared.zo, shared.zo_joint
        else:
            zo = zero_offset_fit(up, traj, problem)
            zo_j = zero_offset_joint(zo, X_comb)
        record["fit"]["zero_offset"] = zo_j.record
    fitted = time.perf_counter()

    frozen_cov = None
    if model == "tsr":
        cov = tsr_j.cov
    elif model == "zero_offset":
        cov = zo_j.cov
    elif model == "gauss":
        view, _, state = gauss_state(tsr, stage, traj, problem, centered=True)
        _, cov = gauss_cov(view, state, stage, cand_rows, X_comb, tsr_j, centered=True)
        record["trust"] = {"mbar": stage.mbar, **tm.public(state)}
        if k == 1:
            frozen["v"] = state["v"]
        else:
            _, _, fstate = gauss_state(tsr, stage, traj, problem, centered=True, v=frozen["v"])
            _, frozen_cov = gauss_cov(view, fstate, stage, cand_rows, X_comb, tsr_j,
                                      centered=True)
            record["frozen_trust"] = {"v": frozen["v"], "var_beta": fstate["var_beta"]}
    else:  # bma
        parts = bma_parts(tsr, zo, stage, traj, problem)
        _, cov = bma_cov(parts, parts["weights"], stage, cand_rows, tsr_j, zo_j)
        record["trust"] = parts
        if k == 1:
            frozen["weights"] = parts["weights"]
        else:
            _, frozen_cov = bma_cov(parts, frozen["weights"], stage, cand_rows, tsr_j, zo_j)
            record["frozen_trust"] = {"weights": frozen["weights"]}
    modelled = time.perf_counter()

    raw, chosen, summary = scorer(cov, cand_rows, traj.rank)
    record["summary"] = summary
    positions = chosen["positions"]
    rows, arms = cand_rows[positions], chosen["arms"][positions]
    if frozen_cov is not None:
        _, fchosen, _ = scorer(frozen_cov, cand_rows, traj.rank)
        fpos = fchosen["positions"]
        record["frozen_batch"] = {"rows": cand_rows[fpos].tolist(),
                                  "arms": fchosen["arms"][fpos].tolist()}
    elif model in ("gauss", "bma"):
        record["frozen_batch"] = {"rows": rows.tolist(), "arms": arms.tolist()}
    traj.arrays[f"s0__{traj.arm}__{k}"] = raw[0]
    traj.arrays[f"s1__{traj.arm}__{k}"] = raw[1]
    del cov, frozen_cov
    traj.reveal(rows, arms)
    record["rows"], record["arms"] = rows.tolist(), arms.tolist()
    record["seconds"] = {"fit": fitted - tic, "model": modelled - fitted,
                         "score_and_reveal": time.perf_counter() - modelled}
    return record


def shared_pilot(up, cfg: dict, problem: Problem, stage: Stage1, traj: Trajectory,
                 workdir: Path) -> Shared:
    """The pilot TSR fit and the pilot zero-offset CMGP, each with its joint prediction.

    The TSR fit uses a dataset holding the pilot alone. A method failure of one component
    is kept in `errors`; an infrastructure fault is re-raised.
    """
    cand_rows = traj.candidates()
    shared = Shared(cand_rows=cand_rows, X_comb=comb_inputs(problem, cand_rows))
    try:
        ds = history_dataset(up, problem, traj.rows, traj.arms, traj.y)
        shared.tsr = tsr_fit(up, cfg, ds, stage, workdir / "pilot-tsr")
        shared.tsr_joint = tsr_joint(shared.tsr, stage, cand_rows, shared.X_comb)
    except Exception as exc:
        if stage0.is_infrastructure(exc):
            raise stage0.InfrastructureError(f"{type(exc).__name__}: {exc}") from exc
        shared.tsr = shared.tsr_joint = None
        shared.errors["tsr"] = exc
    try:
        shared.zo = zero_offset_fit(up, traj, problem)
        shared.zo_joint = zero_offset_joint(shared.zo, shared.X_comb)
    except Exception as exc:
        if stage0.is_infrastructure(exc):
            raise stage0.InfrastructureError(f"{type(exc).__name__}: {exc}") from exc
        shared.zo = shared.zo_joint = None
        shared.errors["zero_offset"] = exc
    return shared


# ----------------------------------------------------------------------------
# final estimators
# ----------------------------------------------------------------------------

def mse_of(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean((np.asarray(prediction).astype(np.float64) - truth) ** 2))


def eval_delta_r(view, state, stage: Stage1, X_eval64: np.ndarray, centered: bool) -> np.ndarray:
    shift = stage.mbar if centered else 0.0
    r = [tm.beta_r(view, state, stage.eval_mu[arm] - shift, tm.augment(X_eval64, arm))
         for arm in (0, 1)]
    return r[1] - r[0]


def final_fits(up, cfg: dict, problem: Problem, stage: Stage1, traj: Trajectory, budget: int,
               workdir: Path, *, smoke: bool, secondary: bool) -> tuple[dict, dict]:
    """TSR, PureRCT and the trust estimators on the arm's first `budget` rows."""
    if len(traj.rows) != budget:
        raise RuntimeError("final fit called off its budget")
    rows, arms = traj.rows, traj.arms
    X_eval32 = problem.eval_X.astype(np.float32)
    X_eval64 = X_eval32.astype(np.float64)
    names = ["TSR", "PureRCT", "GaussBeta", "BMA"] + (["GaussBetaRaw", "BMA_LOO"]
                                                      if secondary else [])
    record = {"arm": traj.arm, "budget": budget,
              "estimators": {name: {"status": "ok"} for name in names}}
    est, arrays, taus = record["estimators"], {}, {}

    def fail(names_, exc: BaseException | None, message: str | None = None) -> None:
        for name in names_:
            if est[name]["status"] == "ok":
                est[name]["status"] = "failed"
                est[name]["error"] = (stage0.failure(exc) if exc is not None else
                                      {"type": "ComponentFailure", "message": message})

    def score(name: str, prediction: np.ndarray) -> None:
        if not np.isfinite(prediction).all():
            fail([name], None, "non-finite CATE predictions")
            return
        taus[name] = prediction
        if not smoke:
            est[name]["mse"] = mse_of(prediction, problem.eval_tau)

    tsr = rct = None
    ds = history_dataset(up, problem, rows, arms, traj.y)
    try:
        tic = time.perf_counter()
        tsr = tsr_fit(up, cfg, ds, stage, workdir / f"{traj.arm}-final{budget}")
        est["TSR"]["fit_seconds"] = time.perf_counter() - tic
        tic = time.perf_counter()
        residual = np.asarray(tsr.trial_model.predict(X_eval32)["tau_hat"],
                              dtype=np.float32).flatten()
        est["TSR"]["predict_seconds"] = time.perf_counter() - tic
        est["TSR"]["cmgp"] = tm.cmgp_record(tsr.trial_model)
        score("TSR", stage.eval_tau32 + residual)
    except Exception as exc:
        stage0.method_failure(est["TSR"], exc)
    try:
        tic = time.perf_counter()
        rct = up.train_purerct(ds_train=ds, job_dir=workdir / f"{traj.arm}-rct{budget}",
                               config=dict(cfg["models"]["purerct"]))
        est["PureRCT"]["fit_seconds"] = time.perf_counter() - tic
        tic = time.perf_counter()
        preds = rct._predict_outcomes(problem.eval_X)
        est["PureRCT"]["predict_seconds"] = time.perf_counter() - tic
        est["PureRCT"]["cmgp"] = tm.cmgp_record(rct.regressor.model)
        if preds is None:
            fail(["PureRCT"], None, "no PureRCT predictions")
        else:
            score("PureRCT", np.asarray(preds["tau_hat"]).reshape(-1))
    except Exception as exc:
        stage0.method_failure(est["PureRCT"], exc)

    if "TSR" not in taus:
        fail([n for n in names if n not in ("PureRCT",)], None, "TSR failed")
    if "PureRCT" not in taus:
        fail([n for n in names if n.startswith("BMA")], None, "PureRCT failed")

    forms = [("GaussBeta", True)] + ([("GaussBetaRaw", False)] if secondary else [])
    for name, centered in forms:
        if est[name]["status"] != "ok":
            continue
        try:
            view, _, state = gauss_state(tsr, stage, traj, problem, centered=centered)
            delta = eval_delta_r(view, state, stage, X_eval64, centered)
            finite("r(x,1) - r(x,0)", delta)
            est[name].update({"centered": centered, "mbar": stage.mbar, **tm.public(state)})
            arrays[f"delta_r__{traj.arm}__{budget}__{'centered' if centered else 'raw'}"] = delta
            score(name, tm.beta_tau(state, taus["TSR"], delta))
        except Exception as exc:
            stage0.method_failure(est[name], exc)

    shared_inputs = None   # BMA's components and views, which BMA-LOO also uses
    if est["BMA"]["status"] == "ok":
        try:
            tsr_view = tm.FitView(tsr.trial_model)
            tsr_view.check_training(problem.pool_X[rows], arms, tsr.eta_trial)
            rct_view = tm.FitView(rct.regressor.model)
            rct_view.check_training(problem.pool_X[rows], arms, traj.y)
            offset = tm.offset_only_state(tsr.eta_trial, arms)
            components = [taus["TSR"], taus["PureRCT"], stage.eval_tau32]
            shared_inputs = (tsr_view, rct_view, offset, components)
            logs = [tsr_view.log_likelihood, rct_view.log_likelihood, offset["log_likelihood"]]
            weights = tm.weights_from(logs)
            est["BMA"].update({
                "log_likelihood": dict(zip(("TSR", "PureRCT", "OffsetOnly"), logs)),
                "offset_only_noise": offset["noise_variance"], "weights": weights})
            score("BMA", sum(w * np.asarray(c).astype(np.float64)
                             for w, c in zip(weights, components)))
        except Exception as exc:
            stage0.method_failure(est["BMA"], exc)
            if shared_inputs is None:
                fail(["BMA_LOO"] if secondary else [], exc)
    # BMA-LOO, a secondary estimator, fails on its own: a failure here never fails BMA
    if secondary and est["BMA_LOO"]["status"] == "ok":
        try:
            if shared_inputs is None:
                raise RuntimeError("BMA's components are unavailable")
            tsr_view, rct_view, offset, components = shared_inputs
            loo = [float(np.sum(tm.loo_terms(tsr_view))),
                   float(np.sum(tm.loo_terms(rct_view))), offset["log_likelihood"]]
            loo_weights = tm.weights_from(loo)
            est["BMA_LOO"].update({"loo": dict(zip(("TSR", "PureRCT", "OffsetOnly"), loo)),
                                   "weights": loo_weights})
            score("BMA_LOO", sum(w * np.asarray(c).astype(np.float64)
                                 for w, c in zip(loo_weights, components)))
        except Exception as exc:
            stage0.method_failure(est["BMA_LOO"], exc)

    if not smoke:
        for name in ("TSR", "PureRCT"):
            if name in taus:
                arrays[f"tau__{traj.arm}__{budget}__{name}"] = taus[name]
    else:  # smoke: status and timing only
        arrays = {}
        for name in names:
            for key in list(est[name]):
                if key not in ("status", "error", "fit_seconds", "predict_seconds"):
                    est[name].pop(key)
    return record, arrays


def ineligible(traj: Trajectory, budget: int, secondary: bool) -> dict:
    names = ["TSR", "PureRCT", "GaussBeta", "BMA"] + (["GaussBetaRaw", "BMA_LOO"]
                                                      if secondary else [])
    message = (f"trajectory ended before batch {traj.failed_before_batch}; budget {budget} "
               "was never reached")
    return {"arm": traj.arm, "budget": budget,
            "estimators": {n: {"status": "failed",
                               "error": {"type": "TrajectoryEnded", "message": message}}
                           for n in names}}


# ----------------------------------------------------------------------------
# one unit
# ----------------------------------------------------------------------------

def run_unit(up, cfg: dict, mechanism: dict, seed: int, *, smoke: bool,
             workdir: Path) -> tuple[dict, dict]:
    design = cfg["design"]
    started = time.perf_counter()
    problem = make_problem(up, mechanism, design, seed)
    order = uniform_order(seed, design["n_pool"])
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    pilot = order[: design["pilot"]]
    up.set_seed(seed)

    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    obs = obs_data_of(problem)
    scorer = Scorer(up, design)
    arrays: dict[str, np.ndarray] = {}
    trajectories = {arm: Trajectory(up, arm, problem, rank,
                                    None if arm == "rdesign_zero_offset" else obs)
                    for arm in ARMS}
    for traj in trajectories.values():
        traj.reveal(pilot, problem.pool_arms[pilot])
    # A Stage-1 failure (TabPFN on the OBS sample or its predictions) leaves no record:
    # the unit is an unrecorded failure and the study stops for review (Runs and failures).
    stage = fit_stage1(up, cfg, problem, workdir)
    stage1_seconds = time.perf_counter() - started

    finals: list[dict] = []
    arm_seconds = {}
    budgets = design["budgets"]

    def finish(traj: Trajectory, budget: int) -> None:
        record, found = final_fits(up, cfg, problem, stage, traj, budget, workdir, smoke=smoke,
                                   secondary=traj.arm == "uniform")
        finals.append(record)
        arrays.update(found)

    # uniform: the next rows of the permutation with their pre-drawn arms
    tic = time.perf_counter()
    traj = trajectories["uniform"]
    for k in range(1, design["n_batches"] + 1):
        start = design["pilot"] + (k - 1) * design["batch"]
        rows = order[start: start + design["batch"]]
        traj.reveal(rows, problem.pool_arms[rows])
        if len(traj.rows) in budgets:
            finish(traj, len(traj.rows))
    traj.status = "complete"
    arm_seconds["uniform"] = time.perf_counter() - tic

    # adaptive arms: the first batch shares the pilot fit; later batches refit per arm.
    # A failed shared component ends every arm whose model uses it before batch 1.
    tic = time.perf_counter()
    shared = shared_pilot(up, cfg, problem, stage, trajectories["rdesign"], workdir)
    shared_seconds = time.perf_counter() - tic
    frozen = {arm: {} for arm in ADAPTIVE}
    for arm in ADAPTIVE:
        traj = trajectories[arm]
        tic = time.perf_counter()
        failed = [c for c in COMPONENTS[ARM_MODEL[arm]] if c in shared.errors]
        if failed:
            mark_failed(traj, 1, shared.errors[failed[0]])
        else:
            try:
                traj.batches.append(acquisition_step(up, cfg, problem, stage, traj, 1, scorer,
                                                     workdir, shared, frozen[arm]))
            except Exception as exc:
                mark_failed(traj, 1, exc)
        arm_seconds[arm] = time.perf_counter() - tic
    del shared
    gc.collect()
    for arm in ADAPTIVE:
        traj = trajectories[arm]
        tic = time.perf_counter()
        for k in range(2, design["n_batches"] + 1):
            if traj.status == "failed":
                break
            if len(traj.rows) in budgets:
                finish(traj, len(traj.rows))
            try:
                traj.batches.append(acquisition_step(up, cfg, problem, stage, traj, k, scorer,
                                                     workdir, None, frozen[arm]))
            except Exception as exc:
                mark_failed(traj, k, exc)
        if traj.status != "failed":
            traj.status = "complete"
            finish(traj, len(traj.rows))
        for budget in budgets:
            if not any(f["arm"] == arm and f["budget"] == budget for f in finals):
                finals.append(ineligible(traj, budget, secondary=False))
        arm_seconds[arm] += time.perf_counter() - tic
        arrays.update(traj.arrays if not smoke else {})
        traj.arrays = {}
        gc.collect()

    trajectories_out = {}
    for arm, traj in trajectories.items():
        out = {"status": traj.status, "rows": traj.rows.tolist(), "arms": traj.arms.tolist(),
               "charges": traj.pool.charges, "batches": traj.batches}
        if traj.status == "failed":
            out.update(failed_before_batch=traj.failed_before_batch, error=traj.error)
        if smoke:
            out = {"status": traj.status, "charges": traj.pool.charges,
                   "n_batches": len(traj.batches),
                   **({"failed_before_batch": traj.failed_before_batch, "error": traj.error}
                      if traj.status == "failed" else {})}
        else:
            arrays[f"y__{arm}"] = traj.y
        trajectories_out[arm] = out

    if not smoke:
        arrays.update({
            "stage1_mu0_pool": np.asarray(stage.cache["mu0_hat"]),
            "stage1_mu1_pool": np.asarray(stage.cache["mu1_hat"]),
            "stage1_mu_reference": stage.ref_mu, "stage1_mu_eval": stage.eval_mu,
            "stage1_tau_eval": stage.eval_tau32, "stage1_mu_obs": stage.obs_mu,
        })
    diagnostics = {"stage1_seconds": stage1_seconds, "shared_pilot_seconds": shared_seconds,
                   "arm_seconds": arm_seconds,
                   "tabpfn": stage0.tabpfn_state(stage.obj)}
    if torch.cuda.is_available():
        diagnostics["max_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    unit = {
        "schema": UNIT_SCHEMA, "mechanism": mechanism["id"], "seed": seed, "smoke": smoke,
        "status": "complete", "mbar": None if smoke else stage.mbar,
        "trajectories": trajectories_out, "finals": finals, "diagnostics": diagnostics,
        "data": {
            "meta": problem.meta, "n_obs": len(problem.obs_X), "n_pool": len(problem.pool_X),
            "n_eval": len(problem.eval_X), "n_reference": len(problem.reference_X),
            "d": int(problem.pool_X.shape[1]), "pilot_rows": pilot.tolist(),
            "order_sha256": stage0.array_sha256(order),
            "obs_sha256": stage0.array_sha256(problem.obs_X, problem.obs_A, problem.obs_Y),
            "pool_X_sha256": stage0.array_sha256(problem.pool_X),
            "pool_arms_sha256": stage0.array_sha256(problem.pool_arms),
            "eval_X_sha256": stage0.array_sha256(problem.eval_X),
            "eval_tau_sha256": None if smoke else stage0.array_sha256(problem.eval_tau),
            "reference_X_sha256": stage0.array_sha256(problem.reference_X),
        },
        "timing": {"unit_seconds": time.perf_counter() - started},
    }
    if not smoke:
        arrays["eval_tau"] = problem.eval_tau
    return unit, arrays


def mark_failed(traj: Trajectory, k: int, exc: BaseException) -> None:
    """An acquisition failure ends the trajectory (a method failure); faults are re-raised."""
    if stage0.is_infrastructure(exc):
        raise stage0.InfrastructureError(f"{type(exc).__name__}: {exc}") from exc
    traj.status = "failed"
    traj.failed_before_batch = k
    traj.error = stage0.failure(exc)


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------

def harness_identity(config_path: Path) -> dict:
    missing = [name for name in TRUST_SCRIPTS if not (SCRIPT_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"frozen scripts missing beside the harness: {missing}")
    identity = {name: ru.sha256_file(SCRIPT_DIR / name) for name in TRUST_SCRIPTS}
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
        import io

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


def run_identity(args) -> dict:
    return {
        "harness": harness_identity(args.config), "code_id": args.code_id,
        "upstream": ru.verify_source(args.upstream, args.upstream_tar),
        "tabpfn_cache": ru.verify_tabpfn_cache(), "versions": ru.package_versions(),
        "device": ru.device_record(), "host": os.uname().nodename,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }


def require_cuda(allow_cpu: bool) -> None:
    import torch

    if not torch.cuda.is_available() and not allow_cpu:
        print("Step 2 runs TabPFN-2.5 on CUDA; no GPU is visible. No record written.",
              flush=True)
        raise SystemExit(3)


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
    require_cuda(args.allow_cpu)
    import torch

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    identity = run_identity(args)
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
            states = {arm: t["status"] for arm, t in unit["trajectories"].items()}
            print(f"done {mechanism['id']} {seed} {unit['timing']['unit_seconds']:.1f}s "
                  f"{states}", flush=True)
            del unit, arrays
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:  # no record is written: an infrastructure fault is
            # rerun; any other error stops the study for review (Runs and failures)
            if stage0.is_infrastructure(exc):
                print(f"INFRASTRUCTURE {mechanism['id']} {seed} on {identity['host']}: "
                      f"{stage0.failure(exc)}", flush=True)
                return 3
            print(f"ERROR {mechanism['id']} {seed}: {stage0.failure(exc)}", flush=True)
            status = 1
    return status


def decide_seeds(cfg: dict, output: Path) -> dict:
    """The smoke gate, then the fixed seed-count rule (docs/RDESIGN_TRUST.md, Seeds and compute).

    incomplete: a smoke unit or the admission record is missing (infrastructure; rerun).
    blocked: admission or L1 failed, or a smoke trajectory or fit failed; stop and report.
    decided: mean smoke seconds per mechanism <= the limit gives the main seeds, else fallback.
    """
    smoke_root = output / "smoke"
    admission_path = output / "admission" / "admission.json"
    seconds, failures, missing = {}, [], []
    if not admission_path.exists():
        missing.append("admission")
    for mechanism in cfg["mechanisms"]:
        path, _ = unit_paths(smoke_root, mechanism["id"], cfg["seeds"]["smoke"])
        if not path.exists():
            missing.append(mechanism["id"])
            continue
        unit = json.loads(path.read_text())
        seconds[mechanism["id"]] = unit["timing"]["unit_seconds"]
        for arm, traj in unit["trajectories"].items():
            if traj["status"] != "complete":
                failures.append(f"{mechanism['id']}:{arm}:trajectory")
        for final in unit["finals"]:
            for name, est in final["estimators"].items():
                if est["status"] != "ok":
                    failures.append(f"{mechanism['id']}:{final['arm']}@{final['budget']}:{name}")
    if missing:
        return {"status": "incomplete", "missing": missing}
    admission = json.loads(admission_path.read_text())
    if admission["admission"] != "pass":
        failures.append(f"admission:{admission['admission']}")
    if failures:
        return {"status": "blocked", "smoke_failures": failures,
                "smoke_unit_seconds": seconds}
    limit = cfg["seeds"]["max_mean_smoke_mechanism_seconds"]
    mean = float(np.mean(list(seconds.values())))
    seeds = cfg["_main_seeds"] if mean <= limit else cfg["_fallback_seeds"]
    return {"status": "decided",
            "rule": f"mean smoke seconds per mechanism <= {limit} -> "
                    f"{len(cfg['_main_seeds'])} seeds, else {len(cfg['_fallback_seeds'])}",
            "smoke_unit_seconds": seconds, "mean_smoke_unit_seconds": mean, "seeds": seeds}


def command_decide(args) -> int:
    cfg = load_config(args.config)
    target = args.output / "seed_decision.json"
    if target.exists():
        raise SystemExit(f"{target} already exists; the decision is made once")
    decision = decide_seeds(cfg, args.output)
    if decision["status"] == "decided":
        target.write_text(json.dumps(decision, indent=1) + "\n")
    elif decision["status"] == "blocked":
        (args.output / "smoke").mkdir(parents=True, exist_ok=True)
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
