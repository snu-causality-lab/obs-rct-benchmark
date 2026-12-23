"""V1 line-59 admission replay of the official R-Design code (docs/RDESIGN_STAGE0.md).

The "source" is the authors' own active-learning loop compiled from the pinned
checkout. The "adapter" is the path a benchmark policy takes: it sees only pool
covariates, OBS data, a reference sample and the revealed history, refits TSR
through the authors' classes, and scores the remaining candidates with their
``repig_tau``.

  A  The released example (run_example.sh: CausalICM dim 6, OBS 100, pool 1000,
     warm start 10, step 5, 20 acquisitions, CMGP offset, top-k, seed 2025).
  B  The softmax branch of the same loop (batch 16, use_gumbel False) at
     temperatures 1 and 0.5; the adapter's sampler replays the captured RNG state.
  C  The example with the TabPFN-2.5 offset that V1 specifies (GPU).
  D  Separate Gaussian calculations: D1 a known analytic covariance; D2 Part A
     rounds (scalar oracle on the source covariance, and the posterior covariance
     recomputed from the fitted hyperparameters); D3 V1 settings (TabPFN-2.5
     offset, shared 32-row pilot, remaining pool, separate 512-row target reference).

A, B, D1 and D2 decide admission and run first. C and D3 are diagnostics: a
method error there is recorded as a failed diagnostic, while an infrastructure
fault (GPU, memory, I/O) stops the replay without a record so it is rerun.
The arrays keep what the independent checker needs to re-derive every criterion.
Writes OUT/replay/<part>/record.json, arrays.npz and OUT/replay/admission.json.
Usage: python rdesign_stage0_replay.py --config C --upstream U --upstream-tar T --output OUT
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import rdesign_stage0_run as harness
import rdesign_upstream as ru

SCORE_ATOL = 1e-12          # adapter vs source: identical computations expected
ORACLE_RTOL = 1e-8          # scalar oracle vs upstream on the same covariance
COVARIANCE_RTOL = 1e-6      # recomputed posterior covariance vs GPy's
GPY_JITTER = 1e-8           # GPy ExactGaussianInference adds this to the training diagonal
EPS = 1e-7                  # upstream _eps in the temperature transform
D2_ROUNDS = (1, 10, 19)
STREAM_D2_POSITIONS, STREAM_D3_POSITIONS = 9, 10   # Stage-0 streams at the smoke seed


# ----------------------------------------------------------------------------
# Gaussian helpers shared by parts A-D
# ----------------------------------------------------------------------------

def layout_index(n_cand: int, n_ref: int, block: str, arm: int, units):
    """Position of (block, arm, unit) in upstream's [cand Y0, ref Y0, cand Y1, ref Y1]."""
    return arm * (n_cand + n_ref) + (0 if block == "cand" else n_cand) + np.asarray(units)


def oracle_scores(cov: np.ndarray, n_cand: int, n_ref: int, positions) -> np.ndarray:
    """Mean over references of H(tau_j) - H(tau_j | y_i), from 2x2 Gaussian projections."""
    refs = np.arange(n_ref)
    r1 = layout_index(n_cand, n_ref, "ref", 1, refs)
    r0 = layout_index(n_cand, n_ref, "ref", 0, refs)
    cov_with_contrast = cov[:, r1] - cov[:, r0]              # Cov(z, tau_j) for every z
    var_contrast = cov_with_contrast[r1, refs] - cov_with_contrast[r0, refs]
    scores = np.empty((len(positions), 2))
    for row, candidate in enumerate(positions):
        for arm in (0, 1):
            q = int(layout_index(n_cand, n_ref, "cand", arm, candidate))
            joint_det = cov[q, q] * var_contrast - cov_with_contrast[q] ** 2
            residual = joint_det / cov[q, q]                  # Var(tau_j | y_i)
            if np.any(residual <= 0) or np.any(var_contrast <= 0):
                raise ValueError("covariance is not strictly positive for a contrast")
            gains = 0.5 * (np.log(var_contrast) - np.log(residual))
            scores[row, arm] = math.fsum(gains.tolist()) / n_ref
    return scores


def fixture_covariance() -> np.ndarray:
    """Known analytic fixture (also used in the 2026-11-26 round-1 check)."""
    loadings = np.array([
        [0.1, 0.2, 0.0], [0.0, 1.5, 0.2], [0.0, 0.1, 1.1], [0.0, 0.0, 0.0],
        [-0.2, 0.1, 0.1], [0.1, -0.2, 0.3], [0.2, 0.1, -0.1],
        [1.2, 0.1, 0.0], [0.2, -0.1, 0.1], [0.1, 0.1, 0.3], [0.0, 0.0, 0.0],
        [1.1, 0.1, 0.0], [0.1, 0.9, 0.2], [0.3, 0.2, 1.4],
    ])
    return loadings @ loadings.T + np.diag(np.linspace(0.3, 0.9, len(loadings)))


def per_arm(up, results: dict, temperature: float = 1.0) -> list[np.ndarray]:
    """Upstream causal_epig_tau_close_form for each arm, as repig_tau calls it."""
    config = {"acquisition_function": "cepig_tau", "task_type": "shift"}
    m = int(results["n_train"])
    return [np.asarray(up.acquisitions.causal_epig_tau_close_form(
        results, np.full(m, arm, dtype=int), pt=None, temperature=temperature, config=config),
        dtype=np.float64) for arm in (0, 1)]


def gp_parts(cmgp) -> dict:
    """Training inputs and hyperparameters of a fitted upstream CMGP (GPy LCM)."""
    gp = cmgp.model
    kern = getattr(gp.kern, "sum", gp.kern)
    X = np.asarray(gp.X, dtype=np.float64)
    parts = []
    for q in (0, 1):
        icm = getattr(kern, f"ICM{q}")
        W = np.asarray(icm.B.W, dtype=float)
        kappa = np.asarray(icm.B.kappa, dtype=float)
        parts.append({"variance": float(np.asarray(icm.rbf.variance, dtype=float)[0]),
                      "lengthscale": np.asarray(icm.rbf.lengthscale, dtype=float),
                      "B": W[:2] @ W[:2].T + np.diag(kappa[:2])})
    noise = np.array([float(np.asarray(gp.mixed_noise.Gaussian_noise_0.variance)[0]),
                      float(np.asarray(gp.mixed_noise.Gaussian_noise_1.variance)[0])])
    return {"X": X[:, :-1], "o": X[:, -1].astype(int), "kernels": parts, "noise": noise}


def lcm_kernel(XA, oA, XB, oB, kernels) -> np.ndarray:
    total = np.zeros((len(XA), len(XB)))
    for k in kernels:
        A, B = XA / k["lengthscale"], XB / k["lengthscale"]
        sq = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
        total += k["variance"] * np.exp(-0.5 * np.maximum(sq, 0.0)) * k["B"][np.ix_(oA, oB)]
    return total


def training_kernel(parts: dict) -> np.ndarray:
    """K + diag(noise) + jitter on the training inputs, as GPy factorizes it."""
    X, o = parts["X"], parts["o"]
    return lcm_kernel(X, o, X, o, parts["kernels"]) + np.diag(parts["noise"][o] + GPY_JITTER)


def posterior_covariance(parts: dict, X_test: np.ndarray, o_test: np.ndarray) -> np.ndarray:
    """Predictive covariance of noisy outcomes (GPy predict, include_likelihood=True)."""
    from scipy.linalg import cho_factor, cho_solve

    X, o, kernels, noise = parts["X"], parts["o"], parts["kernels"], parts["noise"]
    cross = lcm_kernel(X_test, o_test, X, o, kernels)
    prior = lcm_kernel(X_test, o_test, X_test, o_test, kernels) + np.diag(noise[o_test])
    return prior - cross @ cho_solve(cho_factor(training_kernel(parts), lower=True), cross.T)


def block_index(n_cand: int, n_ref: int, positions) -> np.ndarray:
    """Rows of [checked cand Y0, ref Y0, checked cand Y1, ref Y1] in upstream's layout."""
    return np.concatenate([layout_index(n_cand, n_ref, "cand", 0, positions),
                           layout_index(n_cand, n_ref, "ref", 0, np.arange(n_ref)),
                           layout_index(n_cand, n_ref, "cand", 1, positions),
                           layout_index(n_cand, n_ref, "ref", 1, np.arange(n_ref))])


def independent_check(cmgp, cand_X, ref_X, positions, source_cov, source_raw) -> dict:
    """Recompute the posterior covariance block and its scores without GPy predict.

    Near a noise bound or with an ill-conditioned K, rounding alone can exceed the
    tolerance; such comparisons are labelled inconclusive rather than mismatched.
    """
    n_cand, n_ref = len(cand_X), len(ref_X)
    sub = np.vstack([cand_X[positions], ref_X]).astype(np.float64)
    X_test = np.vstack([sub, sub])
    o_test = np.repeat([0, 1], len(sub))
    parts = gp_parts(cmgp)
    mine = posterior_covariance(parts, X_test, o_test)
    idx = block_index(n_cand, n_ref, positions)
    theirs = source_cov[np.ix_(idx, idx)]
    scale = float(np.max(np.abs(theirs)))
    rel = float(np.max(np.abs(mine - theirs)) / scale)
    scores = oracle_scores(mine, len(positions), n_ref, np.arange(len(positions)))
    expected = np.column_stack([source_raw[0][positions], source_raw[1][positions]])
    score_rel = float(np.max(np.abs(scores - expected)) / max(np.max(np.abs(expected)), 1e-300))
    condition = float(np.linalg.cond(training_kernel(parts)))
    return {"covariance_max_relative_error": rel, "score_max_relative_error": score_rel,
            "noise_variance": parts["noise"].tolist(), "training_condition_number": condition,
            "inconclusive": bool(condition > 1e6 or float(parts["noise"].min()) < 1e-5),
            "pass": bool(rel <= COVARIANCE_RTOL and score_rel <= 1e3 * COVARIANCE_RTOL)}


def oracle_check(cov, n_cand, n_ref, positions, raw) -> dict:
    expected = oracle_scores(cov, n_cand, n_ref, positions)
    actual = np.column_stack([raw[0][positions], raw[1][positions]])
    error = float(np.max(np.abs(actual - expected)))
    bound = ORACLE_RTOL * float(np.max(np.abs(expected))) + 1e-12
    oracle_arm = np.argmax(expected, axis=1)
    tied = np.isclose(expected[:, 0], expected[:, 1], rtol=0, atol=bound)
    arms_ok = bool(np.all((oracle_arm == (actual[:, 1] > actual[:, 0])) | tied))
    return {"n_candidates_checked": len(positions), "max_abs_error": error, "bound": bound,
            "arm_agreement": arms_ok, "pass": bool(error <= bound and arms_ok)}


def check_positions(scores: np.ndarray, rng: np.random.Generator, top: int, extra: int):
    order = np.argsort(scores)
    chosen = list(order[-top:])
    rest = np.setdiff1d(np.arange(len(scores)), chosen)
    chosen += list(rng.choice(rest, size=min(extra, len(rest)), replace=False))
    return np.array(sorted(chosen), dtype=np.int64)


def softmax_batch(scores: np.ndarray, size: int, rng_state) -> tuple[np.ndarray, np.ndarray]:
    """The adapter's sampler: upstream's softmax branch on float32 scores, same RNG state."""
    state = np.random.RandomState()
    state.set_state(rng_state)
    shifted = scores - np.max(scores)
    weights = np.exp(shifted)
    p = weights / weights.sum()
    return state.choice(range(len(p)), replace=False, p=p, size=size), p


def concentration(scores: np.ndarray, batch: int) -> dict:
    shifted = scores.astype(np.float64) - np.max(scores)
    p = np.exp(shifted) / np.exp(shifted).sum()
    top = np.sort(p)[-batch:].sum()
    return {"n_candidates": len(p), "max_over_min_probability": float(p.max() / p.min()),
            "effective_candidates": float(1.0 / np.sum(p ** 2)),
            "entropy_over_uniform": float(-(p * np.log(p)).sum() / np.log(len(p))),
            "top_batch_probability_mass": float(top),
            "uniform_top_batch_mass": batch / len(p)}


# ----------------------------------------------------------------------------
# source loop and adapter
# ----------------------------------------------------------------------------

def example_config(experiment_dir: Path, *, obs_model_name="cmgp", step_size=5,
                   warm_start_size=10, max_acquisitions=20, temperature=1.0,
                   use_gumbel=True, use_probabilistic_sampling=False) -> dict:
    """context.obj as upstream main.py builds it for run_example.sh."""
    import torch

    n_gpu = torch.cuda.device_count()
    data = {"dim_input": 6, "n_confounders": 2, "simulation_index": 1,
            "covariate_shift": False, "beta0": -1.0, "beta1": -1.0, "beta2": None,
            "seed": None}
    return {
        "n_gpu": n_gpu, "job_dir": str(experiment_dir), "trial_seeds": [0], "num_trials": 1,
        "step_size": step_size, "warm_start_size": warm_start_size,
        "max_acquisitions": max_acquisitions, "acquisition_function": "repig_tau",
        "temperature": temperature, "use_gumbel": use_gumbel,
        "use_probabilistic_sampling": use_probabilistic_sampling,
        "gpu_per_trial": 1 if n_gpu else 0, "cpu_per_trial": 1.0, "verbose": False,
        "seed": 2025, "mode": "active", "dataset_name": "causalicm",
        "experiment_dir": str(experiment_dir),
        "ds_train": {**data, "num_examples_trial": 1000, "num_examples_obs": 100},
        "ds_valid": {**data, "num_examples_trial": 100, "num_examples_obs": 10},
        "ds_test": {**data, "num_examples_trial": 10, "num_examples_obs": 1000},
        "model_name": "tsr", "obs_model_name": obs_model_name, "trial_model_name": "cmgp",
        "cmde_ensemble_size": 20, "cmde_epochs": 100, "cmde_lr": 0.001, "kernel_type": "rbf",
    }


def run_source(up, config: dict, experiment_dir: Path, keep_cov=()) -> dict:
    """Run the authors' active_learner, recording every round without changing it."""
    state = {"rounds": [], "acquisitions": [], "models": [], "pending": None}

    class ObservedActiveDataset(up.ActiveLearningDataset):
        def __init__(self, synthetic, *args, **kwargs):
            state.setdefault("synthetic", synthetic)
            super().__init__(synthetic, *args, **kwargs)

        def acquire(self, pool_indices, t_rec):
            positions = np.asarray(pool_indices).astype(np.int64).copy()
            rows = self.pool_indices[positions].copy()
            outcome = super().acquire(pool_indices, t_rec)
            state["acquisitions"].append({
                "positions": positions, "rows": rows,
                "arms": np.asarray(t_rec).astype(np.int64).copy(),
                "y": np.asarray(outcome, dtype=np.float32).copy()})
            return outcome

    def predict(**kwargs):
        results = up.predict_tsr(**kwargs)
        state["pending"] = {"candidate_rows": kwargs["ds_train"].pool_indices.copy(),
                            "model": kwargs["model_last"]}
        return results

    def acquisition(results, temperature, config):
        scores, t_rec = up.acquisitions.repig_tau(results=results, temperature=temperature,
                                                  config=config)
        rng_state = np.random.get_state()
        entry = state["pending"]
        state["pending"] = None
        entry.update(round=len(state["rounds"]) + 1, scores=np.asarray(scores).copy(),
                     t_rec=np.asarray(t_rec).copy(), raw=per_arm(up, results, 1.0),
                     temperature=temperature, rng_state=rng_state,
                     n_reference=int(results["cov_joint_combined"].shape[0] // 2
                                     - results["n_train"]))
        if entry["round"] in keep_cov:
            entry["cov"] = np.array(results["cov_joint_combined"], dtype=np.float64)
        state["rounds"].append(entry)
        return scores, t_rec

    def train(**kwargs):
        model = up.train_tsr(**kwargs)
        state["models"].append(model)
        return model

    utils = SimpleNamespace(set_seed=up.set_seed, directory=up.directory,
                            TRAIN_FUNCTIONS={"tsr": train}, PREDICT_FUNCTIONS={"tsr": predict})
    datasets = SimpleNamespace(ActiveLearningDataset=ObservedActiveDataset,
                               DATASETS={"causalicm": up.CausalICMSim})
    acquisitions = SimpleNamespace(FUNCTIONS={"repig_tau": acquisition},
                                   random=up.acquisitions.random)
    learner = ru.load_active_learner(up, utils, datasets, acquisitions)
    learner(model_name="tsr", config=config, experiment_dir=experiment_dir, trial=0)
    return state


class HistoryPool:
    """The adapter's ``synthetic``: pool covariates, OBS data and revealed outcomes only."""

    def __init__(self, x, obs_data, rows, arms, outcomes):
        n = len(x)
        self.x = np.asarray(x, dtype=np.float32)
        self.y0 = np.full(n, np.nan, dtype=np.float32)
        self.y1 = np.full(n, np.nan, dtype=np.float32)
        self.tau = np.full(n, np.nan, dtype=np.float32)
        self.dim_input = int(self.x.shape[1])
        self.obs_data = {"X": obs_data["X"], "A": obs_data["A"], "Y": obs_data["Y"],
                         "tau": np.full(len(obs_data["X"]), np.nan, dtype=np.float32)}
        self._revealed = {int(r): (int(a), y) for r, a, y in zip(rows, arms, outcomes)}

    def get_trial_outcome(self, indices, A):
        values = []
        for row, arm in zip(np.asarray(indices), np.asarray(A)):
            known_arm, value = self._revealed[int(row)]
            if int(arm) != known_arm:
                raise ValueError("adapter asked for an arm that was never revealed")
            values.append(value)
        return np.asarray(values, dtype=np.float32)


def history_until(source: dict, round_index: int):
    acquired = source["acquisitions"][:round_index]
    return (np.concatenate([a["rows"] for a in acquired]),
            np.concatenate([a["arms"] for a in acquired]),
            np.concatenate([a["y"] for a in acquired]))


def adapter_round(up, synthetic, history, reference_X, tsr_config, workdir: Path,
                  stage1=None) -> dict:
    """Refit TSR from the revealed history and score the remaining pool."""
    rows, arms, outcomes = history
    pool = HistoryPool(synthetic.x, synthetic.obs_data, rows, arms, outcomes)
    ds = up.ActiveLearningDataset(pool, start_indices=rows, start_treatments=arms)
    model = up.TSR(job_dir=workdir, ds_train=ds, ds_valid=None, config=dict(tsr_config),
                   obs_model=None if stage1 is None else stage1[0],
                   stage1_cache=None if stage1 is None else stage1[1])
    candidates = SimpleNamespace(x=ds.get_pool_X(), indices=ds.pool_indices.copy())
    results = model.predict_mus(candidates, SimpleNamespace(
        x=np.asarray(reference_X, dtype=np.float32)))
    scores, t_rec = up.acquisitions.repig_tau(results=results, temperature=1.0,
                                              config={"acquisition_function": "repig_tau"})
    return {"rows": ds.pool_indices.copy(), "scores": np.asarray(scores),
            "t_rec": np.asarray(t_rec), "raw": per_arm(up, results, 1.0), "model": model,
            "results": results}


def transformed(raw: list[np.ndarray], temperature: float):
    """repig_tau's scores and arms after upstream's temperature transform."""
    if temperature == 1:
        arms_scores = raw
    else:
        arms_scores = [(1 / temperature) * np.log(r + EPS) for r in raw]
    return (np.maximum(arms_scores[0], arms_scores[1]).astype(np.float32),
            (arms_scores[1] > arms_scores[0]).astype(np.int32))


def round_record(entry: dict, adapted: dict, acquired: dict, *, batch: int,
                 mode: str) -> tuple[dict, dict]:
    """Compare one adapter round with its source round: the record row and its arrays.

    entry is the source round (round, temperature, candidate rows, scores, t_rec,
    per-arm raw EPIG, RNG state, reference count); adapted is the adapter's (rows,
    raw, scores); acquired is the source's batch (positions, rows, arms).
    """
    i = entry["round"]
    arrays = {}
    scores, t_rec = transformed(adapted["raw"], entry["temperature"])
    raw_gap = np.abs(adapted["raw"][1] - adapted["raw"][0])
    if mode == "topk":
        positions = np.argsort(scores)[-batch:]
        ordered = np.sort(scores)
        boundary_tie = len(scores) > batch and abs(
            float(ordered[-batch]) - float(ordered[-batch - 1])) <= SCORE_ATOL
    else:
        positions, p = softmax_batch(scores, batch, entry["rng_state"])
        arrays[f"round{i}_softmax_p"] = p
        _, keys, pos, has_gauss, cached = entry["rng_state"]
        arrays.update({f"round{i}_rng_keys": np.asarray(keys),
                       f"round{i}_rng_pos": np.asarray(pos),
                       f"round{i}_rng_has_gauss": np.asarray(has_gauss),
                       f"round{i}_rng_cached_gaussian": np.asarray(cached)})
        boundary_tie = False
    row = {
        "round": i, "temperature": entry["temperature"],
        "n_candidates": len(adapted["rows"]), "n_reference": entry["n_reference"],
        "same_candidates": bool(np.array_equal(adapted["rows"], entry["candidate_rows"])),
        "raw_max_abs_diff": float(max(np.max(np.abs(adapted["raw"][a] - entry["raw"][a]))
                                      for a in (0, 1))),
        "score_max_abs_diff": float(np.max(np.abs(
            scores.astype(np.float64) - entry["scores"].astype(np.float64)))),
        "upstream_adapter_score_max_abs_diff": float(np.max(np.abs(
            adapted["scores"].astype(np.float64) - transformed(entry["raw"], 1.0)[0]))),
        "arm_disagreements": int(np.sum((t_rec != entry["t_rec"]) & (raw_gap > SCORE_ATOL))),
        "arm_ties": int(np.sum(raw_gap <= SCORE_ATOL)),
        "same_positions": bool(np.array_equal(positions, acquired["positions"])),
        "same_rows": bool(np.array_equal(adapted["rows"][positions], acquired["rows"])),
        "same_arms": bool(np.array_equal(t_rec[positions], acquired["arms"])),
        "boundary_tie": bool(boundary_tie),
        "softmax_concentration": concentration(entry["scores"], batch),
    }
    row["pass"] = bool(
        row["same_candidates"] and row["raw_max_abs_diff"] <= SCORE_ATOL
        and row["score_max_abs_diff"] <= SCORE_ATOL and row["arm_disagreements"] == 0
        and ((row["same_rows"] and row["same_arms"]) or row["boundary_tie"]))
    for name, value in (("source_scores", entry["scores"]), ("adapter_scores", scores),
                        ("source_raw0", entry["raw"][0]), ("source_raw1", entry["raw"][1]),
                        ("adapter_raw0", adapted["raw"][0]), ("adapter_raw1", adapted["raw"][1]),
                        ("source_t_rec", entry["t_rec"]), ("adapter_t_rec", t_rec),
                        ("candidate_rows", entry["candidate_rows"]),
                        ("adapter_rows", adapted["rows"]),
                        ("source_positions", acquired["positions"]),
                        ("source_rows", acquired["rows"]), ("source_arms", acquired["arms"]),
                        ("adapter_positions", positions)):
        arrays[f"round{i}_{name}"] = np.asarray(value)
    return row, arrays


def compare_rounds(up, source: dict, synthetic, tsr_config, workdir: Path, *, batch: int,
                   mode: str, reuse_source_stage1=False) -> tuple[dict, dict]:
    """Replay every adaptive round of one source run through the adapter."""
    rows_out, arrays = [], {}
    stage1 = None
    if reuse_source_stage1:
        first = source["models"][0]
        stage1 = (first.obs_model, first.stage1_cache)
    for entry in source["rounds"]:
        i = entry["round"]
        adapted = adapter_round(up, synthetic, history_until(source, i),
                                synthetic.obs_data["X"], tsr_config, workdir / f"round-{i}",
                                stage1=stage1)
        if stage1 is None:
            stage1 = (adapted["model"].obs_model, adapted["model"].stage1_cache)
        row, round_arrays = round_record(entry, adapted, source["acquisitions"][i],
                                         batch=batch, mode=mode)
        rows_out.append(row)
        arrays.update(round_arrays)
        del adapted
    stage1_equal = None
    if not reuse_source_stage1:
        source_cache = source["models"][0].stage1_cache
        stage1_equal = all(np.array_equal(source_cache[k], stage1[1][k]) for k in source_cache)
        for k in source_cache:
            arrays[f"source_stage1_{k}"] = np.asarray(source_cache[k])
            arrays[f"adapter_stage1_{k}"] = np.asarray(stage1[1][k])
    summary = {"rounds": rows_out, "stage1_cache_identical": stage1_equal,
               "pass": bool(all(r["pass"] for r in rows_out) and stage1_equal is not False)}
    return summary, arrays


# ----------------------------------------------------------------------------
# parts
# ----------------------------------------------------------------------------

def part_a(up, work: Path) -> tuple[dict, dict, dict]:
    config = example_config(work / "A")
    source = run_source(up, config, work / "A", keep_cov=D2_ROUNDS)
    tsr_config = {k: config[k] for k in ("obs_model_name", "trial_model_name", "kernel_type")}
    summary, arrays = compare_rounds(up, source, source["synthetic"], tsr_config,
                                     work / "A-adapter", batch=config["step_size"], mode="topk")
    summary.update(config=config, n_rounds=len(source["rounds"]),
                   source_execution="in-process; upstream main.py runs the trial in a loky "
                   "worker with the same seed and code")
    return summary, arrays, source


def part_b(up, work: Path) -> tuple[dict, dict]:
    record, arrays = {}, {}
    for temperature, rounds in ((1.0, 4), (0.5, 3)):
        config = example_config(work / f"B-T{temperature}", step_size=16,
                                max_acquisitions=rounds, temperature=temperature,
                                use_gumbel=False, use_probabilistic_sampling=True)
        source = run_source(up, config, work / f"B-T{temperature}")
        tsr_config = {k: config[k] for k in ("obs_model_name", "trial_model_name",
                                             "kernel_type")}
        summary, part_arrays = compare_rounds(up, source, source["synthetic"], tsr_config,
                                              work / f"B-T{temperature}-adapter", batch=16,
                                              mode="softmax")
        record[f"temperature_{temperature}"] = summary
        arrays.update({f"T{temperature}_{k}": v for k, v in part_arrays.items()})
    record["pass"] = all(v["pass"] for v in record.values())
    return record, arrays


def part_c(up, work: Path) -> tuple[dict, dict]:
    import torch

    if not torch.cuda.is_available():
        return {"pass": False, "skipped": "no CUDA device; TabPFN-2.5 offset not replayed"}, {}
    config = example_config(work / "C", obs_model_name="tabpfn", max_acquisitions=4)
    source = run_source(up, config, work / "C")
    tsr_config = {k: config[k] for k in ("obs_model_name", "trial_model_name", "kernel_type")}
    summary, arrays = compare_rounds(up, source, source["synthetic"], tsr_config,
                                     work / "C-adapter", batch=5, mode="topk",
                                     reuse_source_stage1=True)
    synthetic = source["synthetic"]
    first = source["models"][0]
    refit = up.PFN(mode="TabPFN").fit(
        np.asarray(synthetic.obs_data["X"], dtype=np.float32),
        np.asarray(synthetic.obs_data["A"], dtype=np.float32).reshape(-1),
        np.asarray(synthetic.obs_data["Y"], dtype=np.float32).reshape(-1))
    again = refit.predict(np.asarray(synthetic.x, dtype=np.float32))
    summary["tabpfn"] = harness.tabpfn_state(first.obs_model)
    summary["stage1_refit_max_abs_diff"] = float(max(
        np.max(np.abs(np.asarray(again[k]).flatten() - first.stage1_cache[k]))
        for k in ("mu0_hat", "mu1_hat")))
    summary["config"] = config
    summary["pass"] = bool(summary["pass"] and summary["tabpfn"]["device"] == "cuda")
    return summary, arrays


def guarded(label: str, run):
    """Run a diagnostic part: a method error becomes a failed record, a fault is re-raised."""
    try:
        return run()
    except Exception as exc:
        if harness.is_infrastructure(exc):
            raise
        return {"pass": False, "error": harness.failure(exc), "part": label}, {}


def part_d12(up, cfg: dict, source_a: dict) -> tuple[dict, dict]:
    """D1 (known fixture) and D2 (Part A rounds): admission criteria, CPU only."""
    record, arrays = {}, {}
    smoke = cfg["seeds"]["smoke"]
    rng = np.random.default_rng(np.random.SeedSequence(
        smoke, spawn_key=(harness.STAGE0_KEY, STREAM_D2_POSITIONS)))

    # D1: the known analytic fixture.
    cov = fixture_covariance()
    data = {"model_name": "tsr", "n_train": 4, "cov_joint_combined": cov}
    raw = per_arm(up, data)
    scores, arms = up.acquisitions.repig_tau(data, temperature=1.0, config={})
    d1 = oracle_check(cov, 4, 3, np.arange(4), raw)
    d1["arms"] = np.asarray(arms).tolist()
    d1["pass"] = bool(d1["pass"] and d1["arms"] == [1, 0, 0, 0]
                      and np.allclose(scores, np.maximum(*raw), rtol=1e-7, atol=0))
    arrays.update(D1_covariance=cov, D1_upstream_raw0=raw[0], D1_upstream_raw1=raw[1],
                  D1_upstream_scores=np.asarray(scores))
    record["D1_known_fixture"] = d1

    # D2: Part A rounds, on the source covariance and on a recomputed covariance. The
    # covariance block over the checked candidates and all references is kept for the checker.
    synthetic = source_a["synthetic"]
    d2 = []
    for entry in source_a["rounds"]:
        if entry["round"] not in D2_ROUNDS:
            continue
        cand_X = np.asarray(synthetic.x[entry["candidate_rows"]], dtype=np.float64)
        ref_X = np.asarray(synthetic.obs_data["X"], dtype=np.float64)
        positions = check_positions(entry["scores"], rng, 10, 20)
        result = {"round": entry["round"], "n_candidates": len(cand_X), "n_reference": len(ref_X),
                  "oracle": oracle_check(entry["cov"], len(cand_X), len(ref_X), positions,
                                         entry["raw"]),
                  "independent": independent_check(entry["model"].trial_model, cand_X, ref_X,
                                                   positions, entry["cov"], entry["raw"])}
        idx = block_index(len(cand_X), len(ref_X), positions)
        arrays[f"D2_round{entry['round']}_positions"] = positions
        arrays[f"D2_round{entry['round']}_cov_block"] = entry["cov"][np.ix_(idx, idx)]
        d2.append(result)
    record["D2_example_rounds"] = d2
    return record, arrays


def part_d3(up, cfg: dict, work: Path) -> tuple[list, dict]:
    """D3: V1 settings on M3 and the positive control at the smoke seed (diagnostic, GPU)."""
    import torch

    d3, arrays = [], {}
    seed = cfg["seeds"]["smoke"]
    rng = np.random.default_rng(np.random.SeedSequence(
        seed, spawn_key=(harness.STAGE0_KEY, STREAM_D3_POSITIONS)))
    for mechanism in cfg["mechanisms"]:
        if mechanism["id"] not in ("M3", "PC"):
            continue
        if not torch.cuda.is_available():
            d3.append({"mechanism": mechanism["id"], "skipped": "no CUDA device", "pass": False})
            continue

        def one(mechanism=mechanism):
            problem = harness.make_problem(up, mechanism, cfg["design"], seed)
            order = harness.uniform_order(seed, cfg["design"]["n_pool"])
            pilot = order[: cfg["design"]["pilot"]]
            up.set_seed(seed)
            shim = harness.PoolShim(problem)
            ds = up.ActiveLearningDataset(shim)
            harness.acquire_rows(ds, pilot, problem.pool_arms[pilot])
            model = up.train_tsr(ds_train=ds, ds_valid=None,
                                 job_dir=work / f"D3-{mechanism['id']}",
                                 config=dict(cfg["models"]["tsr"]), model_last=None)
            candidates = SimpleNamespace(x=ds.get_pool_X(), indices=ds.pool_indices.copy())
            reference = np.asarray(problem.reference_X, dtype=np.float32)
            results = model.predict_mus(candidates, SimpleNamespace(x=reference))
            scores, t_rec = up.acquisitions.repig_tau(
                results=results, temperature=1.0, config={"acquisition_function": "repig_tau"})
            raw = per_arm(up, results)
            cov = np.asarray(results["cov_joint_combined"], dtype=np.float64)
            n_cand = len(candidates.x)
            positions = check_positions(np.asarray(scores), rng, 16, 48)
            draw = np.random.RandomState(seed)
            batch, _ = softmax_batch(np.asarray(scores), 16, draw.get_state())
            hashes = {"reference": harness.array_sha256(problem.reference_X),
                      "eval": harness.array_sha256(problem.eval_X),
                      "pool": harness.array_sha256(problem.pool_X)}
            entry = {
                "mechanism": mechanism["id"], "seed": seed, "n_candidates": n_cand,
                "n_reference": len(reference), "charges": shim.charges, "hashes": hashes,
                "covariance_shape": list(cov.shape),
                "reference_is_separate": bool(len(set(hashes.values())) == 3
                                              and cov.shape[0] == 2 * (n_cand + len(reference))),
                "pilot_rows_removed": bool(not np.isin(pilot, candidates.indices).any()),
                "tabpfn": harness.tabpfn_state(model.obs_model),
                "oracle": oracle_check(cov, n_cand, len(reference), positions, raw),
                "independent": independent_check(
                    model.trial_model, np.asarray(candidates.x, dtype=np.float64),
                    reference.astype(np.float64), positions, cov, raw),
                "softmax_concentration_T1": concentration(np.asarray(scores), 16),
                "softmax_concentration_T0.5": concentration(transformed(raw, 0.5)[0], 16),
                "example_batch_rows": candidates.indices[batch].tolist(),
                "arm_share_treated": float(np.mean(t_rec)),
            }
            entry["pass"] = bool(entry["oracle"]["pass"] and entry["reference_is_separate"]
                                 and entry["pilot_rows_removed"]
                                 and entry["charges"] == len(pilot)
                                 and entry["tabpfn"]["device"] == "cuda")
            idx = block_index(n_cand, len(reference), positions)
            m = mechanism["id"]
            found = {f"D3_{m}_scores": np.asarray(scores), f"D3_{m}_positions": positions,
                     f"D3_{m}_raw0": raw[0], f"D3_{m}_raw1": raw[1],
                     f"D3_{m}_candidate_rows": candidates.indices,
                     f"D3_{m}_cov_block": cov[np.ix_(idx, idx)]}
            return entry, found

        entry, found = guarded(f"D3-{mechanism['id']}", one)
        entry.setdefault("mechanism", mechanism["id"])
        d3.append(entry)
        arrays.update(found)
    return d3, arrays


def write_part(out: Path, name: str, record: dict, arrays: dict) -> None:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "arrays.npz", **arrays)
    (folder / "record.json").write_text(
        json.dumps(ru.jsonable(record), indent=1, allow_nan=False) + "\n")


def admission_record(a, b, c, d, identity) -> dict:
    d2_oracle = bool(d["D2_example_rounds"]) and all(
        r["oracle"]["pass"] for r in d["D2_example_rounds"])
    criteria = {"A_example_replay": a["pass"], "B_softmax_branch": b["pass"],
                "D1_known_fixture": d["D1_known_fixture"]["pass"],
                "D2_example_oracle": d2_oracle}
    d3 = d["D3_v1_settings"]
    t1 = [e["softmax_concentration_T1"] for e in d3 if "softmax_concentration_T1" in e]
    t05 = [e["softmax_concentration_T0.5"] for e in d3 if "softmax_concentration_T0.5" in e]
    return {
        "schema": "rdesign_stage0_admission_v1",
        "admission": "pass" if all(criteria.values()) else "fail",
        "criteria": criteria,
        "diagnostics": {
            "C_tabpfn_offset_replay": c.get("pass"),
            "C_stage1_refit_max_abs_diff": c.get("stage1_refit_max_abs_diff"),
            "D2_independent_covariance": all(r["independent"]["pass"]
                                             for r in d["D2_example_rounds"]),
            "D2_independent_inconclusive": any(r["independent"]["inconclusive"]
                                               for r in d["D2_example_rounds"]),
            "D3_oracle": all(e.get("oracle", {}).get("pass", False) for e in d3),
            "D3_independent_covariance": all(e.get("independent", {}).get("pass", False)
                                             for e in d3),
            "D3_independent_inconclusive": any(e.get("independent", {}).get("inconclusive",
                                                                             False) for e in d3),
            "C_error": c.get("error"),
            "D3_errors": {e["mechanism"]: e["error"] for e in d3 if "error" in e},
        },
        "v1_settings": {
            "tabpfn_v25_offset": {
                "verified": bool(c.get("pass") and all(e["pass"] for e in d3)),
                "evidence": "Part C replays the authors' loop with obs_model_name='tabpfn' "
                            "(TabPFN-2.5 checkpoint, CUDA); D3 scores V1-sized pools with it."},
            "independent_target_reference": {
                "verified": bool(d3) and all(e["pass"] for e in d3),
                "evidence": "D3 passes a separate 512-row target sample as predict_mus's test "
                            "set and checks the scores with the scalar Gaussian oracle; the "
                            "recomputed covariance is reported separately as "
                            "diagnostics.D3_independent_covariance. The authors' loop always "
                            "uses OBS X."},
            "softmax_batch_sampling": {
                "verified": bool(b["pass"]),
                "evidence": "Part B runs the authors' softmax branch with batch 16 and "
                            "reproduces each batch from the captured RNG state."},
            "shared_pilot_in_source_loop": {
                "verified": False,
                "reason": "The authors' loop draws its own random warm start; the shared "
                          "32-row Bernoulli(0.5) pilot enters only through the adapter (D3)."},
            "temperature": {
                "verified": False,
                "reason": "V1 freezes the temperature before its main run. At temperature 1 "
                          "the softmax acts on raw EPIG values; see the concentration records.",
                "D3_softmax_concentration_T1": t1, "D3_softmax_concentration_T0.5": t05},
        },
        "adapter_differences": [
            "Data boundary: V1 gives predict_mus a separate target reference; the authors' "
            "loop gives OBS X.",
            "Pilot: V1 shares one uniformly ordered 32-row pilot with Bernoulli(0.5) arms; the "
            "authors draw a random warm start with random arms.",
            "Batch: V1 samples 16 by softmax without replacement; the example takes the top 5 "
            "by score.",
            "Pool: V1 fixes both potential outcomes per candidate before any policy runs; "
            "CausalICMSim stores both outcomes with shared noise.",
        ],
        "identity": identity,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--upstream-tar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-id", default=None)
    args = parser.parse_args(argv)
    cfg = harness.load_config(args.config)
    out = args.output / "replay"
    if (out / "admission.json").exists():
        raise SystemExit(f"{out / 'admission.json'} exists; replay records are written once")
    import torch

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    identity = {"harness": harness.harness_identity(args.config),
                "replay": ru.sha256_file(Path(__file__).resolve()), "code_id": args.code_id,
                "upstream": ru.verify_source(args.upstream, args.upstream_tar),
                "versions": ru.package_versions(), "device": ru.device_record(),
                "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    if torch.cuda.is_available():
        identity["tabpfn_cache"] = ru.verify_tabpfn_cache()
    up = ru.load_upstream(args.upstream)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        work = Path(tmp)
        # Admission parts first: A, then D1 and D2 (which need only A's source run), then B.
        a, a_arrays, source_a = part_a(up, work)
        d, d_arrays = part_d12(up, cfg, source_a)
        del source_a
        write_part(out, "A", a, a_arrays)
        b, b_arrays = part_b(up, work)
        write_part(out, "B", b, b_arrays)
        # Diagnostics: a method error is recorded, an infrastructure fault is re-raised.
        c, c_arrays = guarded("C", lambda: part_c(up, work))
        write_part(out, "C", c, c_arrays)
        d["D3_v1_settings"], d3_arrays = part_d3(up, cfg, work)
        write_part(out, "D", d, {**d_arrays, **d3_arrays})
    admission = admission_record(a, b, c, d, identity)
    (out / "admission.json").write_text(
        json.dumps(ru.jsonable(admission), indent=1, allow_nan=False) + "\n")
    print(json.dumps({"admission": admission["admission"], "criteria": admission["criteria"],
                      "diagnostics": admission["diagnostics"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
