"""Independent checker for the R-Design trust addendum (docs/RDESIGN_TRUST.md, Checks).

It imports neither the harness (rdesign_trust_run.py, rdesign_trust_models.py), the
admission (rdesign_trust_admission.py), the analyzer (analyze_rdesign_trust.py) nor the
Stage-0 harness and replay they build on. From rdesign_upstream it takes the pins,
sha256_file and verify_source; from obs_rct_benchmark.structural_dgp only unchanged
primitives. Its LCM kernel, Gaussian posterior, trust-model formulas, scalar Gaussian
oracle, tie rule and statistics are written out here.

From the seeds and the stream table it regenerates every pool and sample and both potential
outcomes (structural presets by its own assembly of the outcome equation, PC through the
pinned CausalICM.py). From the records (docs/RDESIGN_TRUST_RECORDS.md) it re-derives every
batch (float32 scores, arms, rows, summary), the revealed outcomes and charges, the trust
state of every acquisition and final fit from the stored hyperparameters, the trust
estimators and every MSE, the per-arm scores of a subset (config checker_score_seeds) from
rebuilt acquisition covariances, the analysis files with the sealing rule, the config binding
(the eight scripts by name; a temperature commit emptied by one substitution), the smoke gate
with its ordered smoke_failures and the seed set, every admission item R0-O1 from
admission.json and arrays.npz, and L1 from l1.npz and the regenerated stream-12 draws.

A failed admission recorded honestly is a result, not a checker failure. Every recorded field
of an admission item is re-derived: a digest comparison or a statistic of stored arrays
exactly, a value of an independent recomputation within c*kappa*eps of the terms it sums
(kappa the condition number of the matrix factored) or 1% of the tolerance it is compared
with. A verdict whose error lies within that noise of its tolerance is listed as borderline,
and the recorded pass stands. G2's gaps are rounding-level, so its verdict comes from the
stored grid ("G2 against the stored grid values") once every grid value agrees with the
checker's own. A comparison whose factored matrix has condition number above
1e6, a score comparison in a flat batch and the activation indicator within 1e-6 of z^2 = 1
are inconclusive: they are listed, not failed. The conditioning labels of G1, G2, B1 and B2
are the checker's own (condition number above 1e6); a recorded condition number must agree
with the checker's within relative 1e-6 (or the matrix's rounding, if larger), and only a
condition number within that tolerance of 1e6 leaves the recorded label standing. Each
verdict, the inconclusive lists and the admission follow from the validated items. O1 and B2
use the record page's oracle as written: a term whose denominator is not positive leaves the
candidate's oracle score undefined, and the agreement fails.

Stored arrays must be what they name. Where a digest the record compares covers a stored
array, it is also computed from that array; the arrays a bitwise or all-zero criterion
compares have the record page's dtype and shape; the arrays the checks of one point share
(one model's joint mean, covariance or scores) are equal exactly; and R0's first predictions
on its probe, the scores, O1 blocks and degeneracy of every score attempt, the G0 and B0
scores (through the O1 scores they equal, when stored) and every later fit's log likelihood
are compared with the checker's rebuild of that fit (Ties). A mismatch within the rebuild's
rounding is listed as borderline. Any other mismatch fails, unless the record already fails an
item at the same point: a harness whose model differs from the checker's fails there too, so
the mismatch is listed under not_re_derived. L1's outcomes_sha256 is the stream-12 array with
every (row, arm) pair the real trajectory revealed, pilot included, restored. Parts of a
criterion that the record does not let the checker repeat are listed under not_re_derived,
never counted as confirmed.

summary.json and SUMMARY.md are re-derived: SUMMARY.md's summary lines in their documented
form, and label counts by family from the table under "## Label counts by family" alone; while
sealed, sealed/'s own summary.json and SUMMARY.md count the sealed rows. While sealed,
every file under OUT/analysis outside sealed/ is read (but this checker's own report and
Finder's .DS_Store): none may hold a sealed number, a row of a sealed mechanism and an
adaptive arm with MSE columns, or a label of a family with sealed conditions, and a file that
is not UTF-8 text fails.

Writes OUT/analysis/verification.json and exits 1 on any failed check. While the V1
temperature is unbound, the details of every check on a sealed result go to
OUT/analysis/sealed/verification.json; the open file keeps their names and verdicts only, and
any sealed number left in a message is replaced.

Usage: python verify_rdesign_trust.py --config C --run OUT --upstream U --upstream-tar T
                                      --code-id SHA
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import re
import runpy
import tomllib
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import linalg as sla
from scipy import stats

import rdesign_upstream as pins

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KEY = 0x52445330
UNIT_SCHEMA = "rdesign_trust_unit_v1"
ADMISSION_SCHEMA = "rdesign_trust_admission_v1"
ARMS = ("uniform", "rdesign", "rdesign_zero_offset", "rdesign_trust_gauss", "rdesign_trust_bma")
ADAPTIVE = ARMS[1:]
TRUST_ARMS = ("rdesign_trust_gauss", "rdesign_trust_bma")
SEALED_MECHANISMS = ("M0", "M3", "M7")
BASE_ESTIMATORS = ("TSR", "PureRCT", "GaussBeta", "BMA")
UNIFORM_ESTIMATORS = BASE_ESTIMATORS + ("GaussBetaRaw", "BMA_LOO")
FIT_KEYS = {"rdesign": ("tsr",), "rdesign_zero_offset": ("zero_offset",),
            "rdesign_trust_gauss": ("tsr",), "rdesign_trust_bma": ("tsr", "zero_offset")}
# identity.harness binds the config and exactly these eight scripts, by name, in every unit
# record and in the admission record (docs/RDESIGN_TRUST_RECORDS.md, Main unit JSON).
REQUIRED_SCRIPTS = ("rdesign_trust_run.py", "rdesign_trust_models.py", "rdesign_trust_admission.py",
                    "analyze_rdesign_trust.py", "verify_rdesign_trust.py", "rdesign_upstream.py",
                    "rdesign_stage0_run.py", "rdesign_stage0_replay.py")
JITTER = 1e-8            # GPy's exact-inference jitter on the training diagonal
RTOL = 1e-8              # trust states, estimates and scores (protocol, Checks)
CONDITION_LIMIT = 1e6    # above it a comparison is inconclusive
# Two float64 condition numbers of one training matrix, built by two codes, agree within this
# relative difference, or within c*kappa*eps*(1 + s^2) when that is larger (condition_tolerance).
CONDITION_RTOL = 1e-6
CONDITION_HUGE = 1e11    # beyond it float64 condition numbers only say "huge"
R0_PROBE = 32            # R0's probe: candidate positions 0-31, then reference units 0-31
G0_TAU = 8               # G0's test tau: 8 values (0, 1, ..., 7)
EPS = float(np.finfo(np.float64).eps)
NOISE_FACTOR = 16.0      # c in the borderline band c*kappa*eps*magnitude of a recomputation
ACTIVATION_BAND = 1e-6   # |z^2 - 1| below it the indicator v > 0 is inconclusive
NOISE_BOUNDS = (1e-6, 1e2)
SUBSET_CANDIDATES = 8
PC_ULPS = 4              # "a few float32 ulp" of max(|y0|, |y1|)
EXACT = 1e-12            # re-derivations by the same formula from stored values
SCORE_ROUNDING_FLOOR = 1e-15  # the closed form's own rounding of a mean of log ratios
LOG2PI = math.log(2.0 * math.pi)
# The harness's admission constants exactly as the record page writes them
# (docs/RDESIGN_TRUST_RECORDS.md, Admission JSON: settings); the record must hold these.
ADMISSION_SETTINGS = {"degenerate_score": 1e-08, "rtol": 1e-08, "g2_rtol": 1e-10,
                      "g2_slack": 1e-09, "z0_rtol": 1e-10, "p0_mean_rtol": 1e-06,
                      "condition_limit": 1000000.0, "fixed_v": 0.5,
                      "fixed_weights": [0.5, 0.3, 0.2],
                      "v_grid": [0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                      "g1_block": [16, 64, 256],
                      "points": {"32": [48], "64": [80, 96, 112]},
                      "models": ["tsr", "gauss", "bma", "zero_offset", "mix_fixed"]}
POINTS = (32, 64)
LATER_FITS = {int(n): tuple(later) for n, later in ADMISSION_SETTINGS["points"].items()}
MODELS = tuple(ADMISSION_SETTINGS["models"])     # the stream-11 model index is the position
POINT_CHECKS = ("R0", "P0", "G0", "G1", "G2", "B0", "B1", "Z0")
FIT_FIELDS = ("n", "rows", "arms", "n_candidates", "tsr", "zero_offset", "mbar")
# Only a comparison against an independent recomputation carries a conditioning label
# (docs/RDESIGN_TRUST_RECORDS.md, Conditioning); B2's label sits on its score attempts.
LABELLED_CHECKS = ("G1", "G2", "B1")
# A recorded relative error must equal the checker's within the recomputation's numerical noise
# or this fraction of the tolerance it is compared with, whichever is larger.
AGREEMENT = 0.01
# A G1 entry whose v is 0, exactly as the record page writes it (Point: G1).
G1_SKIPPED = {"v": 0.0, "skipped": "v_hat = 0 (G0 covers it)"}
L1_NOT_RE_DERIVED = ("the sentinels of (c) and (d) leave no trace in the record unless one "
                     "raised; that they raise on any use is not re-derived")
SEALED_DETAIL = "sealed: the details are in analysis/sealed/verification.json"
# docs/RDESIGN_TRUST_RECORDS.md, Main unit JSON: a unit record's fields. A smoke record has the
# same ones ("As the main record, but `mbar` and `data.eval_tau_sha256` are `null`").
UNIT_KEYS = frozenset({"schema", "mechanism", "seed", "smoke", "status", "mbar", "trajectories",
                       "finals", "diagnostics", "data", "timing", "identity"})
DATA_KEYS = frozenset({"meta", "n_obs", "n_pool", "n_eval", "n_reference", "d", "pilot_rows",
                       "order_sha256", "obs_sha256", "pool_X_sha256", "pool_arms_sha256",
                       "eval_X_sha256", "eval_tau_sha256", "reference_X_sha256"})
DIAGNOSTIC_KEYS = frozenset({"stage1_seconds", "shared_pilot_seconds", "arm_seconds", "tabpfn",
                             "max_gpu_memory_bytes"})
# Smoke unit JSON: "each trajectory keeps only `status`, `charges`, `n_batches` (and
# `failed_before_batch` and `error` when failed); every estimator keeps only `status`,
# `fit_seconds`, `predict_seconds` and `error`".
SMOKE_TRAJECTORY_KEYS = frozenset({"status", "charges", "n_batches"})
SMOKE_FAILURE_KEYS = frozenset({"failed_before_batch", "error"})
SMOKE_ESTIMATOR_KEYS = frozenset({"status", "fit_seconds", "predict_seconds", "error"})
FINAL_KEYS = frozenset({"arm", "budget", "estimators"})
ERROR_KEYS = frozenset({"type", "message", "traceback"})
TSR_PILOT_ARMS = frozenset({"rdesign", "rdesign_trust_gauss", "rdesign_trust_bma"})
ZERO_PILOT_ARMS = frozenset({"rdesign_zero_offset", "rdesign_trust_bma"})
O1_TOP, O1_EXTRA = 16, 48

# Analysis families (docs/RDESIGN_TRUST_RECORDS.md, Analysis outputs): (alt est, alt arm,
# ref est, ref arm); conditions in the order mechanism, budget, comparison.
FAMILIES = (
    ("Q1", (("GaussBeta", "uniform", "TSR", "uniform"), ("BMA", "uniform", "TSR", "uniform"))),
    ("Q2", (("GaussBeta", "rdesign_trust_gauss", "GaussBeta", "rdesign"),
            ("BMA", "rdesign_trust_bma", "BMA", "rdesign"))),
    ("S1", (("TSR", "rdesign", "TSR", "uniform"),)),
    ("S2", (("TSR", "rdesign", "TSR", "rdesign_zero_offset"),)),
    ("S3", (("GaussBeta", "rdesign_trust_gauss", "GaussBeta", "uniform"),
            ("BMA", "rdesign_trust_bma", "BMA", "uniform"))),
    ("S4", (("GaussBeta", "uniform", "PureRCT", "uniform"),
            ("BMA", "uniform", "PureRCT", "uniform"))),
    ("S5", (("GaussBeta", "rdesign_trust_gauss", "TSR", "rdesign"),
            ("BMA", "rdesign_trust_bma", "TSR", "rdesign"))),
    ("S6", (("GaussBetaRaw", "uniform", "TSR", "uniform"),
            ("BMA_LOO", "uniform", "TSR", "uniform"))),
    ("S6_descriptive", (("GaussBetaRaw", "uniform", "GaussBeta", "uniform"),
                        ("BMA_LOO", "uniform", "BMA", "uniform"))),
)
DESCRIPTIVE_FAMILIES = ("S6_descriptive",)
S4_CONDITIONS = 16
CONTRAST_COLUMNS = [
    "family", "alternative", "reference", "mechanism", "budget", "n_expected", "n_pairs",
    "mean_alternative", "mean_reference", "mean_diff", "relative_diff", "sd_diff", "ci_low",
    "ci_high", "t", "df", "p_raw", "p_holm", "status", "label", "cc_n_pairs", "cc_mean_diff",
    "cc_ci_low", "cc_ci_high", "cc_p_raw", "adv_mean_diff", "adv_ci_low", "adv_ci_high",
    "adv_p_raw", "s4_ci_high_bonferroni", "s4_margin", "s4_no_loss"]
SCORE_COLUMNS = ["mechanism", "seed", "arm", "budget", "estimator", "status", "mse",
                 "error_type", "v", "beta_bar", "w_tsr", "w_purerct", "w_offset_only"]
CELL_COLUMNS = ["mechanism", "arm", "estimator", "budget", "n_expected", "n_ok", "n_failed",
                "n_missing", "mean_mse", "sd_mse", "median_mse", "q25_mse", "q75_mse"]
FLAG_COLUMNS = ["mechanism", "arm", "k", "n_batches", "flat", "exact_tie", "single_arm",
                "flat_only", "n_seeds_with_flat_any"]
BIAS_COLUMNS = ["mechanism", "seed", "arm", "k", "n_bought", "pooled_share",
                "pooled_benchmark", "arm0_share", "arm1_share", "m3_region_share"]
OPEN_FILES = ("scores.csv", "cells.csv", "contrasts.csv", "batch_flags.csv",
              "bias_regions.csv", "summary.json", "SUMMARY.md")
# The sealed files' columns that hold MSEs or anything computed from them (trust states stay
# open: protocol, Sequencing with V1).
SEALED_COLUMNS = {"scores.csv": ("mse",),
                  "cells.csv": ("mean_mse", "sd_mse", "median_mse", "q25_mse", "q75_mse"),
                  "contrasts.csv": tuple(c for c in CONTRAST_COLUMNS[7:]
                                         if c not in ("status", "label", "cc_n_pairs",
                                                      "s4_no_loss"))}
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
LABEL_WORDS = frozenset({"negligible", "better", "worse", "inconclusive", "identical",
                         "unresolved", "untested"})
# summary.json: the record spec names its fields, not its keys; these spellings are accepted.
SUMMARY_KEYS = {"admission": ("admission", "admission_status"), "seeds": ("seeds", "seed_set"),
                "units": ("units_found", "units", "n_units"),
                "sealing": ("sealed", "sealing", "sealing_active", "sealed_active"),
                "commit": ("temperature_commit", "v1_temperature_commit"),
                "labels": ("label_counts", "labels_by_family", "labels")}
# SUMMARY.md's label counts: the table under this heading, and no other text.
LABEL_TABLE_HEADING = "## Label counts by family"


# ----------------------------------------------------------------------------
# accumulator and verdict helpers
# ----------------------------------------------------------------------------

class Findings:
    """Problems, inconclusive comparisons and parts not re-derivable, for one named check."""

    def __init__(self):
        self.failed: list[str] = []
        self.unsure: list[str] = []
        self.unverified: list[str] = []

    def need(self, ok, message: str) -> bool:
        if not ok:
            self.failed.append(message)
        return bool(ok)

    def outcome(self, result, message: str):
        """result True, False, or None for inconclusive."""
        if result is None:
            self.unsure.append(message)
        elif not result:
            self.failed.append(message)
        return result

    def not_re_derived(self, message: str) -> None:
        """A part of a criterion the record does not let the checker re-derive."""
        self.unverified.append(message)


class Checks:
    """Every check has a kind (the first word of its name); inconclusive ones and parts not
    re-derivable are listed. A check on a sealed result is marked so that its details can be
    kept out of the open report."""

    def __init__(self):
        self.items: list[dict] = []
        self.inconclusive: list[dict] = []
        self.not_re_derived: list[dict] = []

    def add(self, kind: str, name: str, ok, detail=None, sealed: bool = False) -> bool:
        self.items.append({"kind": kind, "check": f"{kind}: {name}", "pass": bool(ok),
                           "detail": detail, "sealed": bool(sealed)})
        return bool(ok)

    def close(self, kind: str, name: str, findings: Findings, sealed: bool = False) -> bool:
        for target, messages in ((self.inconclusive, findings.unsure),
                                 (self.not_re_derived, findings.unverified)):
            for message in messages:
                target.append({"kind": kind, "check": f"{kind}: {name}", "detail": message,
                               "sealed": bool(sealed)})
        return self.add(kind, name, not findings.failed, findings.failed[:40] or None, sealed)

    def run(self, kind: str, name: str, section, *args, sealed: bool = False):
        """Run one section; an exception becomes a failed check, so a report is always written."""
        try:
            return section(*args)
        except Exception as exc:
            self.add(kind, f"{name} completed", False,
                     f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}", sealed)
            return None

    @property
    def ok(self) -> bool:
        return all(item["pass"] for item in self.items)


def threshold(error: float, bound: float, slack: float = 0.0) -> bool | None:
    """True when the error is inside the bound by more than the slack, False when it exceeds
    the bound by more than the slack, None within the slack of the bound. The slack never falls
    below the rounding of the comparison itself (4 eps of the bound)."""
    if not (math.isfinite(error) and math.isfinite(bound)):
        return False
    slack = max(slack, 4.0 * EPS * abs(bound))
    if error <= bound - slack:
        return True
    if error > bound + slack:
        return False
    return None


def recompute_slack(condition, magnitude: float, amplification: float = 1.0) -> float:
    """c*kappa*eps*magnitude: how far two correct float64 computations through a factor of a
    matrix with condition number kappa may differ. None (two stored arrays): no slack.
    `amplification` (kernel_amplification) widens it for a side whose kernel entries carry
    more than eps of relative rounding."""
    if condition is None:
        return 0.0
    if not (math.isfinite(float(condition)) and math.isfinite(float(amplification))):
        return math.inf
    return NOISE_FACTOR * max(float(condition), 1.0) * EPS * float(amplification) \
        * float(magnitude)


def tie_verdict(error: float, bound: float, slack: float) -> bool | None:
    """A stored array against the checker's rebuild of the model it names: True within the
    bound, None (listed) within the rebuild's rounding past it, False beyond that."""
    if not math.isfinite(error):
        return False
    if error <= bound:
        return True
    return None if error <= bound + slack else False


def combine(verdicts) -> bool | None:
    verdicts = list(verdicts)
    if any(v is False for v in verdicts):
        return False
    if any(v is None for v in verdicts):
        return None
    return True


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

def generator(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(KEY, *keys)))


def digest(*arrays) -> str:
    """SHA-256 over each array's dtype, shape and bytes, in order (the records' hash)."""
    h = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        h.update(str(array.dtype).encode() + str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def finite(value) -> bool:
    return (isinstance(value, (int, float, np.floating, np.integer))
            and not isinstance(value, bool) and math.isfinite(float(value)))


def close_abs(recorded, mine, tol: float) -> bool:
    if recorded is None or mine is None:
        return recorded is None and mine is None
    if not (finite(recorded) and finite(mine)):
        return False
    return abs(float(recorded) - float(mine)) <= tol


def close_rel(recorded, mine, rtol: float, scale: float = 0.0) -> bool:
    if recorded is None or mine is None:
        return recorded is None and mine is None
    if not (finite(recorded) and finite(mine)):
        return False
    return abs(float(recorded) - float(mine)) <= rtol * max(abs(float(recorded)),
                                                            abs(float(mine)), scale)


def array_error(stored, mine) -> tuple[float, float]:
    """(max abs difference, largest magnitude compared); inf when shapes or values break."""
    stored = np.asarray(stored, dtype=np.float64)
    mine = np.asarray(mine, dtype=np.float64)
    if stored.shape != mine.shape:
        return math.inf, 0.0
    if stored.size == 0:
        return 0.0, 0.0
    if not (np.all(np.isfinite(stored)) and np.all(np.isfinite(mine))):
        return math.inf, 0.0
    return (float(np.max(np.abs(stored - mine))),
            float(max(np.max(np.abs(stored)), np.max(np.abs(mine)))))


def arrays_close(stored, mine, rtol: float, scale: float = 0.0) -> tuple[bool, float]:
    error, magnitude = array_error(stored, mine)
    bound = rtol * max(magnitude, scale)
    return error <= bound, error / max(magnitude, scale, 1e-300)


def array_verdict(stored, mine, rtol: float, condition=None, scale: float = 0.0) -> bool | None:
    """Admission tolerance, relative to the largest magnitude compared. Exact for two stored
    arrays (condition None); for a recomputation through a factor of a matrix with condition
    number `condition`, borderline only within c*kappa*eps*max(magnitude, scale) of it."""
    error, magnitude = array_error(stored, mine)
    return threshold(error, rtol * magnitude, recompute_slack(condition, max(magnitude, scale)))


def stable_gpy_order(arms) -> np.ndarray:
    """GPy's training order: control rows, then treated rows, each in the given order."""
    arms = np.asarray(arms)
    return np.concatenate([np.flatnonzero(arms == 0), np.flatnonzero(arms == 1)])


def plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


# ----------------------------------------------------------------------------
# LCM kernel and Gaussian posterior, written out
# ----------------------------------------------------------------------------

def coregion(part: dict) -> np.ndarray:
    """B_q = W_q W_q' + diag(kappa_q) restricted to outputs 0 and 1."""
    W = np.asarray(part["W"], dtype=np.float64).reshape(2, -1)
    return W @ W.T + np.diag(np.asarray(part["kappa"], dtype=np.float64).reshape(2))


def lcm_kernel(cmgp: dict, X1, t1, X2, t2) -> np.ndarray:
    """k((x,t),(x',t')) = sum_q s_q exp(-1/2 sum_d (x_d - x'_d)^2 / l_qd^2) B_q[t, t']."""
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    t1 = np.asarray(t1, dtype=np.int64)
    t2 = np.asarray(t2, dtype=np.int64)
    K = np.zeros((len(X1), len(X2)))
    for q in (0, 1):
        part = cmgp[f"ICM{q}"]
        ell = np.asarray(part["rbf_lengthscale"], dtype=np.float64).reshape(-1)
        if ell.size == 1:
            ell = np.full(X1.shape[1], ell[0])
        sq = np.zeros_like(K)
        for d in range(X1.shape[1]):
            diff = (X1[:, d, None] - X2[None, :, d]) / ell[d]
            sq += diff * diff
        K += float(part["rbf_variance"]) * np.exp(-0.5 * sq) * coregion(part)[np.ix_(t1, t2)]
    return K


def kernel_amplification(cmgp: dict, *Xs) -> float:
    """1 + s^2, with s^2 = max over both ICMs and the inputs given of sum_d (x_d / l_qd)^2.

    GPy and Stage 0 form |a - b|^2 as |a|^2 + |b|^2 - 2ab with a = x / l, so each of their
    kernel entries carries a relative rounding of about eps*s^2 that this checker's kernel
    (differences first) does not; a matrix factor amplifies it by kappa."""
    top = 0.0
    for q in (0, 1):
        ell = np.asarray(cmgp[f"ICM{q}"]["rbf_lengthscale"], dtype=np.float64).reshape(-1)
        for X in Xs:
            X = np.asarray(X, dtype=np.float64)
            if X.size:
                scaled = X / (ell if ell.size == X.shape[1] else ell[0])
                top = max(top, float(np.max(np.sum(scaled * scaled, axis=1))))
    return 1.0 + top


def prior_at_zero(cmgp: dict) -> np.ndarray:
    """The 2x2 prior covariance of (f(x,0), f(x,1)) at one input."""
    return sum(float(cmgp[f"ICM{q}"]["rbf_variance"]) * coregion(cmgp[f"ICM{q}"]) for q in (0, 1))


def condition_number(A) -> float:
    eig = np.linalg.eigvalsh(A)
    return float(eig[-1] / eig[0]) if eig[0] > 0 else math.inf


class GP:
    """The posterior of one CMGP fit rebuilt from its stored hyperparameters.

    A = K + diag(noise_t) + 1e-8 I on the training inputs (float32 covariates in float64).
    """

    def __init__(self, cmgp: dict, X, t, target):
        self.cmgp = cmgp
        self.X = np.asarray(X, dtype=np.float64)
        self.t = np.asarray(t, dtype=np.int64)
        self.target = np.asarray(target, dtype=np.float64)
        self.noise = np.asarray(cmgp["noise_variance"], dtype=np.float64).reshape(2)
        self.A = lcm_kernel(cmgp, self.X, self.t, self.X, self.t) + np.diag(
            self.noise[self.t] + JITTER)
        self.condition = condition_number(self.A)
        self.L = np.linalg.cholesky(self.A)
        self.alpha = self.solve(self.target)
        self.quad = float(self.target @ self.alpha)
        self.logdet = 2.0 * float(np.sum(np.log(np.diag(self.L))))
        n = len(self.target)
        self.loglik = -0.5 * self.quad - 0.5 * self.logdet - 0.5 * n * LOG2PI
        self.loglik_scale = 0.5 * abs(self.quad) + 0.5 * abs(self.logdet) + 0.5 * n * LOG2PI

    @property
    def conclusive(self) -> bool:
        return self.condition <= CONDITION_LIMIT

    def solve(self, b):
        return sla.cho_solve((self.L, True), b)

    def half(self, b):
        return sla.solve_triangular(self.L, b, lower=True)

    def loo(self) -> np.ndarray:
        """Closed-form leave-one-out log densities (GPML eqs. 5.10-5.12), in training order."""
        return self.loo_with_scale()[0]

    def loo_with_scale(self) -> tuple[np.ndarray, float]:
        """The leave-one-out log densities and the largest magnitude of their terms."""
        d = np.diag(self.solve(np.eye(len(self.target))))
        log_term, quad_term = 0.5 * np.log(d), 0.5 * self.alpha ** 2 / d
        scale = float(np.max(np.abs(log_term) + np.abs(quad_term))) + 0.5 * LOG2PI
        return -0.5 * LOG2PI + log_term - quad_term, scale


def gauss_trust(gp: GP, h) -> dict:
    """Gaussian beta with v re-learned: c = h'A^-1 h, b = h'A^-1 eta, v = max(0, (b^2-c)/c^2)."""
    h = np.asarray(h, dtype=np.float64)
    u = gp.half(h)
    c = float(u @ u)
    b = float(h @ gp.alpha)
    valid = bool(math.isfinite(c) and c > 0 and math.isfinite(b))
    z2 = b * b / c if valid else None
    v = max(0.0, (b * b - c) / (c * c)) if valid else 0.0
    if v > 0:
        beta_bar, var_beta = 1.0 + v * b / (1.0 + v * c), v / (1.0 + v * c)
    else:
        beta_bar, var_beta = 1.0, 0.0
    return {"b": b, "c": c, "z2": z2, "v": v, "beta_bar": beta_bar, "var_beta": var_beta,
            "valid": valid, "scale_b": math.sqrt(max(c, 0.0) * max(gp.quad, 0.0))}


def rank_one_posterior(gp: GP, h_train, v: float, Xs, ts, m_star, h_star) -> dict:
    """Direct posterior of y* under prior mean m and kernel K + v h h' (noisy and latent)."""
    h_train = np.asarray(h_train, dtype=np.float64)
    h_star = np.asarray(h_star, dtype=np.float64)
    ts = np.asarray(ts, dtype=np.int64)
    A2 = gp.A + v * np.outer(h_train, h_train)
    L2 = np.linalg.cholesky(A2)
    Ks = lcm_kernel(gp.cmgp, gp.X, gp.t, Xs, ts) + v * np.outer(h_train, h_star)
    Kss = lcm_kernel(gp.cmgp, Xs, ts, Xs, ts) + v * np.outer(h_star, h_star)
    alpha2 = sla.cho_solve((L2, True), gp.target)
    V = sla.solve_triangular(L2, Ks, lower=True)
    latent = Kss - V.T @ V
    m_star = np.asarray(m_star, dtype=np.float64)
    shift = Ks.T @ alpha2
    return {"mean": m_star + shift, "cov": latent + np.diag(gp.noise[ts]), "cov_latent": latent,
            "condition": condition_number(A2), "alpha": alpha2,
            # the largest magnitude of the terms each result sums (the scale of its rounding)
            "mean_scale": float(max(np.max(np.abs(m_star)), np.max(np.abs(shift)))),
            "cov_scale": float(max(np.max(np.abs(Kss)), np.max(np.sum(V * V, axis=0))))}


def rank_one_loglik(gp: GP, h, v: float) -> tuple[float, float, float]:
    """Log marginal likelihood of eta under A + v h h' by Cholesky, that matrix's condition
    number and the magnitude of the likelihood's terms."""
    A2 = gp.A + v * np.outer(h, h)
    L2 = np.linalg.cholesky(A2)
    alpha = sla.cho_solve((L2, True), gp.target)
    quad, half_logdet = float(gp.target @ alpha), float(np.sum(np.log(np.diag(L2))))
    n_term = 0.5 * len(gp.target) * LOG2PI
    return (-0.5 * quad - half_logdet - n_term, condition_number(A2),
            0.5 * abs(quad) + abs(half_logdet) + n_term)


def closed_loglik(gp: GP, trust: dict, v: float) -> float:
    """l(v) = l(0) - 1/2 log(1 + v c) + 1/2 v b^2 / (1 + v c) (protocol, Gaussian beta)."""
    c, b = trust["c"], trust["b"]
    return gp.loglik - 0.5 * math.log1p(v * c) + 0.5 * v * b * b / (1.0 + v * c)


def offset_only(eta32, arms) -> tuple[list[float], float]:
    """OffsetOnly: sigma^2_t = mean eta^2 in arm t clipped to the noise bounds; its log density."""
    eta = np.asarray(eta32).astype(np.float64)
    arms = np.asarray(arms, dtype=np.int64)
    sig = []
    for a in (0, 1):
        sel = eta[arms == a]
        value = float(np.mean(sel * sel)) if len(sel) else math.nan
        sig.append(min(max(value, NOISE_BOUNDS[0]), NOISE_BOUNDS[1]) if math.isfinite(value)
                   else math.nan)
    var = np.asarray(sig)[arms]
    return sig, float(np.sum(-0.5 * np.log(2.0 * math.pi * var) - eta * eta / (2.0 * var)))


def offset_only_scale(sig, arms) -> float:
    return float(np.sum(np.abs(0.5 * np.log(2.0 * math.pi * np.asarray(sig)[arms])))) + len(arms)


def evidence_weights(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    w = np.exp(v - np.max(v))
    return w / np.sum(w)


# ----------------------------------------------------------------------------
# closed-form blocks, mixture and the scalar Gaussian oracle
# ----------------------------------------------------------------------------

@dataclass
class Blocks:
    """What the closed form reads, for candidates (nc) and references (nr).

    mean_c (nc, 2), mean_r (nr, 2): outcome-scale means per arm; var_y (nc, 2): Var(y_i^t)
    of noisy outcomes; cov_y_tau (nc, 2, nr): Cov(y_i^t, tau_j); var_tau (nr,): Var(tau_j).
    """
    mean_c: np.ndarray
    mean_r: np.ndarray
    var_y: np.ndarray
    cov_y_tau: np.ndarray
    var_tau: np.ndarray
    k_star: dict = field(default_factory=dict)


def gp_blocks(gp: GP, Xc, Xr) -> Blocks:
    """Posterior blocks of noisy outcomes at candidates Xc and references Xr (both arms)."""
    Xc = np.asarray(Xc, dtype=np.float64)
    Xr = np.asarray(Xr, dtype=np.float64)
    nc, nr = len(Xc), len(Xr)
    X_all = np.vstack([Xc, Xr])
    K, V, mean = {}, {}, {}
    for a in (0, 1):
        K[a] = lcm_kernel(gp.cmgp, gp.X, gp.t, X_all, np.full(len(X_all), a))
        V[a] = gp.half(K[a])
        mean[a] = K[a].T @ gp.alpha
    prior = prior_at_zero(gp.cmgp)
    var_y = np.column_stack([prior[a, a] - np.sum(V[a][:, :nc] ** 2, axis=0) + gp.noise[a]
                             for a in (0, 1)])
    var_r = {a: prior[a, a] - np.sum(V[a][:, nc:] ** 2, axis=0) + gp.noise[a] for a in (0, 1)}
    cov_r10 = prior[1, 0] - np.sum(V[1][:, nc:] * V[0][:, nc:], axis=0)
    cross = {}
    for a in (0, 1):
        for s in (0, 1):
            cross[a, s] = (lcm_kernel(gp.cmgp, Xc, np.full(nc, a), Xr, np.full(nr, s))
                           - V[a][:, :nc].T @ V[s][:, nc:])
    cov_y_tau = np.stack([cross[a, 1] - cross[a, 0] for a in (0, 1)], axis=1)
    return Blocks(mean_c=np.column_stack([mean[a][:nc] for a in (0, 1)]),
                  mean_r=np.column_stack([mean[a][nc:] for a in (0, 1)]),
                  var_y=var_y, cov_y_tau=cov_y_tau,
                  var_tau=var_r[1] + var_r[0] - 2.0 * cov_r10,
                  k_star={a: K[a] for a in (0, 1)})


def gp_means(gp: GP, X) -> np.ndarray:
    """Posterior means (n, 2) of both arms at X."""
    X = np.asarray(X, dtype=np.float64)
    return np.column_stack([lcm_kernel(gp.cmgp, gp.X, gp.t, X, np.full(len(X), a)).T @ gp.alpha
                            for a in (0, 1)])


def shift_means(blocks: Blocks, m_c, m_r) -> Blocks:
    return Blocks(blocks.mean_c + m_c, blocks.mean_r + m_r, blocks.var_y, blocks.cov_y_tau,
                  blocks.var_tau, blocks.k_star)


def gauss_blocks(tsr: Blocks, gp: GP, h_train, h_c, h_r, scale: float, beta_bar: float) -> Blocks:
    """TSR blocks plus r r' v/(1 + v c) (scale = Var(beta)); mean plus (beta_bar - 1) r.
    k_star holds the largest |r| under "r" (the reach of an error in Var(beta))."""
    nc = len(h_c)
    a_h = gp.solve(np.asarray(h_train, dtype=np.float64))
    r = {a: np.concatenate([h_c[:, a], h_r[:, a]]) - tsr.k_star[a].T @ a_h for a in (0, 1)}
    r_c = np.column_stack([r[a][:nc] for a in (0, 1)])
    r_r = np.column_stack([r[a][nc:] for a in (0, 1)])
    d_r = r_r[:, 1] - r_r[:, 0]
    return Blocks(tsr.mean_c + (beta_bar - 1.0) * r_c, tsr.mean_r + (beta_bar - 1.0) * r_r,
                  tsr.var_y + scale * r_c ** 2,
                  tsr.cov_y_tau + scale * r_c[:, :, None] * d_r[None, None, :],
                  tsr.var_tau + scale * d_r ** 2, {"r": largest(r_c, d_r)})


def offset_blocks(m_c, m_r, sig) -> Blocks:
    nc, nr = len(m_c), len(m_r)
    return Blocks(np.asarray(m_c, dtype=np.float64), np.asarray(m_r, dtype=np.float64),
                  np.tile(np.asarray(sig, dtype=np.float64), (nc, 1)), np.zeros((nc, 2, nr)),
                  np.full(nr, float(sig[0]) + float(sig[1])))


def mixture_blocks(components: list[Blocks], weights) -> Blocks:
    """Moment-matched mixture: mean sum w_k mu_k, covariance sum w_k (C_k + d_k d_k')."""
    w = [float(x) for x in weights]
    mean_c = sum(wk * b.mean_c for wk, b in zip(w, components))
    mean_r = sum(wk * b.mean_r for wk, b in zip(w, components))
    tau_bar = mean_r[:, 1] - mean_r[:, 0]
    var_y = np.zeros_like(mean_c)
    cov = np.zeros_like(components[0].cov_y_tau)
    var_tau = np.zeros_like(tau_bar)
    for wk, b in zip(w, components):
        d_c = b.mean_c - mean_c
        d_tau = (b.mean_r[:, 1] - b.mean_r[:, 0]) - tau_bar
        var_y = var_y + wk * (b.var_y + d_c ** 2)
        cov = cov + wk * (b.cov_y_tau + d_c[:, :, None] * d_tau[None, None, :])
        var_tau = var_tau + wk * (b.var_tau + d_tau ** 2)
    return Blocks(mean_c, mean_r, var_y, cov, var_tau)


def oracle_terms(var_y, cov_y_tau, var_tau) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The terms 1/2 [log Var(tau_j) - log(Var(tau_j) - Cov(y_i, tau_j)^2 / Var(y_i))] (nc, 2,
    nr), where each is defined (both variances, Var(y) Var(tau) - Cov^2 and the conditional
    variance positive, the term finite), and that determinant."""
    var_y = np.asarray(var_y, dtype=np.float64)
    var_tau = np.asarray(var_tau, dtype=np.float64)
    cov = np.asarray(cov_y_tau, dtype=np.float64)
    det = var_y[:, :, None] * var_tau[None, None, :] - cov ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        conditional = var_tau[None, None, :] - cov ** 2 / var_y[:, :, None]
        gain = 0.5 * (np.log(var_tau)[None, None, :] - np.log(conditional))
    valid = ((var_y[:, :, None] > 0) & (var_tau[None, None, :] > 0) & (det > 0)
             & (conditional > 0) & np.isfinite(gain))
    return gain, valid, det


def closed_form_scores(var_y, cov_y_tau, var_tau) -> tuple[np.ndarray, np.ndarray]:
    """Per-arm scores as the authors' closed form computes them: the mean over references of
    the oracle's terms, a term whose denominator Var(y) Var(tau) - Cov^2 is not positive (NaN
    included) set to zero (protocol, Runs and failures: Finiteness). The second value counts
    such terms per arm, as the batch summaries' invalid_log_terms do."""
    gain, valid, det = oracle_terms(var_y, cov_y_tau, var_tau)
    n_ref = max(np.shape(var_tau)[0], 1)
    return np.where(valid, gain, 0.0).sum(axis=2) / n_ref, (~(det > 0)).sum(axis=(0, 2))


def oracle_scores(var_y, cov_y_tau, var_tau) -> np.ndarray:
    """Stage 0's scalar Gaussian oracle as the record page writes it: the score of candidate i
    under arm t is the mean over references j of
    1/2 [log Var(tau_j) - log(Var(tau_j) - Cov(y_i, tau_j)^2 / Var(y_i))].
    Where a term is undefined (a non-positive variance or conditional variance) the formula
    has no finite value, so that candidate and arm score NaN; Stage 0's oracle raises there.
    Nothing is set to zero: O1 and B2 use this, the closed form's zeroing is what O1 tests."""
    gain, valid, _ = oracle_terms(var_y, cov_y_tau, var_tau)
    n_ref = max(np.shape(var_tau)[0], 1)
    scores = np.where(valid, gain, 0.0).sum(axis=2) / n_ref
    return np.where(valid.all(axis=2), scores, np.nan)


def blocks_from_covariance(cov, n_cand: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """var_y, cov_y_tau, var_tau from a joint covariance laid out [cand@0, ref@0, cand@1, ref@1]."""
    cov = np.asarray(cov, dtype=np.float64)
    half = len(cov) // 2
    c = np.arange(n_cand)
    r = np.arange(n_cand, half)
    var_y = np.column_stack([cov[c, c], cov[half + c, half + c]])
    cov_y_tau = np.stack([cov[np.ix_(c + a * half, half + r)] - cov[np.ix_(c + a * half, r)]
                          for a in (0, 1)], axis=1)
    var_tau = cov[half + r, half + r] + cov[r, r] - 2.0 * cov[half + r, r]
    return var_y, cov_y_tau, var_tau


def oracle_by_projection(cov, n_cand: int) -> np.ndarray:
    """Brute force: each (y_i, tau_j) 2x2 covariance as P S P' of the 3x3 block (y_i, Y1_j, Y0_j)."""
    cov = np.asarray(cov, dtype=np.float64)
    half = len(cov) // 2
    refs = range(n_cand, half)
    P = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -1.0]])
    out = np.zeros((n_cand, 2))
    for i in range(n_cand):
        for a in (0, 1):
            gains = []
            for j in refs:
                idx = [i + a * half, half + j, j]
                S = P @ cov[np.ix_(idx, idx)] @ P.T
                gains.append(0.5 * math.log(S[0, 0] * S[1, 1] / np.linalg.det(S)))
            out[i, a] = math.fsum(gains) / len(gains)
    return out


def oracle_term_scale(var_y, cov_y_tau, var_tau) -> float:
    """The largest mean magnitude of the oracle's log terms: the scale of its own rounding."""
    var_y = np.asarray(var_y, dtype=np.float64)
    var_tau = np.asarray(var_tau, dtype=np.float64)
    cov = np.asarray(cov_y_tau, dtype=np.float64)
    if var_y.size == 0 or var_tau.size == 0:
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        conditional = var_tau[None, None, :] - cov ** 2 / var_y[:, :, None]
        terms = 0.5 * (np.abs(np.log(var_tau))[None, None, :] + np.abs(np.log(conditional)))
    terms = np.where(np.isfinite(terms), terms, 0.0)
    return float(np.max(terms.mean(axis=2)))


def oracle_agreement(var_y, cov_y_tau, var_tau, raw0, raw1, positions) -> dict:
    """Admission O1 (docs/RDESIGN_TRUST_RECORDS.md, ScoreCheck: O1). expected = the scalar
    oracle's scores of the checked candidates (arms 0 and 1) from the stored blocks; actual = the
    stored closed-form scores at the same positions; bound = rtol * max |expected|;
    max_abs_error = max |actual - expected|; arm_agreement holds when, for every candidate, the
    argmax of expected equals (actual_1 > actual_0) or |expected_0 - expected_1| <= bound;
    pass = max_abs_error <= bound and arm_agreement.

    Both sides come from the same stored blocks, so a result is borderline (None) only within
    the oracle's own rounding (`rounding`, absolute) of a threshold. Where the oracle has no
    finite value (oracle_scores), expected is NaN: the bound and max_abs_error are then not
    finite (null in the record), arm_agreement is undefined (None: either value is accepted)
    and O1 fails."""
    rtol = ADMISSION_SETTINGS["rtol"]
    expected = oracle_scores(var_y, cov_y_tau, var_tau)
    positions = np.asarray(positions, dtype=np.int64)
    actual = np.column_stack([np.asarray(raw0, dtype=np.float64)[positions],
                              np.asarray(raw1, dtype=np.float64)[positions]])
    if actual.shape != expected.shape or expected.size == 0:
        return {"max_abs_error": math.inf, "bound": 0.0, "arm_agreement": False, "pass": False,
                "rounding": 0.0}
    if not np.all(np.isfinite(expected)):
        return {"max_abs_error": math.inf, "bound": math.inf, "arm_agreement": None,
                "pass": False, "rounding": 0.0}
    error = float(np.max(np.abs(actual - expected)))
    bound = rtol * float(np.max(np.abs(expected)))
    # var_y and cov_y_tau are the blocks of the checked candidates themselves
    rounding = NOISE_FACTOR * EPS * oracle_term_scale(var_y, cov_y_tau, var_tau)
    within = threshold(error, bound, rounding) if math.isfinite(error) else False
    gap = np.abs(expected[:, 0] - expected[:, 1])
    disagree = (expected[:, 1] > expected[:, 0]) != (actual[:, 1] > actual[:, 0])
    sure = disagree & (gap > bound + rounding)
    unsure = disagree & ~sure & (gap > bound - rounding)
    arms = False if sure.any() else (None if unsure.any() else True)
    return {"max_abs_error": error, "bound": bound, "arm_agreement": arms,
            "pass": combine([within, arms]), "rounding": rounding}


# ----------------------------------------------------------------------------
# tie rule
# ----------------------------------------------------------------------------

def batch_from_scores(s0, s1, candidates, rank, size: int) -> dict:
    """Float32 scores max(s0, s1), arms s1 > s0, and the top `size` under the frozen tie rule:
    np.lexsort((rank, -score)), ties to the row earliest in uniform-permutation order."""
    s0 = np.asarray(s0, dtype=np.float64)
    s1 = np.asarray(s1, dtype=np.float64)
    score = np.maximum(s0, s1).astype(np.float32)
    arm = (s1 > s0).astype(np.int64)
    order = np.lexsort((np.asarray(rank)[candidates], -score))
    top = order[:size]
    return {"score": score, "arm": arm, "order": order, "positions": top,
            "rows": np.asarray(candidates)[top], "arms": arm[top]}


def checked_positions(n_total: int, rng: np.random.Generator, top_positions) -> np.ndarray:
    """Stage-0 D3 selection: the top positions plus 48 drawn without replacement from the rest."""
    chosen = [int(p) for p in top_positions]
    rest = np.setdiff1d(np.arange(n_total), chosen)
    chosen += [int(p) for p in rng.choice(rest, size=min(O1_EXTRA, len(rest)), replace=False)]
    return np.array(sorted(chosen), dtype=np.int64)


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------

def holm(p: list[float]) -> list[float]:
    m = len(p)
    ranked = sorted(range(m), key=p.__getitem__)
    out, best = [0.0] * m, 0.0
    for k, i in enumerate(ranked):
        best = max(best, min(1.0, (m - k) * p[i]))
        out[i] = best
    return out


def paired(alt, ref) -> dict:
    """Paired two-sided t-test of alt - ref over seeds: the mean and sd (ddof 1) of the
    differences, t, df, p, the 95% interval and the Bonferroni upper bound over S4's 16
    conditions (t quantile 1 - 0.05/32). Zero variance means that every difference is bitwise
    equal (docs/RDESIGN_TRUST_RECORDS.md, Field conventions): then sd is 0, no t, p or interval
    is computed, and the Bonferroni bound (two or more pairs) equals the mean difference."""
    d = np.asarray(alt, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    n = len(d)
    out = {"n": n, "mean_diff": float(np.mean(d)) if n else None, "sd": None, "t": None,
           "df": n - 1 if n else None, "p": None, "ci": (None, None), "ci_high_bonf": None,
           "zero_variance": False, "all_zero": bool(n) and bool(np.all(d == 0))}
    if n == 0:
        return out
    bits = d.view(np.uint64)
    if bool(np.all(bits == bits[0])):   # one difference is always "all equal"
        out.update(zero_variance=True, sd=0.0)
        if n >= 2:
            out["ci_high_bonf"] = out["mean_diff"]
        return out
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    q = float(stats.t.ppf(0.975, n - 1))
    q_bonf = float(stats.t.ppf(1.0 - 0.05 / (2 * S4_CONDITIONS), n - 1))
    t = out["mean_diff"] / se
    out.update(sd=sd, t=t, p=float(2.0 * stats.t.sf(abs(t), n - 1)),
               ci=(out["mean_diff"] - q * se, out["mean_diff"] + q * se),
               ci_high_bonf=out["mean_diff"] + q_bonf * se)
    return out


def label_options(p_holm: float, mean_diff: float, ci, mean_ref: float, alpha: float) -> set:
    """Labels of a tested condition: negligible, better, worse or inconclusive. At a threshold
    tie (p_holm at alpha, or a CI end at the band within rounding) both readings are allowed."""
    near_alpha = abs(p_holm - alpha) <= 1e-9 * alpha
    labels = set()
    for significant in ({True, False} if near_alpha else {p_holm < alpha}):
        if not significant:
            labels.add("inconclusive")
            continue
        band = 0.05 * mean_ref
        inside = ci[0] >= -band and ci[1] <= band
        tie = min(abs(ci[0] + band), abs(ci[1] - band)) <= 1e-12 * max(abs(band), 1e-300)
        for value in ({True, False} if tie else {inside}):
            labels.add("negligible" if value else ("better" if mean_diff < 0 else "worse"))
    return labels


# ----------------------------------------------------------------------------
# data regeneration
# ----------------------------------------------------------------------------

@dataclass
class World:
    """One (mechanism, seed) regenerated without the harness."""
    mechanism: str
    seed: int
    order: np.ndarray
    rank: np.ndarray
    pool_X: np.ndarray          # float32 candidate covariates
    pool_arms: np.ndarray       # int64 pre-drawn fair-coin arms
    outcome: np.ndarray         # (2, n_pool) float32 revealed outcome of each arm
    eval_X: np.ndarray          # float64
    eval_tau: np.ndarray        # float64
    reference_X: np.ndarray     # float64
    digests: dict               # record digests; obs_Y and obs_Y_flat: the float32 OBS outcomes
    mu_nf: np.ndarray           # (2, n_pool) float64 noise-free trial-law means
    region: np.ndarray | None   # structural biased region indicator (M3's localized geometry)
    findings: Findings


def permutation_rank(order: np.ndarray) -> np.ndarray:
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank


def structural_config(cfg: dict, mechanism: dict):
    from obs_rct_benchmark import structural_dgp as sd

    design = cfg["design"]
    return sd.make_structural_config(
        name=f"rdesign_trust_{mechanism['id']}", mechanism=mechanism["id"],
        n_obs=design["n_obs"], n_rct_train=design["n_pool"], n_eval=design["n_eval"],
        n_target_reference=design["n_reference"], **mechanism.get("parameters", {}))


def structural_potential_outcomes(config, seed: int) -> dict:
    """Replay the rct_train role's draws in order (covariates, latent severity, hidden
    variables, participation, arm, noise) and assemble Y(0) and Y(1) from the outcome
    equation Y(t) = mu0(x) + t tau(x) + beta_t(x) h + eps (+ the arm's participation loading)."""
    from obs_rct_benchmark import structural_dgp as sd

    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(5)[1])
    n = config.n_rct_train
    X = sd._draw_covariates(rng, n, config, "rct")
    region, sign = sd._geometry(X, config)
    latent = rng.binomial(1, 0.5, size=n).astype(np.float64)
    severity = sd._severity(region, latent, config)
    z1 = sd._draw_hidden(rng, n, config.hidden_distribution)
    z2 = sd._draw_hidden(rng, n, config.hidden_distribution)
    participation = sd._draw_participation_hidden(rng, n, config, source="rct")
    T = rng.binomial(1, np.full(n, config.rct_propensity), size=n).astype(np.float64)
    noise = sd._draw_noise(rng, X, config)
    hidden_scale = np.sqrt(max(0.0, 1.0 - config.u_predictability ** 2))
    rho = config.hidden_outcome_correlation
    hidden = config.u_predictability * sd._hidden_proxy(X, config) + hidden_scale * (
        rho * z1 + np.sqrt(max(0.0, 1.0 - rho ** 2)) * z2)
    mu0, tau, _ = sd._target_surfaces(X, config, region)
    mu0_source = mu0 + np.zeros(n)              # the trial role has no source shift
    tau_source = tau + np.zeros(n) - np.zeros(n)
    beta = (config.confounding_outcome_0 * severity * sign,
            config.confounding_outcome_1 * severity * sign)
    loading = (config.participation_outcome_loading_0, config.participation_outcome_loading_1)
    Y = []
    for a in (0, 1):
        value = mu0_source + float(a) * tau_source + beta[a] * hidden + noise
        if participation is not None:
            value = value + loading[a] * participation
        Y.append(value)
    effect = tau + (beta[1] - beta[0]) * hidden
    if participation is not None:
        effect = effect + (loading[1] - loading[0]) * participation
    return {"X": X, "T": T, "Y0": Y[0], "Y1": Y[1], "effect": effect}


def structural_world(cfg: dict, mechanism: dict, seed: int) -> World:
    from obs_rct_benchmark import structural_dgp as sd

    design = cfg["design"]
    f = Findings()
    config = structural_config(cfg, mechanism)
    problem = sd.generate_structural_problem(config, seed)
    two = structural_potential_outcomes(config, seed)
    rct, obs = problem.rct_train, problem.obs_train
    f.need(np.array_equal(two["X"], rct.X) and np.array_equal(two["T"], rct.T),
           "replayed covariates and arms equal rct_train")
    pre = np.where(rct.T == 1.0, two["Y1"], two["Y0"])
    f.need(np.array_equal(pre, rct.Y), "outcome at the pre-drawn arm equals rct_train.Y exactly")
    gap = float(np.max(np.abs((two["Y1"] - two["Y0"]) - two["effect"])))
    f.need(gap <= 1e-12, f"Y(1) - Y(0) = tau + (beta1 - beta0) h within 1e-12 (gap {gap:.3g})")
    truth = sd.structural_truth_at(rct.X, config)
    if sd._participation_is_active(config):
        mu_nf = np.vstack([truth["mu0_rct"], truth["mu1_rct"]])
    else:
        mu_nf = np.vstack([truth["mu0_target"], truth["mu1_target"]])
    order = generator(seed, cfg["streams"]["order"]).permutation(design["n_pool"]).astype(np.int64)
    pool_X = rct.X.astype(np.float32)
    arms = rct.T.astype(np.int64)
    eval_X = np.asarray(problem.eval_X, dtype=np.float64)
    eval_tau = np.asarray(problem.eval_tau, dtype=np.float64)
    reference_X = np.asarray(problem.target_reference.X, dtype=np.float64)
    obs_y = np.asarray(obs.Y, dtype=np.float32)
    digests = {"order": digest(order),
               "obs": digest(obs.X.astype(np.float32), obs.T.astype(np.float32), obs_y),
               "pool_X": digest(pool_X), "pool_arms": digest(arms), "eval_X": digest(eval_X),
               "eval_tau": digest(eval_tau), "reference_X": digest(reference_X),
               "obs_Y": digest(obs_y), "obs_Y_flat": digest(obs_y.ravel())}
    return World(mechanism["id"], seed, order, permutation_rank(order), pool_X, arms,
                 np.vstack([two["Y0"], two["Y1"]]).astype(np.float32), eval_X, eval_tau,
                 reference_X, digests, mu_nf, np.asarray(truth["region_score"], dtype=np.float64),
                 f)


def load_causal_icm(upstream: Path) -> dict:
    """The pinned CausalICM.py (imports torch; runs on the cluster only)."""
    root = Path(upstream).resolve()
    pins.verify_source(root)
    return runpy.run_path(str(root / "src/library/datasets/CausalICM.py"))


def pc_world(cfg: dict, mechanism: dict, seed: int, icm: dict) -> World:
    """PC through the authors' CausalICMSim; noise-free means from a CausalICM_simulation rerun."""
    design, p, streams = cfg["design"], mechanism["parameters"], cfg["streams"]
    f = Findings()
    n = design["n_pool"]
    args = dict(dim_input=p["dim_input"], n_confounders=p["n_confounders"], beta0=p["beta0"],
                beta1=p["beta1"], beta2=None, simulation_index=p["simulation_index"],
                covariate_shift=p["covariate_shift"])
    sim = icm["CausalICMSim"](num_examples_trial=n, num_examples_obs=design["n_obs"],
                              seed=seed, **args)
    arms = (generator(seed, streams["pc_arms"]).random(n) < 0.5).astype(np.int64)
    y0, y1 = np.asarray(sim.y0, dtype=np.float32), np.asarray(sim.y1, dtype=np.float32)
    pre = np.asarray(sim.get_trial_outcome(np.arange(n), arms), dtype=np.float32)
    f.need(np.array_equal(pre, np.where(arms == 1, y1, y0)),
           "outcome at the pre-drawn arm equals get_trial_outcome")
    tau = np.asarray(sim.tau, dtype=np.float32).astype(np.float64)
    scale = np.maximum(np.abs(y0), np.abs(y1))
    gap = np.abs((y1.astype(np.float64) - y0.astype(np.float64)) - tau)
    allowed = PC_ULPS * np.spacing(scale).astype(np.float64)
    f.need(bool(np.all(gap <= allowed)),
           f"|(y1 - y0) - tau| within {PC_ULPS} float32 ulp of max(|y0|, |y1|) (worst ratio "
           f"{float(np.max(gap / np.maximum(allowed, 1e-300))):.3g})")
    np.random.seed(seed)
    trial, _ = icm["CausalICM_simulation"](sample_size_trial=n, sample_size_obs=design["n_obs"],
                                           **args)
    f.need(np.array_equal(np.asarray(trial["X"]).astype(np.float32), sim.x)
           and np.array_equal(np.asarray(trial["Y0"]).astype(np.float32), y0)
           and np.array_equal(np.asarray(trial["Y1"]).astype(np.float32), y1),
           "CausalICM_simulation rerun equals CausalICMSim bit for bit after the float32 cast")
    mu_nf = np.vstack([np.asarray(trial["Y0_nf"], dtype=np.float64),
                       np.asarray(trial["Y1_nf"], dtype=np.float64)])
    order = generator(seed, streams["order"]).permutation(n).astype(np.int64)
    d = p["dim_input"]
    eval_X = generator(seed, streams["pc_eval"]).uniform(-2.0, 2.0, size=(design["n_eval"], d))
    reference_X = generator(seed, streams["pc_reference"]).uniform(
        -2.0, 2.0, size=(design["n_reference"], d))
    eval_tau = np.asarray(icm["_compute_tau_general"](eval_X), dtype=np.float64)
    written = 1.0 + 2.0 * np.sin(2.0 * np.pi * eval_X[:, 0]) + 0.5 * np.cos(np.pi * eval_X[:, 1])
    f.need(np.allclose(eval_tau, written, rtol=0, atol=1e-12),
           "scoring truth equals the authors' effect written out")
    obs = sim.obs_data
    pool_X = np.asarray(sim.x, dtype=np.float32)
    obs_y = np.asarray(obs["Y"], dtype=np.float32)
    digests = {"order": digest(order),
               "obs": digest(np.asarray(obs["X"], dtype=np.float32),
                             np.asarray(obs["A"], dtype=np.float32), obs_y),
               "pool_X": digest(pool_X), "pool_arms": digest(arms), "eval_X": digest(eval_X),
               "eval_tau": digest(eval_tau), "reference_X": digest(reference_X),
               "obs_Y": digest(obs_y), "obs_Y_flat": digest(obs_y.ravel())}
    return World(mechanism["id"], seed, order, permutation_rank(order), pool_X, arms,
                 np.vstack([y0, y1]), eval_X, eval_tau, reference_X, digests, mu_nf, None, f)


def make_world(cfg: dict, mechanism: dict, seed: int, icm: dict | None) -> World:
    if mechanism["kind"] == "structural":
        return structural_world(cfg, mechanism, seed)
    if icm is None:
        raise RuntimeError("PC needs the pinned upstream CausalICM.py (--upstream)")
    return pc_world(cfg, mechanism, seed, icm)


# ----------------------------------------------------------------------------
# records: stage-1 arrays, training sets
# ----------------------------------------------------------------------------

@dataclass
class Stage1:
    mu_pool: tuple             # (mu0, mu1) as stored
    mu_reference: np.ndarray   # (2, n_reference) float64
    mu_eval: np.ndarray        # (2, n_eval) float64
    mu_obs: np.ndarray         # (2, n_obs) float64
    tau_eval: np.ndarray | None
    mbar: float

    def m_rows(self, rows, arms) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        arms = np.asarray(arms, dtype=np.int64)
        return np.where(arms == 0, self.mu_pool[0][rows], self.mu_pool[1][rows]).astype(np.float64)

    def m_pool_both(self, rows) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        return np.column_stack([self.mu_pool[0][rows].astype(np.float64),
                                self.mu_pool[1][rows].astype(np.float64)])


def stage1_from(arrays, prefix: str = "") -> Stage1:
    mu_obs = np.asarray(arrays[f"{prefix}stage1_mu_obs"], dtype=np.float64)
    key = f"{prefix}stage1_tau_eval"
    tau = arrays[key] if key in arrays.files else None
    return Stage1((np.asarray(arrays[f"{prefix}stage1_mu0_pool"]).reshape(-1),
                   np.asarray(arrays[f"{prefix}stage1_mu1_pool"]).reshape(-1)),
                  np.asarray(arrays[f"{prefix}stage1_mu_reference"], dtype=np.float64),
                  np.asarray(arrays[f"{prefix}stage1_mu_eval"], dtype=np.float64), mu_obs,
                  tau, float(np.mean(mu_obs)))


@dataclass
class Training:
    rows: np.ndarray
    arms: np.ndarray
    y32: np.ndarray
    X: np.ndarray        # float32 covariates in float64
    eta32: np.ndarray    # float32(y - m), as the authors' TSR computes it
    m: np.ndarray        # float64 offset at the training inputs


def training_set(world: World, stage1: Stage1, rows, arms, y32) -> Training:
    rows = np.asarray(rows, dtype=np.int64)
    arms = np.asarray(arms, dtype=np.int64)
    y32 = np.asarray(y32, dtype=np.float32)
    mu0, mu1 = stage1.mu_pool
    eta = np.where(arms == 0, y32 - mu0[rows], y32 - mu1[rows]).astype(np.float32)
    return Training(rows, arms, y32, world.pool_X[rows].astype(np.float64), eta,
                    stage1.m_rows(rows, arms))


def check_cmgp(cmgp: dict, gp: GP, target32, n: int, f: Findings, label: str) -> None:
    """Stored log likelihood against the Cholesky recomputation; outputs and size."""
    f.need(cmgp.get("n_train") == n, f"{label}: n_train {cmgp.get('n_train')} != {n}")
    f.need(cmgp.get("num_outputs") == len(np.unique(np.asarray(target32, dtype=np.float32))),
           f"{label}: num_outputs is not the number of distinct float32 targets")
    if not gp.conclusive:
        f.outcome(None, f"{label}: log likelihood (condition number {gp.condition:.3g})")
        return
    f.need(close_rel(cmgp.get("log_likelihood"), gp.loglik, RTOL, gp.loglik_scale),
           f"{label}: log likelihood {cmgp.get('log_likelihood')} != {gp.loglik}")


def compare_gauss(rec: dict, mine: dict, gp: GP, f: Findings, label: str) -> None:
    """b and c at relative 1e-8 (b against the Cauchy-Schwarz scale sqrt(c eta'A^-1 eta) as
    well as |b|), v and Var(beta) at the propagated tolerance 1e-8 (4b^2 + 3c)/c^2, beta_bar at
    relative 1e-8; a differing activation within |z^2 - 1| < 1e-6 is inconclusive."""
    missing = [key for key in ("b", "c", "v", "beta_bar", "var_beta", "valid") if key not in rec]
    if missing:
        f.need(False, f"{label}: no {missing}")
        return
    if rec["v"] == 0:
        f.need(rec["beta_bar"] == 1.0 and rec["var_beta"] == 0.0,
               f"{label}: v = 0 but beta_bar/var_beta are not exactly 1/0")
    c_ok = finite(rec["c"]) and rec["c"] > 0
    f.need(bool(rec["valid"]) in (c_ok, c_ok and finite(rec["b"])),
           f"{label}: valid {rec['valid']} is not 'c positive and finite'")
    if not rec["valid"]:
        f.need(rec.get("z2") is None and rec["v"] == 0, f"{label}: invalid but z2 or v set")
    for key in ("v", "beta_bar", "var_beta"):
        f.need(finite(rec[key]), f"{label}: {key} is not finite")
    if not gp.conclusive:
        f.outcome(None, f"{label}: trust state (condition number {gp.condition:.3g})")
        return
    if not mine["valid"]:
        f.need(not rec["valid"], f"{label}: c not positive in the rebuild but recorded valid")
        return
    b, c, z2 = mine["b"], mine["c"], mine["z2"]
    scale_b = max(abs(b), mine["scale_b"])
    f.need(close_abs(rec["b"], b, RTOL * scale_b), f"{label}: b {rec['b']} != {b}")
    f.need(close_rel(rec["c"], c, RTOL), f"{label}: c {rec['c']} != {c}")
    tol_z2 = RTOL * (2.0 * abs(b) * scale_b + b * b) / c + EXACT * z2
    f.need(close_abs(rec.get("z2"), z2, tol_z2), f"{label}: z2 {rec.get('z2')} != {z2}")
    if not finite(rec["v"]):
        return
    if (rec["v"] > 0) != (mine["v"] > 0):
        band = abs(z2 - 1.0) < ACTIVATION_BAND
        f.outcome(None if band else False,
                  f"{label}: activation v > 0 differs (recorded v {rec['v']!r}, z2 {z2!r})")
        return
    tol_v = RTOL * (4.0 * b * b + 3.0 * c) / (c * c)
    f.need(close_abs(rec["v"], mine["v"], tol_v), f"{label}: v {rec['v']} != {mine['v']}")
    f.need(close_abs(rec["var_beta"], mine["var_beta"], tol_v),
           f"{label}: var_beta {rec['var_beta']} != {mine['var_beta']}")
    beta = mine["beta_bar"]
    propagated = RTOL * (2.0 * abs(b) / c + 1.0 / max(abs(b), 1e-300)) if mine["v"] > 0 else 0.0
    tol_beta = max(RTOL * max(abs(beta), 1.0, abs(beta - 1.0)), propagated)
    f.need(close_abs(rec["beta_bar"], beta, tol_beta),
           f"{label}: beta_bar {rec['beta_bar']} != {beta}")


def compare_weights(recorded, values, f: Findings, label: str) -> None:
    """Weights from the recorded log densities (softmax), relative 1e-8 of the largest weight."""
    if not (isinstance(recorded, list) and len(recorded) == 3 and all(finite(w) for w in recorded)):
        f.need(False, f"{label}: weights missing or not finite")
        return
    if not all(finite(v) for v in values):
        f.need(False, f"{label}: a log density is missing or not finite")
        return
    mine = evidence_weights(values)
    ok, _ = arrays_close(recorded, mine, RTOL)
    f.need(ok and abs(sum(recorded) - 1.0) <= 1e-12,
           f"{label}: weights {recorded} != {mine.tolist()}")


def mse(prediction, truth) -> float:
    return float(np.mean((np.asarray(prediction).astype(np.float64) - truth) ** 2))


def delta_r(gp: GP, h_train, X_eval32, h_eval) -> tuple[np.ndarray, float]:
    """r(x,1) - r(x,0) with r(x,t) = h(x,t) - K((x,t), X) A^-1 h and the magnitude it involves."""
    a_h = gp.solve(np.asarray(h_train, dtype=np.float64))
    n_eval = len(X_eval32)
    k1 = lcm_kernel(gp.cmgp, gp.X, gp.t, X_eval32, np.ones(n_eval, dtype=np.int64)).T @ a_h
    k0 = lcm_kernel(gp.cmgp, gp.X, gp.t, X_eval32, np.zeros(n_eval, dtype=np.int64)).T @ a_h
    dh = h_eval[1] - h_eval[0]
    out = (h_eval[1] - k1) - (h_eval[0] - k0)
    scale = float(max(np.max(np.abs(dh)), np.max(np.abs(k1)), np.max(np.abs(k0)),
                      np.max(np.abs(out))))
    return out, scale


# ----------------------------------------------------------------------------
# main units
# ----------------------------------------------------------------------------

def check_data(cfg: dict, unit: dict, arrays, world: World, stage1: Stage1 | None, f: Findings,
               smoke: bool = False) -> None:
    design = cfg["design"]
    data = unit.get("data") or {}
    for key, name in (("order_sha256", "order"), ("obs_sha256", "obs"), ("pool_X_sha256", "pool_X"),
                      ("pool_arms_sha256", "pool_arms"), ("eval_X_sha256", "eval_X"),
                      ("reference_X_sha256", "reference_X")):
        f.need(data.get(key) == world.digests[name], f"{key} differs from the regenerated data")
    if smoke:
        f.need(data.get("eval_tau_sha256") is None, "smoke record holds eval_tau_sha256")
    else:
        f.need(data.get("eval_tau_sha256") == world.digests["eval_tau"],
               "eval_tau_sha256 differs from the regenerated truth")
    f.need(data.get("pilot_rows") == world.order[: design["pilot"]].tolist(),
           "pilot rows are not the first rows of the uniform permutation")
    f.need((data.get("n_obs"), data.get("n_pool"), data.get("n_eval"), data.get("n_reference"))
           == (design["n_obs"], design["n_pool"], design["n_eval"], design["n_reference"]),
           "sample sizes differ from the config")
    f.need(data.get("d") == world.pool_X.shape[1], "covariate dimension differs")
    for message in world.findings.failed:
        f.need(False, f"regeneration: {message}")
    if smoke or arrays is None or stage1 is None:
        return
    f.need("eval_tau" in arrays.files and arrays["eval_tau"].dtype == np.float64
           and np.array_equal(np.asarray(arrays["eval_tau"]), world.eval_tau),
           "stored eval_tau differs from its regeneration")
    shapes = {"stage1_mu0_pool": (design["n_pool"],), "stage1_mu1_pool": (design["n_pool"],),
              "stage1_mu_reference": (2, design["n_reference"]),
              "stage1_mu_eval": (2, design["n_eval"]), "stage1_tau_eval": (design["n_eval"],),
              "stage1_mu_obs": (2, design["n_obs"])}
    for key, shape in shapes.items():
        ok = (key in arrays.files and np.asarray(arrays[key]).shape == shape
              and bool(np.all(np.isfinite(arrays[key]))))
        f.need(ok, f"{key}: missing, misshapen or not finite")
    f.need(stage1.tau_eval is not None and stage1.tau_eval.dtype == np.float32,
           "stage1_tau_eval is not float32")
    scale = float(np.max(np.abs(stage1.mu_obs)))
    f.need(close_rel(unit.get("mbar"), stage1.mbar, RTOL, scale),
           f"mbar {unit.get('mbar')} != mean of stage1_mu_obs {stage1.mbar}")
    if stage1.tau_eval is not None and stage1.tau_eval.shape == (design["n_eval"],):
        # Not a protocol rule: tau_OffsetOnly should be m(x,1) - m(x,0) on the scoring rows.
        diff = stage1.mu_eval[1] - stage1.mu_eval[0]
        allowed = PC_ULPS * np.spacing(np.maximum(np.abs(stage1.mu_eval[0]),
                                                  np.abs(stage1.mu_eval[1])).astype(np.float32))
        if not np.all(np.abs(stage1.tau_eval.astype(np.float64) - diff) <= allowed):
            f.outcome(None, "stage1_tau_eval is not m(x,1) - m(x,0) within float32 rounding")


def check_trajectories(cfg: dict, unit: dict, arrays, world: World, name: str,
                       checks: Checks) -> dict:
    """Rows, arms, revealed outcomes and every batch under the frozen tie rule."""
    design = cfg["design"]
    pilot, size, n_batches = design["pilot"], design["batch"], design["n_batches"]
    n_pool = design["n_pool"]
    full = pilot + size * n_batches
    out = {}
    trajectories = unit.get("trajectories") or {}
    for arm in ARMS:
        f = Findings()
        traj = trajectories.get(arm)
        if not isinstance(traj, dict):
            checks.add("trajectory", f"{name} {arm} present", False)
            continue
        rows = np.asarray(traj.get("rows", []), dtype=np.int64)
        arms = np.asarray(traj.get("arms", []), dtype=np.int64)
        batches = traj.get("batches") or []
        status = traj.get("status")
        if status == "complete":
            f.need(len(rows) == full and "failed_before_batch" not in traj and "error" not in traj,
                   f"complete trajectory has {len(rows)} rows")
            expected_batches = n_batches if arm != "uniform" else 0
        elif status == "failed" and arm != "uniform":
            k = traj.get("failed_before_batch")
            f.need(isinstance(k, int) and 1 <= k <= n_batches
                   and isinstance(traj.get("error"), dict),
                   "failed trajectory lacks failed_before_batch or error")
            k = k if isinstance(k, int) else 1
            f.need(len(rows) == pilot + size * (k - 1), "failed trajectory row count")
            expected_batches = k - 1
        else:
            f.need(False, f"status {status!r}")
            expected_batches = len(batches)
        f.need(len(batches) == expected_batches,
               f"{len(batches)} batches, {expected_batches} expected")
        f.need(len(arms) == len(rows) and traj.get("charges") == len(rows),
               "arms or charges differ from the number of rows")
        valid_rows = (len(set(rows.tolist())) == len(rows)
                      and bool(np.all((rows >= 0) & (rows < n_pool)))
                      and bool(np.all((arms == 0) | (arms == 1))) and len(arms) == len(rows))
        f.need(valid_rows, "rows are not distinct pool rows with arms 0/1")
        f.need(np.array_equal(rows[:pilot], world.order[:pilot])
               and np.array_equal(arms[:pilot], world.pool_arms[world.order[:pilot]]),
               "the pilot is not order[:pilot] with its pre-drawn arms")
        key = f"y__{arm}"
        y = np.asarray(arrays[key]) if key in arrays.files else None
        ok_y = (valid_rows and y is not None and y.dtype == np.float32
                and y.shape == (len(rows),) and np.array_equal(y, world.outcome[arms, rows]))
        f.need(ok_y, "revealed outcomes differ from the regenerated pool")
        if arm == "uniform":
            f.need(valid_rows and np.array_equal(rows, world.order[: len(rows)])
                   and np.array_equal(arms, world.pool_arms[rows]) and not batches,
                   "uniform rows are not the uniform permutation with its pre-drawn arms")
        derived = []
        if valid_rows:
            for index, batch in enumerate(batches):
                derived.append(check_batch(cfg, arm, index + 1, batch, rows, arms, arrays, world, f))
            rederive_frozen(arm, batches, derived, size, f)
        out[arm] = {"status": status, "rows": rows, "arms": arms, "y": y if ok_y else None,
                    "batches": batches if valid_rows else [], "derived": derived}
        checks.close("trajectory", f"{name} {arm}", f)
    shared_pilot(out, trajectories, name, checks)
    return out


def pilot_failure_problems(trajectories: dict) -> list[str]:
    """Shared pilot failure (protocol, Runs and failures): the adaptive arms that failed before
    batch 1 are exactly those whose acquisition model uses a failed pilot component (TSR:
    rdesign and both trust arms; zero-offset CMGP: rdesign_zero_offset and the BMA arm), each
    with its component's error; every other adaptive arm goes on to batch 1."""
    failed = {arm for arm in ADAPTIVE if isinstance(trajectories.get(arm), dict)
              and trajectories[arm].get("status") == "failed"
              and trajectories[arm].get("failed_before_batch") == 1}
    if not failed:
        return []
    if failed not in (TSR_PILOT_ARMS, ZERO_PILOT_ARMS, TSR_PILOT_ARMS | ZERO_PILOT_ARMS):
        return [f"arms failed before batch 1 {sorted(failed)} are not the arms of a failed shared "
                f"pilot component (TSR {sorted(TSR_PILOT_ARMS)}, zero-offset "
                f"{sorted(ZERO_PILOT_ARMS)} or both)"]

    def error(arm):
        e = trajectories[arm].get("error") or {}
        return (e.get("type"), e.get("message"))

    problems = []
    if failed == TSR_PILOT_ARMS | ZERO_PILOT_ARMS:
        same = (error("rdesign") == error("rdesign_trust_gauss")
                and error("rdesign_trust_bma") in (error("rdesign"), error("rdesign_zero_offset")))
    else:
        same = len({error(arm) for arm in failed}) == 1
    if not same:
        problems.append(f"arms failed before batch 1 {sorted(failed)} do not carry their shared "
                        "pilot component's error")
    return problems


def check_batch(cfg, arm, k, batch, rows, arms, arrays, world, f: Findings) -> dict:
    design = cfg["design"]
    pilot, size, n_pool = design["pilot"], design["batch"], design["n_pool"]
    label = f"batch {k}"
    n_train = pilot + size * (k - 1)
    candidates = np.setdiff1d(np.arange(n_pool), rows[:n_train])
    f.need(batch.get("k") == k and batch.get("n_train") == n_train
           and batch.get("n_candidates") == len(candidates)
           and batch.get("shared_pilot_fit") == (k == 1), f"{label}: k, sizes or shared flag")
    fit = batch.get("fit") or {}
    f.need(set(fit) == set(FIT_KEYS[arm]), f"{label}: fit keys {sorted(fit)}")
    keys = (f"s0__{arm}__{k}", f"s1__{arm}__{k}")
    s0 = arrays[keys[0]] if keys[0] in arrays.files else None
    s1 = arrays[keys[1]] if keys[1] in arrays.files else None
    if (s0 is None or s1 is None or s0.shape != (len(candidates),) or s1.shape != s0.shape
            or s0.dtype != np.float64 or s1.dtype != np.float64):
        f.need(False, f"{label}: per-arm scores missing or misshapen")
        return {"k": k, "ok": False, "n_train": n_train}
    f.need(bool(np.all(np.isfinite(s0)) and np.all(np.isfinite(s1))), f"{label}: scores not finite")
    chosen = batch_from_scores(s0, s1, candidates, world.rank, size)
    score = chosen["score"]
    in_traj = rows[n_train:n_train + size]
    f.need(len(in_traj) == size and np.array_equal(in_traj, chosen["rows"])
           and np.array_equal(arms[n_train:n_train + size], chosen["arms"]),
           f"{label}: revealed rows or arms differ from the tie rule on the stored scores")
    f.need(batch.get("rows") == chosen["rows"].tolist()
           and batch.get("arms") == chosen["arms"].tolist(),
           f"{label}: batch rows or arms differ from the tie rule")
    s16 = float(score[chosen["order"][size - 1]])
    span32 = float(score.max() - score.min())
    span64 = float(score.max()) - float(score.min())
    largest = float(max(s0.max(), s1.max()))
    summary = batch.get("summary") or {}
    span = summary.get("score_span")
    flat_span = span if span in (span32, span64) else span64
    expected = {
        "score16": s16, "score17": float(score[chosen["order"][size]]),
        "n_tied16": int(np.sum(score == score[chosen["order"][size - 1]])),
        "n_near16": int(np.sum(np.abs(score.astype(np.float64) - s16) <= design["near_tie"])),
        "s0_range": [float(s0.min()), float(s0.max())],
        "s1_range": [float(s1.min()), float(s1.max())], "largest_score": largest,
        "treated_share": float(np.mean(chosen["arms"])),
        "flat": bool(flat_span <= design["flat_span"] or largest < design["flat_max"]),
        "exact_tie": bool(np.all(score == score[0])),
        "single_arm": bool(np.all(chosen["arms"] == chosen["arms"][0]))}
    differ = [key for key, value in expected.items() if summary.get(key) != value]
    f.need(not differ, f"{label}: summary fields {differ} differ from the re-derivation")
    f.need(span in (span32, span64), f"{label}: score_span {span} is neither float32 nor float64 span")
    f.need(close_rel(summary.get("candidate_treated_share"), float(np.mean(chosen["arm"])), EXACT),
           f"{label}: candidate_treated_share")
    invalid = summary.get("invalid_log_terms")
    f.need(isinstance(invalid, list) and len(invalid) == 2
           and all(isinstance(x, int) and 0 <= x <= len(candidates) * design["n_reference"]
                   for x in invalid), f"{label}: invalid_log_terms")
    return {"k": k, "ok": True, "candidates": candidates, "n_train": n_train,
            "flat": expected["flat"], "exact_tie": expected["exact_tie"],
            "single_arm": expected["single_arm"], "rows": chosen["rows"], "arms": chosen["arms"],
            "s0": s0, "s1": s1}


def rederive_frozen(arm: str, batches: list, derived: list, size: int, f: Findings) -> None:
    """Frozen-trust state equals the pilot fit's; the frozen batch is the actual one at k = 1.
    At k >= 2 no frozen scores are stored, so a frozen batch that differs from the actual one
    while the two trust states coincide is listed as inconclusive."""
    if arm not in TRUST_ARMS:
        for batch in batches:
            f.need("frozen_trust" not in batch and "frozen_batch" not in batch,
                   f"batch {batch.get('k')}: frozen fields on a non-trust arm")
        return
    first = (batches[0].get("trust") or {}) if batches else {}
    for batch, mine in zip(batches, derived):
        k = batch.get("k")
        frozen = batch.get("frozen_batch") or {}
        rows, arms = frozen.get("rows"), frozen.get("arms")
        if not (isinstance(rows, list) and isinstance(arms, list)
                and len(rows) == len(arms) == size):
            f.need(False, f"batch {k}: frozen_batch missing")
            continue
        if mine.get("ok"):
            f.need(len(set(rows)) == size and set(rows) <= set(mine["candidates"].tolist())
                   and set(arms) <= {0, 1}, f"batch {k}: frozen batch is not {size} candidates")
        trust = batch.get("trust") or {}
        if k == 1:
            f.need("frozen_trust" not in batch, "batch 1 carries frozen_trust")
            f.need(rows == batch.get("rows") and arms == batch.get("arms"),
                   "batch 1: frozen batch differs from the actual batch")
            continue
        ft = batch.get("frozen_trust") or {}
        if arm == "rdesign_trust_gauss":
            v1, c_k = first.get("v"), trust.get("c")
            f.need(ft.get("v") == v1, f"batch {k}: frozen v differs from the pilot fit's")
            var = ft.get("var_beta")
            options = [first.get("var_beta")]
            if finite(v1) and finite(c_k):
                options.append(v1 / (1.0 + v1 * c_k) if v1 > 0 else 0.0)
            f.need(any(o is not None and (var == o or close_rel(var, o, 1e-12)) for o in options),
                   f"batch {k}: frozen var_beta {var} is neither the pilot's nor v1/(1 + v1 c_k)")
            same_state = finite(var) and var == trust.get("var_beta")
        else:
            f.need(ft.get("weights") == first.get("weights"),
                   f"batch {k}: frozen weights differ from the pilot fit's")
            same_state = ft.get("weights") == trust.get("weights")
        if same_state and not (rows == batch.get("rows") and arms == batch.get("arms")):
            f.outcome(None, f"batch {k}: frozen state equals the current one but the batches differ")


def shared_pilot(out: dict, trajectories: dict, name: str, checks: Checks) -> None:
    """Every adaptive arm reuses the same pilot fits, and a failed pilot fit ends exactly the
    arms that use it; the Gaussian beta arm is bitwise rdesign's while its data equal rdesign's
    and v = 0 at its acquisition fits."""
    f = Findings()
    for problem in pilot_failure_problems(trajectories):
        f.need(False, problem)
    first = {arm: out[arm]["batches"][0] for arm in ADAPTIVE if arm in out and out[arm]["batches"]}
    tsr = [(first[a].get("fit") or {}).get("tsr")
           for a in ("rdesign", "rdesign_trust_gauss", "rdesign_trust_bma") if a in first]
    zero = [(first[a].get("fit") or {}).get("zero_offset")
            for a in ("rdesign_zero_offset", "rdesign_trust_bma") if a in first]
    f.need(all(x == tsr[0] for x in tsr), "pilot TSR fits differ between arms")
    f.need(all(x == zero[0] for x in zero), "pilot zero-offset fits differ between arms")
    gauss, rdesign = out.get("rdesign_trust_gauss"), out.get("rdesign")
    if gauss and rdesign:
        for b_g, b_r, d_g, d_r in zip(gauss["batches"], rdesign["batches"], gauss["derived"],
                                      rdesign["derived"]):
            n = d_g.get("n_train")
            if (n is None or not np.array_equal(gauss["rows"][:n], rdesign["rows"][:n])
                    or not np.array_equal(gauss["arms"][:n], rdesign["arms"][:n])):
                break
            f.need((b_g.get("fit") or {}).get("tsr") == (b_r.get("fit") or {}).get("tsr"),
                   f"batch {b_g.get('k')}: same data but different TSR fits (gauss, rdesign)")
            if (b_g.get("trust") or {}).get("v") != 0:
                break
            if d_g.get("ok") and d_r.get("ok"):
                f.need(np.array_equal(d_g["s0"], d_r["s0"]) and np.array_equal(d_g["s1"], d_r["s1"]),
                       f"batch {b_g.get('k')}: v = 0 but the scores are not bitwise rdesign's")
    checks.close("trajectory", f"{name} shared pilot fits and no-activation identity", f)


def check_acquisition_trust(cfg, world, stage1, traj, name, checks, keep: dict) -> dict:
    """Every acquisition fit: likelihoods, Gaussian beta state and BMA state from hyperparameters."""
    acq_v = {}
    for arm in ADAPTIVE:
        info = traj.get(arm)
        if info is None or info["y"] is None:
            continue
        f = Findings()
        for batch, mine in zip(info["batches"], info["derived"]):
            k, n = batch.get("k"), mine.get("n_train")
            if n is None:
                continue
            train = training_set(world, stage1, info["rows"][:n], info["arms"][:n], info["y"][:n])
            fits = {}
            for kind in FIT_KEYS[arm]:
                cmgp = (batch.get("fit") or {}).get(kind)
                if not isinstance(cmgp, dict) or "ICM0" not in cmgp:
                    f.need(False, f"batch {k}: {kind} fit record missing")
                    continue
                target = train.eta32 if kind == "tsr" else train.y32
                gp = GP(cmgp, train.X, train.arms, target.astype(np.float64))
                check_cmgp(cmgp, gp, target, n, f, f"batch {k} {kind}")
                fits[kind] = gp
            keep[(arm, k)] = (train, fits)
            trust = batch.get("trust") or {}
            if arm == "rdesign_trust_gauss" and "tsr" in fits:
                f.need(close_rel(trust.get("mbar"), stage1.mbar, EXACT),
                       f"batch {k}: trust mbar differs from the unit's")
                compare_gauss(trust, gauss_trust(fits["tsr"], train.m - stage1.mbar), fits["tsr"],
                              f, f"batch {k} gauss")
                acq_v[k] = trust.get("v")
            elif arm == "rdesign_trust_bma" and len(fits) == 2:
                check_bma_state(trust, batch["fit"]["tsr"], batch["fit"]["zero_offset"], train, f,
                                f"batch {k} bma")
            elif arm in TRUST_ARMS:
                f.need(False, f"batch {k}: trust state cannot be rebuilt")
        checks.close("trust", f"{name} {arm} acquisition fits", f)
    return acq_v


def check_offset_only(recorded_noise, recorded_ll, train: Training, f: Findings,
                      label: str) -> tuple[list, float]:
    sig, ll = offset_only(train.eta32, train.arms)
    f.need(isinstance(recorded_noise, list) and len(recorded_noise) == 2
           and all(close_rel(a, b, RTOL) for a, b in zip(recorded_noise, sig)),
           f"{label}: OffsetOnly noise {recorded_noise} != {sig}")
    f.need(close_rel(recorded_ll, ll, RTOL, offset_only_scale(sig, train.arms)),
           f"{label}: l_OffsetOnly {recorded_ll} != {ll}")
    return sig, ll


def check_bma_state(trust: dict, tsr: dict, zero: dict, train: Training, f: Findings,
                    label: str) -> None:
    ll = trust.get("log_likelihood") or {}
    f.need(ll.get("TSR") == tsr.get("log_likelihood")
           and ll.get("PureRCT") == zero.get("log_likelihood"),
           f"{label}: l_TSR or l_PureRCT differ from the fits' log likelihoods")
    check_offset_only(trust.get("offset_only_noise"), ll.get("OffsetOnly"), train, f, label)
    values = [ll.get("TSR"), ll.get("PureRCT"), ll.get("OffsetOnly")]
    compare_weights(trust.get("weights"), values, f, label)
    if all(finite(v) for v in values):
        f.need(close_rel(trust.get("delta_offset_only"), values[0] - values[2], EXACT,
                         max(abs(values[0]), abs(values[2])))
               and close_rel(trust.get("delta_purerct"), values[0] - values[1], EXACT,
                             max(abs(values[0]), abs(values[1]))),
               f"{label}: delta_offset_only or delta_purerct")


def sealing_active(cfg: dict) -> bool:
    """While V1's temperature commit is empty, adaptive-arm MSEs on M0, M3 and M7 are sealed."""
    return (cfg.get("v1") or {}).get("temperature_commit", "") == ""


def check_finals(cfg, unit, arrays, world, stage1, traj, name, checks, est, vfinal) -> None:
    """Final fits: likelihoods, trust states, delta r, estimators and every MSE. The estimate
    checks of a sealed cell are marked sealed (their details hold its MSEs); trust states are
    open diagnostics."""
    design = cfg["design"]
    finals = unit.get("finals") or []
    keyed = {(x.get("arm"), x.get("budget")): x for x in finals}
    checks.add("estimate", f"{name} one final per arm and budget",
               len(finals) == len(ARMS) * len(design["budgets"])
               and set(keyed) == {(a, b) for a in ARMS for b in design["budgets"]})
    X_eval32 = world.eval_X.astype(np.float32).astype(np.float64)
    for arm in ARMS:
        info = traj.get(arm)
        sealed = sealing_active(cfg) and is_sealed(world.mechanism, [arm], True)
        for budget in design["budgets"]:
            final = keyed.get((arm, budget))
            if final is None or info is None:
                continue
            f, tf = Findings(), Findings()
            estimators = final.get("estimators") or {}
            names = UNIFORM_ESTIMATORS if arm == "uniform" else BASE_ESTIMATORS
            f.need(set(estimators) == set(names), f"estimator names {sorted(estimators)}")
            for e in names:
                est[(arm, budget, e)] = estimators.get(e) or {}
            if len(info["rows"]) < budget:
                f.need(all((estimators.get(e) or {}).get("status") == "failed"
                           and ((estimators.get(e) or {}).get("error") or {}).get("type")
                           == "TrajectoryEnded" for e in names),
                       "an ended trajectory's estimators are not TrajectoryEnded")
                checks.close("estimate", f"{name} {arm}@{budget}", f, sealed)
                continue
            status = {e: (estimators.get(e) or {}).get("status") for e in names}
            f.need(all(s in ("ok", "failed") for s in status.values()), f"statuses {status}")
            if status.get("TSR") != "ok":
                f.need(all(status[e] == "failed" for e in names if e != "PureRCT"),
                       "TSR failed but a dependent estimator is ok")
            if status.get("PureRCT") != "ok":
                f.need(all(status[e] == "failed" for e in names if e.startswith("BMA")),
                       "PureRCT failed but BMA is ok")
            for e in names:
                rec = estimators.get(e) or {}
                if rec.get("status") == "failed":
                    f.need("mse" not in rec and isinstance(rec.get("error"), dict)
                           and f"tau__{arm}__{budget}__{e}" not in arrays.files,
                           f"{e}: failed estimator keeps a score or lacks its error")
            if info["y"] is None:
                f.need(False, "revealed outcomes unavailable")
                checks.close("estimate", f"{name} {arm}@{budget}", f, sealed)
                continue
            train = training_set(world, stage1, info["rows"][:budget], info["arms"][:budget],
                                 info["y"][:budget])
            gps = final_components(arm, budget, estimators, train, arrays, world, f, tf)
            final_trust(arm, budget, estimators, gps, train, arrays, stage1, world, X_eval32,
                        f, tf, vfinal)
            checks.close("estimate", f"{name} {arm}@{budget}", f, sealed)
            checks.close("trust", f"{name} {arm}@{budget} final fits", tf)


def final_components(arm, budget, estimators, train, arrays, world, f, tf) -> dict:
    gps = {}
    for e, target in (("TSR", train.eta32), ("PureRCT", train.y32)):
        rec = estimators.get(e) or {}
        if rec.get("status") != "ok":
            continue
        key = f"tau__{arm}__{budget}__{e}"
        if key not in arrays.files:
            f.need(False, f"{e}: no {key}")
            continue
        tau = arrays[key]
        if not f.need(tau.dtype == np.float32 and tau.shape == world.eval_tau.shape
                      and bool(np.all(np.isfinite(tau))),
                      f"{e}: prediction dtype, shape or finiteness"):
            continue
        f.need(close_rel(rec.get("mse"), mse(tau, world.eval_tau), EXACT),
               f"{e}: mse {rec.get('mse')} != {mse(tau, world.eval_tau)}")
        cmgp = rec.get("cmgp")
        if not isinstance(cmgp, dict) or "ICM0" not in cmgp:
            tf.need(False, f"{e}: cmgp record missing")
            continue
        gp = GP(cmgp, train.X, train.arms, target.astype(np.float64))
        check_cmgp(cmgp, gp, target, budget, tf, f"{e} fit")
        gps[e] = (gp, tau)
    return gps


def final_trust(arm, budget, estimators, gps, train, arrays, stage1, world, X_eval32, f, tf,
                vfinal) -> None:
    tsr = gps.get("TSR")
    forms = [("GaussBeta", "centered")] + ([("GaussBetaRaw", "raw")] if arm == "uniform" else [])
    for e, form in forms:
        rec = estimators.get(e) or {}
        if rec.get("status") != "ok":
            continue
        if tsr is None:
            f.need(False, f"{e}: ok without a usable TSR fit")
            continue
        gp, tau_tsr = tsr
        centered = form == "centered"
        mbar = stage1.mbar if centered else 0.0
        f.need(rec.get("centered") is centered, f"{e}: centered flag")
        if centered:
            f.need(close_rel(rec.get("mbar"), stage1.mbar, EXACT), f"{e}: mbar")
        compare_gauss(rec, gauss_trust(gp, train.m - mbar), gp, tf, e)
        vfinal[(arm, budget, form)] = rec.get("v")
        key = f"delta_r__{arm}__{budget}__{form}"
        dr, scale = delta_r(gp, train.m - mbar, X_eval32, stage1.mu_eval - mbar)
        stored = None
        if key in arrays.files:
            stored = np.asarray(arrays[key], dtype=np.float64)
            f.need(arrays[key].dtype == np.float64 and stored.shape == dr.shape,
                   f"{e}: {key} dtype or shape")
            if gp.conclusive:
                ok, rel = arrays_close(stored, dr, RTOL, scale)
                tf.need(ok, f"{e}: delta r differs from its rebuild (relative {rel:.3g})")
            else:
                tf.outcome(None, f"{e}: delta r (condition number {gp.condition:.3g})")
        else:
            f.need(rec.get("v") == 0, f"{e}: no {key} although v > 0")
        beta, recorded = rec.get("beta_bar"), rec.get("mse")
        if not (finite(beta) and finite(recorded)):
            f.need(False, f"{e}: beta_bar or mse not finite")
            continue
        if rec.get("v") == 0:
            f.need(recorded == (estimators.get("TSR") or {}).get("mse") and beta == 1.0,
                   f"{e}: v = 0 but the estimate is not bitwise TSR's")
            continue
        if stored is not None and stored.shape == dr.shape:
            f.need(close_rel(recorded, mse(tau_tsr.astype(np.float64) + (beta - 1.0) * stored,
                                           world.eval_tau), EXACT),
                   f"{e}: mse does not follow from the stored delta r")
        value = mse(tau_tsr.astype(np.float64) + (beta - 1.0) * dr, world.eval_tau)
        own_r_mse(recorded, value, abs(beta - 1.0) * RTOL * scale, gp, f, e)
    for e, loo in (("BMA", False), ("BMA_LOO", True)):
        rec = estimators.get(e) or {}
        if rec.get("status") != "ok" or (loo and arm != "uniform"):
            continue
        if "TSR" not in gps or "PureRCT" not in gps:
            f.need(False, f"{e}: ok without both components")
            continue
        (g_t, tau_t), (g_p, tau_p) = gps["TSR"], gps["PureRCT"]
        if not loo:
            ll = rec.get("log_likelihood") or {}
            tf.need(ll.get("TSR") == ((estimators.get("TSR") or {}).get("cmgp") or {}).get(
                "log_likelihood") and ll.get("PureRCT") == ((estimators.get("PureRCT") or {}).get(
                    "cmgp") or {}).get("log_likelihood"),
                "BMA: l_TSR or l_PureRCT differ from the final fits'")
            check_offset_only(rec.get("offset_only_noise"), ll.get("OffsetOnly"), train, tf, "BMA")
            values = [ll.get("TSR"), ll.get("PureRCT"), ll.get("OffsetOnly")]
        else:
            loo_rec = rec.get("loo") or {}
            for comp, gp in (("TSR", g_t), ("PureRCT", g_p)):
                if not gp.conclusive:
                    tf.outcome(None, f"BMA_LOO: {comp} (condition number {gp.condition:.3g})")
                    continue
                densities = gp.loo()
                total = float(np.sum(densities))
                tf.need(close_rel(loo_rec.get(comp), total, RTOL, float(np.sum(np.abs(densities)))),
                        f"BMA_LOO: {comp} {loo_rec.get(comp)} != {total}")
            sig, ll_oo = offset_only(train.eta32, train.arms)
            tf.need(close_rel(loo_rec.get("OffsetOnly"), ll_oo, RTOL,
                              offset_only_scale(sig, train.arms)),
                    f"BMA_LOO: OffsetOnly {loo_rec.get('OffsetOnly')} is not its l {ll_oo}")
            values = [loo_rec.get("TSR"), loo_rec.get("PureRCT"), loo_rec.get("OffsetOnly")]
        compare_weights(rec.get("weights"), values, tf, e)
        weights = rec.get("weights")
        if (isinstance(weights, list) and len(weights) == 3 and all(finite(w) for w in weights)
                and stage1.tau_eval is not None):
            combined = np.zeros(len(world.eval_tau))
            for w, tau in zip(weights, (tau_t, tau_p, stage1.tau_eval)):
                combined = combined + w * np.asarray(tau).astype(np.float64)
            f.need(close_rel(rec.get("mse"), mse(combined, world.eval_tau), EXACT),
                   f"{e}: mse {rec.get('mse')} != {mse(combined, world.eval_tau)}")


def own_r_mse(recorded, value, bound: float, gp: GP, f: Findings, label: str) -> None:
    """The Gaussian beta MSE recomputed from the checker's own delta r: its allowance propagates
    a delta r agreement at relative 1e-8, which an ill-conditioned A cannot give, so the
    comparison is inconclusive above condition number 1e6, like delta r itself."""
    allowed = EXACT * value + 2.0 * math.sqrt(value) * bound + bound ** 2
    ok = close_abs(recorded, value, allowed)
    if not gp.conclusive:
        if not ok:
            f.outcome(None, f"{label}: mse from the rebuilt delta r (condition number "
                            f"{gp.condition:.3g})")
        return
    f.need(ok, f"{label}: mse {recorded} != {value} (own r)")


def arm_blocks(arm, batch, fits, train, Xc, X_ref, m_c, m_ref, stage1, f, k) -> Blocks | None:
    if arm == "rdesign_zero_offset":
        return gp_blocks(fits["zero_offset"], Xc, X_ref)
    tsr = shift_means(gp_blocks(fits["tsr"], Xc, X_ref), m_c, m_ref)
    if arm == "rdesign":
        return tsr
    trust = batch.get("trust") or {}
    if arm == "rdesign_trust_gauss":
        if not (finite(trust.get("var_beta")) and finite(trust.get("beta_bar"))):
            f.need(False, f"batch {k}: trust state not finite")
            return None
        return gauss_blocks(tsr, fits["tsr"], train.m - stage1.mbar, m_c - stage1.mbar,
                            m_ref - stage1.mbar, trust["var_beta"], trust["beta_bar"])
    weights, noise = trust.get("weights"), trust.get("offset_only_noise")
    if not (isinstance(weights, list) and len(weights) == 3
            and isinstance(noise, list) and len(noise) == 2):
        f.need(False, f"batch {k}: BMA weights or noise missing")
        return None
    zero = gp_blocks(fits["zero_offset"], Xc, X_ref)
    return mixture_blocks([tsr, zero, offset_blocks(m_c, m_ref, noise)], weights)


def check_scores_subset(cfg, world, stage1, traj, keep, name, mech_index, checks) -> None:
    """Rebuild each adaptive arm's acquisition covariance at every batch for 8 candidates from
    stream 13 and the full reference, and recompute their per-arm scores (relative 1e-8).
    Every model sees the float32-rounded covariates (protocol, Code and environment)."""
    seed_offset = world.seed - cfg["seeds"]["main_start"]
    X_ref = world.reference_X.astype(np.float32).astype(np.float64)
    m_ref = stage1.mu_reference.T
    for arm in ADAPTIVE:
        info = traj.get(arm)
        if info is None:
            continue
        f = Findings()
        for batch, mine in zip(info["batches"], info["derived"]):
            k = batch.get("k")
            if not mine.get("ok") or (arm, k) not in keep:
                continue
            train, fits = keep[(arm, k)]
            if set(fits) != set(FIT_KEYS[arm]):
                continue
            rng = generator(world.seed, cfg["streams"]["checker_candidates"], mech_index,
                            seed_offset, ARMS.index(arm), k)
            n_pick = min(SUBSET_CANDIDATES, len(mine["candidates"]))
            positions = np.sort(rng.choice(len(mine["candidates"]), size=n_pick, replace=False))
            rows = mine["candidates"][positions]
            Xc = world.pool_X[rows].astype(np.float64)
            m_c = stage1.m_pool_both(rows)
            stored = np.column_stack([mine["s0"][positions], mine["s1"][positions]])
            blocks = arm_blocks(arm, batch, fits, train, Xc, X_ref, m_c, m_ref, stage1, f, k)
            if blocks is None:
                continue
            scores, invalid = closed_form_scores(blocks.var_y, blocks.cov_y_tau,
                                                 blocks.var_tau)
            error, magnitude = array_error(stored, scores)
            recorded_invalid = (batch.get("summary") or {}).get("invalid_log_terms")
            if isinstance(recorded_invalid, list) and len(recorded_invalid) == 2:
                f.need(all(isinstance(r, int) and r >= int(i)
                           for r, i in zip(recorded_invalid, invalid)),
                       f"batch {k}: invalid_log_terms {recorded_invalid} below the subset's "
                       f"{invalid.tolist()}")
            if error <= RTOL * magnitude:
                continue
            detail = (f"batch {k}: per-arm scores of {n_pick} stream-13 candidates differ from "
                      f"the rebuilt covariance on the float32 reference (relative "
                      f"{error / max(magnitude, 1e-300):.3g})")
            if mine["flat"]:
                f.outcome(None, detail + "; flat batch")
            elif not all(gp.conclusive for gp in fits.values()):
                f.outcome(None, detail + "; condition number")
            elif error <= SCORE_ROUNDING_FLOOR:
                f.outcome(None, detail + "; within the closed form's rounding floor")
            else:
                f.need(False, detail)
        checks.close("score", f"{name} {arm}", f)


def bias_rows(cfg, world: World, stage1: Stage1, traj: dict) -> dict:
    """Bias-region shares per arm and batch (docs/RDESIGN_TRUST_RECORDS.md, bias_regions.csv)."""
    design = cfg["design"]
    pilot, size = design["pilot"], design["batch"]
    rest = np.setdiff1d(np.arange(design["n_pool"]), world.order[:pilot])
    e = np.abs(np.vstack([stage1.mu_pool[0][rest].astype(np.float64),
                          stage1.mu_pool[1][rest].astype(np.float64)]) - world.mu_nf[:, rest])
    n_rest = len(rest)
    flat_mask = np.zeros(2 * n_rest, dtype=bool)
    flat_mask[np.argsort(-e.reshape(-1), kind="stable")[: (2 * n_rest) // 4]] = True
    pooled = flat_mask.reshape(2, n_rest)
    per_arm = np.zeros((2, n_rest), dtype=bool)
    for a in (0, 1):
        per_arm[a, np.argsort(-e[a], kind="stable")[: n_rest // 4]] = True
    where = -np.ones(design["n_pool"], dtype=np.int64)
    where[rest] = np.arange(n_rest)
    out = {}
    for arm, info in traj.items():
        rows, arms = info["rows"], info["arms"]
        for k in range(1, (len(rows) - pilot) // size + 1):
            start = pilot + size * (k - 1)
            b_rows, b_arms = rows[start:start + size], arms[start:start + size]
            if len(b_rows) < size or np.any((b_rows < 0) | (b_rows >= design["n_pool"])):
                continue
            idx = where[b_rows]
            if np.any(idx < 0):
                continue
            r_idx = where[np.setdiff1d(rest, rows[:start])]
            pi = float(np.mean(b_arms))
            q = [float(np.mean(pooled[a, r_idx])) for a in (0, 1)]
            row = {"n_bought": int(len(b_rows)),
                   "pooled_share": float(np.mean(pooled[b_arms, idx])),
                   "pooled_benchmark": (1.0 - pi) * q[0] + pi * q[1]}
            for a in (0, 1):
                sel = b_arms == a
                row[f"arm{a}_share"] = float(np.mean(per_arm[a, idx[sel]])) if sel.any() else None
            row["m3_region_share"] = (float(np.mean(world.region[b_rows] > 0.5))
                                      if world.mechanism == "M3" and world.region is not None
                                      else None)
            out[(arm, k)] = row
    return out


def check_unit(cfg, run, mechanism, mech_index, seed, icm, checks, store) -> dict | None:
    m = mechanism["id"]
    name = f"{m}:{seed}"
    jpath = run / "units" / m / f"seed-{seed}.json"
    npath = jpath.with_suffix(".npz")
    if not checks.add("seeds", f"unit present {name}", jpath.exists() and npath.exists()):
        return None
    unit = json.loads(jpath.read_text())
    arrays = np.load(npath)
    checks.add("data", f"header {name}", unit.get("schema") == UNIT_SCHEMA
               and unit.get("status") == "complete" and unit.get("smoke") is False
               and unit.get("mechanism") == m and unit.get("seed") == seed)
    world = make_world(cfg, mechanism, seed, icm)
    stage1 = stage1_from(arrays)
    f = Findings()
    check_data(cfg, unit, arrays, world, stage1, f)
    checks.close("data", f"{name} regenerated", f)
    traj = check_trajectories(cfg, unit, arrays, world, name, checks)
    keep: dict = {}
    acq_v = check_acquisition_trust(cfg, world, stage1, traj, name, checks, keep)
    est, vfinal = {}, {}
    check_finals(cfg, unit, arrays, world, stage1, traj, name, checks, est, vfinal)
    if seed in cfg["seeds"]["checker_score_seeds"]:
        check_scores_subset(cfg, world, stage1, traj, keep, name, mech_index, checks)
    flags = {(arm, d["k"]): (d["flat"], d["exact_tie"], d["single_arm"])
             for arm, info in traj.items() for d in info["derived"] if d.get("ok")}
    result = {"identity": unit.get("identity") or {}, "estimators": est, "vfinal": vfinal,
              "acq_v": acq_v, "flags": flags, "bias": bias_rows(cfg, world, stage1, traj),
              "pureobs": (mse(stage1.tau_eval, world.eval_tau) if stage1.tau_eval is not None
                          else None),
              "tabpfn": ((unit.get("diagnostics") or {}).get("tabpfn") or {})}
    store[(m, seed)] = result
    return result


# ----------------------------------------------------------------------------
# binding, smoke gate and seeds
# ----------------------------------------------------------------------------

def accepted_config_hash(config_bytes: bytes, commit: str) -> str | None:
    """The config hash a record may carry (docs/RDESIGN_TRUST_RECORDS.md, Config binding): the
    SHA-256 of the config file while [v1] temperature_commit is empty; once it holds a commit,
    that of the text with exactly one substitution of temperature_commit = "<commit>" by
    temperature_commit = "". None when the config does not hold that literal (refused)."""
    if not commit:
        return hashlib.sha256(config_bytes).hexdigest()
    needle = f'temperature_commit = "{commit}"'.encode()
    if needle not in config_bytes:
        return None
    return hashlib.sha256(config_bytes.replace(needle, b'temperature_commit = ""', 1)).hexdigest()


def check_identity(cfg, config_path: Path, identities: dict, code_id, upstream, tar,
                   checks: Checks) -> None:
    """One config, the eight scripts and one code id in every record; the pins, the checkpoint
    and CUDA."""
    if not checks.add("binding", "records carry an identity", bool(identities)):
        return
    wanted_keys = ("harness", "code_id", "upstream", "tabpfn_cache", "versions", "device")
    bare = {label: [k for k in wanted_keys if not isinstance(ident, dict) or k not in ident]
            for label, ident in identities.items()}
    bare = {label: keys for label, keys in bare.items() if keys}
    checks.add("binding", "every record's identity holds harness, code_id, upstream, "
                          "tabpfn_cache, versions and device", not bare,
               dict(list(bare.items())[:12]) or None)
    identities = {label: ident if isinstance(ident, dict) else {}
                  for label, ident in identities.items()}
    codes = {str(ident.get("code_id")) for ident in identities.values()}
    checks.add("binding", "one code id in every record", len(codes) == 1, sorted(codes))
    recorded = next(iter(identities.values())).get("code_id")
    checks.add("binding", "code id is a full commit SHA",
               isinstance(recorded, str) and re.fullmatch(r"[0-9a-f]{40}", recorded) is not None,
               recorded)
    checks.add("binding", "code id equals the analyzed snapshot", recorded == code_id,
               {"recorded": recorded, "given": code_id})
    harnesses = {label: ident.get("harness") if isinstance(ident.get("harness"), dict) else {}
                 for label, ident in identities.items()}
    commit = (cfg.get("v1") or {}).get("temperature_commit", "")
    accepted = accepted_config_hash(Path(config_path).read_bytes(), commit)
    configs = {str(harness.get("config")) for harness in harnesses.values()}
    checks.add("binding", "config equals the run's in every record (temperature commit emptied "
                          "by one substitution)", accepted is not None and configs == {accepted},
               {"recorded": sorted(configs),
                "accepted": accepted or f'refused: no temperature_commit = "{commit}" in it'})
    wanted = {"config", *REQUIRED_SCRIPTS}
    wrong = {label: {"missing": sorted(wanted - set(map(str, harness))),
                     "extra": sorted(set(map(str, harness)) - wanted)}
             for label, harness in harnesses.items() if set(map(str, harness)) != wanted}
    checks.add("binding", "every record binds the config and the eight scripts, by name",
               not wrong, dict(list(wrong.items())[:12]) or None)
    for script in REQUIRED_SCRIPTS:
        values = {str(harness.get(script)) for harness in harnesses.values()}
        path = HERE / script
        checks.add("binding", f"{script} equals the analyzed snapshot's in every record",
                   path.exists() and values == {pins.sha256_file(path)}, sorted(values))
    checks.add("binding", "config pins equal rdesign_upstream's",
               cfg["upstream"]["commit"] == pins.COMMIT
               and cfg["upstream"]["archive_sha256"] == pins.TAR_SHA256
               and cfg["tabpfn"]["checkpoint_sha256"] == pins.CHECKPOINT_SHA256)
    f_up, f_dev = Findings(), Findings()
    versions = set()
    for label, ident in identities.items():
        up = ident.get("upstream") or {}
        f_up.need(up.get("commit") == pins.COMMIT and up.get("files") == pins.SOURCE_SHA256
                  and up.get("tar_sha256") == pins.TAR_SHA256, f"{label}: upstream pins")
        cache, vers, device = ident.get("tabpfn_cache"), ident.get("versions"), ident.get("device")
        f_dev.need((cache or {}).get("sha256") == pins.CHECKPOINT_SHA256,
                   f"{label}: checkpoint sha256")
        f_dev.need((vers or {}).get("tabpfn") == cfg["tabpfn"]["package"],
                   f"{label}: tabpfn version")
        versions.add(json.dumps(vers, sort_keys=True))
        f_dev.need((device or {}).get("cuda_available") is True, f"{label}: no CUDA")
    checks.close("binding", "upstream pins in every record", f_up)
    checks.close("binding", "checkpoint, TabPFN version and CUDA in every record", f_dev)
    checks.add("binding", "one package set in every record", len(versions) == 1)
    checks.add("binding", "V1 temperature commit is empty or a full commit SHA",
               commit == "" or re.fullmatch(r"[0-9a-f]{40}", str(commit)) is not None, commit)
    try:
        pins.verify_source(Path(upstream), Path(tar))
        checks.add("binding", "upstream tree and archive equal the pins", True)
    except Exception as exc:
        checks.add("binding", "upstream tree and archive equal the pins", False, str(exc))


@dataclass
class Smoke:
    """The smoke records as the seed decision reads them: each mechanism's unit seconds, the
    gate's failures in its order, and what keeps the decision from being re-derived (a missing
    record, or a record that misses a trajectory, a final or an estimator)."""
    seconds: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    incomplete: list = field(default_factory=list)
    identities: dict = field(default_factory=dict)


def seconds_or_null(value) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)
                             and math.isfinite(value) and value >= 0)


def error_record(value) -> bool:
    return isinstance(value, dict) and set(value) <= ERROR_KEYS and "type" in value


def smoke_layout_problems(unit: dict) -> list[str]:
    """What a smoke record holds beyond the main record's fields with status and timing only
    (docs/RDESIGN_TRUST_RECORDS.md, Smoke unit JSON: "No metric, trust state or array is
    written"): its top-level fields are the main record's, `data` holds only the documented
    fields (eval_tau_sha256 null), `diagnostics` only the documented timings, memory and TabPFN
    record, and `timing` only unit_seconds."""
    problems = []
    if set(unit) != UNIT_KEYS:
        problems.append(f"top-level fields: extra {sorted(set(unit) - UNIT_KEYS)}, missing "
                        f"{sorted(UNIT_KEYS - set(unit))}")
    data = unit.get("data")
    if not (isinstance(data, dict) and set(data) <= DATA_KEYS and "eval_tau_sha256" in data):
        problems.append("data holds fields outside the main record's, or no null "
                        "eval_tau_sha256")
    diagnostics = unit.get("diagnostics")
    arm_seconds = diagnostics.get("arm_seconds") if isinstance(diagnostics, dict) else None
    if not (isinstance(diagnostics, dict) and set(diagnostics) <= DIAGNOSTIC_KEYS
            and all(seconds_or_null(diagnostics.get(k)) for k in
                    ("stage1_seconds", "shared_pilot_seconds", "max_gpu_memory_bytes"))
            and (arm_seconds is None or (isinstance(arm_seconds, dict)
                                         and set(arm_seconds) <= set(ARMS)
                                         and all(map(seconds_or_null, arm_seconds.values()))))
            and isinstance(diagnostics.get("tabpfn", {}), dict)):
        problems.append("diagnostics hold more than the documented timings, memory and TabPFN "
                        "record")
    timing = unit.get("timing")
    if not (isinstance(timing, dict) and set(timing) == {"unit_seconds"}):
        problems.append("timing holds more than unit_seconds")
    return problems


def check_smoke(cfg, run: Path, worlds: dict, checks: Checks) -> Smoke:
    """Smoke records: status and timing only (smoke_layout_problems; each trajectory, final and
    estimator keeps only its documented fields). The gate's failures, mechanism by mechanism in
    config order (docs/RDESIGN_TRUST_RECORDS.md, Seed decision): <m>:<arm>:trajectory for each
    trajectory not complete, then <m>:<arm>@<budget>:<estimator> for each estimator not ok,
    both in the smoke record's order."""
    design = cfg["design"]
    smoke_seed = cfg["seeds"]["smoke"]
    full = design["pilot"] + design["batch"] * design["n_batches"]
    wanted = [(arm, budget) for arm in ARMS for budget in design["budgets"]]
    out = Smoke()
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        path = run / "smoke" / "units" / m / f"seed-{smoke_seed}.json"
        if not checks.add("smoke", f"record present {m}", path.exists()):
            out.missing.append(m)
            continue
        unit = json.loads(path.read_text())
        if not isinstance(unit, dict):
            unit = {}
        out.identities[f"smoke {m}"] = unit.get("identity") or {}
        timing = unit.get("timing") if isinstance(unit.get("timing"), dict) else {}
        out.seconds[m] = timing.get("unit_seconds")
        f = Findings()
        f.need(unit.get("schema") == UNIT_SCHEMA and unit.get("smoke") is True
               and unit.get("status") == "complete" and unit.get("mechanism") == m
               and unit.get("seed") == smoke_seed, "header")
        f.need(finite(out.seconds[m]), "unit_seconds not finite")
        f.need(not path.with_suffix(".npz").exists() and unit.get("mbar") is None,
               "a smoke record holds arrays or mbar")
        for problem in smoke_layout_problems(unit):
            f.need(False, problem)
        trajectories = unit.get("trajectories") if isinstance(unit.get("trajectories"), dict) \
            else {}
        f.need(set(trajectories) == set(ARMS), f"trajectories {sorted(trajectories)} are not the "
                                                "five arms")
        for arm, traj in trajectories.items():
            if arm not in ARMS:
                continue
            if not isinstance(traj, dict):
                f.need(False, f"{arm}: trajectory is not a record")
                out.incomplete.append(f"{m}:{arm}")
                continue
            failed = traj.get("status") != "complete"
            allowed = SMOKE_TRAJECTORY_KEYS | (SMOKE_FAILURE_KEYS if failed else frozenset())
            f.need(SMOKE_TRAJECTORY_KEYS <= set(traj) <= allowed
                   and traj.get("status") in ("complete", "failed")
                   and ("error" not in traj or error_record(traj["error"])),
                   f"{arm}: trajectory fields are not status, charges and n_batches "
                   "(with failed_before_batch and error only when failed)")
            if traj.get("status") == "complete":
                f.need(traj.get("charges") == full and traj.get("n_batches")
                       == (0 if arm == "uniform" else design["n_batches"]),
                       f"{arm}: charges or batch count")
            else:
                out.failures.append(f"{m}:{arm}:trajectory")
        out.incomplete += [f"{m}:{arm}" for arm in ARMS if arm not in trajectories]
        for problem in pilot_failure_problems(trajectories):
            f.need(False, problem)
        finals = unit.get("finals") if isinstance(unit.get("finals"), list) else []
        cells = collections.Counter((x.get("arm"), x.get("budget")) for x in finals
                                    if isinstance(x, dict))
        f.need(len(finals) == len(wanted) and set(cells) == set(wanted)
               and all(count == 1 for count in cells.values()),
               "smoke finals are not exactly one per arm and budget")
        out.incomplete += [f"{m}:{arm}@{budget}" for arm, budget in wanted
                           if (arm, budget) not in cells]
        estimator_failures, seen = [], set()
        f.need(all(isinstance(x, dict) and set(x) == FINAL_KEYS for x in finals),
               "a smoke final holds other fields than arm, budget and estimators")
        for final in finals:
            cell = (final.get("arm"), final.get("budget")) if isinstance(final, dict) else None
            if cell not in set(wanted) or cell in seen:
                continue
            seen.add(cell)
            estimators = final.get("estimators") if isinstance(final.get("estimators"), dict) \
                else {}
            names = UNIFORM_ESTIMATORS if cell[0] == "uniform" else BASE_ESTIMATORS
            f.need(set(estimators) == set(names),
                   f"{cell[0]}@{cell[1]}: estimators {sorted(estimators)} are not the arm's")
            for e, rec in estimators.items():
                if e not in names:
                    continue
                if not isinstance(rec, dict):
                    f.need(False, f"{cell[0]}@{cell[1]} {e}: no estimator record")
                    out.incomplete.append(f"{m}:{cell[0]}@{cell[1]}:{e}")
                    continue
                ok = rec.get("status") == "ok"
                f.need(set(rec) <= SMOKE_ESTIMATOR_KEYS - ({"error"} if ok else set())
                       and rec.get("status") in ("ok", "failed")
                       and seconds_or_null(rec.get("fit_seconds"))
                       and seconds_or_null(rec.get("predict_seconds"))
                       and (ok or error_record(rec.get("error"))),
                       f"{cell[0]}@{cell[1]} {e}: keeps other fields than status, timing and "
                       "an error (only when failed)")
                if rec.get("status") != "ok":
                    estimator_failures.append(f"{m}:{cell[0]}@{cell[1]}:{e}")
            out.incomplete += [f"{m}:{cell[0]}@{cell[1]}:{e}" for e in names
                               if e not in estimators]
        out.failures += estimator_failures
        if m in worlds:
            check_data(cfg, unit, None, worlds[m], None, f, smoke=True)
        checks.close("smoke", f"record {m} holds status and timing only", f)
    return out


def check_seeds(cfg, run: Path, smoke: Smoke, admission_recorded,
                checks: Checks) -> list[int] | None:
    """Re-derive the seed decision (docs/RDESIGN_TRUST_RECORDS.md, Seed decision): incomplete
    when a smoke record or the admission record is missing (nothing is written); blocked, with
    the exact smoke_failures list, when admission failed or a smoke trajectory or estimator
    failed; otherwise the seed-count rule, written once."""
    seeds_cfg = cfg["seeds"]
    decision_path = run / "seed_decision.json"
    blocked_path = run / "smoke" / "gate_blocked.json"
    start = seeds_cfg["main_start"]
    full = list(range(start, start + seeds_cfg["main_count"]))
    checks.add("seeds", "seeds avoid 70000-99999, Stage 0's and the smoke seed",
               all(not 70000 <= s < 100000 and not 61000 <= s <= 61999 for s in full)
               and seeds_cfg["smoke"] not in full)
    missing = list(smoke.missing) + ([] if admission_recorded in ("pass", "fail")
                                     else ["admission"])
    if missing or smoke.incomplete:
        checks.add("seeds", "smoke and admission records complete before the decision", False,
                   {"missing": missing, "incomplete": smoke.incomplete[:20]})
        return None
    failures = smoke.failures + (["admission:fail"] if admission_recorded == "fail" else [])
    values = [smoke.seconds.get(m["id"]) for m in cfg["mechanisms"]]

    def same_seconds(recorded) -> bool:
        # the record page names smoke_unit_seconds without fixing its shape
        return recorded == smoke.seconds if isinstance(recorded, dict) else recorded == values

    if failures:
        checks.add("seeds", "the gate blocks: gate_blocked.json and no seed decision",
                   blocked_path.exists() and not decision_path.exists(), {"failures": failures})
        if blocked_path.exists():
            record = json.loads(blocked_path.read_text())
            problems = []
            if record.get("status") != "blocked":
                problems.append(f"status {record.get('status')!r}")
            if record.get("smoke_failures") != failures:
                problems.append({"smoke_failures": record.get("smoke_failures"),
                                 "re_derived": failures})
            if not same_seconds(record.get("smoke_unit_seconds")):
                problems.append("smoke_unit_seconds differ from the smoke records' unit seconds")
            checks.add("seeds", "gate_blocked.json re-derived (status, smoke_failures in order, "
                                "seconds)", not problems, problems or None)
        checks.add("seeds", "no main unit after a blocked gate",
                   not any((run / "units").glob("*/seed-*.json")))
        return None
    checks.add("seeds", "the gate passes: one seed decision and no block record",
               decision_path.exists() and not blocked_path.exists())
    if not decision_path.exists():
        return None
    mean = float(np.mean(values)) if all(finite(v) for v in values) else None
    expected = (full if mean is not None and mean <= seeds_cfg["max_mean_smoke_mechanism_seconds"]
                else full[: seeds_cfg["fallback_count"]])
    decision = json.loads(decision_path.read_text())
    recorded = decision.get("smoke_unit_seconds")
    checks.add("seeds", "seed decision follows the smoke timing rule",
               decision.get("status") == "decided" and decision.get("seeds") == expected
               and same_seconds(recorded)
               and close_rel(decision.get("mean_smoke_unit_seconds"), mean, EXACT)
               and bool(decision.get("rule")),
               {"expected": f"{expected[0]}..{expected[-1]} ({len(expected)})",
                "mean": mean, "recorded_mean": decision.get("mean_smoke_unit_seconds")})
    return expected


def check_unit_set(cfg, run: Path, seeds: list[int], checks: Checks) -> set:
    allowed = {(m["id"], s) for m in cfg["mechanisms"] for s in seeds}
    found = set()
    for path in (run / "units").glob("*/seed-*.json"):
        match = re.fullmatch(r"seed-(\d+)\.json", path.name)
        if match:
            found.add((path.parent.name, int(match.group(1))))
    checks.add("seeds", "main records use exactly the decided seed set", found == allowed,
               {"extra": sorted(found - allowed)[:20], "missing": sorted(allowed - found)[:20]})
    return found


# ----------------------------------------------------------------------------
# admission and L1
# ----------------------------------------------------------------------------

def bitwise(a, b) -> bool:
    """Same dtype, shape and bytes."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def is_digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def raised(record) -> bool:
    return isinstance(record, dict) and "error" in record


def recorded_float(value) -> float | None:
    """A recorded number as a float. JSON holds no inf or nan, so null (a non-finite value)
    reads as infinite; anything that is not a number gives None."""
    if value is None:
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def same_value(recorded, mine: float, rtol: float = EXACT, atol: float = 0.0) -> bool:
    """A recorded number re-derived by the same formula from stored values (inf matches inf)."""
    value = recorded_float(recorded)
    if value is None or math.isnan(value) or math.isnan(mine):
        return False
    if math.isinf(value) or math.isinf(mine):
        return value == mine
    return abs(value - mine) <= max(rtol * max(abs(value), abs(mine)), atol)


def joint_relative_error(pairs) -> float:
    """max |a - b| / max |b| over the arrays compared together, b being the independent or
    reference value (docs/RDESIGN_TRUST_RECORDS.md, Point); inf when a shape differs or a value
    is not finite."""
    if any(np.shape(a) != np.shape(b) for a, b in pairs):
        return math.inf
    a = np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x, _ in pairs])
    b = np.concatenate([np.asarray(y, dtype=np.float64).ravel() for _, y in pairs])
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return math.inf
    if a.size == 0:
        return 0.0
    diff, top = float(np.max(np.abs(a - b))), float(np.max(np.abs(b)))
    if top == 0.0:
        return 0.0 if diff == 0.0 else math.inf
    return diff / top


def relative_error(a, b) -> float:
    return joint_relative_error([(a, b)])


def largest(*arrays) -> float:
    values = [float(np.max(np.abs(np.asarray(x, dtype=np.float64)))) for x in arrays
              if np.size(x)]
    return max(values) if values else 0.0


@dataclass
class Rederived:
    """One admission check re-derived: the pass that follows from its parts once each part
    agrees with the checker's recomputation (None when the checker cannot decide it, a
    borderline result) and its conditioning label (G1, G2 and B1: any part inconclusive)."""
    verdict: bool | None
    inconclusive: bool = False


@dataclass
class AdmissionFit:
    """One Fit record rebuilt on the regenerated uniform trajectory."""
    n: int
    record: dict
    train: Training
    tsr: GP                # the TSR residual fit on eta
    zero: GP               # the zero-offset CMGP on y
    stage1: Stage1
    cand: np.ndarray       # the candidate rows, ascending (n<n>_cand_rows)
    gpy: np.ndarray        # GPy's training order: control rows, then treated rows
    amp: dict = field(default_factory=dict)      # kernel_amplification of each training matrix
    models: dict = field(default_factory=dict)   # rebuilt acquisition models (model_scores)


def point_of(n: int) -> int:
    """The full point a fit belongs to: itself, or the point whose later fit it is."""
    return next(p for p in POINTS if n == p or n in LATER_FITS[p])


@dataclass
class Ties:
    """Stored arrays and records that must be the model they name: scores, O1 blocks, digests
    and later fits' log likelihoods against the checker's rebuild. A mismatch is kept with its
    point and resolved once the point's items are re-derived (resolve_ties)."""
    items: list = field(default_factory=list)

    def add(self, point: int, verdict, message: str) -> None:
        if verdict is not True:
            self.items.append((point, verdict, message))


def resolve_ties(ties: Ties, expected_checks: dict, f: Findings) -> None:
    """A borderline tie is listed. A mismatch fails the checker, unless the record already fails
    an item at the same point: a harness whose GP, mixture or closed form disagrees with the
    checker's also fails B1, G1, B0, B2 or O1 there, and a failed admission is a result, not a
    checker failure. The checker cannot tell which recorded failure caused the mismatch, so it
    is then listed under not_re_derived with those failures named."""
    for point, verdict, message in ties.items:
        failing = sorted(k for k, v in expected_checks.items()
                         if v is False and k.endswith(f"@{point}"))
        if verdict is None:
            f.outcome(None, f"{message} (within the rebuild's rounding)")
        elif failing:
            f.not_re_derived(f"{message}; point {point} already fails on {failing}, so the "
                             "mismatch is taken as part of that recorded failure")
        else:
            f.need(False, message)


def condition_tolerance(kappa: float, amplification: float = 1.0) -> float:
    """The relative difference allowed between two float64 condition numbers of one training
    matrix built by two codes: CONDITION_RTOL, or c*kappa*eps*(1 + s^2) when larger (the
    smallest eigenvalue moves by the matrices' rounding, which GPy's and Stage 0's kernel
    formula amplifies by 1 + s^2; kernel_amplification)."""
    return max(CONDITION_RTOL, NOISE_FACTOR * max(kappa, 1.0) * EPS * amplification)


def conditions_agree(a: float, b: float, amplification: float = 1.0) -> bool:
    """Two condition numbers of one matrix computed two ways: within condition_tolerance of the
    larger, or both beyond what float64 resolves."""
    if a >= CONDITION_HUGE and b >= CONDITION_HUGE:
        return True
    if not (math.isfinite(a) and math.isfinite(b)) or min(a, b) <= 0:
        return False
    top = max(a, b)
    return abs(a - b) <= condition_tolerance(top, amplification) * top


def condition_label(part: dict, kappa: float, f: Findings, label: str,
                    key: str = "condition_number", amplification: float = 1.0) -> bool:
    """The conditioning label of one part of G1, G2, B1 or B2 (docs/RDESIGN_TRUST_RECORDS.md,
    Conditioning): inconclusive exactly when the condition number of the training matrix the
    recomputation factors exceeds condition_limit (1e6). The label is the one the checker's own
    `kappa` gives ("It re-derives every conditioning label from its own condition numbers").
    The recorded number (null reads as infinite) must agree with `kappa` within
    condition_tolerance, and the recorded label must follow from it. Only when `kappa` lies
    within that tolerance of 1e6 itself can float64 not decide the label; there the recorded
    label stands. Returns the label used."""
    flag = part.get("inconclusive")
    f.need(isinstance(flag, bool), f"{label}: no boolean inconclusive label")
    recorded = recorded_float(part[key]) if key in part else None
    if not f.need(recorded is not None and not math.isnan(recorded) and recorded > 0,
                  f"{label}: {key} {part.get(key)!r} is not a positive number"):
        recorded = None
    if isinstance(flag, bool) and recorded is not None:
        f.need(flag == (recorded > CONDITION_LIMIT),
               f"{label}: labelled {'inconclusive' if flag else 'conclusive'} at its own "
               f"{key} {recorded:.9g}")
    if recorded is not None:
        f.need(conditions_agree(recorded, kappa, amplification),
               f"{label}: recorded {key} {recorded:.9g}, rebuilt {kappa:.9g}")
    at_limit = abs(kappa - CONDITION_LIMIT) <= (condition_tolerance(CONDITION_LIMIT, amplification)
                                                * CONDITION_LIMIT)
    if isinstance(flag, bool) and at_limit:
        return flag
    mine = kappa > CONDITION_LIMIT
    f.need(flag is mine, f"{label}: labelled {'inconclusive' if flag else 'conclusive'}, but the "
                         f"rebuilt matrix has condition number {kappa:.9g}")
    return mine


def compare_part(recorded, verdict: bool | None, f: Findings, label: str) -> None:
    """A recorded pass against the checker's own verdict (None: borderline, listed)."""
    if verdict is None:
        f.outcome(None, f"{label}: re-derivation borderline (recorded pass {recorded})")
    else:
        f.need(recorded is verdict, f"{label}: recorded pass {recorded}, re-derived {verdict}")


def part_error(recorded, pairs, rtol: float, kappa, scale: float, f: Findings, label: str,
               agree: bool = True) -> bool | None:
    """One recorded relative error of stored arrays against the checker's own independent
    values. The error is re-derived over the pairs together; the recorded one must equal it
    within the recomputation's noise c*kappa*eps*scale (relative to the largest independent
    value) or AGREEMENT of the tolerance; the checker's verdict error <= rtol is borderline
    only within that noise. Returns that verdict."""
    if any(s is None for s, _ in pairs):
        f.need(False, f"{label}: stored array missing")
        return False
    error = joint_relative_error(pairs)
    top = largest(*(m for _, m in pairs))
    noise = recompute_slack(kappa, max(scale, top)) / top if top > 0 else 0.0
    if agree:
        value = recorded_float(recorded)
        ok = value is not None and not math.isnan(value) and (
            value == error or abs(value - error) <= noise + AGREEMENT * rtol + 4.0 * EPS * error)
        f.need(ok, f"{label}: recorded {recorded!r}, re-derived {error!r}")
    return threshold(error, rtol, noise)


def compare_v(recorded, mine: dict, f: Findings, label: str) -> None:
    """A recorded v-hat against the checker's at the propagated absolute tolerance
    1e-8 (4b^2 + 3c)/c^2; a differing activation within |z^2 - 1| < 1e-6 is inconclusive
    (protocol, Checks: Trust state)."""
    value = recorded_float(recorded)
    if not f.need(value is not None and math.isfinite(value) and value >= 0,
                  f"{label}: v-hat {recorded!r} is not a non-negative number"):
        return
    if not mine["valid"]:
        f.need(value == 0.0, f"{label}: v-hat {value!r}, but c is not positive in the rebuild")
        return
    if (value > 0) != (mine["v"] > 0):
        band = abs(mine["z2"] - 1.0) < ACTIVATION_BAND
        f.outcome(None if band else False,
                  f"{label}: activation differs (recorded v-hat {value!r}, rebuilt "
                  f"{mine['v']!r}, z2 {mine['z2']!r})")
        return
    b, c = mine["b"], mine["c"]
    tol = RTOL * (4.0 * b * b + 3.0 * c) / (c * c)
    f.need(abs(value - mine["v"]) <= tol, f"{label}: v-hat {value!r}, rebuilt {mine['v']!r}")


def used_parameters(cmgp) -> list | None:
    """The CMGP parameters that enter the likelihood, in the record page's order: for ICM0 then
    ICM1, rbf_variance, the lengthscales, W row by row, kappa; then the two noise variances."""
    if not isinstance(cmgp, dict):
        return None
    try:
        out = []
        for q in (0, 1):
            part = cmgp[f"ICM{q}"]
            out.append(float(part["rbf_variance"]))
            out += [float(x) for x in np.asarray(part["rbf_lengthscale"], dtype=float).ravel()]
            for row in part["W"][:2]:
                out += [float(x) for x in row]
            out += [float(x) for x in part["kappa"]]
        out += [float(x) for x in cmgp["noise_variance"]]
        return out
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def joint_inputs(Xc, Xr) -> tuple[np.ndarray, np.ndarray]:
    """Inputs and arms of the joint layout [candidate Y0, reference Y0, candidate Y1,
    reference Y1] (docs/RDESIGN_TRUST_RECORDS.md, Joint layout and blocks)."""
    u = len(Xc) + len(Xr)
    return (np.vstack([Xc, Xr, Xc, Xr]).astype(np.float64),
            np.repeat(np.array([0, 1], dtype=np.int64), u))


def joint_values(c, r) -> np.ndarray:
    """Per-arm values (n, 2) of candidates and references in the joint layout."""
    c, r = np.asarray(c, dtype=np.float64), np.asarray(r, dtype=np.float64)
    return np.concatenate([c[:, 0], r[:, 0], c[:, 1], r[:, 1]])


def joint_mean(gp: GP, X, ts) -> tuple[np.ndarray, float]:
    """Posterior mean of one GP at the inputs X with arms ts (no offset), and the largest sum of
    the magnitudes of the terms it adds (the scale of its rounding)."""
    K = lcm_kernel(gp.cmgp, gp.X, gp.t, X, ts)
    return K.T @ gp.alpha, float(np.max(np.abs(K).T @ np.abs(gp.alpha))) if len(X) else 0.0


def joint_cov(gp: GP, X, ts) -> tuple[np.ndarray, float]:
    """Posterior covariance of noisy outcomes at X (arms ts), and its terms' magnitude."""
    V = gp.half(lcm_kernel(gp.cmgp, gp.X, gp.t, X, ts))
    K = lcm_kernel(gp.cmgp, X, ts, X, ts)
    scale = float(max(np.max(np.abs(K)), np.max(np.sum(V * V, axis=0))))
    return K - V.T @ V + np.diag(gp.noise[ts]), scale


def joint_variances(gp: GP, X, ts) -> np.ndarray:
    """The diagonal of joint_cov, without the full matrix."""
    V = gp.half(lcm_kernel(gp.cmgp, gp.X, gp.t, X, ts))
    prior = prior_at_zero(gp.cmgp)
    return prior[ts, ts] - np.sum(V * V, axis=0) + gp.noise[ts]


def chunked_cov_error(gp_a: GP, gp_b: GP, X, ts, rows: int = 512) -> tuple[float, float]:
    """max |C_a - C_b| and max |C_b| over the full joint covariance of noisy outcomes, built in
    row chunks so that no full matrix is held."""
    Va = gp_a.half(lcm_kernel(gp_a.cmgp, gp_a.X, gp_a.t, X, ts))
    Vb = gp_b.half(lcm_kernel(gp_b.cmgp, gp_b.X, gp_b.t, X, ts))
    diff = top = 0.0
    for start in range(0, len(X), rows):
        idx = np.arange(start, min(start + rows, len(X)))
        Ca = lcm_kernel(gp_a.cmgp, X[idx], ts[idx], X, ts) - Va[:, idx].T @ Va
        Cb = lcm_kernel(gp_b.cmgp, X[idx], ts[idx], X, ts) - Vb[:, idx].T @ Vb
        Ca[np.arange(len(idx)), idx] += gp_a.noise[ts[idx]]
        Cb[np.arange(len(idx)), idx] += gp_b.noise[ts[idx]]
        diff = max(diff, float(np.max(np.abs(Ca - Cb))))
        top = max(top, float(np.max(np.abs(Cb))))
    return diff, top


def judge_point_check(c: str, n: int, rec, mine: Rederived | None, f: Findings) -> None:
    """One point check of the record against its re-derivation: its pass and, for G1, G2 and B1,
    its label (inconclusive when any part is). R0, P0, G0, B0 and Z0 are never inconclusive; a
    check that raised has failed and carries no label."""
    label = f"{c}@{n}"
    if not (isinstance(rec, dict) and isinstance(rec.get("pass"), bool)):
        f.need(False, f"{label}: no record with a boolean pass")
        return
    if raised(rec):
        f.need(rec["pass"] is False and not rec.get("inconclusive"),
               f"{label}: a recorded error did not fail its check")
        return
    if c in LABELLED_CHECKS:
        flag = rec.get("inconclusive")
        f.need(isinstance(flag, bool), f"{label}: no boolean inconclusive label")
        if mine is not None:
            f.need(flag is mine.inconclusive,
                   f"{label}: inconclusive {flag!r}, but its parts give {mine.inconclusive}")
    else:
        f.need(not rec.get("inconclusive"), f"{label}: labelled inconclusive, but only G1, G2, "
                                            "B1 and B2 carry a conditioning label")
    if mine is not None:
        compare_part(rec["pass"], mine.verdict, f, label)


def error_key(error) -> tuple | None:
    if not isinstance(error, dict):
        return None
    return (str(error.get("type")), str(error.get("message")))


def check_error_list(entry: dict, record: dict, m: str, pool: list, first_missing,
                     f: Findings) -> None:
    """mechanisms.<m>.errors: every listed error is the recorded failure of an item
    (docs/RDESIGN_TRUST_RECORDS.md, Error; protocol, Trust-model admission: Failure): a check or
    a score attempt that raised (`pool`, matched by type and message, since an Error names no
    item), or the fits at the first point not reached, which must be listed; an error of the
    mechanism's L1 is accepted as such."""
    errors = entry.get("errors", [])
    if not f.need(isinstance(errors, list) and all(isinstance(e, dict) for e in errors),
                  "errors is not a list of Error records"):
        return
    pool = [k for k in pool if k is not None]
    l1 = (record.get("l1") or {}).get(m)
    l1_errors = []
    if isinstance(l1, dict):
        l1_errors.append(error_key(l1.get("error")))
        l1_errors += [error_key(arm.get("error")) for arm in (l1.get("arms") or {}).values()
                      if isinstance(arm, dict)]
    l1_errors = [k for k in l1_errors if k is not None]
    fits_filled = False
    for error in errors:
        key = error_key(error)
        f.need(isinstance(error.get("type"), str) and isinstance(error.get("message"), str),
               f"error {key}: no type or message")
        if key in pool:
            pool.remove(key)
        elif first_missing is not None and not fits_filled:
            fits_filled = True
        elif key in l1_errors:
            l1_errors.remove(key)
        else:
            f.need(False, f"error {key[0]}: {key[1][:120]} is the failure of no item")
    if first_missing is not None:
        f.need(fits_filled, f"point {first_missing} missing without a recorded error of its fits")


def compare_verdict(recorded: dict, expected: dict, f: Findings) -> None:
    """A mechanism's verdict (docs/RDESIGN_TRUST_RECORDS.md, Verdicts): exactly the expected keys
    and values in checks, the sorted inconclusive list and pass."""
    values = recorded.get("checks")
    if not f.need(isinstance(values, dict), "verdict: checks is not a mapping"):
        values = {}
    want = expected["checks"]
    extra = sorted(set(values) - set(want))
    missing = sorted(set(want) - set(values))
    wrong = sorted(k for k in want if k in values and values[k] is not want[k])
    f.need(not (extra or missing or wrong),
           f"verdict: checks differ from the items (extra {extra}, missing {missing}, "
           f"wrong {wrong})")
    f.need(recorded.get("inconclusive") == expected["inconclusive"],
           f"verdict: inconclusive {recorded.get('inconclusive')!r}, re-derived "
           f"{expected['inconclusive']}")
    f.need(recorded.get("pass") is expected["pass"],
           f"verdict: pass {recorded.get('pass')!r}, re-derived {expected['pass']}")


def check_admission(cfg, run: Path, worlds: dict, checks: Checks) -> dict:
    """Re-derive R0-O1 from arrays.npz and L1 from l1.npz; the verdicts, PC's inconclusive
    list and the admission from the validated items."""
    adm = run / "admission"
    record = json.loads((adm / "admission.json").read_text())
    arrays = np.load(adm / "arrays.npz")
    l1 = np.load(adm / "l1.npz")
    checks.add("admission", "record schema", record.get("schema") == ADMISSION_SCHEMA)
    settings = record.get("settings")
    differ = sorted(k for k in set(ADMISSION_SETTINGS) | set(settings or {})
                    if (settings or {}).get(k, "missing") != ADMISSION_SETTINGS.get(k, "extra"))
    checks.add("admission", "settings are the harness's constants as the record page writes them",
               isinstance(settings, dict) and not differ,
               {k: (settings or {}).get(k) for k in differ} or None)
    mech_index = {m["id"]: i for i, m in enumerate(cfg["mechanisms"])}
    wanted = list(cfg["admission"]["mechanisms"])
    checks.add("admission", "verdicts and mechanisms cover exactly the admission mechanisms",
               sorted(record.get("verdicts") or {}) == sorted(wanted)
               and sorted(record.get("mechanisms") or {}) == sorted(wanted))
    derived = {}
    for m in wanted:
        derived[m] = checks.run("admission", f"{m} re-derivation", admission_mechanism, cfg,
                                record, arrays, worlds.get(m), m, mech_index[m], checks)
    l1_pass = checks.run("l1", "L1 re-derivation", check_l1, cfg, record, l1, worlds, checks)
    pc_derived = (derived.get("PC") or {}).get("inconclusive", [])
    checks.add("admission", "pc_inconclusive is PC's re-derived inconclusive list",
               record.get("pc_inconclusive") == pc_derived,
               {"recorded": record.get("pc_inconclusive"), "re_derived": pc_derived})
    if any(d is None for d in derived.values()) or l1_pass is None:
        admission = None
    else:
        admission = "pass" if (all(d["pass"] for d in derived.values()) and not pc_derived
                               and l1_pass is True) else "fail"
    checks.add("admission", "admission follows the re-derived verdicts, PC's labels and L1",
               admission is not None and record.get("admission") == admission,
               {"recorded": record.get("admission"), "re_derived": admission})
    return {"admission": admission, "recorded": record.get("admission"), "l1": l1_pass,
            "pc_inconclusive": pc_derived}


def admission_identity(run: Path) -> dict | None:
    """The admission record's identity for the binding (docs/RDESIGN_TRUST_RECORDS.md:
    "identity.harness binds the config and these eight scripts, in every unit record and in the
    admission record"), read even when its re-derivation raised: {} when the record holds none or
    cannot be read, None when there is no admission record (its absence fails elsewhere)."""
    path = run / "admission" / "admission.json"
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text())
    except ValueError:
        return {}
    identity = record.get("identity") if isinstance(record, dict) else None
    return identity if isinstance(identity, dict) else {}


def admission_mechanism(cfg, record, arrays, world, m, mech_index, checks) -> dict | None:
    """One mechanism: every point check and score check re-derived, the error list, and the
    verdict rebuilt exactly from the validated items. Returns that verdict, or None."""
    f = Findings()
    name = f"{m} re-derived from arrays.npz"
    entry = (record.get("mechanisms") or {}).get(m)
    mv = (record.get("verdicts") or {}).get(m)
    if not isinstance(mv, dict):
        checks.add("admission", name, False, "no verdict for the mechanism")
        return None
    if isinstance(entry, dict) and raised(entry) and "points" not in entry:
        expected = {"checks": {"setup": False}, "inconclusive": [], "pass": False}
        compare_verdict(mv, expected, f)
        checks.close("admission", name, f)
        return expected
    if world is None or not isinstance(entry, dict) or not entry:
        checks.add("admission", name, False, "no record or no regenerated data")
        return None
    f.need(entry.get("mechanism") == m, f"mechanism {entry.get('mechanism')!r}")
    fits = entry.get("fits") if isinstance(entry.get("fits"), dict) else {}
    cache: dict = {}
    ties = Ties()

    def fitted(n) -> AdmissionFit | None:
        if n not in cache:
            cache[n] = admission_fit(cfg, m, n, fits.get(str(n)), arrays, world, f, ties)
        return cache[n]

    recorded_points = entry.get("points") if isinstance(entry.get("points"), dict) else {}
    present = [n for n in POINTS if str(n) in recorded_points]
    first_missing = next((n for n in POINTS if n not in present), None)
    f.need(present == list(POINTS[: len(present)]) and set(recorded_points)
           <= {str(n) for n in POINTS}, f"points {sorted(recorded_points)} are not a prefix of "
                                        "32, 64")
    expected_checks, labels, pool = {}, [], []
    for n in present:
        point = recorded_points[str(n)] if isinstance(recorded_points[str(n)], dict) else {}
        fit = fits.get(str(n)) if isinstance(fits.get(str(n)), dict) else {}
        differ = [k for k in FIT_FIELDS if point.get(k) != fit.get(k)]
        f.need(not differ, f"point {n}: {differ} differ from its fit record")
        mine = admission_point(m, n, point, arrays, world, fitted(n), f, ties)
        for c in POINT_CHECKS:
            rec = point.get(c)
            judge_point_check(c, n, rec, mine.get(c), f)
            rec = rec if isinstance(rec, dict) else {}
            if raised(rec):
                pool.append(error_key(rec.get("error")))
            got = mine.get(c)
            passed = rec.get("pass") is True
            if got is not None and got.verdict is not None:
                passed = got.verdict
            expected_checks[f"{c}@{n}"] = passed
            label = rec.get("inconclusive") is True if got is None else got.inconclusive
            if c in LABELLED_CHECKS and not raised(rec) and label:
                labels.append(f"{c}@{n}")
    score_checks = entry.get("score_checks") if isinstance(entry.get("score_checks"), dict) else {}
    f.need(set(score_checks) == {str(n) for n in present},
           f"score checks at {sorted(score_checks)}, points at {present}")
    attempted = set()
    for n in present:
        at_point = score_checks.get(str(n)) if isinstance(score_checks.get(str(n)), dict) else {}
        f.need(set(at_point) == set(MODELS), f"score checks at {n}: {sorted(at_point)}")
        for model in MODELS:
            check = at_point.get(model)
            if not f.need(isinstance(check, dict), f"{model}@{n}: no score check"):
                expected_checks[f"O1:{model}@{n}"] = False
                continue
            for a in check.get("attempts") or []:
                if isinstance(a, dict):
                    if raised(a):
                        pool.append(error_key(a.get("error")))
                    elif isinstance(a.get("n"), int):
                        attempted.add(a["n"])
            got = admission_scores(cfg, m, n, model, check, arrays, world, mech_index, fitted, f,
                                   ties)
            if got["conclusive"]:
                expected_checks[f"O1:{model}@{n}"] = got["o1"]
                if model == "mix_fixed":
                    expected_checks[f"B2@{n}"] = got["b2"]
                    if got["b2_inconclusive"]:
                        labels.append(f"B2@{n}")
            else:
                labels.append(f"O1:{model}@{n}")
                if model == "mix_fixed":
                    labels.append(f"B2@{n}")
    if first_missing is not None:
        expected_checks[f"fits@{first_missing}"] = False
    allowed = {n for point in POINTS for n in (point, *LATER_FITS[point])}
    f.need(all(re.fullmatch(r"\d+", str(k)) and int(k) in allowed for k in fits),
           f"fit keys {sorted(fits)} are not points the admission fits")
    missing_fits = sorted(n for n in attempted | set(present) if str(n) not in fits)
    f.need(not missing_fits, f"fit records missing for {missing_fits}")
    for key in fits:
        if re.fullmatch(r"\d+", str(key)):
            fitted(int(key))
    resolve_ties(ties, expected_checks, f)
    check_error_list(entry, record, m, pool, first_missing, f)
    expected = {"checks": expected_checks, "inconclusive": sorted(labels),
                "pass": all(expected_checks.values())}
    compare_verdict(mv, expected, f)
    checks.close("admission", name, f)
    return expected


def admission_fit(cfg, m, n, fit, arrays, world, f: Findings, ties: Ties) -> AdmissionFit | None:
    """One Fit record against the regenerated uniform trajectory (rows, arms, candidates, the
    stored training set, m-bar), with its two GPs rebuilt: TSR on eta, the zero-offset CMGP on
    y. At a later fit (48, 80, 96, 112), where no B1 runs, each recorded log likelihood must be
    the checker's Cholesky value (relative 1e-8, as B1's); at 32 and 64 B1 re-derives it."""
    design = cfg["design"]
    label = f"fit n={n}"
    if not isinstance(fit, dict):
        f.need(False, f"{label}: no fit record")
        return None
    pre = f"{m}_n{n}_"
    rows = world.order[:n]
    arms = world.pool_arms[rows]
    cand = np.setdiff1d(np.arange(design["n_pool"]), rows)
    f.need(fit.get("n") == n and fit.get("rows") == rows.tolist()
           and fit.get("arms") == arms.tolist() and fit.get("n_candidates") == len(cand),
           f"{label}: rows, arms or candidate count differ from the uniform trajectory")
    keys = [pre + k for k in ("train_rows", "train_arms", "train_y", "cand_rows")]
    if not all(k in arrays.files for k in keys):
        f.need(False, f"{label}: training-set arrays missing")
        return None
    tr_rows, tr_arms, tr_y = (np.asarray(arrays[k]) for k in keys[:3])
    same = (tr_rows.shape == (n,) and sorted(tr_rows.tolist()) == sorted(rows.tolist())
            and tr_arms.shape == tr_rows.shape and tr_y.shape == tr_rows.shape)
    if same:
        r, a = tr_rows.astype(np.int64), tr_arms.astype(np.int64)
        same = (np.array_equal(a, world.pool_arms[r]) and tr_y.dtype == np.float32
                and np.array_equal(tr_y, world.outcome[a, r]))
    f.need(same, f"{label}: stored training set differs from the regenerated outcomes")
    f.need(np.array_equal(np.asarray(arrays[keys[3]]), cand), f"{label}: candidate rows")
    stage1 = stage1_from(arrays, f"{m}_")
    f.need(close_rel(fit.get("mbar"), stage1.mbar, RTOL, float(np.max(np.abs(stage1.mu_obs)))),
           f"{label}: mbar")
    if not all(used_parameters(fit.get(k)) is not None for k in ("tsr", "zero_offset")):
        f.need(False, f"{label}: CMGP records missing")
        return None
    train = training_set(world, stage1, rows, arms, world.outcome[arms, rows])
    tsr = GP(fit["tsr"], train.X, train.arms, train.eta32.astype(np.float64))
    zero = GP(fit["zero_offset"], train.X, train.arms, train.y32.astype(np.float64))
    for kind, target in (("tsr", train.eta32), ("zero_offset", train.y32)):
        f.need(fit[kind].get("n_train") == n
               and fit[kind].get("num_outputs") == len(np.unique(target)),
               f"{label} {kind}: n_train or num_outputs")
    amp = {"tsr": kernel_amplification(fit["tsr"], train.X),
           "zero_offset": kernel_amplification(fit["zero_offset"], train.X)}
    if n not in POINTS:
        for kind, gp in (("tsr", tsr), ("zero_offset", zero)):
            value = recorded_float(fit[kind].get("log_likelihood"))
            error = (abs(value - gp.loglik) if value is not None and math.isfinite(value)
                     else math.inf)
            ties.add(point_of(n), tie_verdict(error, RTOL * abs(gp.loglik), recompute_slack(
                gp.condition, gp.loglik_scale, amp[kind])),
                f"{label} {kind}: log likelihood {fit[kind].get('log_likelihood')!r}, the "
                f"checker's Cholesky value {gp.loglik!r}")
    return AdmissionFit(n, fit, train, tsr, zero, stage1, cand, stable_gpy_order(train.arms),
                        amp)


def admission_point(m, n, point, arrays, world, fit: AdmissionFit | None,
                    f: Findings, ties: Ties) -> dict:
    """Re-derive the eight point checks at one full point: {check: Rederived}. A check whose
    record holds an error is not re-derived. The arrays the point's checks share are equal
    exactly (shared_arrays). The TSR and zero-offset scores G0 and B0 store are tied to the
    checker's rebuild of those models through the O1 scores of that model's first attempt at n,
    which they equal bitwise; when that attempt stored none, directly."""
    pre = f"{m}_n{n}_"
    live = {c: isinstance(point.get(c), dict) and not raised(point.get(c)) for c in POINT_CHECKS}
    n_cand = len(world.pool_X) - n
    out = {}
    if live["R0"]:
        out["R0"] = admission_r0(point["R0"], point, arrays, pre, world, fit, f, n, ties)
    if live["P0"]:
        out["P0"] = admission_p0(point["P0"], arrays, pre, world, fit, f, n)
    if live["G0"]:
        out["G0"] = Rederived(admission_g0(point["G0"], arrays, pre, f, n, n_cand))
    if live["B0"]:
        out["B0"] = Rederived(admission_b0(point["B0"], arrays, pre, f, n, n_cand))
    shared_arrays(point, live, arrays, m, n, f)
    if fit is None:
        return out
    stored_scores = []
    if live["G0"]:
        stored_scores.append(("tsr", "G0_tsr_raw", f"G0@{n} TSR"))
    if live["B0"]:
        stored_scores += [("tsr", "B0_TSR_model_raw", f"B0@{n} TSR model"),
                          ("zero_offset", "B0_PureRCT_model_raw", f"B0@{n} PureRCT model")]
    for model, key, label in stored_scores:
        keys = [pre + key + "0", pre + key + "1"]
        if all(o1_scores(m, model, n, t) in arrays.files for t in "01"):
            continue                    # bitwise O1's scores, whose tie is the attempt's
        if all(k in arrays.files and np.shape(arrays[k]) == (n_cand,) for k in keys):
            score_tie(arrays[keys[0]], arrays[keys[1]], acquisition_model(fit, model, world), n,
                      ties, label)
    if live["G1"]:
        out["G1"] = admission_g1(point["G1"], arrays, pre, world, fit, f, n)
    if live["G2"]:
        out["G2"] = admission_g2(point["G2"], fit, f, n)
    if live["B1"]:
        out["B1"] = admission_b1(point["B1"], arrays, pre, fit, f, n)
    if live["Z0"]:
        out["Z0"] = admission_z0(point["Z0"], arrays, pre, world, fit, f, n, ties)
    return out


def o1_scores(m: str, model: str, n: int, t: str) -> str:
    """The arrays.npz key of the scores of `model`'s score attempt at fit n, arm t."""
    return f"{m}_O1_{model}_n{n}_raw{t}"


def shared_arrays(point: dict, live: dict, arrays, m: str, n: int, f: Findings) -> None:
    """Within a point the checks digest and store the same arrays, so these are equal exactly
    (docs/RDESIGN_TRUST_RECORDS.md, Shared arrays): digest(n<n>_P0_mean_direct) = G0
    tsr.mean_sha256 = B0 digests.TSR.model_mean_sha256 = B0
    digests.offset_plus_residual.tsr_mean_sha256 (TSR's joint mean); P0 cov_sha256_direct = G0
    tsr.cov_sha256 = B0 digests.TSR.model_cov_sha256 (TSR's joint covariance);
    digest(n<n>_Z0_zero_offset_mean) = B0 digests.PureRCT.model_mean_sha256 and Z0
    zero_offset_cov_sha256 = B0 digests.PureRCT.model_cov_sha256 (the zero-offset CMGP's);
    n<n>_G0_tsr_raw<t> and n<n>_B0_TSR_model_raw<t> bitwise O1_tsr_n<n>_raw<t>, and
    n<n>_B0_PureRCT_model_raw<t> bitwise O1_zero_offset_n<n>_raw<t>, when that model's first
    attempt at n is stored. A record that raised gives none; a value a record lacks fails its
    own check."""
    pre = f"{m}_n{n}_"

    def get(check, *path):
        node = point.get(check) if live.get(check) else None
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        return node

    def stored(check, key):
        return digest(arrays[pre + key]) if live.get(check) and pre + key in arrays.files \
            else None

    groups = {
        "TSR's joint mean": [
            ("the digest of P0_mean_direct", stored("P0", "P0_mean_direct")),
            ("G0 tsr.mean_sha256", get("G0", "tsr", "mean_sha256")),
            ("B0 TSR.model_mean_sha256", get("B0", "digests", "TSR", "model_mean_sha256")),
            ("B0 offset_plus_residual.tsr_mean_sha256",
             get("B0", "digests", "offset_plus_residual", "tsr_mean_sha256"))],
        "TSR's joint covariance": [
            ("P0 cov_sha256_direct", get("P0", "cov_sha256_direct")),
            ("G0 tsr.cov_sha256", get("G0", "tsr", "cov_sha256")),
            ("B0 TSR.model_cov_sha256", get("B0", "digests", "TSR", "model_cov_sha256"))],
        "the zero-offset CMGP's joint mean": [
            ("the digest of Z0_zero_offset_mean", stored("Z0", "Z0_zero_offset_mean")),
            ("B0 PureRCT.model_mean_sha256", get("B0", "digests", "PureRCT", "model_mean_sha256"))],
        "the zero-offset CMGP's joint covariance": [
            ("Z0 zero_offset_cov_sha256", get("Z0", "zero_offset_cov_sha256")),
            ("B0 PureRCT.model_cov_sha256", get("B0", "digests", "PureRCT", "model_cov_sha256"))]}
    for what, entries in groups.items():
        present = [(name, value) for name, value in entries if value is not None]
        f.need(len({str(value) for _, value in present}) <= 1,
               f"point {n}: {what} differs across {[name for name, _ in present]}, which the "
               "record page has equal exactly")
    for check, key, model in (("G0", "G0_tsr_raw", "tsr"), ("B0", "B0_TSR_model_raw", "tsr"),
                              ("B0", "B0_PureRCT_model_raw", "zero_offset")):
        for t in "01":
            mine, o1 = pre + key + t, o1_scores(m, model, n, t)
            if live.get(check) and mine in arrays.files and o1 in arrays.files:
                f.need(bitwise(arrays[mine], arrays[o1]),
                       f"point {n}: {key}{t} is not bitwise O1_{model}_n{n}_raw{t}")


def rebuilt_cmgp(cmgp: dict, fit: AdmissionFit, kind: str) -> GP | None:
    """A CMGP record of the point's fit rebuilt on its training set (tsr on eta, the zero-offset
    CMGP on y): the fit's own GP when the record's used parameters are the fit's; None when its
    training matrix cannot be factored."""
    if used_parameters(cmgp) == used_parameters(fit.record.get(kind)):
        return fit.tsr if kind == "tsr" else fit.zero
    target = fit.train.eta32 if kind == "tsr" else fit.train.y32
    try:
        return GP(cmgp, fit.train.X, fit.train.arms, target.astype(np.float64))
    except (np.linalg.LinAlgError, ValueError, KeyError, TypeError, IndexError):
        return None


def prediction_agreement(gp: GP, *Xs) -> float:
    """How far a stored float64 prediction of one CMGP (GPy's predict) may lie from the checker's
    rebuild at the inputs Xs, relative to the largest entry: z0_rounding plus AGREEMENT of
    z0_rtol, as Z0 allows each of its sides."""
    return (z0_rounding(gp, kernel_amplification(gp.cmgp, gp.X, *Xs))
            + AGREEMENT * ADMISSION_SETTINGS["z0_rtol"])


def admission_r0(rec: dict, point: dict, arrays, pre: str, world, fit: AdmissionFit | None,
                 f: Findings, n: int, ties: Ties) -> Rederived:
    """R0 from the two fits' CMGP records and predictions: for the TSR residual fit and the
    zero-offset CMGP, the used parameters, the log likelihood and the stored predictions of the
    fit (`first`, the point's own fit) and the refit (`second`) equal exactly.

    The predictions are GPy's predict with each output's noise (full_cov) on the R0 probe:
    candidate positions 0-31 (n<n>_cand_rows order), then reference units 0-31, float32-rounded
    covariates in float64; a mean (2*probe, 1) and a covariance (2*probe, 2*probe), float64, on
    the joint layout (tsr: the residual CMGP's prediction of eta, without the offset). The first
    fit's must also be its CMGP record's as the checker rebuilds it, within
    prediction_agreement (a tie)."""
    label = f"R0@{n}"
    passes = []
    probe = min(R0_PROBE, len(world.pool_X) - n) + min(R0_PROBE, len(world.reference_X))
    if fit is not None:
        Xc = world.pool_X[fit.cand[:R0_PROBE]].astype(np.float64)
        Xr = world.reference_X[:R0_PROBE].astype(np.float32).astype(np.float64)
        X, ts = joint_inputs(Xc, Xr)
    for kind in ("tsr", "zero_offset"):
        tag = f"{label} {kind}"
        part = rec.get(kind)
        if not f.need(isinstance(part, dict), f"{tag}: no record"):
            passes.append(False)
            continue
        first, second = part.get("first"), part.get("second")
        p1, p2 = used_parameters(first), used_parameters(second)
        f.need(p1 is not None and p2 is not None, f"{tag}: first or second is not a CMGP record")
        own = point.get(kind) if isinstance(point.get(kind), dict) else {}
        f.need(p1 is not None and p1 == used_parameters(own)
               and first.get("log_likelihood") == own.get("log_likelihood"),
               f"{tag}: first is not the point's fit")
        keys = [pre + f"R0_{kind}_{which}_{q}" for which in ("first", "second")
                for q in ("mean", "cov")]
        have = f.need(all(k in arrays.files for k in keys), f"{tag}: arrays missing")
        if have:
            want = [(2 * probe, 1), (2 * probe, 2 * probe)] * 2
            got = [(str(np.asarray(arrays[k]).dtype), np.shape(arrays[k])) for k in keys]
            have = f.need(got == [("float64", shape) for shape in want],
                          f"{tag}: predictions of dtypes and shapes {got}, not float64 of the "
                          f"probe's joint layout {want[:2]}")
        mine = {"same_parameters": p1 is not None and p1 == p2,
                "same_log_likelihood": isinstance(first, dict) and isinstance(second, dict)
                and "log_likelihood" in first
                and first.get("log_likelihood") == second.get("log_likelihood"),
                "same_predictions": have and bitwise(arrays[keys[0]], arrays[keys[2]])
                and bitwise(arrays[keys[1]], arrays[keys[3]])}
        differ = [k for k, v in mine.items() if part.get(k) is not v]
        f.need(not differ, f"{tag}: {differ} differ from the records and arrays")
        f.need(part.get("pass") is all(mine.values()), f"{tag}: pass does not follow")
        passes.append(all(mine.values()))
        if have and fit is not None and p1 is not None:
            gp = rebuilt_cmgp(first, fit, kind)
            if gp is None:
                ties.add(n, False, f"{tag}: first's training matrix cannot be factored, so its "
                                   "stored predictions are not its CMGP record's")
                continue
            seen = max(relative_error(np.ravel(arrays[keys[0]]), joint_mean(gp, X, ts)[0]),
                       relative_error(arrays[keys[1]], joint_cov(gp, X, ts)[0]))
            allowed = prediction_agreement(gp, Xc, Xr)
            ties.add(n, bool(seen <= allowed),
                     f"{tag}: the first fit's stored predictions are not its CMGP record's on the "
                     f"probe (relative {seen:.3g}, allowed {allowed:.3g})")
    return Rederived(all(passes))


def admission_p0(rec: dict, arrays, pre: str, world, fit: AdmissionFit | None, f: Findings,
                 n: int) -> Rederived | None:
    """P0: covariance_bitwise from the two covariance digests; mean_max_relative_error re-derived
    exactly from the two stored joint means (b = predict_mus's, the reference); pass = bitwise
    covariance and mean error <= p0_mean_rtol. The direct mean must also be m plus the TSR
    residual mean on the joint layout, as the checker rebuilds it."""
    label = f"P0@{n}"
    d1, d2 = rec.get("cov_sha256_direct"), rec.get("cov_sha256_predict_mus")
    f.need(is_digest(d1) and is_digest(d2), f"{label}: covariance digests are not SHA-256")
    bitwise_cov = is_digest(d1) and d1 == d2
    f.need(rec.get("covariance_bitwise") is bitwise_cov,
           f"{label}: covariance_bitwise {rec.get('covariance_bitwise')!r}, digests give "
           f"{bitwise_cov}")
    keys = (pre + "P0_mean_direct", pre + "P0_mean_predict_mus")
    if not f.need(all(k in arrays.files for k in keys), f"{label}: arrays missing"):
        return None
    direct, pm = (np.asarray(arrays[k], dtype=np.float64) for k in keys)
    error = relative_error(direct, pm)
    f.need(same_value(rec.get("mean_max_relative_error"), error),
           f"{label}: mean_max_relative_error {rec.get('mean_max_relative_error')!r}, re-derived "
           f"{error!r}")
    passed = bitwise_cov and error <= ADMISSION_SETTINGS["p0_mean_rtol"]
    if fit is not None:
        p0_direct_mean(direct, world, fit, f, n)
    return Rederived(passed)


def p0_direct_mean(direct, world, fit: AdmissionFit, f: Findings, n: int) -> None:
    """The stored direct joint mean is TSR's predictive mean, m plus the residual mean, on the
    full joint layout (every candidate, the 512 reference units, float32-rounded covariates).
    P0's own mean tolerance (relative 1e-6) is used, since the record page does not say in which
    precision the harness adds m; borderline within c*kappa*eps of the terms."""
    Xc = world.pool_X[fit.cand].astype(np.float64)
    Xr = world.reference_X.astype(np.float32).astype(np.float64)
    X, ts = joint_inputs(Xc, Xr)
    offset = joint_values(fit.stage1.m_pool_both(fit.cand), fit.stage1.mu_reference.T)
    residual, scale = joint_mean(fit.tsr, X, ts)
    if not f.need(np.shape(direct) == offset.shape, f"P0@{n}: direct mean has shape "
                                                    f"{np.shape(direct)}, not {offset.shape}"):
        return
    mine = offset + residual
    error = float(np.max(np.abs(direct - mine))) if np.all(np.isfinite(direct)) else math.inf
    verdict = threshold(error, ADMISSION_SETTINGS["p0_mean_rtol"] * largest(mine),
                        recompute_slack(fit.tsr.condition, max(scale, largest(offset))))
    f.outcome(verdict, f"P0@{n}: the direct mean is not m plus the rebuilt TSR residual mean "
                       f"(max error {error:.3g})")


def stored_layout(arrays, wanted: dict, f: Findings, label: str) -> bool:
    """Stored arrays of the documented dtype and shape ({key: (dtype, shape)}); an empty or
    truncated array would otherwise satisfy a bitwise or all-zero criterion."""
    wrong = {key.split("_", 1)[1]: f"{np.asarray(arrays[key]).dtype}{np.shape(arrays[key])}"
             for key, (dtype, shape) in wanted.items()
             if np.asarray(arrays[key]).dtype != dtype or np.shape(arrays[key]) != shape}
    return f.need(not wrong, f"{label}: {wrong} are not of the documented dtype and shape")


def admission_g0(rec: dict, arrays, pre: str, f: Findings, n: int, n_cand: int) -> bool:
    """G0 from the stored scores and tau and the recorded digests, both forms: same_mean and
    same_cov from the digests, same_scores bitwise, same_tau by value (the form's float64 tau
    equals the float32 test tau converted to float64, element by element). The per-arm scores
    are float64 of every candidate, the test tau 8 values (float32 for TSR, float64 for each
    form)."""
    tsr = rec.get("tsr") or {}
    base = [pre + "G0_tsr_raw0", pre + "G0_tsr_raw1", pre + "G0_tau_tsr"]
    scores, taus = (np.dtype(np.float64), (n_cand,)), (np.dtype(np.float64), (G0_TAU,))
    passes = []
    for form in ("centered", "raw"):
        sub = rec.get(form) or {}
        keys = [pre + f"G0_{form}_raw0", pre + f"G0_{form}_raw1", pre + f"G0_{form}_tau"]
        if not all(k in arrays.files for k in base + keys):
            f.need(False, f"G0@{n} {form}: arrays missing")
            passes.append(False)
            continue
        shaped = stored_layout(arrays, {base[0]: scores, base[1]: scores,
                                        base[2]: (np.dtype(np.float32), (G0_TAU,)),
                                        keys[0]: scores, keys[1]: scores, keys[2]: taus},
                               f, f"G0@{n} {form}")
        tau_form, tau_tsr = np.asarray(arrays[keys[2]]), np.asarray(arrays[base[2]])
        mine = {"same_mean": is_digest(sub.get("mean_sha256"))
                and sub.get("mean_sha256") == tsr.get("mean_sha256"),
                "same_cov": is_digest(sub.get("cov_sha256"))
                and sub.get("cov_sha256") == tsr.get("cov_sha256"),
                "same_scores": shaped and bitwise(arrays[keys[0]], arrays[base[0]])
                and bitwise(arrays[keys[1]], arrays[base[1]]),
                "same_tau": shaped and bool(np.array_equal(tau_form.astype(np.float64),
                                                           tau_tsr.astype(np.float64)))}
        differ = [k for k, v in mine.items() if sub.get(k) is not v]
        f.need(not differ, f"G0@{n} {form}: {differ} differ from the arrays and digests")
        f.need(sub.get("pass") is all(mine.values()), f"G0@{n} {form}: pass")
        passes.append(all(mine.values()))
    return all(passes)


def admission_b0(rec: dict, arrays, pre: str, f: Findings, n: int, n_cand: int) -> bool:
    """B0 from the stored scores (bitwise, all-zero; float64 of every candidate) and the
    recorded digests."""
    digests = rec.get("digests") or {}
    scores = (np.dtype(np.float64), (n_cand,))
    mine = {}
    for model in ("TSR", "PureRCT"):
        d = digests.get(model) or {}
        keys = [pre + f"B0_{model}_{q}" for q in ("raw0", "raw1", "model_raw0", "model_raw1")]
        if not all(k in arrays.files for k in keys):
            f.need(False, f"B0@{n} {model}: arrays missing")
            mine[model] = False
            continue
        shaped = stored_layout(arrays, {k: scores for k in keys}, f, f"B0@{n} {model}")
        mine[model] = (shaped and all(is_digest(d.get(k)) for k in ("mean_sha256", "cov_sha256"))
                       and d.get("mean_sha256") == d.get("model_mean_sha256")
                       and d.get("cov_sha256") == d.get("model_cov_sha256")
                       and bitwise(arrays[keys[0]], arrays[keys[2]])
                       and bitwise(arrays[keys[1]], arrays[keys[3]]))
    zero_keys = [pre + "B0_OffsetOnly_raw0", pre + "B0_OffsetOnly_raw1"]
    if all(k in arrays.files for k in zero_keys):
        shaped = stored_layout(arrays, {k: scores for k in zero_keys}, f, f"B0@{n} OffsetOnly")
        mine["OffsetOnly_zero_scores"] = shaped and all(
            bool(np.all(np.asarray(arrays[k]) == 0.0)) for k in zero_keys)
    else:
        f.need(False, f"B0@{n} OffsetOnly: arrays missing")
        mine["OffsetOnly_zero_scores"] = False
    rebuilt = digests.get("offset_plus_residual") or {}
    mine["tsr_mean_is_offset_plus_residual"] = (is_digest(rebuilt.get("rebuilt_sha256"))
                                                and rebuilt.get("rebuilt_sha256")
                                                == rebuilt.get("tsr_mean_sha256"))
    differ = [k for k, v in mine.items() if rec.get(k) is not v]
    f.need(not differ, f"B0@{n}: {differ} differ from the arrays and digests")
    return all(mine.values())


def recorded_pass(entry: dict, keys, rtol: float) -> bool:
    """A part's pass as the record page defines it: every recorded error at most rtol (a null,
    non-finite error never passes)."""
    values = [recorded_float(entry.get(k)) for k in keys]
    return all(v is not None and v <= rtol for v in values)


def labelled_part(entry: dict, verdict: bool | None, flag: bool, f: Findings,
                  label: str) -> bool | None:
    """One labelled part: inconclusive by conditioning counts as passing (and is listed);
    otherwise its recorded pass must be the re-derived one."""
    if flag:
        f.outcome(None, f"{label}: inconclusive by conditioning (recorded pass "
                        f"{entry.get('pass')!r})")
        return True
    compare_part(entry.get("pass"), verdict, f, label)
    return verdict


def check_combination(rec: dict, parts: list, f: Findings, label: str,
                      extra: bool = True) -> None:
    """A labelled check's own inconclusive and pass from its parts' recorded values: inconclusive
    when any part is, pass when every part passes or is inconclusive (and `extra` holds)."""
    parts = [p for p in parts if isinstance(p, dict)]
    flag = any(p.get("inconclusive") is True for p in parts)
    passed = extra and all(p.get("pass") is True or p.get("inconclusive") is True for p in parts)
    f.need(rec.get("inconclusive") is flag and rec.get("pass") is passed,
           f"{label}: inconclusive {rec.get('inconclusive')!r} and pass {rec.get('pass')!r} do "
           f"not follow from its parts ({flag}, {passed})")


def admission_g1(rec: dict, arrays, pre: str, world, fit: AdmissionFit, f: Findings,
                 n: int) -> Rederived:
    """G1: each entry's stored Gaussian beta mean and covariance block and tau against the
    checker's direct posterior under prior mean m and kernel K + v h h', at the entry's v, on
    G1's block (candidate positions 0-15, reference units 0-63) and the first 256 scoring rows,
    all on float32-rounded covariates; the label from the condition number of A + v h h'. An
    entry whose v is 0 is exactly G1_SKIPPED and takes no part in G1's pass or label."""
    label = f"G1@{n}"
    rtol = ADMISSION_SETTINGS["rtol"]
    n_p, n_u, n_tau = ADMISSION_SETTINGS["g1_block"]
    P = np.arange(min(n_p, len(fit.cand)))
    U = np.arange(min(n_u, len(world.reference_X)))
    keys = [pre + "G1_positions", pre + "G1_reference_units"]
    if not f.need(all(k in arrays.files for k in keys), f"{label}: block arrays missing"):
        return Rederived(False)
    f.need(np.array_equal(np.asarray(arrays[keys[0]]), P)
           and np.array_equal(np.asarray(arrays[keys[1]]), U),
           f"{label}: the stored block is not candidate positions 0-{len(P) - 1} and reference "
           f"units 0-{len(U) - 1}")
    rows = fit.cand[P]
    X, ts = joint_inputs(world.pool_X[rows].astype(np.float64),
                         world.reference_X[U].astype(np.float32).astype(np.float64))
    m_star = joint_values(fit.stage1.m_pool_both(rows), fit.stage1.mu_reference[:, U].T)
    n_eval = min(n_tau, len(world.eval_X))
    Xe = world.eval_X[:n_eval].astype(np.float32).astype(np.float64)
    mu_eval = fit.stage1.mu_eval[:, :n_eval]
    verdicts, flags, entries = [], [], []
    for form in ("centered", "raw"):
        mbar = fit.stage1.mbar if form == "centered" else 0.0
        h = fit.train.m - mbar
        key = pre + f"G1_h_train_{form}"
        f.need(key in arrays.files and relative_error(arrays[key], h[fit.gpy]) <= EXACT,
               f"{label}: the stored {form} basis is not h at the training rows in GPy order")
        trust = gauss_trust(fit.tsr, h)
        for which in ("fixed", "vhat"):
            tag = f"{label} {form}_{which}"
            entry = rec.get(f"{form}_{which}")
            entries.append(entry)
            if not f.need(isinstance(entry, dict), f"{tag}: no entry"):
                verdicts.append(False)
                continue
            if which == "fixed":
                f.need(entry.get("v") == ADMISSION_SETTINGS["fixed_v"] and "skipped" not in entry,
                       f"{tag}: v {entry.get('v')!r} is not fixed_v")
            else:
                compare_v(entry.get("v"), trust, f, tag)
                if "skipped" in entry or entry.get("v") == 0:
                    f.need(entry == G1_SKIPPED and isinstance(entry.get("v"), float),
                           f"{tag}: a skipped entry is not exactly {G1_SKIPPED}")
                    continue
            v = recorded_float(entry.get("v"))
            if not f.need(v is not None and math.isfinite(v) and v > 0,
                          f"{tag}: v {entry.get('v')!r} is not positive"):
                verdicts.append(False)
                continue
            names = [pre + f"G1_{form}_{which}_{q}" for q in ("mean_block", "cov_block", "tau")]
            stored = [np.asarray(arrays[k], dtype=np.float64) if k in arrays.files else None
                      for k in names]
            post = rank_one_posterior(fit.tsr, h, v, X, ts, m_star, m_star - mbar)
            kappa = post["condition"]
            shift = {a: (lcm_kernel(fit.tsr.cmgp, fit.tsr.X, fit.tsr.t, Xe,
                                    np.full(n_eval, a, dtype=np.int64))
                         + v * np.outer(h, mu_eval[a] - mbar)).T @ post["alpha"] for a in (0, 1)}
            diff = mu_eval[1] - mu_eval[0]
            tau = diff + (shift[1] - shift[0])
            ravel = [None if s is None else (s if q == 1 else s.ravel())
                     for q, s in enumerate(stored)]
            parts = [part_error(entry.get("mean_relative_error"), [(ravel[0], post["mean"])],
                                rtol, kappa, post["mean_scale"], f, f"{tag} mean"),
                     part_error(entry.get("cov_relative_error"), [(ravel[1], post["cov"])],
                                rtol, kappa, post["cov_scale"], f, f"{tag} covariance"),
                     part_error(entry.get("tau_relative_error"), [(ravel[2], tau)], rtol, kappa,
                                largest(diff, shift[0], shift[1]), f, f"{tag} tau")]
            flag = condition_label(entry, kappa, f, tag, amplification=fit.amp["tsr"])
            f.need(entry.get("pass") is recorded_pass(
                entry, ("mean_relative_error", "cov_relative_error", "tau_relative_error"), rtol),
                f"{tag}: pass does not follow from its three errors")
            flags.append(flag)
            verdicts.append(labelled_part(entry, combine(parts), flag, f, tag))
    check_combination(rec, [e for e in entries if isinstance(e, dict) and "skipped" not in e],
                      f, label)
    return Rederived(combine(verdicts), any(flags))


def admission_g2(rec: dict, fit: AdmissionFit, f: Findings, n: int) -> Rederived:
    """G2 against the stored grid: the grid's v values from the recorded v-hat; every stored
    Cholesky value against the checker's own Cholesky log density of eta under A + v h h', every
    stored closed form against the closed form from the fit's GPy log likelihood and the checker's
    b and c; max_relative_gap and best_minus_at_v_hat re-computed exactly from the stored grid;
    the verdict from the stored grid; the label from the largest condition number."""
    label = f"G2@{n}"
    g2_rtol, g2_slack = ADMISSION_SETTINGS["g2_rtol"], ADMISSION_SETTINGS["g2_slack"]
    ell = recorded_float(fit.record["tsr"].get("log_likelihood"))
    verdicts, flags, parts = [], [], []
    for form in ("centered", "raw"):
        tag = f"{label} {form}"
        part = rec.get(form)
        parts.append(part)
        if not f.need(isinstance(part, dict), f"{tag}: no record"):
            verdicts.append(False)
            continue
        h = fit.train.m - (fit.stage1.mbar if form == "centered" else 0.0)
        trust = gauss_trust(fit.tsr, h)
        compare_v(part.get("v_hat"), trust, f, tag)
        v_hat = recorded_float(part.get("v_hat"))
        grid = part.get("grid")
        if not f.need(v_hat is not None and math.isfinite(v_hat) and v_hat >= 0
                      and isinstance(grid, list) and grid
                      and all(isinstance(g, dict) for g in grid), f"{tag}: no v-hat or grid"):
            verdicts.append(False)
            continue
        want = sorted({float(v) for v in ADMISSION_SETTINGS["v_grid"]}
                      | ({v_hat / 2.0, v_hat, 2.0 * v_hat} if v_hat > 0 else set()))
        vs = [recorded_float(g.get("v")) for g in grid]
        chol = [recorded_float(g.get("cholesky")) for g in grid]
        closed = [recorded_float(g.get("closed_form")) for g in grid]
        if not (f.need(vs == want, f"{tag}: grid v {vs} is not the sorted union of v_grid and "
                                   f"v-hat/2, v-hat, 2 v-hat ({want})")
                and f.need(all(x is not None and math.isfinite(x) for x in chol + closed)
                           and ell is not None and math.isfinite(ell),
                           f"{tag}: a grid value or the fit's log likelihood is missing")):
            verdicts.append(False)
            continue
        gap = max(abs(c - k) / abs(k) if k != 0 else math.inf for c, k in zip(closed, chol))
        at_v_hat = chol[vs.index(v_hat)]
        best = max(chol) - at_v_hat
        f.need(same_value(part.get("max_relative_gap"), gap),
               f"{tag}: max_relative_gap {part.get('max_relative_gap')!r}, the stored grid gives "
               f"{gap!r}")
        f.need(same_value(part.get("best_minus_at_v_hat"), best),
               f"{tag}: best_minus_at_v_hat {part.get('best_minus_at_v_hat')!r}, the stored grid "
               f"gives {best!r}")
        f.need(part.get("pass") is (recorded_pass(part, ("max_relative_gap",), g2_rtol)
                                    and recorded_pass(part, ("best_minus_at_v_hat",), g2_slack)),
               f"{tag}: pass does not follow from its gap and best - at v-hat")
        # Every stored value must be the checker's own within the noise of a Cholesky
        # log density at that condition number. The gap and the excess over v-hat are
        # rounding-level quantities the checker cannot reproduce, so the verdict is taken
        # from the stored grid ("G2 against the stored grid values").
        b, c = trust["b"], trust["c"]
        kappas = []
        for v, k_rec, c_rec in zip(vs, chol, closed):
            value, kappa, scale = rank_one_loglik(fit.tsr, h, v)
            first, second = 0.5 * math.log1p(v * c), 0.5 * v * b * b / (1.0 + v * c)
            form_value = ell - first + second
            slack_chol = recompute_slack(max(kappa, fit.tsr.condition), scale) \
                + 4.0 * EPS * abs(value)
            slack_closed = (NOISE_FACTOR * max(fit.tsr.condition, 1.0) * EPS
                            * (1.0 + abs(first) + abs(second) + abs(fit.tsr.quad))
                            + 4.0 * EPS * (abs(ell) + abs(form_value)))
            f.need(abs(k_rec - value) <= slack_chol + AGREEMENT * g2_rtol * abs(value),
                   f"{tag} v={v!r}: cholesky {k_rec!r}, rebuilt {value!r}")
            f.need(abs(c_rec - form_value) <= slack_closed + AGREEMENT * g2_rtol * abs(form_value),
                   f"{tag} v={v!r}: closed_form {c_rec!r}, rebuilt {form_value!r}")
            kappas.append(kappa)
        flag = condition_label(part, max(kappas), f, tag, key="max_condition_number",
                               amplification=fit.amp["tsr"])
        flags.append(flag)
        verdicts.append(labelled_part(part, gap <= g2_rtol and best <= g2_slack, flag, f, tag))
    check_combination(rec, parts, f, label)
    return Rederived(combine(verdicts), any(flags))


def loo_part(recorded, arrays, key: str, gp: GP, gpy, f: Findings, label: str) -> bool | None:
    """B1's leave-one-out comparison at n = 64. The stored array is one side of it ("the
    leave-one-out log densities at n = 64, GPy order"); the checker re-derives the recorded error
    from it and its own densities. When the stored array instead equals the checker's own
    densities (the independent side), the recorded error of GPy's side is taken as recorded and
    listed as not re-derived."""
    rtol = ADMISSION_SETTINGS["rtol"]
    value = recorded_float(recorded)
    if not (f.need(key in arrays.files, f"{label}: leave-one-out array missing")
            and f.need(value is not None and not math.isnan(value),
                       f"{label}: loo_relative_error {recorded!r} is not a number")):
        return False
    loo, scale = gp.loo_with_scale()
    mine = loo[gpy]
    error = relative_error(np.asarray(arrays[key], dtype=np.float64), mine)
    top = largest(mine)
    noise = recompute_slack(gp.condition, max(scale, top)) / top if top > 0 else 0.0
    if value == error or abs(value - error) <= noise + AGREEMENT * rtol + 4.0 * EPS * error:
        return threshold(error, rtol, noise)
    if error <= noise:
        f.not_re_derived(f"{label}: the stored leave-one-out array equals the checker's own "
                         f"(relative {error:.3g}), so the recorded loo_relative_error {value!r} "
                         "of the other side is taken as recorded")
        return value <= rtol
    f.need(False, f"{label}: loo_relative_error {recorded!r}, re-derived {error!r}")
    return False


def b1_offset_only(rec, fit: AdmissionFit, f: Findings, label: str) -> bool | None:
    """B1's OffsetOnly: the independent noise and log likelihood equal the checker's own (same
    formula, relative 1e-12); pass when the harness's values agree with the independent ones at
    rtol (the record page does not write this formula out; relative errors, b the independent
    value)."""
    tag = f"{label} OffsetOnly"
    rtol = ADMISSION_SETTINGS["rtol"]
    if not f.need(isinstance(rec, dict) and isinstance(rec.get("pass"), bool),
                  f"{tag}: no record with a boolean pass"):
        return False
    sig, ll = offset_only(fit.train.eta32, fit.train.arms)
    scale = offset_only_scale(sig, fit.train.arms)

    def pair(x):
        return isinstance(x, list) and len(x) == 2 and all(finite(v) for v in x)

    noise_h, noise_i = rec.get("noise_harness"), rec.get("noise_independent")
    ll_h = recorded_float(rec.get("log_likelihood_harness"))
    ll_i = recorded_float(rec.get("log_likelihood_independent"))
    if not f.need(pair(noise_h) and pair(noise_i) and ll_h is not None and ll_i is not None
                  and math.isfinite(ll_h) and math.isfinite(ll_i),
                  f"{tag}: noise or log likelihood missing or not finite"):
        return False
    f.need(relative_error(noise_i, sig) <= EXACT
           and abs(ll_i - ll) <= EXACT * max(abs(ll), scale),
           f"{tag}: independent {noise_i}, {ll_i!r}; the checker's {sig}, {ll!r}")
    f.need(rec["pass"] is (relative_error(noise_h, noise_i) <= rtol
                           and abs(ll_h - ll_i) <= rtol * abs(ll_i)),
           f"{tag}: pass does not follow from the harness and independent values")
    top = largest(sig)
    mine = combine([threshold(float(np.max(np.abs(np.asarray(noise_h) - np.asarray(sig)))),
                              rtol * top, EXACT * top),
                    threshold(abs(ll_h - ll), rtol * abs(ll), EXACT * max(abs(ll), scale))])
    compare_part(rec["pass"], mine, f, tag)
    return mine


def admission_b1(rec: dict, arrays, pre: str, fit: AdmissionFit, f: Findings,
                 n: int) -> Rederived:
    """B1: for TSR (on eta) and PureRCT (the zero-offset CMGP, on y), gpy is the fit's log
    likelihood, independent the checker's Cholesky value, relative_error re-derived exactly; at
    n = 64 the leave-one-out densities; OffsetOnly from the regenerated outcomes and the stored m;
    eta_regenerated is taken as recorded (TSR's own eta is not stored)."""
    label = f"B1@{n}"
    rtol = ADMISSION_SETTINGS["rtol"]
    eta = rec.get("eta_regenerated")
    f.need(isinstance(eta, bool), f"{label}: eta_regenerated is not a boolean")
    if eta is False:
        f.not_re_derived(f"{label}: eta_regenerated is recorded false; TSR's own eta is not "
                         "stored, so that comparison cannot be repeated")
    verdicts, flags, parts = [eta is True], [], []
    for comp, kind, gp in (("TSR", "tsr", fit.tsr), ("PureRCT", "zero_offset", fit.zero)):
        tag = f"{label} {comp}"
        part = rec.get(comp)
        parts.append(part)
        if not f.need(isinstance(part, dict), f"{tag}: no record"):
            verdicts.append(False)
            continue
        gpy, indep = recorded_float(part.get("gpy")), recorded_float(part.get("independent"))
        f.need(part.get("gpy") == fit.record[kind].get("log_likelihood")
               and gpy is not None and math.isfinite(gpy),
               f"{tag}: gpy {part.get('gpy')!r} is not the fit's log likelihood")
        slack = recompute_slack(gp.condition, gp.loglik_scale)
        f.need(indep is not None and math.isfinite(indep)
               and abs(indep - gp.loglik) <= slack + (AGREEMENT * rtol + 4.0 * EPS)
               * abs(gp.loglik), f"{tag}: independent {part.get('independent')!r}, the "
                                 f"checker's Cholesky value {gp.loglik!r}")
        ok = gpy is not None and indep is not None and math.isfinite(gpy) and math.isfinite(indep)
        error = abs(gpy - indep) / abs(indep) if ok and indep != 0 else math.inf
        f.need(same_value(part.get("relative_error"), error),
               f"{tag}: relative_error {part.get('relative_error')!r}, re-derived {error!r}")
        verdict = (threshold(abs(gpy - gp.loglik), rtol * abs(gp.loglik), slack)
                   if gpy is not None and math.isfinite(gpy) else False)
        errors = ["relative_error"]
        if n == POINTS[-1]:
            errors.append("loo_relative_error")
            verdict = combine([verdict, loo_part(part.get("loo_relative_error"), arrays,
                                                 pre + f"B1_loo_{comp}", gp, fit.gpy, f, tag)])
        else:
            f.need("loo_relative_error" not in part,
                   f"{tag}: loo_relative_error at n = {n} (it belongs to n = 64)")
        flag = condition_label(part, gp.condition, f, tag, amplification=fit.amp[kind])
        f.need(part.get("pass") is recorded_pass(part, errors, rtol),
               f"{tag}: pass does not follow from {errors}")
        flags.append(flag)
        verdicts.append(labelled_part(part, verdict, flag, f, tag))
    offset = rec.get("OffsetOnly")
    verdicts.append(b1_offset_only(offset, fit, f, label))
    check_combination(rec, parts, f, label,
                      extra=eta is True and isinstance(offset, dict) and offset.get("pass") is True)
    return Rederived(combine(verdicts), any(flags))


def z0_rounding(gp: GP, amplification: float) -> float:
    """The relative rounding allowed between two float64 predictions of one CMGP in Z0:
    c*kappa*eps*(1 + s^2), relative to the largest entry. Z0's tolerance (1e-10) lies below
    the worst-case bound of a prediction whose terms cancel (c*kappa*eps times the terms' sum,
    1e-8 on small synthetic fits), which would leave every Z0 verdict undecided and let one
    side's predictions stand for the other's. This band is the relative error of a backward
    stable solve, widened by GPy's kernel rounding (kernel_amplification); a prediction by
    GPy's kernel formula stays about 1000 times inside it on the test fits."""
    return NOISE_FACTOR * max(gp.condition, 1.0) * EPS * amplification


def admission_z0(rec: dict, arrays, pre: str, world, fit: AdmissionFit, f: Findings,
                 n: int, ties: Ties) -> Rederived:
    """Z0 from the two CMGP records, the two full joint means and the two covariance blocks
    (protocol, Checks). zero_offset is the point's zero-offset CMGP; purerct's log likelihood
    must be its Cholesky value (a tie, as at a later fit).

    Each stored mean and block must be its own CMGP record's prediction as the checker rebuilds
    it, within z0_rounding plus AGREEMENT of z0_rtol; 1e-8 would let one side stand for the
    other. When both sides are, both verdicts come from the two rebuilt GPs over the full joint
    layout (the covariance in row chunks), borderline only within the sum of the two sides'
    rounding (no band when the two records' used parameters are equal: the rebuilt errors are
    then exactly 0), and both recorded errors must lie within that sum of the rebuilt ones;
    mean_relative_error must also be the stored means' error exactly (b = PureRCT's). When a
    stored side is not its record's prediction, the full-layout errors cannot be rebuilt: a
    recorded pass is refused, a recorded failure is taken as recorded."""
    label = f"Z0@{n}"
    z0_rtol = ADMISSION_SETTINGS["z0_rtol"]
    zo_rec, pr_rec = rec.get("zero_offset"), rec.get("purerct")
    zo_params, pr_params = used_parameters(zo_rec), used_parameters(pr_rec)
    f.need(zo_params is not None and zo_params == used_parameters(fit.record["zero_offset"])
           and zo_rec.get("log_likelihood") == fit.record["zero_offset"].get("log_likelihood"),
           f"{label}: zero_offset is not the point's zero-offset CMGP")
    if not f.need(pr_params is not None, f"{label}: purerct is not a CMGP record"):
        return Rederived(False)
    f.need(pr_rec.get("n_train") == n
           and pr_rec.get("num_outputs") == len(np.unique(fit.train.y32)),
           f"{label}: purerct n_train or num_outputs")
    d_zo, d_pr = rec.get("zero_offset_cov_sha256"), rec.get("purerct_cov_sha256")
    f.need(is_digest(d_zo) and is_digest(d_pr), f"{label}: covariance digests are not SHA-256")
    sides = ("zero_offset", "purerct")
    keys = {w: (pre + f"Z0_{w}_mean", pre + f"Z0_{w}_cov_block") for w in sides}
    if not f.need(all(k in arrays.files for w in sides for k in keys[w]),
                  f"{label}: arrays missing"):
        return Rederived(False)
    mean = {w: np.asarray(arrays[keys[w][0]], dtype=np.float64) for w in sides}
    block = {w: np.asarray(arrays[keys[w][1]], dtype=np.float64) for w in sides}
    gps = {"zero_offset": fit.zero,
           "purerct": GP(pr_rec, fit.train.X, fit.train.arms, fit.train.y32.astype(np.float64))}
    Xc = world.pool_X[fit.cand].astype(np.float64)
    Xr = world.reference_X.astype(np.float32).astype(np.float64)
    X, ts = joint_inputs(Xc, Xr)
    n_p, n_u, _ = ADMISSION_SETTINGS["g1_block"]
    Xb, tb = joint_inputs(Xc[: min(n_p, len(Xc))], Xr[: min(n_u, len(Xr))])
    pr_ll = recorded_float(pr_rec.get("log_likelihood"))
    pr_gp = gps["purerct"]
    ties.add(n, tie_verdict(abs(pr_ll - pr_gp.loglik) if pr_ll is not None
                            and math.isfinite(pr_ll) else math.inf, RTOL * abs(pr_gp.loglik),
                            recompute_slack(pr_gp.condition, pr_gp.loglik_scale,
                                            kernel_amplification(pr_rec, fit.train.X))),
             f"{label} purerct: log likelihood {pr_rec.get('log_likelihood')!r}, the checker's "
             f"Cholesky value {pr_gp.loglik!r}")
    rebuilt, rounding, seen = {}, {}, {}
    for w, gp in gps.items():
        rounding[w] = z0_rounding(gp, kernel_amplification(gp.cmgp, gp.X, Xc, Xr))
        my_mean, _ = joint_mean(gp, X, ts)
        my_cov, _ = joint_cov(gp, Xb, tb)
        rebuilt[w] = my_mean
        seen[w] = max(relative_error(mean[w], my_mean), relative_error(block[w], my_cov))
    agree = {w: seen[w] <= rounding[w] + AGREEMENT * z0_rtol for w in sides}
    mean_error = relative_error(mean["zero_offset"], mean["purerct"])
    f.need(same_value(rec.get("mean_relative_error"), mean_error),
           f"{label}: mean_relative_error {rec.get('mean_relative_error')!r}, the stored means "
           f"give {mean_error!r}")
    cov_rec = recorded_float(rec.get("cov_relative_error"))
    if not f.need(cov_rec is not None and not math.isnan(cov_rec) and cov_rec >= 0,
                  f"{label}: cov_relative_error {rec.get('cov_relative_error')!r}"):
        return Rederived(False)
    if is_digest(d_zo) and d_zo == d_pr:
        f.need(cov_rec == 0.0 and bitwise(arrays[keys["zero_offset"][1]],
                                          arrays[keys["purerct"][1]]),
               f"{label}: equal covariance digests, but cov_relative_error {cov_rec!r} or the "
               "stored blocks differ")
    f.need(rec.get("pass") is recorded_pass(rec, ("mean_relative_error", "cov_relative_error"),
                                            z0_rtol),
           f"{label}: pass does not follow from its two errors")
    if not (agree["zero_offset"] and agree["purerct"]):
        off = [f"{w} (relative {seen[w]:.3g}, allowed {rounding[w] + AGREEMENT * z0_rtol:.3g})"
               for w in sides if not agree[w]]
        f.need(rec.get("pass") is False, f"{label}: recorded pass, but the stored predictions of "
                                         f"{off} are not those of their CMGP records")
        f.not_re_derived(f"{label}: the stored predictions of {off} are not those of their CMGP "
                         "records, so the full-layout errors cannot be rebuilt; the recorded "
                         "failure is taken as recorded")
        return Rederived(False)
    band = rounding["zero_offset"] + rounding["purerct"]
    if zo_params == pr_params:
        # one computation on the same training inputs: the rebuilt errors are exactly 0, and
        # no rounding of the two sides can move them, so the verdicts carry no band
        mean_mine = cov_mine = 0.0
        verdict_band = 0.0
    else:
        mean_mine = relative_error(rebuilt["zero_offset"], rebuilt["purerct"])
        diff, top_full = chunked_cov_error(gps["zero_offset"], gps["purerct"], X, ts)
        cov_mine = diff / top_full if top_full > 0 else math.inf
        verdict_band = band
    allowed = band + 2.0 * AGREEMENT * z0_rtol
    f.need(abs(mean_error - mean_mine) <= allowed + 4.0 * EPS * mean_mine,
           f"{label}: mean_relative_error {mean_error!r}, the rebuilt CMGPs give {mean_mine!r}")
    f.need(abs(cov_rec - cov_mine) <= allowed + 4.0 * EPS * cov_mine,
           f"{label}: cov_relative_error {cov_rec!r}, the rebuilt CMGPs give {cov_mine!r} over "
           "the full layout")
    return Rederived(combine([threshold(mean_mine, z0_rtol, verdict_band),
                              threshold(cov_mine, z0_rtol, verdict_band)]))


def score_slack(blocks: Blocks, delta: float) -> np.ndarray:
    """Per candidate and arm (nc, 2): how far its closed-form score may move when every entry of
    var_y, cov_y_tau and var_tau moves by at most `delta` (first order in the oracle's terms),
    plus the closed form's own rounding of its log terms. A term the rebuild cannot define
    gives an infinite slack (that score cannot be decided)."""
    var_y = np.asarray(blocks.var_y, dtype=np.float64)
    var_tau = np.asarray(blocks.var_tau, dtype=np.float64)
    cov = np.asarray(blocks.cov_y_tau, dtype=np.float64)
    _, valid, _ = oracle_terms(var_y, cov, var_tau)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        y = var_y[:, :, None]
        v = var_tau[None, None, :]
        q = v - cov ** 2 / y
        sens = (0.5 * np.abs(1.0 / v - 1.0 / q) + np.abs(cov) / (y * q)
                + 0.5 * cov ** 2 / (y * y * q))
        own = 0.5 * (np.abs(np.log(v)) + np.abs(np.log(q)))
        total = np.where(valid, delta * sens + NOISE_FACTOR * EPS * own, np.inf)
    return total.sum(axis=2) / max(var_tau.size, 1)


def acquisition_model(fit: AdmissionFit, model: str, world) -> dict:
    """One acquisition model at one admission fit, rebuilt from the fit's CMGP records on every
    candidate (n<n>_cand_rows) and the 512 reference units, float32-rounded covariates in
    float64 (docs/RDESIGN_TRUST_RECORDS.md, Models): tsr (m plus the TSR residual GP), gauss
    (centered, at the checker's v-hat), bma (weights from the fit's recorded GPy log likelihoods
    and the checker's OffsetOnly), zero_offset (the zero-offset CMGP), mix_fixed (0.5, 0.3, 0.2
    over TSR, zero-offset CMGP, OffsetOnly).

    Returns its blocks, its closed-form scores (n_cand, 2), `delta` (how far a block entry from
    another correct float64 computation may lie: c*kappa*eps*(1 + s^2) of the largest prior
    variance, GPy's kernel rounding included), the per-score slack, the training matrices'
    largest condition number, and `undecided` when the checker cannot decide the model (a
    Gaussian beta activation within 1e-6 of z^2 = 1, or a BMA log likelihood that is no
    number)."""
    if model in fit.models:
        return fit.models[model]
    base = fit.models.get("_base")
    if base is None:
        Xc = world.pool_X[fit.cand].astype(np.float64)
        Xr = world.reference_X.astype(np.float32).astype(np.float64)
        m_c, m_r = fit.stage1.m_pool_both(fit.cand), fit.stage1.mu_reference.T
        gps = {"tsr": fit.tsr, "zero_offset": fit.zero}
        base = {"m_c": m_c, "m_r": m_r,
                "tsr": shift_means(gp_blocks(fit.tsr, Xc, Xr), m_c, m_r),
                "zero_offset": gp_blocks(fit.zero, Xc, Xr),
                "amp": {k: kernel_amplification(gp.cmgp, fit.train.X, Xc, Xr)
                        for k, gp in gps.items()},
                "prior": {k: float(np.max(np.diag(prior_at_zero(gp.cmgp))))
                          + float(np.max(gp.noise)) for k, gp in gps.items()}}
        fit.models["_base"] = base
    m_c, m_r, amp, prior = base["m_c"], base["m_r"], base["amp"], base["prior"]
    kappa = {"tsr": fit.tsr.condition, "zero_offset": fit.zero.condition}
    undecided = None
    if model in ("tsr", "zero_offset"):
        blocks = base[model]
        delta = recompute_slack(kappa[model], prior[model], amp[model])
        top_kappa = kappa[model]
    elif model == "gauss":
        mbar = fit.stage1.mbar
        h = fit.train.m - mbar
        trust = gauss_trust(fit.tsr, h)
        blocks = gauss_blocks(base["tsr"], fit.tsr, h, m_c - mbar, m_r - mbar,
                              trust["var_beta"], trust["beta_bar"])
        if trust["valid"] and abs(trust["z2"] - 1.0) < ACTIVATION_BAND:
            undecided = f"the activation v-hat > 0 is within 1e-6 of z^2 = 1 ({trust['z2']!r})"
        reach = blocks.k_star.get("r", 0.0)
        noise = NOISE_FACTOR * max(kappa["tsr"], 1.0) * EPS * amp["tsr"]
        d_var = 0.0
        if trust["v"] > 0:
            b, c = trust["b"], trust["c"]
            d_var = noise * (4.0 * b * b + 3.0 * c) / (c * c) / (1.0 + trust["v"] * c) ** 2
        scale = max(prior["tsr"], largest(blocks.var_y, blocks.var_tau))
        delta = (noise * scale + d_var * reach ** 2
                 + 2.0 * trust["var_beta"] * reach * noise * (reach + largest(h)))
        top_kappa = kappa["tsr"]
    else:
        sig, ll_offset = offset_only(fit.train.eta32, fit.train.arms)
        if model == "bma":
            values = [recorded_float(fit.record[k].get("log_likelihood"))
                      for k in ("tsr", "zero_offset")] + [ll_offset]
            if not all(v is not None and math.isfinite(v) for v in values):
                undecided = "a fit log likelihood is not a finite number"
                values = [0.0, 0.0, 0.0]
            weights = evidence_weights(values)
        else:
            weights = ADMISSION_SETTINGS["fixed_weights"]
        blocks = mixture_blocks([base["tsr"], base["zero_offset"], offset_blocks(m_c, m_r, sig)],
                                weights)
        top_kappa = max(kappa.values())
        scale = max(max(prior.values()), max(sig), largest(blocks.var_y, blocks.var_tau))
        delta = recompute_slack(top_kappa, scale, max(amp.values()))
    scores, _ = closed_form_scores(blocks.var_y, blocks.cov_y_tau, blocks.var_tau)
    out = {"blocks": blocks, "scores": scores, "delta": delta,
           "slack": score_slack(blocks, delta), "kappa": top_kappa, "undecided": undecided}
    fit.models[model] = out
    return out


def score_tie(stored0, stored1, rebuilt: dict, point: int, ties: Ties, label: str) -> None:
    """Stored per-arm scores of every candidate against a rebuilt model's (acquisition_model):
    each score within relative 1e-8 of the largest rebuilt score, listed within its rounding
    slack past that, a mismatch beyond it (undecided models: listed)."""
    stored = np.column_stack([np.asarray(stored0, dtype=np.float64),
                              np.asarray(stored1, dtype=np.float64)])
    mine = rebuilt["scores"]
    if stored.shape != mine.shape or not np.all(np.isfinite(stored)):
        ties.add(point, False, f"{label}: stored scores of shape {stored.shape} are not the "
                               f"{mine.shape} finite scores of every candidate")
        return
    error = np.abs(stored - mine)
    bound = RTOL * float(np.max(np.abs(mine))) if mine.size else 0.0
    within = error <= bound
    unsure = ~within & (error <= bound + rebuilt["slack"])
    verdict = False if (~within & ~unsure).any() else (None if unsure.any() else True)
    if verdict is False and rebuilt["undecided"]:
        verdict = None
    worst = float(np.max(error)) if error.size else 0.0
    ties.add(point, verdict, f"{label}: stored scores are not the model's rebuilt from the fit's "
                             f"CMGP records (largest difference {worst:.3g}, bound {bound:.3g}"
                             + (f"; {rebuilt['undecided']}" if rebuilt["undecided"] else "")
                             + ")")


def admission_scores(cfg, m, n_point, model, check, arrays, world, mech_index, fitted,
                     f: Findings, ties: Ties) -> dict:
    """One ScoreCheck: its attempts at the allowed fits (n, then the later fits while the model
    stays degenerate), each re-derived; conclusive unless the model stayed degenerate at every
    allowed fit (an attempt that raised is not degenerate). Returns the last attempt's O1 and B2
    values for the verdict."""
    tag = f"{model}@{n_point}"
    allowed = [n_point, *LATER_FITS[n_point]]
    out = {"conclusive": True, "o1": False, "b2": False, "b2_inconclusive": False}
    attempts = check.get("attempts")
    if not f.need(isinstance(attempts, list) and attempts
                  and all(isinstance(a, dict) for a in attempts), f"{tag}: no attempts"):
        return out
    ns = [a.get("n") for a in attempts]
    f.need(ns == allowed[: len(ns)], f"{tag}: attempts at fits {ns}, allowed {allowed}")
    for a in attempts[:-1]:
        f.need(a.get("degenerate") is True and not raised(a),
               f"{tag}: the attempt at n = {a.get('n')} is followed by another, but is not "
               "degenerate")
    last = attempts[-1]
    conclusive = raised(last) or last.get("degenerate") is False
    if not raised(last) and last.get("degenerate") is True:
        f.need(ns == allowed, f"{tag}: degenerate at n = {last.get('n')}, but not every allowed "
                              "fit was tried")
    f.need(check.get("conclusive") is conclusive,
           f"{tag}: conclusive {check.get('conclusive')!r}, its attempts give {conclusive}")
    result = None
    for a in attempts:
        if isinstance(a.get("n"), int) and a["n"] in allowed:
            result = attempt_record(cfg, m, a["n"], model, a, arrays, world, mech_index, fitted,
                                    f, ties)
        else:
            result = None
    out["conclusive"] = conclusive
    if conclusive and result is not None:
        out.update(o1=result["o1"], b2=result["b2"], b2_inconclusive=result["b2_label"])
    return out


def attempt_record(cfg, m, n, model, a, arrays, world, mech_index, fitted, f: Findings,
                   ties: Ties) -> dict:
    """One attempt: its stored scores, largest score and degeneracy; when not degenerate, its
    checked candidates (the batch rule's 16 from its own scores, 48 more from stream 11), O1 and,
    for mix_fixed, B2. An attempt that raised has failed O1 (and B2, not inconclusive).

    The stored scores of every candidate, the degeneracy and (but for mix_fixed, whose blocks B2
    compares) the stored O1 blocks must be the named model's at the fit the attempt used,
    rebuilt from that fit's CMGP records (acquisition_model; protocol: "Degeneracy is judged ...
    on that model's own scores")."""
    tag = f"{model}@{n}"
    out = {"o1": False, "b2": False, "b2_label": False}
    f.need(a.get("model") == model, f"{tag}: attempt model {a.get('model')!r}")
    if raised(a):
        f.need(isinstance(a.get("O1"), dict) and a["O1"].get("pass") is False,
               f"{tag}: a failed attempt's O1 did not fail")
        if model == "mix_fixed":
            b2 = a.get("B2") if isinstance(a.get("B2"), dict) else {}
            f.need(b2.get("pass") is False and b2.get("inconclusive") is False,
                   f"{tag}: a failed attempt's B2 did not fail")
        return out
    infix = f"{m}_O1_{model}_n{n}_"
    n_cand = cfg["design"]["n_pool"] - n
    if not f.need(infix + "raw0" in arrays.files and infix + "raw1" in arrays.files,
                  f"{tag}: stored scores missing"):
        return out
    raw0 = np.asarray(arrays[infix + "raw0"], dtype=np.float64)
    raw1 = np.asarray(arrays[infix + "raw1"], dtype=np.float64)
    if not f.need(raw0.shape == raw1.shape == (n_cand,)
                  and bool(np.all(np.isfinite(raw0)) and np.all(np.isfinite(raw1))),
                  f"{tag}: stored scores misshapen or not finite"):
        return out
    top_score = float(max(np.max(raw0), np.max(raw1)))
    threshold_score = ADMISSION_SETTINGS["degenerate_score"]
    degenerate = top_score < threshold_score
    f.need(a.get("largest_score") == top_score and a.get("degenerate") is degenerate,
           f"{tag}: largest_score {a.get('largest_score')!r} or degenerate "
           f"{a.get('degenerate')!r} differ from the stored scores ({top_score!r})")
    fit = fitted(n)
    rebuilt = acquisition_model(fit, model, world) if fit is not None else None
    point = point_of(n)
    if rebuilt is not None:
        score_tie(raw0, raw1, rebuilt, point, ties, f"{tag}")
        mine_top = float(np.max(rebuilt["scores"]))
        if (mine_top < threshold_score) != degenerate:
            near = abs(mine_top - threshold_score) <= float(np.max(rebuilt["slack"]))
            ties.add(point, None if near or rebuilt["undecided"] else False,
                     f"{tag}: degenerate {degenerate} from the stored scores, but the model "
                     f"rebuilt from the fit's CMGP records has largest score {mine_top!r}")
    if degenerate:
        f.need("O1" not in a and "B2" not in a, f"{tag}: a degenerate attempt holds O1 or B2")
        return out
    cand = np.setdiff1d(np.arange(cfg["design"]["n_pool"]), world.order[:n])
    score = np.maximum(raw0, raw1).astype(np.float32)
    top = np.lexsort((world.rank[cand], -score))[:O1_TOP]
    rng = generator(cfg["seeds"]["smoke"], cfg["streams"]["admission_candidates"], mech_index, n,
                    MODELS.index(model))
    positions = checked_positions(len(cand), rng, top)
    key = infix + "positions"
    f.need(key in arrays.files and np.array_equal(np.asarray(arrays[key]), positions),
           f"{tag}: checked positions are not the batch rule's 16 plus 48 from stream 11")
    out["o1"] = o1_record(a.get("O1"), arrays, infix, raw0, raw1, positions,
                          len(world.reference_X), f, tag)
    if rebuilt is not None and model != "mix_fixed":
        o1_blocks_tie(arrays, infix, positions, rebuilt, point, ties, tag)
    if model == "mix_fixed":
        out["b2"], out["b2_label"] = admission_b2(a.get("B2"), m, n, arrays, world, positions,
                                                  raw0, raw1, fit, f)
    return out


def o1_blocks_tie(arrays, infix: str, positions, rebuilt: dict, point: int, ties: Ties,
                  tag: str) -> None:
    """The stored O1 blocks (var_y, cov_y_tau, var_tau of the checked candidates) against the
    rebuilt model's at the same positions: relative 1e-8 of the largest entry compared, listed
    within the rebuild's rounding past it."""
    keys = [infix + k for k in ("var_y", "cov_y_tau", "var_tau")]
    if not all(k in arrays.files for k in keys):
        return                                  # o1_record has failed the attempt already
    blocks = rebuilt["blocks"]
    pairs = [(arrays[keys[0]], blocks.var_y[positions]),
             (arrays[keys[1]], blocks.cov_y_tau[positions]), (arrays[keys[2]], blocks.var_tau)]
    error = joint_relative_error(pairs)
    top = largest(*(mine for _, mine in pairs))
    verdict = tie_verdict(error, RTOL, rebuilt["delta"] / top if top > 0 else math.inf)
    if verdict is False and rebuilt["undecided"]:
        verdict = None
    ties.add(point, verdict, f"{tag}: stored O1 blocks are not the model's rebuilt from the fit's "
                             f"CMGP records (relative {error:.3g})")


def o1_record(rec, arrays, infix: str, raw0, raw1, positions, n_ref: int, f: Findings,
              tag: str) -> bool:
    """O1 from the stored blocks and scores (docs/RDESIGN_TRUST_RECORDS.md, ScoreCheck): bound,
    max_abs_error and arm_agreement re-derived within the oracle's own rounding, and the pass.
    A bound or error that the oracle leaves without a finite value must be null. Returns the O1
    value for the verdict (the recorded pass where the re-derivation is borderline)."""
    rtol = ADMISSION_SETTINGS["rtol"]
    keys = [infix + k for k in ("var_y", "cov_y_tau", "var_tau")]
    if not (f.need(isinstance(rec, dict) and isinstance(rec.get("pass"), bool),
                   f"{tag}: no O1 record with a boolean pass")
            and f.need(all(k in arrays.files for k in keys), f"{tag}: O1 arrays missing")):
        return False
    var_y, cov, var_tau = (np.asarray(arrays[k], dtype=np.float64) for k in keys)
    k = len(positions)
    if not f.need(var_y.shape == (k, 2) and cov.shape == (k, 2, n_ref)
                  and var_tau.shape == (n_ref,), f"{tag}: O1 blocks misshapen"):
        return False
    mine = oracle_agreement(var_y, cov, var_tau, raw0, raw1, positions)
    bound, error = recorded_float(rec.get("bound")), recorded_float(rec.get("max_abs_error"))
    arms = rec.get("arm_agreement")
    rounding = mine["rounding"]

    def agrees(value, theirs, slack) -> bool:
        if value is None or math.isnan(value):
            return False
        if math.isinf(value) or math.isinf(theirs):
            return value == theirs
        return value == theirs or abs(value - theirs) <= slack

    f.need(agrees(bound, mine["bound"], EXACT * abs(mine["bound"]) + rtol * rounding),
           f"{tag}: O1 bound {rec.get('bound')!r}, re-derived {mine['bound']!r}")
    f.need(agrees(error, mine["max_abs_error"], rounding + AGREEMENT * mine["bound"]
                  + 4.0 * EPS * abs(error or 0.0)),
           f"{tag}: O1 max_abs_error {rec.get('max_abs_error')!r}, re-derived "
           f"{mine['max_abs_error']!r}")
    f.need(isinstance(arms, bool)
           and (mine["arm_agreement"] is None or arms is mine["arm_agreement"]),
           f"{tag}: O1 arm_agreement {arms!r}, re-derived {mine['arm_agreement']!r}")
    finite_pair = (error is not None and bound is not None and math.isfinite(error)
                   and math.isfinite(bound))
    f.need(rec["pass"] is bool(finite_pair and error <= bound and arms is True),
           f"{tag}: O1 pass does not follow from its error, bound and arm agreement")
    compare_part(rec["pass"], mine["pass"], f, f"{tag} O1")
    return rec["pass"] if mine["pass"] is None else mine["pass"]


def admission_b2(rec, m, n, arrays, world, positions, raw0, raw1, fit: AdmissionFit | None,
                 f: Findings) -> tuple[bool, bool]:
    """B2 at the fit the attempt used: the fixed-weight mixture (0.5 TSR, 0.3 zero-offset CMGP,
    0.2 OffsetOnly) rebuilt from the checker's own components on B2's block (the checked
    positions, all reference units): its mean against the stored mean block, its closed-form
    blocks against the stored O1 blocks (jointly), and its oracle scores (oracle_scores: no
    term set to zero) against the stored scores at the positions. Returns (B2 pass or
    inconclusive, inconclusive)."""
    label = f"B2 (mix_fixed@{n})"
    rtol = ADMISSION_SETTINGS["rtol"]
    if not f.need(isinstance(rec, dict) and isinstance(rec.get("pass"), bool),
                  f"{label}: no B2 record with a boolean pass"):
        return False, False
    if not f.need(fit is not None, f"{label}: the fit at n = {n} cannot be rebuilt"):
        return False, False
    rows = fit.cand[positions]
    Xc = world.pool_X[rows].astype(np.float64)
    Xr = world.reference_X.astype(np.float32).astype(np.float64)
    m_c, m_r = fit.stage1.m_pool_both(rows), fit.stage1.mu_reference.T
    sig, _ = offset_only(fit.train.eta32, fit.train.arms)
    tsr_b, zero_b = gp_blocks(fit.tsr, Xc, Xr), gp_blocks(fit.zero, Xc, Xr)
    mix = mixture_blocks([shift_means(tsr_b, m_c, m_r), zero_b, offset_blocks(m_c, m_r, sig)],
                         ADMISSION_SETTINGS["fixed_weights"])
    kappa = max(fit.tsr.condition, fit.zero.condition)
    infix = f"{m}_O1_mix_fixed_n{n}_"
    key = f"{m}_B2_mix_fixed_n{n}_mean_block"

    def stored(name, ravel=False):
        if name not in arrays.files:
            return None
        value = np.asarray(arrays[name], dtype=np.float64)
        return value.ravel() if ravel else value

    prior = 4.0 * max(float(np.max(np.diag(prior_at_zero(gp.cmgp)))) + float(np.max(gp.noise))
                      for gp in (fit.tsr, fit.zero))
    actual = np.column_stack([raw0[positions], raw1[positions]])
    scores = oracle_scores(mix.var_y, mix.cov_y_tau, mix.var_tau)
    parts = [part_error(rec.get("mean_relative_error"),
                        [(stored(key, ravel=True), joint_values(mix.mean_c, mix.mean_r))], rtol,
                        kappa, largest(m_c, m_r, tsr_b.mean_c, tsr_b.mean_r, zero_b.mean_c,
                                       zero_b.mean_r), f, f"{label} mean"),
             part_error(rec.get("cov_relative_error"),
                        [(stored(infix + "var_y"), mix.var_y),
                         (stored(infix + "cov_y_tau"), mix.cov_y_tau),
                         (stored(infix + "var_tau"), mix.var_tau)], rtol, kappa,
                        max(prior, largest(mix.var_y, mix.var_tau)), f, f"{label} covariance"),
             part_error(rec.get("score_relative_error"), [(actual, scores)], rtol, kappa,
                        oracle_term_scale(mix.var_y, mix.cov_y_tau, mix.var_tau), f,
                        f"{label} scores")]
    flag = condition_label(rec, kappa, f, label, amplification=max(fit.amp.values()))
    f.need(rec["pass"] is recorded_pass(
        rec, ("mean_relative_error", "cov_relative_error", "score_relative_error"), rtol),
        f"{label}: pass does not follow from its three errors")
    verdict = labelled_part(rec, combine(parts), flag, f, label)
    if flag:
        return True, True
    return (rec["pass"] if verdict is None else verdict), False


def l1_draws(cfg, mech_index: int, d: int) -> dict:
    """The four stream-12 draws of L1, in order (docs/RDESIGN_TRUST_RECORDS.md, L1)."""
    design = cfg["design"]
    rng = generator(cfg["seeds"]["smoke"], cfg["streams"]["l1"], mech_index)
    outcomes = (rng.standard_normal((design["n_pool"], 2)) * 10).astype(np.float32)
    eval_X = rng.uniform(-2.0, 2.0, size=(design["n_eval"], d))
    eval_tau = rng.standard_normal(design["n_eval"])
    obs_y = (rng.standard_normal(design["n_obs"]) * 10).astype(np.float32)
    return {"outcomes": outcomes, "eval_X": eval_X, "eval_tau": eval_tau, "obs_Y": obs_y}


def check_world_inputs(inputs, draws: dict, world: World, arm: str, real, f: Findings) -> None:
    """world_inputs: the digests of what the perturbed world was built from. outcomes_sha256 is
    "its oracle's replacement array": the stream-12 (row, arm) array with the pairs the real
    trajectory revealed (l1.npz's real rows and arms) set back to their real float32 outcomes,
    the array the perturbed oracle serves (protocol, L1 (a): those pairs "keep their outcomes",
    every other potential outcome is replaced). The raw draw is perturbation.outcomes_sha256,
    not this. The OBS outcomes are the replacement for rdesign_zero_offset and the real float32
    OBS outcomes otherwise."""
    if not f.need(isinstance(inputs, dict), f"{arm}: no world_inputs"):
        return
    outcomes = set()
    if real is not None and len(real["rows"]) == len(real["arms"]):
        kept = draws["outcomes"].copy()
        kept[real["rows"], real["arms"]] = world.outcome[real["arms"], real["rows"]]
        outcomes.add(digest(kept))
    else:
        f.need(False, f"{arm}: l1.npz keeps no real rows and arms, so the perturbed oracle's "
                      "replacement array cannot be rebuilt")
    obs = ({digest(draws["obs_Y"])} if arm == "rdesign_zero_offset"
           else {world.digests.get("obs_Y"), world.digests.get("obs_Y_flat")} - {None})
    wrong = [name for name, ok in (
        ("outcomes_sha256", inputs.get("outcomes_sha256") in outcomes),
        ("eval_X_sha256", inputs.get("eval_X_sha256") == digest(draws["eval_X"])),
        ("eval_tau_sha256", inputs.get("eval_tau_sha256") == digest(draws["eval_tau"])),
        ("obs_Y_sha256", inputs.get("obs_Y_sha256") in obs)) if not ok]
    f.need(not wrong, f"{arm}: world_inputs {wrong} are not the digests of the stream-12 draws "
                      "and real outcomes the perturbed world takes")


def l1_arm(cfg, m: str, arm: str, entry, l1, world: World, draws: dict, f: Findings) -> bool:
    """One arm of L1: rows, arms and float64 scores bitwise equal across the two worlds, each
    world's batches following the tie rule from its stored scores, the record's booleans and
    world_inputs; or a world's error, which fails the arm."""
    design = cfg["design"]
    pilot, size = design["pilot"], design["batch"]
    pre = f"{m}_{arm}_"
    if not f.need(isinstance(entry, dict) and isinstance(entry.get("pass"), bool),
                  f"{arm}: no record with a boolean pass"):
        return False
    real = None
    if pre + "real_rows" in l1.files and pre + "real_arms" in l1.files:
        real = {q: np.asarray(l1[pre + f"real_{q}"]).astype(np.int64) for q in ("rows", "arms")}
    if raised(entry):
        error = entry["error"] if isinstance(entry["error"], dict) else {}
        f.need(entry["pass"] is False and error.get("world") in ("real", "perturbed")
               and isinstance(error.get("type"), str) and isinstance(error.get("message"), str),
               f"{arm}: a world's error did not fail L1, or names no world")
        if error.get("world") == "perturbed":
            # "When the perturbed world raised, only the real world's rows and arms are kept."
            kept = sorted(k for k in l1.files if k.startswith(pre + "real_")
                          or k.startswith(pre + "world_"))
            f.need(kept == [pre + "real_arms", pre + "real_rows"],
                   f"{arm}: the perturbed world raised, but l1.npz keeps {kept[:6]}, not only "
                   "the real world's rows and arms")
        if "world_inputs" in entry:
            check_world_inputs(entry["world_inputs"], draws, world, arm, real, f)
        return False
    keys = {w: [pre + f"{w}_{q}" for q in ("rows", "arms")]
            + [pre + f"{w}_s{a}_{k}" for a in (0, 1) for k in (1, 2)] for w in ("real", "world")}
    missing = [x for w in keys for x in keys[w] if x not in l1.files]
    if not f.need(not missing, f"{arm}: missing {missing[:4]}"):
        return False
    data = {w: {q: np.asarray(l1[pre + f"{w}_{q}"]).astype(np.int64) for q in ("rows", "arms")}
            for w in keys}
    rows_eq = bool(np.array_equal(data["real"]["rows"], data["world"]["rows"]))
    arms_eq = bool(np.array_equal(data["real"]["arms"], data["world"]["arms"]))
    scores_eq = all(bitwise(l1[pre + f"real_s{a}_{k}"], l1[pre + f"world_s{a}_{k}"])
                    and l1[pre + f"real_s{a}_{k}"].dtype == np.float64
                    for a in (0, 1) for k in (1, 2))
    for w in keys:
        rows, arms = data[w]["rows"], data[w]["arms"]
        if not f.need(len(rows) == pilot + 2 * size and len(arms) == len(rows)
                      and np.array_equal(rows[:pilot], world.order[:pilot])
                      and np.array_equal(arms[:pilot], world.pool_arms[world.order[:pilot]]),
                      f"{arm} {w}: pilot or length"):
            continue
        for k in (1, 2):
            n_train = pilot + size * (k - 1)
            cand = np.setdiff1d(np.arange(design["n_pool"]), rows[:n_train])
            s0, s1 = l1[pre + f"{w}_s0_{k}"], l1[pre + f"{w}_s1_{k}"]
            if not f.need(s0.shape == s1.shape == (len(cand),),
                          f"{arm} {w}: batch {k} scores misshapen"):
                continue
            chosen = batch_from_scores(s0, s1, cand, world.rank, size)
            f.need(np.array_equal(rows[n_train:n_train + size], chosen["rows"])
                   and np.array_equal(arms[n_train:n_train + size], chosen["arms"]),
                   f"{arm} {w}: batch {k} differs from the tie rule")
    arm_pass = rows_eq and arms_eq and scores_eq
    recorded = [entry.get(k) for k in ("rows", "arms", "scores", "pass")]
    f.need(recorded == [rows_eq, arms_eq, scores_eq, arm_pass]
           and all(isinstance(x, bool) for x in recorded),
           f"{arm}: recorded rows, arms, scores and pass {recorded} differ from the arrays "
           f"{[rows_eq, arms_eq, scores_eq, arm_pass]}")
    check_world_inputs(entry.get("world_inputs"), draws, world, arm, data["real"], f)
    return arm_pass


def check_l1(cfg, record, l1, worlds, checks: Checks) -> bool:
    """L1 on every mechanism: the perturbation digests regenerated from stream 12, then each
    adaptive arm (l1_arm). That the sentinels of (c) and (d) raise on any use leaves no trace in
    the record unless one raised."""
    rec_all = record.get("l1") if isinstance(record.get("l1"), dict) else {}
    ids = [mechanism["id"] for mechanism in cfg["mechanisms"]]
    checks.add("l1", "records cover exactly the mechanisms", sorted(rec_all) == sorted(ids),
               sorted(rec_all))
    stray = [k for k in l1.files if "_perturbed_" in k]
    checks.add("l1", "l1.npz names the perturbed world `world`", not stray, stray[:8] or None)
    all_pass = True
    for mech_index, m in enumerate(ids):
        f = Findings()
        f.not_re_derived(f"L1 {m}: {L1_NOT_RE_DERIVED}")
        name = f"{m} re-derived from l1.npz and stream 12"
        rec, world = rec_all.get(m), worlds.get(m)
        if not (f.need(isinstance(rec, dict) and isinstance(rec.get("pass"), bool),
                       "no L1 record with a boolean pass")
                and f.need(world is not None, "no regenerated data")):
            all_pass = False
            checks.close("l1", name, f)
            continue
        if raised(rec):
            f.need(rec["pass"] is False and rec.get("arms") == {} and "perturbation" not in rec,
                   "an L1 setup error must leave pass false, empty arms and no perturbation")
            all_pass = False
            checks.close("l1", name, f)
            continue
        draws = l1_draws(cfg, mech_index, world.pool_X.shape[1])
        want = {"outcomes_sha256": digest(draws["outcomes"]),
                "eval_X_sha256": digest(draws["eval_X"]),
                "eval_tau_sha256": digest(draws["eval_tau"]),
                "obs_Y_sha256": digest(draws["obs_Y"])}
        f.need(rec.get("perturbation") == want,
               "perturbation digests are not those of the four stream-12 draws")
        arms_rec = rec.get("arms") if isinstance(rec.get("arms"), dict) else {}
        f.need(sorted(arms_rec) == sorted(ADAPTIVE),
               f"arms {sorted(arms_rec)} are not the four adaptive arms")
        mech_pass = True
        for arm in ADAPTIVE:
            mech_pass = l1_arm(cfg, m, arm, arms_rec.get(arm), l1, world, draws, f) and mech_pass
        f.need(rec["pass"] is mech_pass,
               f"recorded pass {rec['pass']}, re-derived {mech_pass}")
        all_pass = all_pass and mech_pass
        checks.close("l1", name, f)
    return all_pass


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------

def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def fnum(text):
    if text is None or text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return "bad"


def fbool(text):
    return {"True": True, "true": True, "1": True, "False": False, "false": False,
            "0": False}.get(text)


def same_number(text, value, rtol=1e-9, atol=0.0) -> bool:
    got = fnum(text)
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return got is None or (isinstance(got, float) and not math.isfinite(got))
    if got is None or got == "bad" or not math.isfinite(got):
        return False
    return abs(got - value) <= max(rtol * max(abs(got), abs(value)), atol)


def is_sealed(mechanism: str, arms, sealed_active: bool) -> bool:
    return sealed_active and mechanism in SEALED_MECHANISMS and any(
        a not in ("uniform", "") for a in arms)


def analysis_table(store: dict) -> dict:
    """(mechanism, seed, arm, budget, estimator) -> the verified estimator record."""
    table = {}
    for (m, seed), unit in store.items():
        for (arm, budget, e), rec in unit["estimators"].items():
            table[(m, seed, arm, budget, e)] = rec
    return table


def relevant_v_zero(cfg, family, alt_est, m, budget, seeds, store) -> bool | None:
    """'identical (no activation)': v = 0 at every relevant fit (protocol, Labels)."""
    design = cfg["design"]

    def final(arm, form):
        return all((store.get((m, s)) or {}).get("vfinal", {}).get((arm, budget, form)) == 0
                   for s in seeds)

    def acquisition():
        ks = [k for k in range(1, design["n_batches"] + 1)
              if design["pilot"] + design["batch"] * (k - 1) < budget]
        return all(all((store.get((m, s)) or {}).get("acq_v", {}).get(k) == 0 for k in ks)
                   for s in seeds)

    if family == "Q1" and alt_est == "GaussBeta":
        return final("uniform", "centered")
    if family == "S6" and alt_est == "GaussBetaRaw":
        return final("uniform", "raw")
    if family == "Q2" and alt_est == "GaussBeta":
        return acquisition()
    if family == "S5" and alt_est == "GaussBeta":
        return acquisition() and final("rdesign_trust_gauss", "centered")
    return None


def recompute_contrasts(cfg, table, seeds, store) -> list[dict]:
    """Every family condition (docs/RDESIGN_TRUST_RECORDS.md, Field conventions): the two cells'
    means over their ok values, the paired test over the complete pairs, the status in the
    protocol's precedence (untested, identical, unresolved, tested), Holm within the family with
    p = 1 for untested, identical and unresolved conditions, and for an untested condition the
    complete-case test and the adversarial imputation."""
    design = cfg["design"]
    alpha = design["alpha"]
    rows = []

    def ok(rec) -> bool:
        return rec.get("status") == "ok" and finite(rec.get("mse"))

    for family, comparisons in FAMILIES:
        members = []
        for mechanism in cfg["mechanisms"]:
            m = mechanism["id"]
            for budget in design["budgets"]:
                for alt_e, alt_a, ref_e, ref_a in comparisons:
                    a = [table.get((m, s, alt_a, budget, alt_e)) or {} for s in seeds]
                    r = [table.get((m, s, ref_a, budget, ref_e)) or {} for s in seeds]
                    alt_ok = [x["mse"] for x in a if ok(x)]
                    ref_ok = [y["mse"] for y in r if ok(y)]
                    pairs = [(x["mse"], y["mse"]) for x, y in zip(a, r) if ok(x) and ok(y)]
                    test = paired([x for x, _ in pairs], [y for _, y in pairs])
                    row = {"family": family, "alternative": f"{alt_e}@{alt_a}",
                           "reference": f"{ref_e}@{ref_a}", "mechanism": m, "budget": budget,
                           "n_expected": len(seeds), "n_pairs": len(pairs), "test": test,
                           "arms": (alt_a, ref_a),
                           "mean_alt": float(np.mean(alt_ok)) if alt_ok else None,
                           "mean_ref": float(np.mean(ref_ok)) if ref_ok else None}
                    if len(pairs) < len(seeds):
                        row["status"] = "untested"
                        row["cc"] = test
                        if alt_ok and ref_ok:
                            hi, lo = max(alt_ok), min(ref_ok)
                            row["adv"] = paired([x["mse"] if ok(x) else hi for x in a],
                                                [y["mse"] if ok(y) else lo for y in r])
                    elif test["all_zero"] and relevant_v_zero(cfg, family, alt_e, m, budget,
                                                              seeds, store):
                        row["status"] = "identical"
                    elif test["zero_variance"]:
                        row["status"] = "unresolved"
                    else:
                        row["status"] = "tested"
                    row["p_used"] = test["p"] if row["status"] == "tested" else 1.0
                    members.append(row)
        if family in DESCRIPTIVE_FAMILIES:
            for row in members:
                row["p_holm"] = None
                row["labels"] = {"descriptive"}
        else:
            for row, p in zip(members, holm([row["p_used"] for row in members])):
                row["p_holm"] = p
                t = row["test"]
                row["labels"] = (label_options(p, t["mean_diff"], t["ci"], row["mean_ref"], alpha)
                                 if row["status"] == "tested" else {row["status"]})
        rows += members
    return rows


def compare_sensitivity(row: dict, other: dict, key: str, scale: float, f: Findings) -> None:
    """An untested row's complete-case (cc_*) and adversarial-imputation (adv_*) columns: "the
    `cc_*` and `adv_*` columns, each empty when its test cannot be computed"
    (docs/RDESIGN_TRUST_RECORDS.md, Field conventions). A test that cannot be computed (fewer
    than two pairs, zero variance, or no ok value on a side for the imputation) leaves every
    column of its group empty, cc_n_pairs and the mean differences included."""
    def empty(*cols):
        return all(other.get(c, "") == "" for c in cols)

    def same(col, value, rtol=1e-9, atol=1e-12 * scale):
        return same_number(other.get(col), value, rtol, atol)

    cc = row.get("cc") or {}
    if cc.get("p") is not None:
        f.need(other.get("cc_n_pairs") == str(row["n_pairs"])
               and same("cc_mean_diff", cc["mean_diff"], 1e-10, 1e-13 * scale)
               and same("cc_ci_low", cc["ci"][0]) and same("cc_ci_high", cc["ci"][1])
               and same("cc_p_raw", cc["p"], 1e-9, 1e-15), f"{key}: complete-case test")
    else:
        f.need(empty("cc_n_pairs", "cc_mean_diff", "cc_ci_low", "cc_ci_high", "cc_p_raw"),
               f"{key}: complete-case columns filled although its test cannot be computed")
    adv = row.get("adv")
    if adv is not None and adv.get("p") is not None:
        f.need(same("adv_mean_diff", adv["mean_diff"], 1e-10, 1e-13 * scale)
               and same("adv_ci_low", adv["ci"][0]) and same("adv_ci_high", adv["ci"][1])
               and same("adv_p_raw", adv["p"], 1e-9, 1e-15), f"{key}: adversarial imputation")
    else:
        f.need(empty("adv_mean_diff", "adv_ci_low", "adv_ci_high", "adv_p_raw"),
               f"{key}: adversarial columns filled although its test cannot be computed")


def compare_contrast(row: dict, other: dict, holm_sealed: bool, f: Findings) -> None:
    """One contrasts.csv row against its re-derivation (docs/RDESIGN_TRUST_RECORDS.md, Field
    conventions): the cells' means on every row; mean_diff, sd_diff and relative_diff over the
    complete pairs; t, df, p_raw and the interval filled by status; the complete-case and
    adversarial columns on untested rows only; S4's bound, margin and no-loss flag."""
    key = (f"{row['family']} {row['alternative']} - {row['reference']} "
           f"{row['mechanism']}@{row['budget']}")
    t = row["test"]
    n = t["n"]
    status = row["status"]
    descriptive = row["family"] in DESCRIPTIVE_FAMILIES
    if holm_sealed:
        status_ok = other.get("status") == "holm_sealed"
    else:   # the protocol defines "identical" for Q1, Q2, S5 and S6 only
        status_ok = other.get("status") == status or (
            descriptive and status == "unresolved" and other.get("status") == "identical")
    f.need(status_ok, f"{key}: status {other.get('status')} != {status}")
    f.need(other.get("n_expected") == str(row["n_expected"])
           and other.get("n_pairs") == str(row["n_pairs"]), f"{key}: n_expected or n_pairs")
    if holm_sealed:
        f.need(other.get("p_holm") == "" and other.get("label") == "", f"{key}: Holm not withheld")
    elif descriptive:
        f.need(other.get("p_holm") == "" and other.get("label") == "descriptive",
               f"{key}: descriptive row label or p_holm")
    else:
        f.need(same_number(other.get("p_holm"), row["p_holm"], 1e-9, 1e-15),
               f"{key}: p_holm {other.get('p_holm')} != {row['p_holm']}")
        f.need(other.get("label") in row["labels"],
               f"{key}: label {other.get('label')} not in {sorted(row['labels'])}")
    scale = max(abs(row["mean_ref"] or 0.0), abs(row["mean_alt"] or 0.0), 1e-300)

    def empty(*cols):
        return all(other.get(c, "") == "" for c in cols)

    def same(col, value, rtol=1e-9, atol=1e-12 * scale):
        return same_number(other.get(col), value, rtol, atol)

    f.need(same("mean_alternative", row["mean_alt"], 1e-10, 1e-13 * scale)
           and same("mean_reference", row["mean_ref"], 1e-10, 1e-13 * scale),
           f"{key}: mean_alternative or mean_reference is not its cell's mean over the ok values")
    f.need(same("mean_diff", t["mean_diff"], 1e-10, 1e-13 * scale),
           f"{key}: mean_diff is not the complete pairs' mean difference")
    # One pair is zero variance ("every complete-pair difference is bitwise equal: then
    # `sd_diff` = 0"); no pair leaves sd_diff empty.
    f.need(same("sd_diff", t["sd"], 1e-10, 1e-13 * scale), f"{key}: sd_diff")
    f.need(same("relative_diff", t["mean_diff"] / row["mean_ref"] if n and row["mean_ref"]
                else None, 1e-9, 1e-12), f"{key}: relative_diff")
    p_one = other.get("p_raw") in ("1", "1.0")
    if status == "tested":
        f.need(same("t", t["t"], 1e-9, 1e-12) and same("df", t["df"], 0.0)
               and same("p_raw", t["p"], 1e-9, 1e-15) and same("ci_low", t["ci"][0])
               and same("ci_high", t["ci"][1]), f"{key}: t, df, p_raw or the interval")
    elif status in ("identical", "unresolved"):
        f.need(same("df", n - 1 if n else None, 0.0) and p_one and empty("t", "ci_low", "ci_high"),
               f"{key}: a zero-variance row fills df and p_raw = 1, not t or an interval")
    else:
        f.need(p_one and empty("t", "df", "ci_low", "ci_high"),
               f"{key}: an untested row has p_raw = 1 and leaves t, df and the interval empty")
    if status == "untested":
        compare_sensitivity(row, other, key, scale, f)
    else:
        f.need(empty("cc_n_pairs", "cc_mean_diff", "cc_ci_low", "cc_ci_high", "cc_p_raw",
                     "adv_mean_diff", "adv_ci_low", "adv_ci_high", "adv_p_raw"),
               f"{key}: complete-case or adversarial columns filled on a complete row")
    if row["family"] != "S4":
        f.need(empty("s4_ci_high_bonferroni", "s4_margin", "s4_no_loss"),
               f"{key}: S4 columns filled")
        return
    bound = t["ci_high_bonf"] if status != "untested" and n >= 2 else None
    margin = 0.10 * row["mean_ref"] if row["mean_ref"] is not None else None
    f.need(same("s4_ci_high_bonferroni", bound), f"{key}: s4_ci_high_bonferroni")
    f.need(same("s4_margin", margin, 1e-12, 1e-15 * scale), f"{key}: s4_margin")
    flag = fbool(other.get("s4_no_loss"))
    if bound is None or margin is None:
        f.need(flag is False, f"{key}: s4_no_loss must be false where no bound exists")
    else:
        near = abs(bound - margin) <= 1e-12 * scale
        f.need(flag is not None and (near or flag == (bound < margin)), f"{key}: s4_no_loss")


def split_rows(path_open: Path, path_sealed: Path, sealed_active: bool, header: list[str],
               checks: Checks, label: str) -> tuple[list[dict], list[dict]] | None:
    if not checks.add("analysis", f"{label} written", path_open.exists()):
        return None
    head, rows = read_csv(path_open)
    checks.add("analysis", f"{label} columns", head == header, head)
    sealed = []
    if sealed_active:
        if checks.add("sealing", f"sealed/{label} written", path_sealed.exists()):
            head_s, sealed = read_csv(path_sealed)
            checks.add("sealing", f"sealed/{label} columns", head_s == header, head_s)
    return rows, sealed


def check_scores_csv(out, sealed_dir, table, store, sealed_active, checks) -> None:
    got = split_rows(out / "scores.csv", sealed_dir / "scores.csv", sealed_active, SCORE_COLUMNS,
                     checks, "scores.csv")
    if got is None:
        return
    open_rows, sealed_rows = got
    expected = {(m, str(seed), arm, str(budget), e): rec
                for (m, seed, arm, budget, e), rec in table.items()}
    for (m, seed), unit in store.items():
        expected[(m, str(seed), "", "", "PureObs")] = {"status": "ok", "mse": unit["pureobs"]}
    f, fs = Findings(), Findings()
    seen_open, seen_sealed = [], []
    for rows, target, seen, sealed_view in ((open_rows, f, seen_open, False),
                                            (sealed_rows, fs, seen_sealed, True)):
        for row in rows:
            key = (row["mechanism"], row["seed"], row["arm"], row["budget"], row["estimator"])
            seen.append(key)
            if not sealed_view:
                target.need(not is_sealed(row["mechanism"], [row["arm"]], sealed_active),
                            f"{key}: a sealed row in the open scores.csv")
            rec = expected.get(key)
            if rec is None:
                target.need(False, f"{key}: no such record")
                continue
            target.need(row["status"] == rec.get("status"), f"{key}: status")
            if rec.get("status") == "ok":
                target.need(same_number(row["mse"], rec.get("mse"), EXACT), f"{key}: mse")
                target.need(row["error_type"] == "", f"{key}: error_type on an ok row")
            else:
                target.need(row["mse"] == ""
                            and row["error_type"] == (rec.get("error") or {}).get("type"),
                            f"{key}: failed row mse or error_type")
            e = row["estimator"]
            gauss = e in ("GaussBeta", "GaussBetaRaw") and rec.get("status") == "ok"
            bma = e in ("BMA", "BMA_LOO") and rec.get("status") == "ok"
            target.need(same_number(row["v"], rec.get("v"), EXACT) if gauss else row["v"] == "",
                        f"{key}: v")
            target.need(same_number(row["beta_bar"], rec.get("beta_bar"), EXACT) if gauss
                        else row["beta_bar"] == "", f"{key}: beta_bar")
            weights = rec.get("weights") if bma else None
            for i, col in enumerate(("w_tsr", "w_purerct", "w_offset_only")):
                target.need(same_number(row[col], weights[i], EXACT) if weights else row[col] == "",
                            f"{key}: {col}")
    wanted_open = {k for k in expected if not is_sealed(k[0], [k[2]], sealed_active)}
    f.need(len(seen_open) == len(set(seen_open)), "scores.csv repeats a row")
    f.need(set(seen_open) == wanted_open,
           f"open rows: {len(wanted_open - set(seen_open))} missing, "
           f"{len(set(seen_open) - wanted_open)} extra")
    checks.close("analysis", "scores.csv re-derived", f)
    if sealed_active:
        fs.need(set(expected) - wanted_open <= set(seen_sealed),
                f"sealed rows missing: {len(set(expected) - wanted_open - set(seen_sealed))}")
        checks.close("sealing", "sealed/scores.csv re-derived", fs, sealed=True)


def cell_stats(values: list[float]) -> dict:
    """cells.csv's statistics: sd_mse with ddof = 1 (none below two values), quantiles by
    NumPy's default linear interpolation."""
    if not values:
        return {"mean_mse": None, "sd_mse": None, "median_mse": None, "q25_mse": None,
                "q75_mse": None}
    x = np.asarray(values, dtype=np.float64)
    return {"mean_mse": float(np.mean(x)),
            "sd_mse": float(np.std(x, ddof=1)) if len(x) > 1 else None,
            "median_mse": float(np.median(x)), "q25_mse": float(np.quantile(x, 0.25)),
            "q75_mse": float(np.quantile(x, 0.75))}


def check_cells_csv(cfg, out, sealed_dir, table, store, seeds, sealed_active, checks) -> None:
    got = split_rows(out / "cells.csv", sealed_dir / "cells.csv", sealed_active, CELL_COLUMNS,
                     checks, "cells.csv")
    if got is None:
        return
    open_rows, sealed_rows = got
    expected = {}
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        for arm in ARMS:
            for e in (UNIFORM_ESTIMATORS if arm == "uniform" else BASE_ESTIMATORS):
                for budget in cfg["design"]["budgets"]:
                    recs = [table.get((m, s, arm, budget, e)) for s in seeds]
                    ok = [r["mse"] for r in recs if r and r.get("status") == "ok"]
                    failed = sum(1 for r in recs if r and r.get("status") == "failed")
                    expected[(m, arm, e, str(budget))] = {
                        "n_ok": len(ok), "n_failed": failed,
                        "n_missing": len(seeds) - len(ok) - failed, **cell_stats(ok)}
        pure = [store[(m, s)]["pureobs"] for s in seeds
                if (m, s) in store and store[(m, s)]["pureobs"] is not None]
        expected[(m, "", "PureObs", "")] = {"n_ok": len(pure), "n_failed": 0,
                                            "n_missing": len(seeds) - len(pure), **cell_stats(pure)}
    f, fs = Findings(), Findings()
    seen_open, seen_sealed = [], []
    for rows, target, seen, sealed_view in ((open_rows, f, seen_open, False),
                                            (sealed_rows, fs, seen_sealed, True)):
        for row in rows:
            key = (row["mechanism"], row["arm"], row["estimator"], row["budget"])
            seen.append(key)
            if not sealed_view:
                target.need(not is_sealed(key[0], [key[1]], sealed_active),
                            f"{key}: a sealed cell in the open cells.csv")
            exp = expected.get(key)
            if exp is None:
                target.need(False, f"{key}: no such cell")
                continue
            target.need(row["n_expected"] == str(len(seeds)) and row["n_ok"] == str(exp["n_ok"])
                        and row["n_failed"] == str(exp["n_failed"])
                        and row["n_missing"] == str(exp["n_missing"]), f"{key}: counts")
            for col in ("mean_mse", "median_mse", "q25_mse", "q75_mse"):
                target.need(same_number(row[col], exp[col], 1e-10), f"{key}: {col}")
            target.need(same_number(row["sd_mse"], exp["sd_mse"], 1e-9), f"{key}: sd_mse")
    wanted_open = {k for k in expected if not is_sealed(k[0], [k[1]], sealed_active)}
    f.need(len(seen_open) == len(set(seen_open)), "cells.csv repeats a cell")
    f.need(set(seen_open) == wanted_open, f"open cells: {len(wanted_open - set(seen_open))} "
                                          f"missing, {len(set(seen_open) - wanted_open)} extra")
    checks.close("analysis", "cells.csv re-derived", f)
    if sealed_active:
        fs.need(set(expected) - wanted_open <= set(seen_sealed), "sealed cells missing")
        checks.close("sealing", "sealed/cells.csv re-derived", fs, sealed=True)


def check_contrasts_csv(cfg, out, sealed_dir, table, store, seeds, sealed_active,
                        checks) -> tuple[list[dict], list[dict]]:
    """Returns the open and the sealed rows as written (for the summaries' label counts)."""
    got = split_rows(out / "contrasts.csv", sealed_dir / "contrasts.csv", sealed_active,
                     CONTRAST_COLUMNS, checks, "contrasts.csv")
    if got is None:
        return [], []
    open_rows, sealed_rows = got
    mine = recompute_contrasts(cfg, table, seeds, store)
    sealed_families = {row["family"] for row in mine
                       if is_sealed(row["mechanism"], row["arms"], sealed_active)}

    def key_of(r):
        return (r["family"], r["alternative"], r["reference"], r["mechanism"], str(r["budget"]))

    open_keyed = {key_of(r): r for r in open_rows}
    sealed_keyed = {key_of(r): r for r in sealed_rows}
    f, fs = Findings(), Findings()
    order_mine = collections.defaultdict(list)
    for row in mine:
        key = key_of(row)
        family_sealed = row["family"] in sealed_families
        if is_sealed(row["mechanism"], row["arms"], sealed_active):
            f.need(key not in open_keyed, f"{key}: a sealed condition in the open contrasts.csv")
        else:
            order_mine[row["family"]].append(key)
            other = open_keyed.get(key)
            if f.need(other is not None, f"{key}: missing from contrasts.csv"):
                compare_contrast(row, other, family_sealed, f)
        if family_sealed:
            other = sealed_keyed.get(key)
            if fs.need(other is not None, f"{key}: missing from sealed/contrasts.csv"):
                compare_contrast(row, other, False, fs)
    f.need(len(open_keyed) == len(open_rows), "open contrasts.csv repeats a condition")
    f.need(len(open_keyed) == sum(len(v) for v in order_mine.values()),
           "open contrasts.csv has extra rows")
    order_open = collections.defaultdict(list)
    for r in open_rows:
        order_open[r["family"]].append(key_of(r))
    f.need(all(order_open[family] == keys for family, keys in order_mine.items()),
           "open contrasts.csv rows are not in the documented order within a family")
    checks.close("analysis", "contrasts.csv re-derived (tests, Holm, labels, S4)", f)
    if sealed_active:
        checks.close("sealing", "sealed/contrasts.csv re-derived", fs, sealed=True)
    return open_rows, sealed_rows


def check_flags_csv(cfg, out, store, seeds, checks) -> None:
    path = out / "batch_flags.csv"
    if not checks.add("analysis", "batch_flags.csv written", path.exists()):
        return
    head, rows = read_csv(path)
    checks.add("analysis", "batch_flags.csv columns", head == FLAG_COLUMNS, head)
    f = Findings()
    got = {(r["mechanism"], r["arm"], r["k"]): r for r in rows}
    expected_keys = set()
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        for arm in ADAPTIVE:
            any_flat = sum(1 for s in seeds if any(
                v[0] for (a, _k), v in (store.get((m, s)) or {}).get("flags", {}).items()
                if a == arm))
            for k in range(1, cfg["design"]["n_batches"] + 1):
                flags = [store[(m, s)]["flags"][(arm, k)] for s in seeds
                         if (m, s) in store and (arm, k) in store[(m, s)]["flags"]]
                key = (m, arm, str(k))
                expected_keys.add(key)
                row = got.get(key)
                if not f.need(row is not None, f"{key}: missing"):
                    continue
                exp = {"n_batches": len(flags), "flat": sum(x[0] for x in flags),
                       "exact_tie": sum(x[1] for x in flags),
                       "single_arm": sum(x[2] for x in flags),
                       "flat_only": sum(1 for x in flags if x[0] and not x[1] and not x[2]),
                       "n_seeds_with_flat_any": any_flat}
                differ = [c for c, v in exp.items() if row.get(c) != str(v)]
                f.need(not differ, f"{key}: {differ}")
    f.need(set(got) == expected_keys and len(got) == len(rows), "batch_flags.csv has extra rows")
    checks.close("analysis", "batch_flags.csv re-derived", f)


def check_bias_csv(out, store, checks) -> None:
    path = out / "bias_regions.csv"
    if not checks.add("analysis", "bias_regions.csv written", path.exists()):
        return
    head, rows = read_csv(path)
    checks.add("analysis", "bias_regions.csv columns", head == BIAS_COLUMNS, head)
    f = Findings()
    got = {(r["mechanism"], r["seed"], r["arm"], r["k"]): r for r in rows}
    expected_keys = set()
    for (m, seed), unit in store.items():
        for (arm, k), exp in unit["bias"].items():
            key = (m, str(seed), arm, str(k))
            expected_keys.add(key)
            row = got.get(key)
            if not f.need(row is not None, f"{key}: missing"):
                continue
            ok = row["n_bought"] == str(exp["n_bought"])
            for col in ("pooled_share", "pooled_benchmark", "arm0_share", "arm1_share",
                        "m3_region_share"):
                value = exp[col]
                ok = ok and (row[col] == "" if value is None else same_number(row[col], value, EXACT))
            f.need(ok, f"{key}: shares differ")
    f.need(set(got) == expected_keys and len(got) == len(rows),
           f"bias_regions.csv rows: {len(expected_keys - set(got))} missing, "
           f"{len(set(got) - expected_keys)} extra")
    checks.close("analysis", "bias_regions.csv re-derived", f)


def significant_digits(text: str) -> int:
    return len(re.split(r"[eE]", text)[0].lstrip("+-").replace(".", "").strip("0"))


def number_reprs(values) -> set[str]:
    return {repr(float(v)) for v in values
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}


def contrast_numbers(row: dict) -> list:
    """Every statistic of one condition: the cells' means, its test, complete cases, imputation,
    relative difference and S4 margin."""
    out = [row.get("mean_alt"), row.get("mean_ref")]
    for test in (row["test"], row.get("cc") or {}, row.get("adv") or {}):
        if not test:
            continue
        ci = test.get("ci") or (None, None)
        out += [test.get(k) for k in ("mean_diff", "sd", "t", "p", "ci_high_bonf")] + list(ci)
    if row["test"].get("mean_diff") is not None and row.get("mean_ref"):
        out.append(row["test"]["mean_diff"] / row["mean_ref"])
    if row.get("mean_ref") is not None:
        out.append(0.10 * row["mean_ref"])
    return out


def arms_of(row: dict) -> list[str]:
    return [str(row.get(c, "")).partition("@")[2] for c in ("alternative", "reference")]


def analysis_needles(cfg, run: Path, seeds: list[int], store: dict) -> dict:
    """While sealed, what no open file may hold: every number of 10 or more significant digits
    that the checker computes for a sealed result (per-seed MSEs, cell statistics, contrast
    statistics, the Holm values of a family with sealed conditions) or that the sealed files
    hold, unless a legitimately open result shares it. Sealed labels are found by family
    (families_with_sealed_conditions), not by number."""
    out, sealed_dir = run / "analysis", run / "analysis" / "sealed"
    table = analysis_table(store)
    sealed, opened = set(), set()
    for (m, seed, arm, budget, e), rec in table.items():
        if rec.get("status") == "ok" and finite(rec.get("mse")):
            (sealed if is_sealed(m, [arm], True) else opened).add(repr(float(rec["mse"])))
    for unit in store.values():
        opened |= number_reprs([unit["pureobs"]])
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        for arm in ARMS:
            for e in (UNIFORM_ESTIMATORS if arm == "uniform" else BASE_ESTIMATORS):
                for budget in cfg["design"]["budgets"]:
                    recs = [table.get((m, s, arm, budget, e)) or {} for s in seeds]
                    stats_ = cell_stats([r["mse"] for r in recs
                                         if r.get("status") == "ok" and finite(r.get("mse"))])
                    values = [stats_["mean_mse"], stats_["sd_mse"], stats_["median_mse"],
                              stats_["q25_mse"], stats_["q75_mse"]]
                    (sealed if is_sealed(m, [arm], True) else opened).update(number_reprs(values))
    rows = recompute_contrasts(cfg, table, seeds, store)
    sealed_families = {r["family"] for r in rows if is_sealed(r["mechanism"], r["arms"], True)}
    for r in rows:
        if is_sealed(r["mechanism"], r["arms"], True):
            sealed.update(number_reprs(contrast_numbers(r)))
            if r["arms"][1] == "uniform":   # a uniform reference cell's mean MSE is open
                opened.update(number_reprs([r["mean_ref"]]))
        else:
            opened.update(number_reprs(contrast_numbers(r)))
        (sealed if r["family"] in sealed_families else opened).update(number_reprs([r["p_holm"]]))
    for name, columns in SEALED_COLUMNS.items():   # the analyzer's own digits of them
        if (sealed_dir / name).exists():
            for row in read_csv(sealed_dir / name)[1]:
                kept = [c for c in columns if not (c == "mean_reference"
                                                   and arms_of(row)[1] == "uniform")]
                sealed.update(NUMBER.findall(",".join(str(row.get(c, "")) for c in kept)))
    for name, arms in (("scores.csv", lambda r: [r.get("arm", "")]),
                       ("cells.csv", lambda r: [r.get("arm", "")]), ("contrasts.csv", arms_of),
                       ("batch_flags.csv", None), ("bias_regions.csv", None)):
        if not (out / name).exists():
            continue
        for row in read_csv(out / name)[1]:
            if arms is None or not is_sealed(row.get("mechanism", ""), arms(row), True):
                opened.update(NUMBER.findall(",".join(str(v) for v in row.values())))
    needles = {s for s in sealed - opened if significant_digits(s) >= 10}
    return {"numbers": needles}


FAMILY_NAMES = tuple(name for name, _ in FAMILIES)
FAMILY_TOKEN = re.compile(r"\b(" + "|".join(sorted(FAMILY_NAMES, key=len, reverse=True))
                          + r")\b")
WORD_OR_INTEGER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
# what a summary may count by family: the labels, and the open rows' holm_sealed status
COUNTED = LABEL_WORDS | {"descriptive", "holm_sealed"}
# An open CSV outside the record page's table with one of these columns holds MSEs or something
# computed from them, so a row of it on a sealed mechanism and an adaptive arm is a sealed row.
MSE_COLUMN = re.compile(r"mse|mean_diff|sd_diff|relative_diff|ci_low|ci_high|p_raw|p_holm|"
                        r"^label$|mean_alternative|mean_reference|best", re.I)
# Finder's folder metadata: written by the operating system, not by the analyzer, and binary.
OS_METADATA = (".DS_Store",)


def label_counts(rows: list[dict]) -> dict:
    """{family: Counter of label, or status when the label is empty} over contrasts.csv rows: the
    counts of SUMMARY.md's table and of summary.json's label_counts in the same directory
    (docs/RDESIGN_TRUST_RECORDS.md, Analysis outputs)."""
    counts: dict = {}
    for row in rows:
        word = row.get("label") or row.get("status") or ""
        counts.setdefault(row.get("family"), collections.Counter())[word] += 1
    return counts


def stated_counts(text: str) -> list[tuple[str, int | None]]:
    """(word, count) for each label or holm_sealed word in a stretch of text, the count being
    the integer next to it: after the word when most such words are followed by one
    ("better 2"), else before it ("2 better"); None when there is no integer on that side.
    "budget 12: better" thus reads as a count of 12."""
    tokens = WORD_OR_INTEGER.findall(text)
    where = [i for i, token in enumerate(tokens) if token.lower() in COUNTED]
    after = sum(1 for i in where if i + 1 < len(tokens) and tokens[i + 1].isdigit())
    before = sum(1 for i in where if i > 0 and tokens[i - 1].isdigit())
    step = 1 if after >= before else -1
    out = []
    for i in where:
        j = i + step
        out.append((tokens[i].lower(),
                    int(tokens[j]) if 0 <= j < len(tokens) and tokens[j].isdigit() else None))
    return out


def sealed_label_lines(text: str, sealed_families: set) -> list[int]:
    """The numbers of the lines of an open text file that give a family with sealed conditions a
    label, read from each stretch of a line that starts at a family's name (up to the next
    family's name) and from markdown tables whose header names labels. Such a family has no
    label in the open rows while the seal holds (its PC rows are holm_sealed), so any label word
    stated for it there, unless with count 0, reports a sealed Holm result."""
    leaks = []
    header = None
    for number, line in enumerate(text.splitlines(), 1):
        stated = []
        cells = [c.strip().strip("*`").strip() for c in line.strip().strip("|").split("|")] \
            if line.strip().startswith("|") else None
        if cells is None:
            header = None
        elif any(c.lower() in COUNTED for c in cells):
            header = [c.lower() for c in cells]
        elif header and not all(re.fullmatch(r":?-*:?", c) for c in cells):
            family = next((c for c in cells if c in FAMILY_NAMES), None)
            if family is not None:
                stated += [(family, word, int(cell)) for word, cell in zip(header, cells)
                           if word in COUNTED and re.fullmatch(r"\d+", cell)]
        marks = list(FAMILY_TOKEN.finditer(line))
        for k, match in enumerate(marks):
            end = marks[k + 1].start() if k + 1 < len(marks) else len(line)
            stated += [(match.group(1), word, count)
                       for word, count in stated_counts(line[match.end():end])]
        if any(family in sealed_families and word in LABEL_WORDS and count != 0
               for family, word, count in stated):
            leaks.append(number)
    return leaks


def count_table_problems(text: str, rows: list[dict], where: str) -> list[str]:
    """A SUMMARY.md's label counts: the table under the heading `## Label counts by family`, the
    only counts read from it (docs/RDESIGN_TRUST_RECORDS.md, Analysis outputs). Its header is
    `| Family | <label> | ... |` with the labels of the same directory's contrasts.csv rows
    sorted, then a separator row, then one row per family that has rows, in the order Q1, Q2,
    S1, ..., S6_descriptive, each cell the number of the family's rows whose label (or, when the
    label is empty, status) is the column's, 0 when none."""
    lines = [line.strip() for line in text.splitlines()]
    at = [i for i, line in enumerate(lines) if line == LABEL_TABLE_HEADING]
    if len(at) != 1:
        return [f"{where}: {len(at)} headings {LABEL_TABLE_HEADING!r}, not one"]
    table = []
    for line in lines[at[0] + 1:]:
        if not line and not table:
            continue
        if not line.startswith("|"):
            break
        table.append([cell.strip() for cell in line.strip("|").split("|")])
    if len(table) < 2 or len(table[1]) != len(table[0]) \
            or not all(re.fullmatch(r":?-+:?", cell) for cell in table[1]):
        return [f"{where}: no table with a header and a separator row under "
                f"{LABEL_TABLE_HEADING!r}"]
    counts = label_counts(rows)
    labels = sorted({word for family in counts.values() for word in family})
    header, body = table[0], table[2:]
    problems = []
    if header != ["Family", *labels]:
        problems.append(f"{where}: header {header}, the rows give {['Family', *labels]}")
    families = [name for name in FAMILY_NAMES if name in counts]
    if [row[0] for row in body] != families:
        problems.append(f"{where}: rows for {[row[0] for row in body]}, the rows give "
                        f"{families} in this order")
    for row in body:
        if len(row) != len(header):
            problems.append(f"{where}: the row of {row[0]} has {len(row) - 1} counts for "
                            f"{len(header) - 1} labels")
        for word, cell in zip(header[1:], row[1:]):
            mine = counts.get(row[0], collections.Counter())[word]
            if cell != str(mine):
                problems.append(f"{where}: {row[0]} {word} {cell}, the rows give {mine}")
    return problems[:20]


def sealed_label_paths(node, families: set, path: tuple = ()) -> int:
    """Values of an open JSON file (summary.json or any other) whose path, every key from the
    top and then the value itself, split into words at every character but letters and
    digits, names a family with sealed conditions and a label word. A count of 0 states
    nothing."""
    if isinstance(node, dict):
        return sum(sealed_label_paths(value, families, path + (str(key),))
                   for key, value in node.items())
    if isinstance(node, list):
        return sum(sealed_label_paths(value, families, path) for value in node)
    if isinstance(node, (int, float)) and not isinstance(node, bool) and node == 0:
        return 0
    words = set(re.findall(r"[A-Za-z0-9]+", " ".join(path + (str(node),))))
    return int(bool(words & families) and bool({w.lower() for w in words} & LABEL_WORDS))


def summary_field(summary: dict, kind: str):
    """The record spec names the summary's fields, not its keys: the first accepted key."""
    for name in SUMMARY_KEYS[kind]:
        if name in summary:
            return summary[name]
    return None


def summary_problems(summary, admission, seeds, found, sealed_active, commit,
                     open_rows) -> list[str]:
    """summary.json against the checker's own results; the messages never echo its values."""
    if not isinstance(summary, dict):
        return ["summary.json is not an object"]
    problems = []
    value = summary_field(summary, "admission")
    if not (admission is not None and (value in ({"pass": ("pass", "passed"),
                                                  "fail": ("fail", "failed")}[admission])
                                       or value is (admission == "pass"))):
        problems.append("admission status is not the re-derived one")
    value = summary_field(summary, "seeds")
    if isinstance(value, dict):
        first = value.get("first", value.get("start"))
        last = value.get("last", value.get("end"))
        ok = bool(seeds) and first == seeds[0] and last == seeds[-1] and value.get(
            "count", len(seeds)) == len(seeds)
    elif isinstance(value, str):
        ok = bool(seeds) and {str(seeds[0]), str(seeds[-1])} <= set(re.findall(r"\d+", value))
    else:
        ok = value == seeds
    if not ok:
        problems.append("seed set is not the decided one")
    if not units_match(summary_field(summary, "units"), found):
        problems.append("units found differ from the unit records")
    value = summary_field(summary, "sealing")
    if isinstance(value, dict):
        value = value.get("active", value.get("sealed"))
    if isinstance(value, str):
        word = value.strip().lower()
        value = (True if word in ("active", "sealed") else
                 False if word in ("lifted", "open", "unsealed", "inactive", "none") else None)
    if value is not sealed_active:
        problems.append("sealing state is not the config's")
    value = summary_field(summary, "commit")
    sealing = summary_field(summary, "sealing")
    if value is None and isinstance(sealing, dict):
        value = next((sealing[k] for k in SUMMARY_KEYS["commit"] if k in sealing), None)
    if not (value in (None, "") if sealed_active else value == commit):
        problems.append("temperature commit is not the config's" if sealed_active
                        else "the temperature commit is not named")
    if not label_counts_equal(summary_field(summary, "labels"), open_rows):
        problems.append("label counts by family differ from the open contrasts.csv rows")
    return problems


def units_match(value, found: set) -> bool:
    per = collections.Counter(m for m, _ in found)

    def count(x):
        return isinstance(x, int) and not isinstance(x, bool)

    if count(value):
        return value == len(found)
    if isinstance(value, dict):
        if "total" in value or "per_mechanism" in value or "by_mechanism" in value:
            per_value = value.get("per_mechanism", value.get("by_mechanism"))
            return ((value.get("total", len(found)) == len(found))
                    and (per_value is None or units_match(per_value, found)))
        return (all(count(v) for v in value.values())
                and {k: v for k, v in value.items() if v} == dict(per))
    if isinstance(value, list):
        got = []
        for x in value:
            if isinstance(x, str) and re.fullmatch(r"[^:]+:\d+", x):
                m, seed = x.split(":")
                got.append((m, int(seed)))
            elif isinstance(x, (list, tuple)) and len(x) == 2 and count(x[1]):
                got.append((str(x[0]), x[1]))
            elif isinstance(x, dict) and count(x.get("seed")):
                got.append((str(x.get("mechanism")), x["seed"]))
        return len(got) == len(value) == len(found) and set(got) == found
    return False


def label_counts_equal(value, rows: list[dict]) -> bool:
    """summary.json's label_counts against the contrasts.csv rows of its directory: by family,
    the label (or status) counts of label_counts exactly; a count of 0, and a family without
    rows, may be absent."""
    if not isinstance(value, dict):
        return False
    got = {}
    for family, counts in value.items():
        if not (isinstance(counts, dict) and all(isinstance(v, int) and not isinstance(v, bool)
                                                 for v in counts.values())):
            return False
        kept = {word: v for word, v in counts.items() if v}
        if kept:
            got[family] = kept
    return got == {family: dict(c) for family, c in label_counts(rows).items()}


def summary_md_lines(text: str, admission, seeds, found: set, expected: set,
                     sealed_active: bool, commit: str) -> list[str]:
    """SUMMARY.md's summary lines, each once and in this order (docs/RDESIGN_TRUST_RECORDS.md,
    Analysis outputs): `- Admission: **<pass|fail>**.`; `- Seeds: <count> (<first>-<last>).`;
    `- Units found: <found> of <expected>.`, or `- Units found: <found> of <expected>; missing:
    <mechanism>:<seed>, ….` (the missing units in any order); then `- **Sealed**: …` while
    sealed, or `- Not sealed: V1 temperature commit <commit>.` once lifted."""
    lines = [line.strip() for line in text.splitlines()]
    units = f"- Units found: {len(found & expected)} of {len(expected)}"
    missing = {f"{m}:{s}" for m, s in expected - found}
    head = units + "; missing: "
    forms = [("- Admission:", f"- Admission: **{admission}**."),
             ("- Seeds:", f"- Seeds: {len(seeds)} ({seeds[0]}-{seeds[-1]})." if seeds else None),
             ("- Units found:", head + ", ".join(sorted(missing)) + "." if missing else units + "."),
             ("- **Sealed**:", "- **Sealed**: …") if sealed_active
             else ("- Not sealed:", f"- Not sealed: V1 temperature commit {commit}.")]

    def ok(prefix: str, form: str | None, line: str) -> bool:
        if prefix == "- **Sealed**:":
            return True
        if prefix == "- Units found:" and missing:
            listed = line[len(head):-1].split(", ")
            return (line.startswith(head) and line.endswith(".")
                    and len(set(listed)) == len(listed) and set(listed) == missing)
        return form is not None and line == form

    problems = []
    if admission not in ("pass", "fail"):
        problems.append("SUMMARY.md: the admission could not be re-derived, so its admission line "
                        "cannot be checked")
        forms = forms[1:]
    last = -1
    for prefix, form in forms:
        at = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        if len(at) != 1:
            problems.append(f"SUMMARY.md: {len(at)} lines start with {prefix!r}, not one")
            continue
        if not ok(prefix, form, lines[at[0]]):
            problems.append(f"SUMMARY.md line {at[0] + 1}: {lines[at[0]]!r}, not {form!r}")
        if at[0] < last:
            problems.append(f"SUMMARY.md line {at[0] + 1}: {prefix!r} is out of the documented "
                            "order")
        last = at[0]
    other = "- Not sealed:" if sealed_active else "- **Sealed**:"
    if any(line.startswith(other) for line in lines):
        problems.append(f"SUMMARY.md: a line starts with {other!r}, but the seal "
                        + ("holds" if sealed_active else "is lifted"))
    return problems


def check_summary(cfg, out: Path, admission, seeds, found, open_rows, sealed_rows,
                  checks) -> None:
    """summary.json and SUMMARY.md re-derived (docs/RDESIGN_TRUST_RECORDS.md, Analysis outputs:
    admission status, seed set, units found, sealing state, label counts by family; once the
    seal lifts the outputs name the commit). While sealed, sealed/ holds its own summary.json
    and SUMMARY.md, whose label counts are the sealed contrasts.csv rows'."""
    sealed_active = sealing_active(cfg)
    commit = (cfg.get("v1") or {}).get("temperature_commit", "")
    expected = {(m["id"], s) for m in cfg["mechanisms"] for s in seeds}
    path_json, path_md = out / "summary.json", out / "SUMMARY.md"
    if checks.add("analysis", "summary.json written", path_json.exists()):
        try:
            summary = json.loads(path_json.read_text())
        except ValueError:
            summary = None
        problems = summary_problems(summary, admission, seeds, found, sealed_active, commit,
                                    open_rows)
        checks.add("analysis", "summary.json re-derived (admission, seeds, units, sealing, "
                               "commit, label counts)", not problems, problems or None)
    if checks.add("analysis", "SUMMARY.md written", path_md.exists()):
        text = path_md.read_text(errors="replace")
        problems = (summary_md_lines(text, admission, seeds, found, expected, sealed_active,
                                     commit)
                    + count_table_problems(text, open_rows, "SUMMARY.md"))
        checks.add("analysis", "SUMMARY.md states the summary", not problems, problems or None)
    if not sealed_active:
        return
    fs = Findings()
    path = out / "sealed" / "summary.json"
    if fs.need(path.exists(), "sealed/summary.json missing"):
        try:
            summary = json.loads(path.read_text())
        except ValueError:
            summary = None
        fs.need(isinstance(summary, dict)
                and label_counts_equal(summary_field(summary, "labels"), sealed_rows),
                "sealed/summary.json: label_counts differ from the sealed contrasts.csv rows")
    path = out / "sealed" / "SUMMARY.md"
    if fs.need(path.exists(), "sealed/SUMMARY.md missing"):
        for problem in count_table_problems(path.read_text(errors="replace"), sealed_rows,
                                            "sealed/SUMMARY.md"):
            fs.need(False, problem)
    checks.close("sealing", "sealed/summary.json and sealed/SUMMARY.md count the sealed "
                            "contrasts.csv rows", fs, sealed=True)


def families_with_sealed_conditions(cfg, sealed_active: bool) -> set:
    """The families holding a sealed condition (Q2, S1, S2, S3 and S5 under the frozen config);
    none once the seal lifts."""
    mechanisms = [m["id"] for m in cfg["mechanisms"]]
    return {name for name, comparisons in FAMILIES
            if any(is_sealed(m, (alt_arm, ref_arm), sealed_active) for m in mechanisms
                   for _, alt_arm, _, ref_arm in comparisons)}


def open_analysis_files(out: Path) -> list[Path]:
    """Every file under OUT/analysis but the sealed/ subtree, this checker's own report and the
    operating system's folder metadata."""
    if not out.is_dir():
        return []
    return sorted(path for path in out.rglob("*")
                  if path.is_file() and path.relative_to(out).parts[0] != "sealed"
                  and path != out / "verification.json" and path.name not in OS_METADATA)


def sealed_csv_rows(text: str) -> int:
    """Rows of an open CSV outside the record page's table that are sealed: the file has a
    mechanism column, an arm (or alternative and reference) column and a column of MSEs or of
    statistics computed from them (MSE_COLUMN), and the row is on M0, M3 or M7 with an adaptive
    arm. Open diagnostics without MSEs (trust states, flags) are not counted."""
    try:
        reader = csv.DictReader(text.splitlines())
        header = [c or "" for c in (reader.fieldnames or [])]
        arm_columns = [c for c in ("arm", "alternative", "reference") if c in header]
        if "mechanism" not in header or not arm_columns \
                or not any(MSE_COLUMN.search(c) for c in header):
            return 0
        return sum(is_sealed(str(row.get("mechanism") or ""),
                             [str(row.get(c) or "").rpartition("@")[2] for c in arm_columns],
                             True) for row in reader)
    except csv.Error:
        return 0


def check_leaks(out: Path, needles: dict, families: set, checks) -> None:
    """While sealed, no open file under OUT/analysis holds a sealed result: every file but
    sealed/ and this checker's verification.json is read, the record page's seven and any other
    (the protocol's descriptive outputs, such as the per-seed best, are not in its table).
    Each must be UTF-8 text (a binary file cannot be shown to hold none) without a sealed
    number; a CSV outside the table holds no sealed row (sealed_csv_rows); no text gives a
    family with sealed conditions a label (sealed_label_lines: "Holm results of a family with
    sealed conditions are released together, when the seal lifts"); no JSON value pairs such a
    family with a label word along its keys (sealed_label_paths)."""
    f, fl = Findings(), Findings()
    numbers = needles.get("numbers", set())
    table_csv = tuple(name for name in OPEN_FILES if name.endswith(".csv"))
    for path in open_analysis_files(out):
        name = path.relative_to(out).as_posix()
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            f.need(False, f"{name} is not UTF-8 text, so it cannot be shown to hold no sealed "
                          "value")
            continue
        found = numbers & set(NUMBER.findall(text))
        f.need(not found, f"{name} holds {len(found)} sealed values")
        if name in table_csv:
            continue
        if path.suffix.lower() == ".csv":
            rows = sealed_csv_rows(text)
            f.need(not rows, f"{name} holds {rows} rows of a sealed mechanism and an adaptive "
                             "arm with MSE columns")
        if path.suffix.lower() == ".json":
            try:
                nodes = sealed_label_paths(json.loads(text), families)
            except ValueError:
                nodes = 0
            fl.need(not nodes, f"{name}: {nodes} values pair a family with sealed conditions "
                               "with a label")
        else:
            lines = sealed_label_lines(text, families)
            fl.need(not lines, f"{name}: lines {lines[:20]} give a family with sealed "
                               "conditions a label")
    checks.close("sealing", "no sealed result in an open file", f)
    checks.close("sealing", "no sealed label in an open file", fl)


def check_analysis(cfg, run: Path, seeds: list[int], store: dict, checks: Checks,
                   admission=None, found: set | None = None, needles: dict | None = None) -> None:
    out = run / "analysis"
    sealed_active = sealing_active(cfg)
    sealed_dir = out / "sealed"
    # While the seal holds the sealed results go to sealed/. Once a commit is recorded
    # "sealed/ is not written and every row is open": the open files' checks below require
    # every row; a sealed/ left from the sealed run (this checker's own sealed report
    # included) is not read and fails nothing.
    if sealed_active:
        checks.add("sealing", "sealed results written to analysis/sealed while the V1 "
                              "temperature is unbound", sealed_dir.is_dir())
    table = analysis_table(store)
    check_scores_csv(out, sealed_dir, table, store, sealed_active, checks)
    check_cells_csv(cfg, out, sealed_dir, table, store, seeds, sealed_active, checks)
    open_rows, sealed_rows = check_contrasts_csv(cfg, out, sealed_dir, table, store, seeds,
                                                 sealed_active, checks)
    check_flags_csv(cfg, out, store, seeds, checks)
    check_bias_csv(out, store, checks)
    families = families_with_sealed_conditions(cfg, sealed_active)
    if sealed_active:
        check_leaks(out, needles or {}, families, checks)
    check_summary(cfg, out, admission, seeds, found if found is not None else set(), open_rows,
                  sealed_rows, checks)


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------

def run_checks(cfg: dict, config_path: Path, run: Path, upstream: Path, tar: Path,
               code_id: str) -> tuple[Checks, dict]:
    checks = Checks()
    report: dict = {}
    icm = None
    if any(m["kind"] != "structural" for m in cfg["mechanisms"]):
        icm = checks.run("binding", "pinned CausalICM.py loaded", load_causal_icm, upstream)
    smoke = cfg["seeds"]["smoke"]
    mech_index = {m["id"]: i for i, m in enumerate(cfg["mechanisms"])}
    worlds = {}
    for mechanism in cfg["mechanisms"]:
        world = checks.run("data", f"smoke-seed regeneration {mechanism['id']}", make_world, cfg,
                           mechanism, smoke, icm)
        if world is not None:
            worlds[mechanism["id"]] = world
    admission = checks.run("admission", "admission re-derivation", check_admission, cfg, run,
                           worlds, checks) or {}
    report["admission_re_derived"] = {k: admission.get(k) for k in ("admission", "recorded", "l1",
                                                                    "pc_inconclusive")}
    smoke_out = checks.run("smoke", "smoke records", check_smoke, cfg, run, worlds,
                           checks) or Smoke(missing=["smoke records unreadable"])
    identities = smoke_out.identities
    recorded_identity = admission_identity(run)
    if recorded_identity is not None:     # a missing or empty identity fails the binding checks
        identities["admission"] = recorded_identity
    seeds = checks.run("seeds", "seed decision", check_seeds, cfg, run, smoke_out,
                       admission.get("recorded"), checks)
    store: dict = {}
    needles: dict = {}
    if seeds:
        found = checks.run("seeds", "unit set", check_unit_set, cfg, run, seeds, checks)
        f_dev = Findings()
        for mechanism in cfg["mechanisms"]:
            for seed in seeds:
                result = checks.run("data", f"unit {mechanism['id']}:{seed}", check_unit, cfg, run,
                                    mechanism, mech_index[mechanism["id"]], seed, icm, checks,
                                    store)
                if result is not None:
                    identities[f"unit {mechanism['id']}:{seed}"] = result["identity"]
                    device = result["tabpfn"].get("device")
                    if device is not None:
                        f_dev.need(str(device).startswith("cuda"),
                                   f"{mechanism['id']}:{seed}: TabPFN device {device}")
        checks.close("binding", "TabPFN ran on CUDA in every unit", f_dev)
        if sealing_active(cfg):
            needles = checks.run("sealing", "sealed values gathered", analysis_needles, cfg, run,
                                 seeds, store) or {}
        checks.run("analysis", "analysis files", check_analysis, cfg, run, seeds, store, checks,
                   admission.get("admission"), found or set(), needles)
    checks.run("binding", "identity", check_identity, cfg, config_path, identities, code_id,
               upstream, tar, checks)
    report["seeds"] = seeds
    report["units_checked"] = len(store)
    report["_needles"] = needles
    return checks, report


def open_view(report: dict, needles: dict) -> dict:
    """The open report: the details of every check on a sealed result give way to a pointer to
    the sealed report, and any sealed number left in a message becomes <sealed>."""
    numbers = needles.get("numbers", set())
    count = 0

    def number(match):
        nonlocal count
        if match.group(0) in numbers:
            count += 1
            return "<sealed>"
        return match.group(0)

    def scrub(value):
        nonlocal count
        if isinstance(value, str):
            return NUMBER.sub(number, value)
        if isinstance(value, (float, np.floating)) and repr(float(value)) in numbers:
            count += 1
            return "<sealed>"
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [scrub(v) for v in value]
        return value

    out = dict(report)
    for key in ("failed", "inconclusive", "not_re_derived"):
        entries = []
        for entry in report.get(key, []):
            entry = dict(entry)
            if entry.get("sealed") and entry.get("detail") not in (None, "", []):
                entry["detail"] = SEALED_DETAIL
                count += 1
            entries.append(entry)
        out[key] = entries
    out = scrub(out)
    out["redacted_details"] = count
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--upstream-tar", type=Path, required=True)
    parser.add_argument("--code-id", required=True, help="full commit SHA of the analyzed code")
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text())
    checks, extra = run_checks(cfg, args.config, args.run, args.upstream, args.upstream_tar,
                               args.code_id)
    needles = extra.pop("_needles", {}) or {}
    failed = [c for c in checks.items if not c["pass"]]
    kinds = collections.Counter(c["kind"] for c in checks.items if c["pass"])
    report = {"pass": checks.ok, "n_checks": len(checks.items), "n_failed": len(failed),
              "passed_by_kind": dict(sorted(kinds.items())),
              "n_inconclusive": len(checks.inconclusive),
              "inconclusive": checks.inconclusive[:500],
              "n_not_re_derived": len(checks.not_re_derived),
              "not_re_derived": checks.not_re_derived[:500], **extra, "failed": failed}
    output = args.run / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    if sealing_active(cfg):
        if extra.get("seeds"):   # the sealed results exist: their details stay sealed
            (output / "sealed").mkdir(exist_ok=True)
            (output / "sealed" / "verification.json").write_text(
                json.dumps(report, indent=1, default=plain) + "\n")
        written = open_view(report, needles)
    else:
        written = report
    (output / "verification.json").write_text(json.dumps(written, indent=1, default=plain) + "\n")
    print(json.dumps({"pass": report["pass"], "n_checks": report["n_checks"],
                      "n_failed": len(failed), "n_inconclusive": report["n_inconclusive"],
                      "admission": extra.get("admission_re_derived", {}).get("admission")}))
    return 0 if checks.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
