"""Analyze the R-Design trust addendum, Step 2 (docs/RDESIGN_TRUST.md).

Reads OUT/admission/admission.json, OUT/seed_decision.json and, for the decided
seeds, the unit records OUT/units/<mechanism>/seed-<seed>.json and .npz
(docs/RDESIGN_TRUST_RECORDS.md). A missing unit leaves its rows out and makes
every condition that needs it "untested"; it is never an error. Units recorded
under another config are refused.

Open results go to DIR (default OUT/analysis): the files and columns of
RDESIGN_TRUST_RECORDS.md, "Analysis outputs" (scores.csv, cells.csv,
contrasts.csv, batch_flags.csv, bias_regions.csv, summary.json, SUMMARY.md),
and the protocol's other descriptive outputs:

  batches.csv            per adaptive arm and batch: treated share, the three flags,
                         ties and near-ties at the 16th score, per-arm score ranges,
                         the acquisition fits' noise variances and likelihoods, the
                         trust state, the frozen trust state and the frozen-trust overlap
  final_fits.csv         per final fit: status, CMGP likelihood and noise, trust state
  trust_shares.csv       shares of fits with v_hat > 0 (final fits; any acquisition fit
                         before a budget), with evidence favouring PureRCT, with an
                         OffsetOnly shortfall, and TSR fits with a kernel parameter at
                         its lower bound
  frozen_overlap.csv     rows and (row, arm) pairs shared with the frozen-trust batch
  bias_region_cells.csv  bias-region shares averaged over seeds
  best_of_three.csv      per-seed best of TSR, PureRCT and PureObs
  pilot_flat_split.csv   Q2, S1 and S2 conditions split by a flat shared pilot TSR fit
  runtime.csv            unit, Stage-1, shared-pilot and per-arm seconds

Sealing ("Sequencing with V1"): while the config's [v1] temperature_commit is
empty, a row whose mechanism is M0, M3 or M7 and that involves an adaptive arm is
written only to DIR/sealed/, as is everything computed from such a row's MSE:
sealed/scores.csv, cells.csv, best_of_three.csv and pilot_flat_split.csv hold the
sealed rows; sealed/contrasts.csv holds every row of the families with a sealed
condition (Q2, S1, S2, S3, S5) with their Holm values and labels, whose PC rows
stay in the open contrasts.csv with p_holm and label empty and status holm_sealed;
sealed/summary.json and sealed/SUMMARY.md hold their label counts. A non-empty
temperature commit must be a 40-character SHA; then nothing is sealed and
sealed/ is not written, and a unit's config hash is accepted only if it equals
the hash of the given (edited) config with that one value emptied again: units run
under the edited config are refused, and an edit that cannot be re-emptied to a
config differing in nothing else is an error.

Interpretation (SUMMARY.md and sealed/SUMMARY.md, from the rows each file holds):
each M3 "better" whose alternative is a trust estimator or arm is listed with the
same contrast at PC, and counts as useful trust updating only if PC is not "worse";
each "worse" at PC, M0 or M7 of a trust estimator or arm against the fixed offset
(reference TSR or rdesign: Q1, Q2, S5, S6) is listed as discarding a useful offset.

Statistics (protocol, Analysis): seed-paired differences of target CATE MSE,
alternative minus reference; two-sided paired t-tests with Holm at alpha within
each family, conditions ordered by mechanism, budget, then comparison. p_raw = 1
for untested, identical and unresolved conditions. Precedence: untested (a
missing or failed pair), identical (every paired difference exactly zero and
v_hat = 0 at every relevant fit; Gaussian beta comparisons of Q1, Q2, S5 and S6
only), unresolved (zero paired variance otherwise, or fewer than two pairs),
then negligible, better or worse, inconclusive. Zero paired variance means
bitwise-equal differences. Identical and unresolved conditions keep their means,
sd_diff (0) and df = n_pairs - 1, without t or CI. mean_alternative and
mean_reference are the two cells' means over every ok value (the cells.csv
means; for a complete condition, the pair means), so relative_diff = mean_diff /
mean_reference is relative to the reference cell's mean and S4's margin is 10% of
PureRCT's mean MSE in that cell, untested conditions included. For an untested
condition, n_pairs, mean_diff and sd_diff describe its complete pairs, as in
Stage 0; the cc_* and adv_* columns hold the complete-case test and the adversarial
imputation (every value that is not ok, failed or missing, imputed: the
alternative to the largest ok MSE of its cell, the reference to the smallest).
A sensitivity test with fewer than two pairs or zero variance has its mean but
no CI or p. S4: the Bonferroni upper bound uses the t quantile 1 - alpha/(2 m)
over the m = 16 S4 conditions and is computed for every complete condition
(zero variance gives the mean difference); an untested condition has no bound
and s4_no_loss false.

Usage:
  python analyze_rdesign_trust.py --config C --run OUT --upstream U [--output OUT/analysis]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

UNIT_SCHEMA = "rdesign_trust_unit_v1"
ANALYSIS_SCHEMA = "rdesign_trust_analysis_v1"
MECHANISMS = ("M0", "M3", "M7", "PC")
SEALABLE = ("M0", "M3", "M7")
ARMS = ("uniform", "rdesign", "rdesign_zero_offset", "rdesign_trust_gauss", "rdesign_trust_bma")
ADAPTIVE = ARMS[1:]
TRUST_ARMS = ("rdesign_trust_gauss", "rdesign_trust_bma")
TSR_ARMS = ("rdesign", "rdesign_trust_gauss", "rdesign_trust_bma")   # arms with a TSR acquisition fit
PRIMARY = ("TSR", "PureRCT", "GaussBeta", "BMA")
SECONDARY = ("GaussBetaRaw", "BMA_LOO")
GAUSS = ("GaussBeta", "GaussBetaRaw")
WEIGHTED = ("BMA", "BMA_LOO")
TRUST_ESTIMATORS = GAUSS + WEIGHTED
POSITIVE_CONTROLS = ("PC", "M0", "M7")   # where a "worse" reads as discarding a useful offset
COMPONENTS = ("TSR", "PureRCT", "OffsetOnly")
BAND = 0.05                    # the smallest effect of interest: +-5% of the reference cell's mean
S4_MARGIN = 0.10               # S4 no-loss margin: 10% of PureRCT's mean MSE
KERNEL_LOWER_BOUND = 1e-3      # the authors' CMGP kernel bounds [1e-3, 1e3] (cmgp.py, 693-697)
LOWER_BOUND_RTOL = 1e-3
EPSILON_PER_ROW = 1e-6         # epsilon = n * 1e-6 / min_t sigma2_t nats (What the trust models can change)
HOLM_SEALED = "holm_sealed"
SCRIPT = Path(__file__).resolve()

# Families of the protocol's analysis table, in table order. A comparison is
# (alternative estimator, alternative arm, reference estimator, reference arm,
# relevant fits). The relevant fits are where v_hat = 0 makes the comparison
# "identical (no activation)" (protocol, Labels): ("final", arm, estimator) is the
# final fit of that estimator on that arm at the condition's budget, and
# ("acquisition", arm) the arm's acquisition fits before that budget (batches
# 1..K). An empty tuple means the label cannot apply. S6_descriptive has no Holm;
# its relevant fits (both Gaussian beta forms) extend the Labels paragraph.
FAMILIES = (
    ("Q1", True, (
        ("GaussBeta", "uniform", "TSR", "uniform", (("final", "uniform", "GaussBeta"),)),
        ("BMA", "uniform", "TSR", "uniform", ()))),
    ("Q2", True, (
        ("GaussBeta", "rdesign_trust_gauss", "GaussBeta", "rdesign",
         (("acquisition", "rdesign_trust_gauss"),)),
        ("BMA", "rdesign_trust_bma", "BMA", "rdesign", ()))),
    ("S1", True, (("TSR", "rdesign", "TSR", "uniform", ()),)),
    ("S2", True, (("TSR", "rdesign", "TSR", "rdesign_zero_offset", ()),)),
    ("S3", True, (
        ("GaussBeta", "rdesign_trust_gauss", "GaussBeta", "uniform", ()),
        ("BMA", "rdesign_trust_bma", "BMA", "uniform", ()))),
    ("S4", True, (
        ("GaussBeta", "uniform", "PureRCT", "uniform", ()),
        ("BMA", "uniform", "PureRCT", "uniform", ()))),
    ("S5", True, (
        ("GaussBeta", "rdesign_trust_gauss", "TSR", "rdesign",
         (("acquisition", "rdesign_trust_gauss"), ("final", "rdesign_trust_gauss", "GaussBeta"))),
        ("BMA", "rdesign_trust_bma", "TSR", "rdesign", ()))),
    ("S6", True, (
        ("GaussBetaRaw", "uniform", "TSR", "uniform", (("final", "uniform", "GaussBetaRaw"),)),
        ("BMA_LOO", "uniform", "TSR", "uniform", ()))),
    ("S6_descriptive", False, (
        ("GaussBetaRaw", "uniform", "GaussBeta", "uniform",
         (("final", "uniform", "GaussBetaRaw"), ("final", "uniform", "GaussBeta"))),
        ("BMA_LOO", "uniform", "BMA", "uniform", ()))),
)
SEALED_FAMILIES = tuple(name for name, _, comparisons in FAMILIES
                        if any(c[1] != "uniform" or c[3] != "uniform" for c in comparisons))
SPLIT_FAMILIES = ("Q2", "S1", "S2")

SCORE_FIELDS = ("mechanism", "seed", "arm", "budget", "estimator", "status", "mse", "error_type",
                "v", "beta_bar", "w_tsr", "w_purerct", "w_offset_only")
CELL_FIELDS = ("mechanism", "arm", "estimator", "budget", "n_expected", "n_ok", "n_failed",
               "n_missing", "mean_mse", "sd_mse", "median_mse", "q25_mse", "q75_mse")
CONTRAST_FIELDS = ("family", "alternative", "reference", "mechanism", "budget", "n_expected",
                   "n_pairs", "mean_alternative", "mean_reference", "mean_diff", "relative_diff",
                   "sd_diff", "ci_low", "ci_high", "t", "df", "p_raw", "p_holm", "status", "label",
                   "cc_n_pairs", "cc_mean_diff", "cc_ci_low", "cc_ci_high", "cc_p_raw",
                   "adv_mean_diff", "adv_ci_low", "adv_ci_high", "adv_p_raw",
                   "s4_ci_high_bonferroni", "s4_margin", "s4_no_loss")
FLAG_FIELDS = ("mechanism", "arm", "k", "n_batches", "flat", "exact_tie", "single_arm",
               "flat_only", "n_seeds_with_flat_any")
BIAS_FIELDS = ("mechanism", "seed", "arm", "k", "n_bought", "pooled_share", "pooled_benchmark",
               "arm0_share", "arm1_share", "m3_region_share")
CMGP_FIELDS = ("noise0", "noise1", "log_likelihood", "optimizer_status")
GAUSS_FIELDS = ("v", "z2", "beta_bar", "var_beta", "b", "c", "valid")
BMA_FIELDS = ("w_tsr", "w_purerct", "w_offset_only", "ll_tsr", "ll_purerct", "ll_offset_only",
              "delta_offset_only", "delta_purerct", "offset_only_noise0", "offset_only_noise1",
              "offset_only_epsilon", "offset_only_shortfall", "evidence_favours_purerct")
BATCH_FIELDS = (("mechanism", "seed", "arm", "k", "n_train", "n_candidates", "shared_pilot_fit",
                 "treated_share", "candidate_treated_share", "flat", "exact_tie", "single_arm",
                 "score16", "score17", "n_tied16", "n_near16", "s0_min", "s0_max", "s1_min",
                 "s1_max", "largest_score", "score_span", "invalid_log_terms0",
                 "invalid_log_terms1")
                + tuple(f"tsr_{f}" for f in CMGP_FIELDS) + ("tsr_kernel_at_lower_bound",)
                + tuple(f"zero_offset_{f}" for f in CMGP_FIELDS) + GAUSS_FIELDS + BMA_FIELDS
                + ("frozen_v", "frozen_var_beta", "frozen_w_tsr", "frozen_w_purerct",
                   "frozen_w_offset_only", "frozen_rows_agree", "frozen_pairs_agree",
                   "fit_seconds", "model_seconds", "score_seconds"))
FINAL_FIELDS = (("mechanism", "seed", "arm", "budget", "estimator", "status", "error_type",
                 "fit_seconds", "predict_seconds", "cmgp_n_train", "cmgp_log_likelihood",
                 "cmgp_noise0", "cmgp_noise1", "cmgp_optimizer_status",
                 "tsr_kernel_at_lower_bound", "centered") + GAUSS_FIELDS + BMA_FIELDS
                + ("loo_tsr", "loo_purerct", "loo_offset_only"))
SHARE_FIELDS = ("mechanism", "arm", "fit", "index", "estimator", "quantity", "n", "count", "share")
OVERLAP_FIELDS = ("mechanism", "arm", "k", "n_batches", "mean_rows_agree", "mean_pairs_agree",
                  "min_pairs_agree", "n_all_pairs_agree")
BIAS_CELL_FIELDS = ("mechanism", "arm", "k", "n_seeds", "mean_pooled_share",
                    "mean_pooled_benchmark", "n_arm0", "mean_arm0_share", "n_arm1",
                    "mean_arm1_share", "mean_m3_region_share")
BEST_FIELDS = ("mechanism", "arm", "budget", "n_expected", "n_complete", "best_tsr",
               "best_purerct", "best_pureobs", "n_tied")
SPLIT_FIELDS = ("family", "alternative", "reference", "mechanism", "budget", "pilot_flat",
                "n_seeds", "n_pairs", "mean_alternative", "mean_reference", "mean_diff",
                "sd_diff")
RUNTIME_FIELDS = (("mechanism", "seed", "unit_seconds", "stage1_seconds", "shared_pilot_seconds")
                  + tuple(f"{arm}_seconds" for arm in ARMS) + ("max_gpu_memory_bytes",))


# ----------------------------------------------------------------------------
# configuration, sealing and records
# ----------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    """Read configs/rdesign_trust.toml and check what the analysis relies on."""
    cfg = tomllib.loads(Path(path).read_text())
    if tuple(m["id"] for m in cfg["mechanisms"]) != MECHANISMS:
        raise ValueError(f"mechanisms must be {MECHANISMS}, in this order")
    design = cfg["design"]
    if tuple(design["arms"]) != ARMS:
        raise ValueError(f"arms must be {ARMS}")
    budgets = list(design["budgets"])
    if (budgets != sorted(set(budgets))
            or any(b <= design["pilot"] or (b - design["pilot"]) % design["batch"] for b in budgets)
            or budgets[-1] != design["pilot"] + design["batch"] * design["n_batches"]):
        raise ValueError("every budget must end a batch, and the last ends the trajectory")
    seeds = cfg["seeds"]
    main = list(range(seeds["main_start"], seeds["main_start"] + seeds["main_count"]))
    cfg["_seed_sets"] = (main, main[: seeds["fallback_count"]])
    return cfg


def seal_state(cfg: dict) -> tuple[bool, str]:
    """(sealed, commit): sealed while [v1] temperature_commit is empty (fail closed)."""
    commit = str(cfg.get("v1", {}).get("temperature_commit") or "")
    if not commit:
        return True, ""
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("[v1] temperature_commit must be empty or a 40-character commit SHA")
    return False, commit


def accepted_config_hashes(path: Path, commit: str) -> set[str]:
    """The one config SHA-256 a unit may carry (protocol, Sequencing with V1, Rules).

    While [v1] temperature_commit is empty: the config file as given, the frozen config.
    Once a commit is recorded: only the hash of the edited config with that one value
    emptied again. A unit run under the edited config itself is refused. The value must
    re-empty exactly: one line `temperature_commit = "<commit>"`, whose emptying gives a
    config that parses as the edited one with that value "" and nothing else changed.
    Otherwise the edit changed more than that value, and this raises.
    """
    raw = Path(path).read_bytes()
    if not commit:
        return {hashlib.sha256(raw).hexdigest()}
    edited = raw.decode("utf-8")
    text, count = re.subn(r'(?m)^(temperature_commit[ \t]*=[ \t]*)"' + re.escape(commit) + '"',
                          r'\1""', edited)
    expected = tomllib.loads(edited)
    expected.setdefault("v1", {})["temperature_commit"] = ""
    line = f'temperature_commit = "{commit}"'
    if count != 1:
        raise ValueError("the config differs from the frozen config by more than [v1] "
                         f"temperature_commit: expected exactly one line {line}, found {count}")
    if tomllib.loads(text) != expected:
        raise ValueError("the config differs from the frozen config by more than [v1] "
                         f"temperature_commit: the one line {line} is not [v1]'s value")
    return {hashlib.sha256(text.encode("utf-8")).hexdigest()}


def estimators_of(arm: str) -> tuple[str, ...]:
    return PRIMARY + SECONDARY if arm == "uniform" else PRIMARY


def batches_before(budget: int, design: dict) -> int:
    """K: the number of batches bought before a budget is reached."""
    return (budget - design["pilot"]) // design["batch"]


def array_sha256(*arrays: np.ndarray) -> str:
    """rdesign_stage0_run.array_sha256: SHA-256 over each array's dtype, shape and bytes."""
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.dtype).encode() + str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def check_unit(record: dict, cfg: dict, mechanism: str, seed: int, accepted: set[str],
               path: Path) -> None:
    """Refuse a record that is not a complete main unit of this config and layout."""
    design = cfg["design"]
    if (record.get("schema") != UNIT_SCHEMA or record.get("smoke") is not False
            or record.get("status") != "complete" or record.get("mechanism") != mechanism
            or record.get("seed") != seed):
        raise ValueError(f"{path} is not a complete main-run unit of {mechanism}:{seed}")
    if record["identity"]["harness"]["config"] not in accepted:
        lifted = (" (a V1 temperature commit is recorded: only units run under the frozen "
                  "config, the edited config with that value emptied again, are accepted)"
                  if (cfg.get("v1") or {}).get("temperature_commit") else "")
        raise ValueError(f"{path} was run with a different config{lifted}")
    if set(record["trajectories"]) != set(ARMS):
        raise ValueError(f"{path} does not hold the five arms")
    pilot, size = list(record["data"]["pilot_rows"]), design["batch"]
    if len(pilot) != design["pilot"]:
        raise ValueError(f"{path}: the pilot has {len(pilot)} rows")
    for arm, traj in record["trajectories"].items():
        rows, arms = traj["rows"], traj["arms"]
        if rows[: design["pilot"]] != pilot or len(rows) != len(arms):
            raise ValueError(f"{path}: {arm} does not start with the shared pilot")
        if traj["status"] == "complete" and len(rows) != design["budgets"][-1]:
            raise ValueError(f"{path}: complete {arm} trajectory of {len(rows)} rows")
        if arm == "uniform":
            if traj["batches"]:
                raise ValueError(f"{path}: uniform has batch records")
            continue
        if len(rows) != design["pilot"] + size * len(traj["batches"]):
            raise ValueError(f"{path}: {arm} rows and batches disagree")
        for k, batch in enumerate(traj["batches"], start=1):
            start = design["pilot"] + (k - 1) * size
            if (batch["k"] != k or batch["rows"] != rows[start: start + size]
                    or batch["arms"] != arms[start: start + size]):
                raise ValueError(f"{path}: {arm} batch {k} differs from its trajectory")
    finals = {}
    for final in record["finals"]:
        key = (final["arm"], final["budget"])
        if key in finals:
            raise ValueError(f"{path}: duplicate final {key}")
        if set(final["estimators"]) != set(estimators_of(final["arm"])):
            raise ValueError(f"{path}: final {key} has estimators {sorted(final['estimators'])}")
        finals[key] = final
    if set(finals) != {(arm, b) for arm in ARMS for b in design["budgets"]}:
        raise ValueError(f"{path}: finals do not cover every arm and budget")


NPZ_KEYS = ("stage1_mu0_pool", "stage1_mu1_pool", "stage1_tau_eval", "eval_tau") + tuple(
    f"y__{arm}" for arm in ARMS)


def load_units(cfg: dict, run: Path, seeds: list[int], accepted: set[str]):
    """Map (mechanism, seed) to its record and the arrays the analysis reads; list absences."""
    units, missing = {}, []
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        for seed in seeds:
            path = Path(run) / "units" / m / f"seed-{seed}.json"
            if not path.exists():
                missing.append(f"{m}:{seed}")
                continue
            record = json.loads(path.read_text())
            check_unit(record, cfg, m, seed, accepted, path)
            npz = path.with_suffix(".npz")
            if not npz.exists():
                raise ValueError(f"{npz} is missing although {path} marks the unit complete")
            with np.load(npz, allow_pickle=False) as data:
                arrays = {key: np.asarray(data[key]) for key in NPZ_KEYS}
            for arm in ARMS:
                if len(arrays[f"y__{arm}"]) != len(record["trajectories"][arm]["rows"]):
                    raise ValueError(f"{npz}: y__{arm} does not match the trajectory")
            units[(m, seed)] = {"mechanism": mechanism, "record": record, "arrays": arrays}
    return units, missing


def build_tables(units: dict) -> tuple[dict, dict]:
    """Estimator records by (mechanism, seed, arm, budget, name); PureObs MSE by (mechanism, seed).

    PureObs is the Stage-1 CATE: mean((float64(stage1_tau_eval) - eval_tau)^2).
    """
    finals, pureobs = {}, {}
    for (m, seed), unit in units.items():
        for final in unit["record"]["finals"]:
            for name, est in final["estimators"].items():
                finals[(m, seed, final["arm"], final["budget"], name)] = est
        a = unit["arrays"]
        value = float(np.mean((np.asarray(a["stage1_tau_eval"]).astype(np.float64)
                               - np.asarray(a["eval_tau"], dtype=np.float64)) ** 2))
        pureobs[(m, seed)] = value if math.isfinite(value) else None
    return finals, pureobs


def mse_of(finals: dict, pureobs: dict, m: str, seed: int, arm: str, budget, name: str):
    """The MSE of an ok estimator, or None (failed, non-finite or missing unit)."""
    if name == "PureObs":
        return pureobs.get((m, seed))
    est = finals.get((m, seed, arm, budget, name))
    if est is None or est.get("status") != "ok":
        return None
    value = est.get("mse")
    return float(value) if value is not None and math.isfinite(value) else None


def sealed_row(mechanism: str, *arms: str) -> bool:
    """A row is sealed when its mechanism is M0, M3 or M7 and it involves an adaptive arm."""
    return mechanism in SEALABLE and any(arm not in ("", "uniform") for arm in arms)


def arm_of(label: str) -> str:
    return label.split("@", 1)[1]


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------

def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, monotone and capped at 1."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def t_summary(diff) -> dict:
    """Mean, sd and, with at least two values and positive sd, the paired t-test.

    Differences that are all bitwise equal have zero variance exactly (their float
    mean and sd can be off by an ulp, which would give a huge t)."""
    diff = np.asarray(diff, dtype=np.float64)
    out = {"n": int(len(diff))}
    if not len(diff):
        return out
    if (diff == diff[0]).all():
        out["mean"] = float(diff[0])
        if len(diff) > 1:
            out["sd"] = 0.0
        return out
    out["mean"] = float(diff.mean())
    if len(diff) > 1:
        out["sd"] = float(diff.std(ddof=1))
        if out["sd"] > 0:
            n = len(diff)
            se = out["sd"] / math.sqrt(n)
            t = out["mean"] / se
            half = float(stats.t.ppf(0.975, n - 1)) * se
            out.update(se=se, t=t, df=n - 1, p=float(2 * stats.t.sf(abs(t), n - 1)),
                       ci_low=out["mean"] - half, ci_high=out["mean"] + half)
    return out


def adversarial(alternative: list, reference: list) -> dict | None:
    """Every value that is not ok imputed: alternative to its cell's largest ok MSE,
    reference to its cell's smallest. None when a cell has no ok value."""
    ok_a = [a for a in alternative if a is not None]
    ok_r = [r for r in reference if r is not None]
    if not ok_a or not ok_r:
        return None
    high, low = max(ok_a), min(ok_r)
    return t_summary([(high if a is None else a) - (low if r is None else r)
                      for a, r in zip(alternative, reference)])


def no_activation(units: dict, finals: dict, m: str, seeds: list[int], budget: int, rules,
                  design: dict) -> bool:
    """True when v_hat = 0 at every relevant fit of every seed (protocol, Labels)."""
    if not rules or not seeds:
        return False
    k_max = batches_before(budget, design)
    for seed in seeds:
        unit = units.get((m, seed))
        if unit is None:
            return False
        for rule in rules:
            if rule[0] == "final":
                est = finals.get((m, seed, rule[1], budget, rule[2]))
                if est is None or est.get("status") != "ok" or est.get("v") != 0.0:
                    return False
            else:
                batches = unit["record"]["trajectories"][rule[1]]["batches"]
                if len(batches) < k_max or any((b.get("trust") or {}).get("v") != 0.0
                                               for b in batches[:k_max]):
                    return False
    return True


def cell_mean(values: list):
    """The mean of a cell's ok MSEs (cells.csv mean_mse), or None when none is ok."""
    ok = np.array([v for v in values if v is not None], dtype=np.float64)
    return float(ok.mean()) if len(ok) else None


def contrast_row(family: str, comparison: tuple, m: str, budget: int, seeds: list[int],
                 units: dict, finals: dict, pureobs: dict, design: dict) -> dict:
    """One condition. mean_alternative and mean_reference are the two cells' means over
    every ok value (for a complete condition, the pair means), so that relative_diff and
    S4's margin are taken against the reference cell's mean (protocol, Analysis), also
    for an untested condition; mean_diff and sd_diff use the complete pairs."""
    alt_name, alt_arm, ref_name, ref_arm, rules = comparison
    alt = [mse_of(finals, pureobs, m, s, alt_arm, budget, alt_name) for s in seeds]
    ref = [mse_of(finals, pureobs, m, s, ref_arm, budget, ref_name) for s in seeds]
    row = {"family": family, "alternative": f"{alt_name}@{alt_arm}",
           "reference": f"{ref_name}@{ref_arm}", "mechanism": m, "budget": budget,
           "n_expected": len(seeds), "mean_alternative": cell_mean(alt),
           "mean_reference": cell_mean(ref)}
    pairs = [(a, r) for a, r in zip(alt, ref) if a is not None and r is not None]
    row["n_pairs"] = len(pairs)
    summary = {}
    if pairs:
        a, r = np.array(pairs, dtype=np.float64).T
        summary = t_summary(a - r)
        row.update(mean_diff=summary["mean"], sd_diff=summary.get("sd"))
        row["relative_diff"] = (row["mean_diff"] / row["mean_reference"]
                                if row["mean_reference"] != 0 else None)
    if len(pairs) < len(seeds):
        row.update(status="untested", p_raw=1.0, cc_n_pairs=len(pairs),
                   cc_mean_diff=summary.get("mean"), cc_ci_low=summary.get("ci_low"),
                   cc_ci_high=summary.get("ci_high"), cc_p_raw=summary.get("p"))
        adv = adversarial(alt, ref)
        if adv is not None:
            row.update(adv_mean_diff=adv.get("mean"), adv_ci_low=adv.get("ci_low"),
                       adv_ci_high=adv.get("ci_high"), adv_p_raw=adv.get("p"))
    elif pairs and all(a == r for a, r in pairs) and no_activation(
            units, finals, m, seeds, budget, rules, design):
        row.update(status="identical", p_raw=1.0, df=len(pairs) - 1)
    elif "t" not in summary:
        row.update(status="unresolved", p_raw=1.0, df=len(pairs) - 1 if pairs else None)
    else:
        row.update(status="tested", t=summary["t"], df=summary["df"], p_raw=summary["p"],
                   ci_low=summary["ci_low"], ci_high=summary["ci_high"])
    return row


def label_of(row: dict, alpha: float) -> str:
    """Labels and precedence (protocol, Labels); the status already holds the first three."""
    if row["status"] != "tested":
        return row["status"]
    if not row["p_holm"] < alpha:
        return "inconclusive"
    band = BAND * row["mean_reference"]
    if -band <= row["ci_low"] and row["ci_high"] <= band:
        return "negligible"
    return "better" if row["mean_diff"] < 0 else "worse"


def add_s4(rows: list[dict], alpha: float) -> None:
    """S4's Bonferroni upper bound over its conditions, the margin and the no-loss verdict.

    The margin is 10% of PureRCT's mean MSE in that cell (mean_reference, the cells.csv
    mean), on every S4 row whose PureRCT cell has an ok value, untested ones included.
    The bound is computed for every complete condition (tested, identical or unresolved,
    with at least two pairs; zero variance gives the mean difference itself), never for
    an untested one, whose s4_no_loss is false.
    """
    s4 = [r for r in rows if r["family"] == "S4"]
    for row in s4:
        if row.get("mean_reference") is not None:
            row["s4_margin"] = S4_MARGIN * row["mean_reference"]
        row["s4_no_loss"] = False
        if (row["status"] != "untested" and row["n_pairs"] >= 2 and row.get("sd_diff") is not None
                and row.get("s4_margin") is not None):
            n = row["n_pairs"]
            quantile = float(stats.t.ppf(1.0 - alpha / (2 * len(s4)), n - 1))
            row["s4_ci_high_bonferroni"] = row["mean_diff"] + quantile * row["sd_diff"] / math.sqrt(n)
            row["s4_no_loss"] = bool(row["s4_ci_high_bonferroni"] < row["s4_margin"])


def contrast_rows(cfg: dict, seeds: list[int], units: dict, finals: dict,
                  pureobs: dict) -> list[dict]:
    """Every family condition in order; Holm within each family; labels; S4 columns."""
    design, alpha, rows = cfg["design"], cfg["design"]["alpha"], []
    for family, with_holm, comparisons in FAMILIES:
        members = [contrast_row(family, comparison, mechanism["id"], budget, seeds, units,
                                finals, pureobs, design)
                   for mechanism in cfg["mechanisms"] for budget in design["budgets"]
                   for comparison in comparisons]
        if with_holm:
            for row, p in zip(members, holm([row["p_raw"] for row in members])):
                row["p_holm"] = p
        for row in members:
            row["label"] = label_of(row, alpha) if with_holm else "descriptive"
        rows += members
    add_s4(rows, alpha)
    return rows


def split_contrasts(rows: list[dict], sealed: bool) -> tuple[list[dict], list[dict]]:
    """Open rows, and the sealed file's rows (every row of a family with a sealed condition)."""
    if not sealed:
        return rows, []
    open_rows, sealed_rows = [], []
    for row in rows:
        if row["family"] not in SEALED_FAMILIES:
            open_rows.append(row)
            continue
        sealed_rows.append(row)
        if not sealed_row(row["mechanism"], arm_of(row["alternative"]), arm_of(row["reference"])):
            open_rows.append({**row, "p_holm": None, "label": None, "status": HOLM_SEALED})
    return open_rows, sealed_rows


def label_counts(rows: list[dict]) -> dict:
    counts = {}
    for family, _, _ in FAMILIES:
        found = Counter(row.get("label") or row["status"] for row in rows
                        if row["family"] == family)
        if found:
            counts[family] = dict(sorted(found.items()))
    return counts


# ----------------------------------------------------------------------------
# scores and cells
# ----------------------------------------------------------------------------

def score_rows(cfg: dict, seeds: list[int], units: dict, finals: dict, pureobs: dict):
    rows = []
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        for seed in seeds:
            if (m, seed) not in units:
                continue
            value = pureobs[(m, seed)]
            rows.append({"mechanism": m, "seed": seed, "arm": "", "budget": "",
                         "estimator": "PureObs", "status": "ok" if value is not None else "failed",
                         "mse": value, "error_type": None if value is not None else "NonFinite"})
            for arm in ARMS:
                for budget in cfg["design"]["budgets"]:
                    for name in estimators_of(arm):
                        est = finals[(m, seed, arm, budget, name)]
                        ok = est.get("status") == "ok"
                        row = {"mechanism": m, "seed": seed, "arm": arm, "budget": budget,
                               "estimator": name, "status": est.get("status"),
                               "mse": est.get("mse") if ok else None,
                               "error_type": (est.get("error") or {}).get("type")}
                        if ok and name in GAUSS:
                            row.update(v=est.get("v"), beta_bar=est.get("beta_bar"))
                        if ok and name in WEIGHTED:
                            w = list(est.get("weights") or [None] * 3)
                            row.update(w_tsr=w[0], w_purerct=w[1], w_offset_only=w[2])
                        rows.append(row)
    return rows


def cell_row(m: str, arm: str, name: str, budget, values: list, present: list[bool]) -> dict:
    ok = np.array([v for v in values if v is not None], dtype=np.float64)
    row = {"mechanism": m, "arm": arm, "estimator": name, "budget": budget,
           "n_expected": len(values), "n_ok": len(ok),
           "n_failed": sum(present) - len(ok), "n_missing": len(present) - sum(present)}
    if len(ok):
        q25, median, q75 = np.quantile(ok, [0.25, 0.5, 0.75])
        row.update(mean_mse=cell_mean(values), median_mse=float(median), q25_mse=float(q25),
                   q75_mse=float(q75), sd_mse=float(ok.std(ddof=1)) if len(ok) > 1 else None)
    return row


def cell_rows(cfg: dict, seeds: list[int], units: dict, finals: dict, pureobs: dict):
    rows = []
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        present = [(m, s) in units for s in seeds]
        rows.append(cell_row(m, "", "PureObs", "", [pureobs.get((m, s)) for s in seeds],
                             present))
        for arm in ARMS:
            for name in estimators_of(arm):
                for budget in cfg["design"]["budgets"]:
                    rows.append(cell_row(m, arm, name, budget,
                                         [mse_of(finals, pureobs, m, s, arm, budget, name)
                                          for s in seeds], present))
    return rows


def best_of_three_rows(cfg: dict, seeds: list[int], finals: dict, pureobs: dict):
    """Per mechanism, arm and budget: how often TSR, PureRCT or PureObs has the lowest MSE."""
    rows = []
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        for arm in ARMS:
            for budget in cfg["design"]["budgets"]:
                counts = Counter()
                for seed in seeds:
                    values = [mse_of(finals, pureobs, m, seed, arm, budget, name)
                              for name in ("TSR", "PureRCT", "PureObs")]
                    if None in values:
                        continue
                    counts["n_complete"] += 1
                    low = min(values)
                    winners = [i for i, v in enumerate(values) if v == low]
                    if len(winners) > 1:
                        counts["n_tied"] += 1
                    else:
                        counts[("best_tsr", "best_purerct", "best_pureobs")[winners[0]]] += 1
                rows.append({"mechanism": m, "arm": arm, "budget": budget,
                             "n_expected": len(seeds),
                             **{key: counts[key] for key in BEST_FIELDS[4:]}})
    return rows


def pilot_flat_of(units: dict) -> dict:
    """Per unit: whether the batch scored from the shared pilot TSR fit (rdesign, k = 1) is flat."""
    out = {}
    for key, unit in units.items():
        batches = unit["record"]["trajectories"]["rdesign"]["batches"]
        out[key] = bool(batches[0]["summary"]["flat"]) if batches else None
    return out


def pilot_flat_split_rows(cfg: dict, seeds: list[int], units: dict, finals: dict,
                          pureobs: dict) -> list[dict]:
    flat = pilot_flat_of(units)
    rows = []
    for family, _, comparisons in FAMILIES:
        if family not in SPLIT_FAMILIES:
            continue
        for mechanism in cfg["mechanisms"]:
            m = mechanism["id"]
            for budget in cfg["design"]["budgets"]:
                for alt_name, alt_arm, ref_name, ref_arm, _ in comparisons:
                    for group, label in ((True, "true"), (False, "false"), (None, "unknown")):
                        chosen = [s for s in seeds if (m, s) in units and flat[(m, s)] is group]
                        pairs = [(a, r) for a, r in (
                            (mse_of(finals, pureobs, m, s, alt_arm, budget, alt_name),
                             mse_of(finals, pureobs, m, s, ref_arm, budget, ref_name))
                            for s in chosen) if a is not None and r is not None]
                        row = {"family": family, "alternative": f"{alt_name}@{alt_arm}",
                               "reference": f"{ref_name}@{ref_arm}", "mechanism": m,
                               "budget": budget, "pilot_flat": label, "n_seeds": len(chosen),
                               "n_pairs": len(pairs)}
                        if pairs:
                            a, r = np.array(pairs, dtype=np.float64).T
                            summary = t_summary(a - r)
                            row.update(mean_alternative=float(a.mean()),
                                       mean_reference=float(r.mean()),
                                       mean_diff=summary["mean"], sd_diff=summary.get("sd"))
                        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# batches, trust states and flags (no CATE MSE: always open)
# ----------------------------------------------------------------------------

def kernel_at_lower_bound(cmgp: dict | None):
    """Any fitted kernel parameter within relative 1e-3 of the lower bound 1e-3."""
    if not cmgp:
        return None
    values = []
    for q in ("ICM0", "ICM1"):
        icm = cmgp[q]
        values += [icm["rbf_variance"], *icm["rbf_lengthscale"],
                   *[v for row in icm["W"] for v in row], *icm["kappa"]]
    return any(v is not None and abs(v - KERNEL_LOWER_BOUND) <= LOWER_BOUND_RTOL * KERNEL_LOWER_BOUND
               for v in values)


def cmgp_fields(prefix: str, cmgp: dict | None) -> dict:
    if not cmgp:
        return {}
    noise = list(cmgp.get("noise_variance") or [None, None])
    return {f"{prefix}_noise0": noise[0], f"{prefix}_noise1": noise[1],
            f"{prefix}_log_likelihood": cmgp.get("log_likelihood"),
            f"{prefix}_optimizer_status": (cmgp.get("optimizer") or {}).get("status")}


def gauss_fields(state: dict | None) -> dict:
    return {key: state.get(key) for key in GAUSS_FIELDS} if state else {}


def bma_fields(log_likelihood: dict | None, noise, weights, n: int, recorded: dict | None = None):
    """Weights, evidence, deltas, OffsetOnly noise and the shortfall Delta_OffsetOnly < -epsilon."""
    out = {}
    if weights:
        out.update(w_tsr=weights[0], w_purerct=weights[1], w_offset_only=weights[2])
    if noise:
        out.update(offset_only_noise0=noise[0], offset_only_noise1=noise[1])
    if not log_likelihood:
        return out
    ll = [log_likelihood.get(name) for name in COMPONENTS]
    out.update(ll_tsr=ll[0], ll_purerct=ll[1], ll_offset_only=ll[2])
    if None in ll:
        return out
    recorded = recorded or {}
    out["delta_offset_only"] = recorded.get("delta_offset_only", ll[0] - ll[2])
    out["delta_purerct"] = recorded.get("delta_purerct", ll[0] - ll[1])
    out["evidence_favours_purerct"] = ll[1] > ll[0]
    if noise and None not in noise and min(noise) > 0:
        out["offset_only_epsilon"] = n * EPSILON_PER_ROW / min(noise)
        out["offset_only_shortfall"] = out["delta_offset_only"] < -out["offset_only_epsilon"]
    return out


def overlap(batch: dict) -> dict:
    """How many of the batch's rows and (row, arm) pairs the frozen-trust batch shares."""
    frozen = batch.get("frozen_batch")
    if not frozen:
        return {}
    return {"frozen_rows_agree": len(set(batch["rows"]) & set(frozen["rows"])),
            "frozen_pairs_agree": len(set(zip(batch["rows"], batch["arms"]))
                                      & set(zip(frozen["rows"], frozen["arms"])))}


def batch_row(m: str, seed: int, arm: str, batch: dict) -> dict:
    summary = batch["summary"]
    row = {"mechanism": m, "seed": seed, "arm": arm, "k": batch["k"],
           "n_train": batch["n_train"], "n_candidates": batch["n_candidates"],
           "shared_pilot_fit": batch.get("shared_pilot_fit")}
    for key in ("treated_share", "candidate_treated_share", "flat", "exact_tie", "single_arm",
                "score16", "score17", "n_tied16", "n_near16", "largest_score", "score_span"):
        row[key] = summary.get(key)
    for t in (0, 1):
        low, high = summary[f"s{t}_range"]
        row.update({f"s{t}_min": low, f"s{t}_max": high})
        row[f"invalid_log_terms{t}"] = (summary.get("invalid_log_terms") or [None, None])[t]
    fit = batch.get("fit") or {}
    row.update(cmgp_fields("tsr", fit.get("tsr")))
    row.update(cmgp_fields("zero_offset", fit.get("zero_offset")))
    row["tsr_kernel_at_lower_bound"] = kernel_at_lower_bound(fit.get("tsr"))
    trust, frozen = batch.get("trust"), batch.get("frozen_trust") or {}
    if arm == "rdesign_trust_gauss":
        row.update(gauss_fields(trust))
        row.update(frozen_v=frozen.get("v"), frozen_var_beta=frozen.get("var_beta"))
    if arm == "rdesign_trust_bma" and trust:
        row.update(bma_fields(trust.get("log_likelihood"), trust.get("offset_only_noise"),
                              trust.get("weights"), batch["n_train"], trust))
        w = list(frozen.get("weights") or [None] * 3)
        row.update(frozen_w_tsr=w[0], frozen_w_purerct=w[1], frozen_w_offset_only=w[2])
    row.update(overlap(batch))
    seconds = batch.get("seconds") or {}
    row.update(fit_seconds=seconds.get("fit"), model_seconds=seconds.get("model"),
               score_seconds=seconds.get("score_and_reveal"))
    return row


def unit_order(cfg: dict, seeds: list[int], units: dict):
    for mechanism in cfg["mechanisms"]:
        for seed in seeds:
            if (mechanism["id"], seed) in units:
                yield mechanism["id"], seed, units[(mechanism["id"], seed)]


def batch_rows(cfg: dict, seeds: list[int], units: dict) -> list[dict]:
    return [batch_row(m, seed, arm, batch) for m, seed, unit in unit_order(cfg, seeds, units)
            for arm in ADAPTIVE for batch in unit["record"]["trajectories"][arm]["batches"]]


def final_fit_rows(cfg: dict, seeds: list[int], units: dict) -> list[dict]:
    rows = []
    for m, seed, unit in unit_order(cfg, seeds, units):
        finals = {(f["arm"], f["budget"]): f for f in unit["record"]["finals"]}
        for arm in ARMS:
            for budget in cfg["design"]["budgets"]:
                for name in estimators_of(arm):
                    est = finals[(arm, budget)]["estimators"][name]
                    row = {"mechanism": m, "seed": seed, "arm": arm, "budget": budget,
                           "estimator": name, "status": est.get("status"),
                           "error_type": (est.get("error") or {}).get("type"),
                           "fit_seconds": est.get("fit_seconds"),
                           "predict_seconds": est.get("predict_seconds")}
                    if est.get("status") == "ok":
                        cmgp = est.get("cmgp")
                        if cmgp:
                            row.update(cmgp_fields("cmgp", cmgp), cmgp_n_train=cmgp.get("n_train"))
                        if name == "TSR":
                            row["tsr_kernel_at_lower_bound"] = kernel_at_lower_bound(cmgp)
                        if name in GAUSS:
                            row.update(gauss_fields(est), centered=est.get("centered"))
                        if name == "BMA":
                            row.update(bma_fields(est.get("log_likelihood"),
                                                  est.get("offset_only_noise"),
                                                  est.get("weights"), budget))
                        if name == "BMA_LOO":
                            loo = est.get("loo") or {}
                            w = list(est.get("weights") or [None] * 3)
                            row.update(loo_tsr=loo.get("TSR"), loo_purerct=loo.get("PureRCT"),
                                       loo_offset_only=loo.get("OffsetOnly"), w_tsr=w[0],
                                       w_purerct=w[1], w_offset_only=w[2])
                    rows.append(row)
    return rows


def share_row(m: str, arm: str, fit: str, index: int, estimator: str, quantity: str,
              flags: list[bool]) -> dict:
    n, count = len(flags), int(sum(bool(f) for f in flags))
    return {"mechanism": m, "arm": arm, "fit": fit, "index": index, "estimator": estimator,
            "quantity": quantity, "n": n, "count": count, "share": count / n if n else None}


def trust_share_rows(cfg: dict, seeds: list[int], units: dict, batches: list[dict],
                     final_fits: list[dict]) -> list[dict]:
    """Shares of fits: v_hat > 0, evidence favouring PureRCT, OffsetOnly shortfall, TSR at bound.

    "acquisition_before_budget" counts seeds whose Gaussian beta arm had v_hat > 0 at any
    acquisition fit before the budget (Q2), among seeds that reached that budget's batches.
    """
    design, rows = cfg["design"], []

    def positive(value) -> bool:
        return value is not None and value > 0

    def fits(mechanism, arm, budget, estimator):
        return [r for r in final_fits if r["mechanism"] == mechanism and r["arm"] == arm
                and r["budget"] == budget and r["estimator"] == estimator and r["status"] == "ok"]

    def acquisitions(mechanism, arm, k):
        return [r for r in batches if r["mechanism"] == mechanism and r["arm"] == arm
                and r["k"] == k]

    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        for arm in ARMS:
            for budget in design["budgets"]:
                for name in ("GaussBeta", "GaussBetaRaw") if arm == "uniform" else ("GaussBeta",):
                    rows.append(share_row(m, arm, "final", budget, name, "vhat_positive",
                                          [positive(r.get("v")) for r in fits(m, arm, budget,
                                                                              name)]))
                bma = fits(m, arm, budget, "BMA")
                rows.append(share_row(m, arm, "final", budget, "BMA", "evidence_favours_purerct",
                                      [r.get("evidence_favours_purerct") for r in bma]))
                rows.append(share_row(m, arm, "final", budget, "BMA", "offset_only_shortfall",
                                      [r.get("offset_only_shortfall") for r in bma]))
                rows.append(share_row(m, arm, "final", budget, "TSR", "tsr_kernel_at_lower_bound",
                                      [r.get("tsr_kernel_at_lower_bound")
                                       for r in fits(m, arm, budget, "TSR")]))
        for arm in TSR_ARMS:
            for k in range(1, design["n_batches"] + 1):
                rows.append(share_row(m, arm, "acquisition", k, "TSR", "tsr_kernel_at_lower_bound",
                                      [r.get("tsr_kernel_at_lower_bound")
                                       for r in acquisitions(m, arm, k)]))
        gauss = "rdesign_trust_gauss"
        for k in range(1, design["n_batches"] + 1):
            rows.append(share_row(m, gauss, "acquisition", k, "GaussBeta", "vhat_positive",
                                  [positive(r.get("v")) for r in acquisitions(m, gauss, k)]))
        for budget in design["budgets"]:
            k_max, flags = batches_before(budget, design), []
            for seed in seeds:
                unit = units.get((m, seed))
                if unit is None:
                    continue
                found = unit["record"]["trajectories"][gauss]["batches"]
                if len(found) >= k_max:
                    flags.append(any(positive((b.get("trust") or {}).get("v"))
                                     for b in found[:k_max]))
            rows.append(share_row(m, gauss, "acquisition_before_budget", budget, "GaussBeta",
                                  "vhat_positive_any", flags))
        bma_arm = "rdesign_trust_bma"
        for k in range(1, design["n_batches"] + 1):
            found = acquisitions(m, bma_arm, k)
            rows.append(share_row(m, bma_arm, "acquisition", k, "BMA", "evidence_favours_purerct",
                                  [r.get("evidence_favours_purerct") for r in found]))
            rows.append(share_row(m, bma_arm, "acquisition", k, "BMA", "offset_only_shortfall",
                                  [r.get("offset_only_shortfall") for r in found]))
    return rows


def batch_flag_rows(cfg: dict, seeds: list[int], units: dict) -> list[dict]:
    """Counts over seeds of flat, exact-tie and single-arm adaptive batches, by k."""
    rows, n_batches = [], cfg["design"]["n_batches"]
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        for arm in ADAPTIVE:
            counts = {k: dict.fromkeys(FLAG_FIELDS[3:8], 0) for k in range(1, n_batches + 1)}
            seeds_flat = 0
            for seed in seeds:
                unit = units.get((m, seed))
                if unit is None:
                    continue
                any_flat = False
                for batch in unit["record"]["trajectories"][arm]["batches"]:
                    s, c = batch["summary"], counts[batch["k"]]
                    flat, tie, single = bool(s["flat"]), bool(s["exact_tie"]), bool(s["single_arm"])
                    c["n_batches"] += 1
                    c["flat"] += flat
                    c["exact_tie"] += tie
                    c["single_arm"] += single
                    c["flat_only"] += flat and not tie and not single
                    any_flat = any_flat or flat
                seeds_flat += any_flat
            rows += [{"mechanism": m, "arm": arm, "k": k, **counts[k],
                      "n_seeds_with_flat_any": seeds_flat} for k in range(1, n_batches + 1)]
    return rows


def frozen_overlap_rows(cfg: dict, batches: list[dict]) -> list[dict]:
    rows = []
    for mechanism in cfg["mechanisms"]:
        for arm in TRUST_ARMS:
            for k in range(1, cfg["design"]["n_batches"] + 1):
                found = [r for r in batches if r["mechanism"] == mechanism["id"]
                         and r["arm"] == arm and r["k"] == k and "frozen_pairs_agree" in r]
                row = {"mechanism": mechanism["id"], "arm": arm, "k": k, "n_batches": len(found)}
                if found:
                    pairs = [r["frozen_pairs_agree"] for r in found]
                    row.update(mean_rows_agree=float(np.mean([r["frozen_rows_agree"]
                                                              for r in found])),
                               mean_pairs_agree=float(np.mean(pairs)), min_pairs_agree=min(pairs),
                               n_all_pairs_agree=sum(p == cfg["design"]["batch"] for p in pairs))
                rows.append(row)
    return rows


def runtime_rows(cfg: dict, seeds: list[int], units: dict) -> list[dict]:
    rows = []
    for m, seed, unit in unit_order(cfg, seeds, units):
        d = unit["record"].get("diagnostics") or {}
        row = {"mechanism": m, "seed": seed,
               "unit_seconds": (unit["record"].get("timing") or {}).get("unit_seconds"),
               "stage1_seconds": d.get("stage1_seconds"),
               "shared_pilot_seconds": d.get("shared_pilot_seconds"),
               "max_gpu_memory_bytes": d.get("max_gpu_memory_bytes")}
        for arm in ARMS:
            row[f"{arm}_seconds"] = (d.get("arm_seconds") or {}).get(arm)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# bias regions (diagnostic only; noise-free means are computed here, never by the harness)
# ----------------------------------------------------------------------------

def structural_config(mechanism: dict, design: dict):
    """The harness's StructuralDGPConfig for a structural preset."""
    from obs_rct_benchmark.structural_dgp import make_structural_config

    return make_structural_config(
        name=f"rdesign_trust_{mechanism['id']}", mechanism=mechanism["id"],
        n_obs=design["n_obs"], n_rct_train=design["n_pool"], n_eval=design["n_eval"],
        n_target_reference=design["n_reference"], **mechanism.get("parameters", {}))


def structural_trial_means(X: np.ndarray, cfg) -> np.ndarray:
    """(2, n) noise-free trial-law means mu_0(x), mu_1(x) of the trial outcome.

    Derivation. The two-outcome pool (docs/RDESIGN_TRUST.md, "Two-outcome pool")
    replays rct_train's draws of structural_dgp._draw_source(source="rct") and
    assembles, for each arm t with the unit's shared draws,

        Y(t) = mu0(x) + t tau(x) + beta_t(x) U + eps [+ lambda_t P],

    as the harness's replay_rct_train does: mu0, tau = _target_surfaces(x, region)
    (the RCT source has no source shift, d0 = d1 = 0); beta_t(x) =
    confounding_outcome_t * severity * sign(x), with severity = bias_min + (1 -
    bias_min)(resolvability region(x) + (1 - resolvability) L), L ~ Bernoulli(1/2);
    U = u_predictability proxy(x) + hidden_scale (rho z1 + sqrt(1 - rho^2) z2);
    eps = noise_std (1 + heteroskedasticity |x_signal,0|) e, with e standard normal
    or a variance-standardized t3; P the participation variable with loading
    lambda_t when the preset has hidden RCT participation. In the trial L, z1, z2,
    e and P are drawn independently of x and of each other; E z1 = E z2 = E e = 0
    for every hidden and noise distribution, and E P is the selected participant
    mean of _rct_participation_moments. Hence

        mu_t(x) = mu0(x) + t tau(x)
                  + confounding_outcome_t * E[severity | x] * sign(x) * u_predictability proxy(x)
                  + lambda_t E P,

    with E[severity | x] = _severity(region, 1/2), which is structural_truth_at's
    mu{t}_target (its target_hidden_t uses expected_severity) plus, when
    participation is active, its rct_source_shift_t: its mu{t}_rct. This function
    returns that structural_truth_at value and checks it against the assembly above
    from the same primitives (relative and absolute 1e-12). For M0, M3 and M7
    (u_predictability = 0, no participation) mu_t(x) = mu0(x) + t tau(x).
    """
    from obs_rct_benchmark import structural_dgp as sd

    X = np.asarray(X, dtype=np.float64)
    truth = sd.structural_truth_at(X, cfg)
    active = sd._participation_is_active(cfg)
    source = "rct" if active else "target"
    mu = np.vstack([truth[f"mu0_{source}"], truth[f"mu1_{source}"]]).astype(np.float64)
    region, sign = sd._geometry(X, cfg)
    base_mu0, base_tau, _ = sd._target_surfaces(X, cfg, region)
    severity = sd._severity(region, np.full(len(X), 0.5), cfg)
    predictable = cfg.u_predictability * sd._hidden_proxy(X, cfg)
    shift = (0.0, 0.0)
    if active:
        _, participant_mean = sd._rct_participation_moments(cfg.rct_hidden_selection_strength,
                                                            cfg.quadrature_order)
        shift = (cfg.participation_outcome_loading_0 * participant_mean,
                 cfg.participation_outcome_loading_1 * participant_mean)
    direct = np.vstack([
        base_mu0 + cfg.confounding_outcome_0 * severity * sign * predictable + shift[0],
        base_mu0 + base_tau + cfg.confounding_outcome_1 * severity * sign * predictable + shift[1]])
    if not np.allclose(mu, direct, rtol=1e-12, atol=1e-12):
        raise RuntimeError("structural_truth_at disagrees with the trial outcome equation")
    return mu


def structural_noise_free(mechanism: dict, design: dict, seed: int) -> dict:
    """Pool covariates, trial-law means, outcomes at the pre-drawn arms and the biased region."""
    from obs_rct_benchmark import structural_dgp as sd

    cfg = structural_config(mechanism, design)
    rct = sd.generate_structural_problem(cfg, seed).rct_train
    X = np.asarray(rct.X, dtype=np.float64)
    arms = np.asarray(rct.T).astype(np.int64)
    outcomes = np.full((len(X), 2), np.nan, dtype=np.float32)
    outcomes[np.arange(len(X)), arms] = np.asarray(rct.Y).astype(np.float32)
    region = None
    if cfg.bias_geometry in ("localized", "multi_region"):
        indicator, _ = sd._geometry(X, cfg)
        region = indicator == 1.0
    return {"X32": X.astype(np.float32), "mu": structural_trial_means(X, cfg),
            "outcomes": outcomes, "pool_arms": arms, "region": region}


_CAUSAL_ICM: dict[str, dict] = {}


def causal_icm_scope(upstream: Path) -> dict:
    """Namespace of the pinned CausalICM.py, after checking every pinned file (imports torch)."""
    import runpy

    import rdesign_upstream as ru

    root = Path(upstream).resolve()
    if str(root) not in _CAUSAL_ICM:
        ru.verify_source(root)
        _CAUSAL_ICM[str(root)] = runpy.run_path(str(root / "src/library/datasets/CausalICM.py"))
    return _CAUSAL_ICM[str(root)]


def pc_noise_free(upstream: Path, mechanism: dict, design: dict, seed: int) -> dict:
    """PC's noise-free trial means from a rerun of the authors' CausalICM_simulation.

    CausalICMSim(seed=s) seeds NumPy's global generator with s and calls
    CausalICM_simulation; the rerun does the same and keeps the trial rows'
    Y0_nf and Y1_nf. The rerun's X, Y0 and Y1, cast to float32 as the class casts
    them, must equal the class's bit for bit. NumPy's global state is restored.
    """
    scope = causal_icm_scope(upstream)
    p = mechanism["parameters"]
    settings = dict(dim_input=p["dim_input"], n_confounders=p["n_confounders"],
                    beta0=p["beta0"], beta1=p["beta1"], beta2=None,
                    simulation_index=p["simulation_index"], covariate_shift=p["covariate_shift"])
    saved = np.random.get_state()
    try:
        sim = scope["CausalICMSim"](num_examples_trial=design["n_pool"],
                                    num_examples_obs=design["n_obs"], seed=seed, **settings)
        np.random.seed(seed)
        trial, _ = scope["CausalICM_simulation"](sample_size_trial=design["n_pool"],
                                                 sample_size_obs=design["n_obs"], **settings)
    finally:
        np.random.set_state(saved)
    for name, mine, theirs in (("X", trial["X"], sim.x), ("Y0", trial["Y0"], sim.y0),
                               ("Y1", trial["Y1"], sim.y1)):
        cast, theirs = np.asarray(mine).astype("float32"), np.asarray(theirs)
        if (cast.dtype != theirs.dtype or cast.shape != theirs.shape
                or cast.tobytes() != theirs.tobytes()):
            raise RuntimeError(f"the CausalICM_simulation rerun differs from CausalICMSim in {name}")
    mu = np.vstack([np.asarray(trial["Y0_nf"], dtype=np.float64).reshape(-1),
                    np.asarray(trial["Y1_nf"], dtype=np.float64).reshape(-1)])
    return {"X32": np.asarray(sim.x, dtype=np.float32), "mu": mu,
            "outcomes": np.column_stack([sim.y0, sim.y1]).astype(np.float32), "region": None}


def noise_free_truth(cfg: dict, mechanism: dict, seed: int, upstream: Path) -> dict:
    """{X32, mu (2, n_pool), outcomes (n_pool, 2; NaN where unknown), region or None}."""
    if mechanism["kind"] == "structural":
        return structural_noise_free(mechanism, cfg["design"], seed)
    if mechanism["kind"] == "causal_icm_example":
        return pc_noise_free(upstream, mechanism, cfg["design"], seed)
    raise ValueError(f"unknown mechanism kind {mechanism['kind']!r}")


def check_truth(unit: dict, truth: dict, design: dict) -> None:
    """The regenerated pool must be the unit's: covariate hash, pre-drawn arms, revealed outcomes."""
    record, label = unit["record"], f"{unit['record']['mechanism']}:{unit['record']['seed']}"
    X32 = np.asarray(truth["X32"])
    if X32.dtype != np.float32 or array_sha256(X32) != record["data"]["pool_X_sha256"]:
        raise RuntimeError(f"{label}: the noise-free truth is not on the unit's pool covariates")
    if truth.get("pool_arms") is not None and array_sha256(
            np.asarray(truth["pool_arms"], dtype=np.int64)) != record["data"]["pool_arms_sha256"]:
        raise RuntimeError(f"{label}: regenerated pre-drawn arms differ from the unit's")
    mu = np.asarray(truth["mu"], dtype=np.float64)
    if mu.shape != (2, design["n_pool"]) or not np.isfinite(mu).all():
        raise RuntimeError(f"{label}: noise-free means must be finite with shape (2, n_pool)")
    outcomes = truth.get("outcomes")
    if outcomes is None:
        return
    outcomes = np.asarray(outcomes, dtype=np.float32)
    for arm, traj in record["trajectories"].items():
        expected = outcomes[np.asarray(traj["rows"], dtype=np.int64),
                            np.asarray(traj["arms"], dtype=np.int64)]
        known = ~np.isnan(expected)
        if not np.array_equal(np.asarray(unit["arrays"][f"y__{arm}"], dtype=np.float32)[known],
                              expected[known]):
            raise RuntimeError(f"{label}: revealed {arm} outcomes differ from the regenerated pool")


def offset_regions(e: np.ndarray, post: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Pooled and per-arm top-quartile regions of |e| over the post-pilot (row, arm) pairs.

    Exactly floor(n/4) pairs are chosen. Equal |e| goes to the earlier pair in the
    order arm 0 before arm 1, then ascending row (the (2, n_post) array flattened row
    by row); the per-arm regions break ties by ascending row. Returns boolean
    (2, n_pool) masks and the number of regions whose boundary value is tied with
    the first excluded pair.
    """
    n_pool, n_post = e.shape[1], len(post)
    magnitude = np.abs(np.asarray(e, dtype=np.float64)[:, post])    # (2, n_post)
    flat = magnitude.reshape(-1)                                    # pair t n_post + j
    pooled = np.zeros((2, n_pool), dtype=bool)
    per_arm = np.zeros((2, n_pool), dtype=bool)
    ties = 0
    n_top = flat.size // 4
    order = np.lexsort((np.arange(flat.size), -flat))
    chosen = order[:n_top]
    pooled[chosen // n_post, post[chosen % n_post]] = True
    ties += int(0 < n_top < flat.size and flat[order[n_top - 1]] == flat[order[n_top]])
    for t in (0, 1):
        values = magnitude[t]
        n_t = values.size // 4
        order_t = np.lexsort((np.arange(values.size), -values))
        per_arm[t, post[order_t[:n_t]]] = True
        ties += int(0 < n_t < values.size and values[order_t[n_t - 1]] == values[order_t[n_t]])
    return pooled, per_arm, ties


def bias_region_rows(e: np.ndarray, pilot, batches, region=None) -> tuple[list[dict], int]:
    """Per batch k of one arm: shares of bought pairs in the pooled, per-arm and M3 regions.

    e is the (2, n_pool) offset error m(x, t) - mu_t(x); batches lists (rows, arms) in
    order k = 1, 2, ...; region is the per-row biased-region indicator (M3) or None.
    The arm-mix benchmark uses q_t over the rows still in the arm's pool before the batch.
    """
    e = np.asarray(e, dtype=np.float64)
    if not np.isfinite(e).all():
        raise ValueError("offset errors must be finite")
    remaining = np.ones(e.shape[1], dtype=bool)
    remaining[np.asarray(pilot, dtype=np.int64)] = False
    pooled, per_arm, ties = offset_regions(e, np.flatnonzero(remaining))
    out = []
    for k, (rows, arms) in enumerate(batches, start=1):
        rows, arms = np.asarray(rows, dtype=np.int64), np.asarray(arms, dtype=np.int64)
        if len(np.unique(rows)) != len(rows) or not remaining[rows].all():
            raise ValueError(f"batch {k} bought a row outside the arm's remaining pool")
        share = float(np.mean(arms))
        q = [float(np.mean(pooled[t, remaining])) for t in (0, 1)]
        row = {"k": k, "n_bought": int(len(rows)),
               "pooled_share": float(np.mean(pooled[arms, rows])),
               "pooled_benchmark": (1.0 - share) * q[0] + share * q[1]}
        for t in (0, 1):
            mask = arms == t
            row[f"arm{t}_share"] = float(np.mean(per_arm[t, rows[mask]])) if mask.any() else None
        if region is not None:
            row["m3_region_share"] = float(np.mean(np.asarray(region, dtype=bool)[rows]))
        out.append(row)
        remaining[rows] = False
    return out, ties


def arm_batches(record: dict, arm: str, design: dict) -> list[tuple[list, list]]:
    traj = record["trajectories"][arm]
    if arm != "uniform":
        return [(b["rows"], b["arms"]) for b in traj["batches"]]
    out, size = [], design["batch"]
    for k in range(1, design["n_batches"] + 1):
        start = design["pilot"] + (k - 1) * size
        if len(traj["rows"]) >= start + size:
            out.append((traj["rows"][start: start + size], traj["arms"][start: start + size]))
    return out


def unit_bias_rows(cfg: dict, unit: dict, truth: dict) -> tuple[list[dict], int]:
    design, record = cfg["design"], unit["record"]
    check_truth(unit, truth, design)
    a = unit["arrays"]
    m = np.vstack([np.asarray(a["stage1_mu0_pool"]).astype(np.float64).reshape(-1),
                   np.asarray(a["stage1_mu1_pool"]).astype(np.float64).reshape(-1)])
    e = m - np.asarray(truth["mu"], dtype=np.float64)
    region = None
    if record["mechanism"] == "M3":
        region = truth.get("region")
        if region is None or np.shape(region) != (design["n_pool"],):
            raise RuntimeError("M3 needs the per-row indicator of its biased region")
    rows, ties = [], 0
    for arm in ARMS:
        found, ties_arm = bias_region_rows(e, record["data"]["pilot_rows"],
                                           arm_batches(record, arm, design), region)
        ties = max(ties, ties_arm)
        rows += [{"mechanism": record["mechanism"], "seed": record["seed"], "arm": arm, **r}
                 for r in found]
    return rows, ties


def bias_cell_rows(cfg: dict, bias: list[dict]) -> list[dict]:
    rows = []
    for mechanism in cfg["mechanisms"]:
        for arm in ARMS:
            for k in range(1, cfg["design"]["n_batches"] + 1):
                found = [r for r in bias if r["mechanism"] == mechanism["id"]
                         and r["arm"] == arm and r["k"] == k]
                row = {"mechanism": mechanism["id"], "arm": arm, "k": k, "n_seeds": len(found)}
                if found:
                    row["mean_pooled_share"] = float(np.mean([r["pooled_share"] for r in found]))
                    row["mean_pooled_benchmark"] = float(np.mean([r["pooled_benchmark"]
                                                                  for r in found]))
                    for t in (0, 1):
                        values = [r[f"arm{t}_share"] for r in found
                                  if r.get(f"arm{t}_share") is not None]
                        row[f"n_arm{t}"] = len(values)
                        row[f"mean_arm{t}_share"] = float(np.mean(values)) if values else None
                    m3 = [r["m3_region_share"] for r in found
                          if r.get("m3_region_share") is not None]
                    row["mean_m3_region_share"] = float(np.mean(m3)) if m3 else None
                rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------

def fmt(value) -> str:
    """CSV text: floats with repr precision, non-finite and None as an empty field."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return repr(value) if math.isfinite(value) else ""
    return str(value)


def write_csv(path: Path, fields, rows) -> None:
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key)) for key in fields})


def num(value, digits: int = 4) -> str:
    if value is None or isinstance(value, bool):
        return "" if value is None else str(value)
    if isinstance(value, (float, int)):
        return f"{value:.{digits}g}" if math.isfinite(value) else ""
    return str(value)


def mean_key(rows: list[dict], key: str):
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def estimate_text(r: dict) -> str:
    """Mean difference with its 95% CI, or an untested condition's complete-case CI."""
    diff = num(r.get("mean_diff"))
    if r.get("ci_low") is not None:
        diff += f" [{num(r['ci_low'])}, {num(r['ci_high'])}]"
    elif r.get("cc_ci_low") is not None:
        diff += f" (complete case [{num(r['cc_ci_low'])}, {num(r['cc_ci_high'])}])"
    return diff


def contrast_lines(rows: list[dict]) -> list[str]:
    lines = ["| Family | Alternative | Reference | Mechanism | Budget | Mean diff [95% CI] | "
             "Relative | Pairs | Holm p | Status | Label |",
             "|---|---|---|---|---:|---|---:|---:|---:|---|---|"]
    for r in rows:
        lines.append(f"| {r['family']} | {r['alternative']} | {r['reference']} | "
                     f"{r['mechanism']} | {r['budget']} | {estimate_text(r)} | "
                     f"{num(r.get('relative_diff'), 3)} | {r['n_pairs']}/{r['n_expected']} | "
                     f"{num(r.get('p_holm'), 3)} | {r['status']} | {r.get('label') or ''} |")
    return lines


def count_lines(counts: dict) -> list[str]:
    labels = sorted({label for c in counts.values() for label in c})
    lines = ["| Family | " + " | ".join(labels) + " |",
             "|---|" + "---:|" * len(labels)]
    for family, c in counts.items():
        lines.append(f"| {family} | " + " | ".join(str(c.get(label, 0)) for label in labels)
                     + " |")
    return lines


def cell_lines(cells: list[dict]) -> list[str]:
    lines = ["| Mechanism | Arm | Estimator | Budget | Mean | Median | Q25 | Q75 | OK | Failed |"
             " Missing |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cells:
        lines.append(f"| {c['mechanism']} | {c['arm']} | {c['estimator']} | {c['budget']} | "
                     f"{num(c.get('mean_mse'))} | {num(c.get('median_mse'))} | "
                     f"{num(c.get('q25_mse'))} | {num(c.get('q75_mse'))} | {c['n_ok']} | "
                     f"{c['n_failed']} | {c['n_missing']} |")
    return lines


def is_trust(label: str) -> bool:
    """`<estimator>@<arm>` is a trust estimator or a trust arm."""
    name, arm = label.split("@", 1)
    return name in TRUST_ESTIMATORS or arm in TRUST_ARMS


def is_fixed_offset(label: str) -> bool:
    """`<estimator>@<arm>` is the fixed-offset procedure: the TSR estimator or `rdesign`."""
    name, arm = label.split("@", 1)
    return name == "TSR" or arm == "rdesign"


def pc_reading(rows: list[dict]) -> list[str]:
    """Protocol, Interpretation: an M3 "better" for a trust estimator or arm counts as
    useful trust updating only if the same contrast at PC, in the same family and budget,
    is not "worse"; PC's estimate and CI go with it. Only rows whose alternative is a trust
    estimator or arm are read (Q1, Q2, S3, S4, S5, S6); S1 and S2 involve neither."""
    by_key = {(r["family"], r["alternative"], r["reference"], r["mechanism"], r["budget"]): r
              for r in rows}
    lines = []
    for r in rows:
        if r["mechanism"] != "M3" or r.get("label") != "better" or not is_trust(r["alternative"]):
            continue
        pc = by_key.get((r["family"], r["alternative"], r["reference"], "PC", r["budget"]))
        if pc is None or not pc.get("label"):
            continue
        if pc["label"] == "worse":
            reading = "PC is worse, so it does not count as useful trust updating"
        else:
            reading = "PC is not worse, so it can count as useful trust updating"
            if (pc["label"] in ("inconclusive", "untested", "unresolved")
                    and (pc.get("mean_diff") or 0) > 0):
                reading += " (a non-significant loss at PC is not evidence of no loss)"
        lines.append(f"- {r['family']} {r['alternative']} - {r['reference']} at {r['budget']}:"
                     f" M3 better; PC {pc['label']} ({estimate_text(pc)}); {reading}")
    return lines


def discard_reading(rows: list[dict]) -> list[str]:
    """Protocol, Interpretation: a "worse" at PC, M0 or M7 is reported as discarding a useful
    offset. Read where a trust estimator or arm is compared with the fixed offset (the TSR
    estimator or the rdesign arm as reference): Q1, Q2, S5 and S6. A "worse" in S3 (against
    uniform acquisition) or S4 (against PureRCT) does not mean an offset was discarded."""
    return [f"- {r['family']} {r['alternative']} - {r['reference']} at {r['mechanism']}, "
            f"{r['budget']}: worse ({estimate_text(r)}); discards a useful offset"
            for r in rows if r["mechanism"] in POSITIVE_CONTROLS and r.get("label") == "worse"
            and is_trust(r["alternative"]) and is_fixed_offset(r["reference"])]


def interpretation_lines(rows: list[dict]) -> list[str]:
    lines = []
    reading = pc_reading(rows)
    if reading:
        lines += ["", "M3 \"better\" for a trust estimator or arm, with the same contrast at PC "
                  "(protocol, Interpretation):", ""] + reading
    discarded = discard_reading(rows)
    if discarded:
        lines += ["", "\"Worse\" at PC, M0 or M7 for a trust estimator or arm against the fixed "
                  "offset, reported as discarding a useful offset (protocol, Interpretation):",
                  ""] + discarded
    return lines


def summary_markdown(info: dict, contrasts: list[dict], cells: list[dict], flags: list[dict],
                     bias_cells: list[dict], shares: list[dict], runtime: list[dict]) -> str:
    sealing = info["sealing"]
    seeds = info["seeds"]
    lines = [
        "# R-Design trust addendum (Step 2): analysis", "",
        "Protocol: docs/RDESIGN_TRUST.md; records: docs/RDESIGN_TRUST_RECORDS.md. Q1 and Q2 "
        "are the primary families; the others are exploratory. Target CATE MSE, seed-paired "
        "differences (alternative minus reference), two-sided paired t-tests, Holm at "
        f"{info['alpha']} within each family.", "",
        f"- Admission: **{info['admission']}**.",
        f"- Seeds: {len(seeds)} ({seeds[0]}-{seeds[-1]})." if seeds else "- Seeds: none.",
        f"- Units found: {info['units_found']} of {info['units_expected']}"
        + (f"; missing: {', '.join(info['missing_units'])}." if info["missing_units"] else "."),
    ]
    if sealing["sealed"]:
        lines.append("- **Sealed**: V1's R-Design temperature commit is not recorded. Every CATE "
                     "MSE of the four adaptive arms on M0, M3 and M7, and everything computed "
                     "from one, is in sealed/ and is not reported here; Holm values and labels "
                     f"of {', '.join(SEALED_FAMILIES)} are sealed (their PC rows below show "
                     "status holm_sealed).")
    else:
        lines.append(f"- Not sealed: V1 temperature commit {sealing['temperature_commit']}.")
    lines += ["", "## Label counts by family", ""] + count_lines(info["label_counts"])
    lines += ["", "## Contrasts", ""] + contrast_lines(contrasts)
    lines += interpretation_lines(contrasts)
    s4 = [r for r in contrasts if r["family"] == "S4"]
    if s4:
        lines += ["", "## S4 no-loss margin (Bonferroni over S4's conditions)", "",
                  "| Alternative | Mechanism | Budget | Upper bound | Margin | No loss |",
                  "|---|---|---:|---:|---:|---|"]
        lines += [f"| {r['alternative']} | {r['mechanism']} | {r['budget']} | "
                  f"{num(r.get('s4_ci_high_bonferroni'))} | {num(r.get('s4_margin'))} | "
                  f"{r.get('s4_no_loss')} |" for r in s4]
    lines += ["", "## Mean target CATE MSE", ""] + cell_lines(cells)
    lines += ["", "## Flat, exact-tie and single-arm batches (counts over seeds)", "",
              "| Mechanism | Arm | k | Batches | Flat | Exact tie | Single arm | Flat only | "
              "Seeds with a flat batch |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['mechanism']} | {r['arm']} | {r['k']} | {r['n_batches']} | {r['flat']} | "
              f"{r['exact_tie']} | {r['single_arm']} | {r['flat_only']} | "
              f"{r['n_seeds_with_flat_any']} |" for r in flags]
    lines += ["", "## Bias-region shares (means over seeds and batches)", "",
              "Uniform recruitment has expectation 0.25 for the pooled and per-arm shares.", "",
              "| Mechanism | Arm | Pooled share | Arm-mix benchmark | Arm-0 share | Arm-1 share "
              "| M3 region share |", "|---|---|---:|---:|---:|---:|---:|"]
    for mechanism in MECHANISMS:
        for arm in ARMS:
            found = [r for r in bias_cells if r["mechanism"] == mechanism and r["arm"] == arm
                     and r["n_seeds"]]
            if found:
                lines.append(" | ".join(
                    [f"| {mechanism}", arm] + [num(mean_key(found, key), 3) for key in (
                        "mean_pooled_share", "mean_pooled_benchmark", "mean_arm0_share",
                        "mean_arm1_share", "mean_m3_region_share")]) + " |")
    lines += ["", "## Trust states (shares of fits; trust_shares.csv has every index)", "",
              "| Mechanism | Arm | Fit | Index | Estimator | Quantity | Count / n |",
              "|---|---|---|---:|---|---|---:|"]
    for r in shares:
        if r["n"] and (r["fit"] in ("final", "acquisition_before_budget")) and r["quantity"] in (
                "vhat_positive", "vhat_positive_any", "evidence_favours_purerct",
                "offset_only_shortfall"):
            lines.append(f"| {r['mechanism']} | {r['arm']} | {r['fit']} | {r['index']} | "
                         f"{r['estimator']} | {r['quantity']} | {r['count']} / {r['n']} |")
    lines += ["", "## Runtime (unit seconds)", "", "| Mechanism | Units | Median | Max |",
              "|---|---:|---:|---:|"]
    for mechanism in MECHANISMS:
        values = [r["unit_seconds"] for r in runtime
                  if r["mechanism"] == mechanism and r.get("unit_seconds") is not None]
        if values:
            lines.append(f"| {mechanism} | {len(values)} | {num(float(np.median(values)))} | "
                         f"{num(float(max(values)))} |")
    failures = [c for c in cells if c["n_failed"] or c["n_missing"]]
    lines += ["", "## Failures and missing fits", ""]
    lines += ([f"- {c['mechanism']} {c['arm'] or '-'} {c['estimator']} {c['budget']}: "
               f"{c['n_failed']} failed, {c['n_missing']} missing" for c in failures]
              or ["- none"])
    return "\n".join(lines) + "\n"


def sealed_markdown(info: dict, contrasts: list[dict], cells: list[dict]) -> str:
    lines = ["# R-Design trust addendum (Step 2): SEALED results", "",
             "Not to be opened or reported, to the user or to the V1 work, until V1 records its "
             "R-Design temperature commit (docs/RDESIGN_TRUST.md, Sequencing with V1).", "",
             "## Label counts by family", ""] + count_lines(info["label_counts"])
    lines += ["", "## Contrasts of the families with sealed conditions", ""]
    lines += contrast_lines(contrasts)
    lines += interpretation_lines(contrasts)
    lines += ["", "## Mean target CATE MSE (sealed cells)", ""] + cell_lines(cells)
    return "\n".join(lines) + "\n"


def split(rows: list[dict], sealed: bool, arms_of) -> tuple[list[dict], list[dict]]:
    if not sealed:
        return rows, []
    open_rows, sealed_rows = [], []
    for row in rows:
        (sealed_rows if sealed_row(row["mechanism"], *arms_of(row)) else open_rows).append(row)
    return open_rows, sealed_rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    design = cfg["design"]
    sealed, commit = seal_state(cfg)
    admission_path = args.run / "admission" / "admission.json"
    if not admission_path.exists():
        raise SystemExit(f"{admission_path} is missing")
    admission = json.loads(admission_path.read_text())
    decision = json.loads((args.run / "seed_decision.json").read_text())
    if decision.get("status") != "decided":
        raise SystemExit("seed decision is not final")
    seeds = list(decision["seeds"])
    if seeds not in [list(s) for s in cfg["_seed_sets"]]:
        raise SystemExit("seed decision names an unplanned seed set")
    output = args.output or args.run / "analysis"
    sealed_dir = output / "sealed"
    if not sealed and sealed_dir.exists():
        raise SystemExit(f"{sealed_dir} exists although the seal is lifted; move it away first")

    accepted = accepted_config_hashes(args.config, commit)
    units, missing = load_units(cfg, args.run, seeds, accepted)
    finals, pureobs = build_tables(units)
    scores = score_rows(cfg, seeds, units, finals, pureobs)
    cells = cell_rows(cfg, seeds, units, finals, pureobs)
    contrasts = contrast_rows(cfg, seeds, units, finals, pureobs)
    best = best_of_three_rows(cfg, seeds, finals, pureobs)
    pilot_split = pilot_flat_split_rows(cfg, seeds, units, finals, pureobs)
    batches = batch_rows(cfg, seeds, units)
    final_fits = final_fit_rows(cfg, seeds, units)
    shares = trust_share_rows(cfg, seeds, units, batches, final_fits)
    flags = batch_flag_rows(cfg, seeds, units)
    overlaps = frozen_overlap_rows(cfg, batches)
    runtime = runtime_rows(cfg, seeds, units)
    bias, boundary_ties = [], 0
    for m, seed, unit in unit_order(cfg, seeds, units):
        found, ties = unit_bias_rows(cfg, unit, noise_free_truth(cfg, unit["mechanism"], seed,
                                                                 args.upstream))
        bias += found
        boundary_ties += ties
    bias_cells = bias_cell_rows(cfg, bias)

    open_scores, sealed_scores = split(scores, sealed, lambda r: (r["arm"],))
    open_cells, sealed_cells = split(cells, sealed, lambda r: (r["arm"],))
    open_best, sealed_best = split(best, sealed, lambda r: (r["arm"],))
    open_split, sealed_split = split(pilot_split, sealed, lambda r: (arm_of(r["alternative"]),
                                                                     arm_of(r["reference"])))
    open_contrasts, sealed_contrasts = split_contrasts(contrasts, sealed)

    analyzer_sha = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    recorded = sorted({u["record"]["identity"]["harness"].get(SCRIPT.name) or ""
                       for u in units.values()})
    failed_trajectories = {m: {arm: sum(1 for (mm, _), u in units.items() if mm == m and u[
        "record"]["trajectories"][arm]["status"] != "complete") for arm in ARMS}
        for m in MECHANISMS}
    info = {
        "schema": ANALYSIS_SCHEMA, "alpha": design["alpha"],
        "admission": admission.get("admission"),
        "admission_verdicts": {m: v.get("pass") for m, v in admission.get("verdicts", {}).items()},
        "pc_inconclusive": admission.get("pc_inconclusive", []),
        "l1": {m: v.get("pass") for m, v in admission.get("l1", {}).items()},
        "seed_rule": decision.get("rule"),
        "mean_smoke_unit_seconds": decision.get("mean_smoke_unit_seconds"),
        "seeds": seeds, "n_seeds": len(seeds),
        "units_expected": len(MECHANISMS) * len(seeds), "units_found": len(units),
        "missing_units": missing, "failed_trajectories": failed_trajectories,
        "sealing": {"sealed": sealed, "temperature_commit": commit,
                    "sealed_dir": "sealed" if sealed else None,
                    "sealed_mechanisms": list(SEALABLE), "sealed_arms": list(ADAPTIVE),
                    "families_with_sealed_conditions": list(SEALED_FAMILIES)},
        "label_counts": label_counts(open_contrasts),
        "bias_region_boundary_ties": boundary_ties,
        "identity": {"config_sha256": sorted(accepted),
                     "config_file_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                     "analyzer_sha256": analyzer_sha,
                     "analyzer_sha256_recorded": recorded,
                     "analyzer_matches_records": recorded == [analyzer_sha] if units else None},
    }

    output.mkdir(parents=True, exist_ok=True)
    tables = (("scores.csv", SCORE_FIELDS, open_scores), ("cells.csv", CELL_FIELDS, open_cells),
              ("contrasts.csv", CONTRAST_FIELDS, open_contrasts),
              ("batch_flags.csv", FLAG_FIELDS, flags), ("bias_regions.csv", BIAS_FIELDS, bias),
              ("batches.csv", BATCH_FIELDS, batches), ("final_fits.csv", FINAL_FIELDS, final_fits),
              ("trust_shares.csv", SHARE_FIELDS, shares),
              ("frozen_overlap.csv", OVERLAP_FIELDS, overlaps),
              ("bias_region_cells.csv", BIAS_CELL_FIELDS, bias_cells),
              ("best_of_three.csv", BEST_FIELDS, open_best),
              ("pilot_flat_split.csv", SPLIT_FIELDS, open_split),
              ("runtime.csv", RUNTIME_FIELDS, runtime))
    for name, fields, rows in tables:
        write_csv(output / name, fields, rows)
    info["files"] = [name for name, _, _ in tables] + ["summary.json", "SUMMARY.md"]
    (output / "summary.json").write_text(json.dumps(info, indent=1, allow_nan=False) + "\n")
    (output / "SUMMARY.md").write_text(summary_markdown(info, open_contrasts, open_cells, flags,
                                                        bias_cells, shares, runtime))
    if sealed:
        sealed_dir.mkdir(parents=True, exist_ok=True)
        sealed_tables = (("scores.csv", SCORE_FIELDS, sealed_scores),
                         ("cells.csv", CELL_FIELDS, sealed_cells),
                         ("contrasts.csv", CONTRAST_FIELDS, sealed_contrasts),
                         ("best_of_three.csv", BEST_FIELDS, sealed_best),
                         ("pilot_flat_split.csv", SPLIT_FIELDS, sealed_split))
        for name, fields, rows in sealed_tables:
            write_csv(sealed_dir / name, fields, rows)
        sealed_info = {"schema": ANALYSIS_SCHEMA, "sealed": True, "temperature_commit": commit,
                       "families": list(SEALED_FAMILIES),
                       "label_counts": label_counts(sealed_contrasts),
                       "files": [name for name, _, _ in sealed_tables]
                       + ["summary.json", "SUMMARY.md"]}
        (sealed_dir / "summary.json").write_text(
            json.dumps(sealed_info, indent=1, allow_nan=False) + "\n")
        (sealed_dir / "SUMMARY.md").write_text(sealed_markdown(sealed_info, sealed_contrasts,
                                                               sealed_cells))
    print(json.dumps({"admission": info["admission"], "units_found": len(units),
                      "missing_units": len(missing), "sealed": sealed,
                      "label_counts": info["label_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
