"""Independent checker for the R-Design Stage-0 preflight (docs/RDESIGN_STAGE0.md).

It imports neither the harness, the replay nor the analyzer; from rdesign_upstream
it takes only the pinned identities. From the seeds it regenerates the recruitment
order, arms, scoring truth, the scoring and reference samples, and the replay's
checked positions and example batches. It recomputes every MSE from the retained
predictions, and the paired tests, Holm values, labels and decision with its own
code. From the replay's stored arrays it re-derives every replay round, the D1,
D2 and D3 Gaussian oracles, each part's pass, the admission and the V1-settings
flags, and requires the records to equal them. A failed admission or diagnostic is
a result, not a checker failure; a record that disagrees with its arrays is a
failure. The config, the Stage-0 scripts and the code id must equal those recorded
by every unit, the smoke records and the replay.

Taken from the records rather than re-derived: device strings, reveal charges,
unit times, the PC OBS and pool samples (drawn by the authors' simulator), the
covariance blocks the replay extracted, and the recomputed-covariance diagnostics
of D2 and D3. Writes OUT/analysis/verification.json; exits 1 on any failed check.

Usage: python verify_rdesign_stage0.py --config C --run OUT [--code-id SHA]
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import re
import tomllib
from pathlib import Path

import numpy as np
from scipy import stats

import rdesign_upstream as pins

KEY = 0x52445330
HERE = Path(__file__).resolve().parent
UNIT_SCHEMA = "rdesign_stage0_unit_v1"
SCRIPTS = ("rdesign_stage0_run.py", "rdesign_upstream.py", "rdesign_stage0_replay.py",
           "analyze_rdesign_stage0.py", "verify_rdesign_stage0.py")
COMPARISONS = (("primary", "TSR", "PureRCT"), ("secondary_tsr_vs_pureobs", "TSR", "PureObs"),
               ("secondary_purerct_vs_pureobs", "PureRCT", "PureObs"))
# The admission replay as designed (docs/RDESIGN_STAGE0.md, Admission replay).
SCORE_ATOL, ORACLE_RTOL, EPS = 1e-12, 1e-8, 1e-7
A_ROUNDS, C_ROUNDS, D2_ROUNDS = list(range(1, 20)), [1, 2, 3], [1, 10, 19]
B_ROUNDS = {1.0: [1, 2, 3], 0.5: [1, 2]}
A_BATCH, B_BATCH, C_BATCH = 5, 16, 5
D2_TOP, D2_EXTRA, D3_TOP, D3_EXTRA, D3_BATCH = 10, 20, 16, 48, 16
STREAM_D2, STREAM_D3 = 9, 10
D3_MECHANISMS = ("M3", "PC")
ROUND_FIELDS = ("same_candidates", "raw_max_abs_diff", "score_max_abs_diff",
                "arm_disagreements", "arm_ties", "same_positions", "same_rows", "same_arms",
                "boundary_tie", "pass")
PROJECT = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -1.0]])  # (y_i, Y1_j, Y0_j) -> (y_i, tau_j)


class Checks:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, name: str, ok, detail=None) -> bool:
        self.items.append({"check": name, "pass": bool(ok), "detail": detail})
        return bool(ok)

    def run(self, name: str, section, *args):
        """Run one section; an exception becomes a failed check, so a report is always written."""
        try:
            return section(*args)
        except Exception as exc:
            self.add(f"{name} completed", False, f"{type(exc).__name__}: {exc}")
            return None

    @property
    def ok(self) -> bool:
        return all(item["pass"] for item in self.items)


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)


def digest(*arrays) -> str:
    h = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        h.update(str(array.dtype).encode() + str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def generator(seed: int, k: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(KEY, k)))


def identity_key(identity: dict) -> str:
    return json.dumps({"harness": identity["harness"], "code_id": identity.get("code_id")},
                      sort_keys=True)


def regenerate(cfg: dict, mechanism: dict, seed: int) -> dict:
    """Order, pool arms, scoring truth, scoring and reference samples, without the harness.

    Digests follow the harness's array types: OBS and pool covariates float32, arms
    int64, scoring and reference covariates float64. PC's OBS and pool samples come
    from the authors' simulator, which the checker does not load.
    """
    design = cfg["design"]
    out = {"order": generator(seed, 1).permutation(design["n_pool"]).astype(np.int64)}
    if mechanism["kind"] == "structural":
        from obs_rct_benchmark.structural_dgp import (
            generate_structural_problem, make_structural_config,
        )

        problem = generate_structural_problem(make_structural_config(
            name=f"rdesign_stage0_{mechanism['id']}", mechanism=mechanism["id"],
            n_obs=design["n_obs"], n_rct_train=design["n_pool"], n_eval=design["n_eval"],
            n_target_reference=design["n_reference"], **mechanism.get("parameters", {})), seed)
        obs, rct = problem.obs_train, problem.rct_train
        out.update(arms=rct.T.astype(np.int64), eval_X=np.asarray(problem.eval_X, np.float64),
                   eval_tau=np.asarray(problem.eval_tau, np.float64),
                   reference_X=np.asarray(problem.target_reference.X, np.float64),
                   obs_sha256=digest(obs.X.astype(np.float32), obs.T.astype(np.float32),
                                     obs.Y.astype(np.float32)),
                   pool_X_sha256=digest(rct.X.astype(np.float32)))
    else:
        d = mechanism["parameters"]["dim_input"]
        X = generator(seed, 3).uniform(-2.0, 2.0, size=(design["n_eval"], d))
        out.update(arms=(generator(seed, 2).random(design["n_pool"]) < 0.5).astype(np.int64),
                   eval_X=X,
                   # The authors' example effect, written out: 1 + 2 sin(2 pi x1) + 0.5 cos(pi x2).
                   eval_tau=1.0 + 2.0 * np.sin(2.0 * np.pi * X[:, 0])
                   + 0.5 * np.cos(np.pi * X[:, 1]),
                   reference_X=generator(seed, 4).uniform(-2.0, 2.0,
                                                          size=(design["n_reference"], d)))
    return out


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------

def holm(p: list[float]) -> list[float]:
    m = len(p)
    ranked = sorted(range(m), key=p.__getitem__)
    out = [0.0] * m
    best = 0.0
    for k, i in enumerate(ranked):
        best = max(best, min(1.0, (m - k) * p[i]))
        out[i] = best
    return out


def recompute_contrasts(cfg: dict, mse: dict, seeds: list[int]) -> list[dict]:
    design, rows = cfg["design"], []
    for family, alt, ref in COMPARISONS:
        primary = []
        for budget in design["budgets"]:
            for mechanism in cfg["mechanisms"]:
                m = mechanism["id"]
                a = [mse.get((m, s, alt, None if alt == "PureObs" else budget)) for s in seeds]
                r = [mse.get((m, s, ref, None if ref == "PureObs" else budget)) for s in seeds]
                pairs = [(x, y) for x, y in zip(a, r) if x is not None and y is not None]
                row = {"family": family if budget in design["primary_budgets"]
                       else f"descriptive_{family}", "mechanism": m, "budget": budget,
                       "alternative": alt, "reference": ref, "n_pairs": len(pairs)}
                diff = np.array([x - y for x, y in pairs])
                if len(pairs) < len(seeds):
                    row.update(status="untested", p_raw=1.0)
                elif len(pairs) < 2 or np.std(diff) == 0:
                    row.update(status="unresolved", p_raw=1.0)
                else:
                    test = stats.ttest_rel([x for x, _ in pairs], [y for _, y in pairs])
                    row.update(status="tested", p_raw=float(test.pvalue))
                if len(pairs):
                    row["mean_diff"] = float(diff.mean())
                rows.append(row)
                if budget in design["primary_budgets"]:
                    primary.append(row)
        for row, p in zip(primary, holm([row["p_raw"] for row in primary])):
            row["p_holm"] = p
    for row in rows:
        if row["status"] != "tested":
            row["label"] = row["status"]
        elif "p_holm" not in row:
            row["label"] = "descriptive"
        elif row["p_holm"] < cfg["design"]["alpha"]:
            row["label"] = "better" if row["mean_diff"] < 0 else "worse"
        else:
            row["label"] = "not significant"
    return rows


# ----------------------------------------------------------------------------
# Gaussian oracle and replay primitives, written out
# ----------------------------------------------------------------------------

def fixture_covariance() -> np.ndarray:
    """The known analytic D1 covariance: 4 candidates and 3 references, two arms."""
    loadings = np.array([
        [0.1, 0.2, 0.0], [0.0, 1.5, 0.2], [0.0, 0.1, 1.1], [0.0, 0.0, 0.0],
        [-0.2, 0.1, 0.1], [0.1, -0.2, 0.3], [0.2, 0.1, -0.1],
        [1.2, 0.1, 0.0], [0.2, -0.1, 0.1], [0.1, 0.1, 0.3], [0.0, 0.0, 0.0],
        [1.1, 0.1, 0.0], [0.1, 0.9, 0.2], [0.3, 0.2, 1.4],
    ])
    return loadings @ loadings.T + np.diag(np.linspace(0.3, 0.9, len(loadings)))


def oracle_by_projection(cov: np.ndarray, n_cand: int) -> np.ndarray:
    """I(y_i; tau_j) averaged over references, by projecting onto (y_i, Y1_j - Y0_j).

    cov is laid out as [cand Y0, ref Y0, cand Y1, ref Y1] with n_cand candidates
    first in each half. Each joint 2x2 covariance is P S P' for the 3x3 principal
    block S of (y_i, Y1_j, Y0_j).
    """
    half = len(cov) // 2
    refs = np.arange(n_cand, half)
    out = np.empty((n_cand, 2))
    for c in range(n_cand):
        for arm in (0, 1):
            idx = np.stack([np.full(len(refs), c + arm * half), half + refs, refs], axis=1)
            joint = PROJECT @ cov[idx[:, :, None], idx[:, None, :]] @ PROJECT.T
            gains = 0.5 * np.log(joint[:, 0, 0] * joint[:, 1, 1] / np.linalg.det(joint))
            out[c, arm] = math.fsum(gains.tolist()) / len(refs)
    return out


def oracle_agrees(block, positions, raw0, raw1) -> tuple[bool, dict]:
    """The replay's oracle criterion on a stored covariance block: values and arm choice."""
    expected = oracle_by_projection(block, len(positions))
    actual = np.column_stack([raw0[positions], raw1[positions]])
    bound = ORACLE_RTOL * float(np.max(np.abs(expected))) + 1e-12
    error = float(np.max(np.abs(actual - expected)))
    tied = np.isclose(expected[:, 0], expected[:, 1], rtol=0, atol=bound)
    arms = bool(np.all((np.argmax(expected, axis=1) == (actual[:, 1] > actual[:, 0])) | tied))
    return bool(error <= bound and arms), {"max_abs_error": error, "bound": bound,
                                           "arm_agreement": arms}


def transform(raw, temperature: float):
    """repig_tau's scores and arm choice from per-arm EPIG at temperature 1, written out."""
    if temperature == 1:
        s0, s1 = raw
    else:
        s0, s1 = ((1 / temperature) * np.log(r + EPS) for r in raw)
    return np.maximum(s0, s1).astype(np.float32), s1 > s0


def softmax_draw(scores, size: int, state: np.random.RandomState) -> np.ndarray:
    """Upstream's softmax branch: shift, exponentiate, normalize, draw without replacement."""
    shifted = scores - np.max(scores)
    weights = np.exp(shifted)
    p = weights / weights.sum()
    return state.choice(range(len(p)), replace=False, p=p, size=size)


def stored_state(arrays, name: str) -> np.random.RandomState:
    state = np.random.RandomState()
    state.set_state(("MT19937", arrays[f"{name}_rng_keys"], int(arrays[f"{name}_rng_pos"]),
                     int(arrays[f"{name}_rng_has_gauss"]),
                     float(arrays[f"{name}_rng_cached_gaussian"])))
    return state


def checked_positions(scores, rng: np.random.Generator, top: int, extra: int) -> np.ndarray:
    """The replay's checked candidates: the top scores plus a seeded draw of the rest."""
    chosen = list(np.argsort(scores)[-top:])
    rest = np.setdiff1d(np.arange(len(scores)), chosen)
    chosen += list(rng.choice(rest, size=min(extra, len(rest)), replace=False))
    return np.array(sorted(chosen), dtype=np.int64)


def replay_round(arrays, name: str, temperature: float, batch: int, mode: str) -> dict:
    """One adaptive round, adapter against source, re-derived from its stored arrays."""
    def get(field):
        return arrays[f"{name}_{field}"]

    src = [get("source_raw0").astype(np.float64), get("source_raw1").astype(np.float64)]
    ada = [get("adapter_raw0").astype(np.float64), get("adapter_raw1").astype(np.float64)]
    scores, arms = transform(ada, temperature)
    source_scores = get("source_scores").astype(np.float64)
    gap = np.abs(ada[1] - ada[0])
    rows = get("adapter_rows")
    if mode == "topk":
        positions = np.argsort(scores)[-batch:]
        ordered = np.sort(scores)
        boundary = bool(len(scores) > batch and abs(
            float(ordered[-batch]) - float(ordered[-batch - 1])) <= SCORE_ATOL)
    else:
        positions, boundary = softmax_draw(scores, batch, stored_state(arrays, name)), False
    out = {
        "same_candidates": bool(np.array_equal(rows, get("candidate_rows"))),
        "raw_max_abs_diff": max(float(np.max(np.abs(ada[k] - src[k]))) for k in (0, 1)),
        "score_max_abs_diff": float(np.max(np.abs(scores.astype(np.float64) - source_scores))),
        "arm_disagreements": int(np.sum((arms != get("source_t_rec").astype(bool))
                                        & (gap > SCORE_ATOL))),
        "arm_ties": int(np.sum(gap <= SCORE_ATOL)),
        "same_positions": bool(np.array_equal(positions, get("source_positions"))),
        "same_rows": bool(np.array_equal(rows[positions], get("source_rows"))),
        "same_arms": bool(np.array_equal(arms[positions].astype(np.int64),
                                         get("source_arms").astype(np.int64))),
        "boundary_tie": boundary,
        # Diagnostics: the written-out transform on the source's own per-arm EPIG, and
        # the stored adapter scores, arms and batch against their re-derivation.
        "source_transform_max_abs_diff": float(np.max(np.abs(
            transform(src, temperature)[0].astype(np.float64) - source_scores))),
        "adapter_arrays_consistent": bool(
            np.array_equal(scores, get("adapter_scores"))
            and np.array_equal(arms, get("adapter_t_rec").astype(bool))
            and np.array_equal(positions, get("adapter_positions"))),
    }
    out["pass"] = bool(out["same_candidates"] and out["raw_max_abs_diff"] <= SCORE_ATOL
                       and out["score_max_abs_diff"] <= SCORE_ATOL
                       and out["arm_disagreements"] == 0
                       and ((out["same_rows"] and out["same_arms"]) or boundary))
    return out


def rederive_rounds(record: dict, arrays, prefix: str, rounds: list[int], temperature: float,
                    batch: int, mode: str, stage1: bool) -> tuple[bool, list, list]:
    """One source run's rounds: (pass as designed, per-round report, problems).

    A problem is a record or a stored array that disagrees with its re-derivation.
    """
    recorded = {row["round"]: row for row in record.get("rounds", [])}
    ok, report, problems = sorted(recorded) == rounds, [], []
    for i in sorted(recorded):
        name = f"{prefix}round{i}"
        if f"{name}_adapter_raw0" not in arrays.files:
            ok = False
            problems.append(f"round {i}: no arrays")
            continue
        mine = replay_round(arrays, name, temperature, batch, mode)
        report.append({"round": i, **mine})
        ok = ok and mine["pass"]
        differ = [k for k in ROUND_FIELDS if recorded[i].get(k) != mine[k]]
        if differ:
            problems.append(f"round {i}: recorded {differ} differ from the arrays")
        if not mine["adapter_arrays_consistent"]:
            problems.append(f"round {i}: stored adapter scores, arms or batch differ")
    if stage1:
        keys = sorted(k.removeprefix(f"{prefix}source_stage1_") for k in arrays.files
                      if k.startswith(f"{prefix}source_stage1_"))
        same = bool(keys) and all(np.array_equal(arrays[f"{prefix}source_stage1_{k}"],
                                                 arrays[f"{prefix}adapter_stage1_{k}"])
                                  for k in keys)
        if record.get("stage1_cache_identical") != same:
            problems.append(f"recorded stage1_cache_identical differs (arrays: {same}, {keys})")
        ok = ok and same
    return bool(ok), report, problems


# ----------------------------------------------------------------------------
# replay
# ----------------------------------------------------------------------------

def rederive_d1(record: dict, d, checks: Checks) -> tuple[bool, dict]:
    cov, raw0, raw1 = d["D1_covariance"], d["D1_upstream_raw0"], d["D1_upstream_raw1"]
    checks.add("replay D1: covariance is the documented fixture", cov.shape == (14, 14)
               and np.allclose(cov, fixture_covariance(), rtol=1e-14, atol=0))
    agrees, detail = oracle_agrees(cov, np.arange(4), raw0, raw1)
    arms = (raw1 > raw0).astype(int).tolist()
    maxima = bool(np.allclose(d["D1_upstream_scores"], np.maximum(raw0, raw1), rtol=1e-7, atol=0))
    ok = bool(agrees and arms == [1, 0, 0, 0] and maxima)
    entry = record.get("D1_known_fixture", {})
    checks.add("replay D1: records equal the arrays", entry.get("arms") == arms
               and entry.get("pass") == ok, {"recorded_arms": entry.get("arms"), "arms": arms})
    return ok, {**detail, "arms": arms, "scores_are_arm_maxima": maxima, "pass": ok}


def rederive_d2(cfg: dict, record: dict, d, a, checks: Checks) -> tuple[bool, list]:
    """Part A rounds 1, 10, 19: regenerated checked positions, oracle on the stored blocks."""
    rng = generator(cfg["seeds"]["smoke"], STREAM_D2)
    entries = record.get("D2_example_rounds", [])
    ok, report, problems = [e["round"] for e in entries] == D2_ROUNDS, [], []
    for e in entries:
        r = e["round"]
        if f"D2_round{r}_cov_block" not in d.files or f"round{r}_source_scores" not in a.files:
            ok = False
            problems.append(f"round {r}: no arrays")
            continue
        scores = a[f"round{r}_source_scores"]
        positions, block = d[f"D2_round{r}_positions"], d[f"D2_round{r}_cov_block"]
        if not np.array_equal(positions, checked_positions(scores, rng, D2_TOP, D2_EXTRA)):
            problems.append(f"round {r}: checked positions differ from stream {STREAM_D2}")
        if (e.get("n_candidates") != len(scores) or block.shape
                != (2 * (len(positions) + e.get("n_reference", -1)),) * 2):
            problems.append(f"round {r}: candidate or reference counts differ from the arrays")
        agrees, detail = oracle_agrees(block, positions, a[f"round{r}_source_raw0"],
                                       a[f"round{r}_source_raw1"])
        if e.get("oracle", {}).get("pass") != agrees:
            problems.append(f"round {r}: recorded oracle pass differs from the re-derivation")
        report.append({"round": r, **detail, "pass": agrees})
        ok = ok and agrees
    checks.add("replay D2: records equal the arrays", not problems, problems)
    return bool(ok), report


def rederive_d3(cfg: dict, record: dict, d, smoke_data: dict,
                checks: Checks) -> tuple[dict, dict]:
    """V1 settings at the smoke seed: pilot, reference, positions, batch and oracle."""
    design, smoke = cfg["design"], cfg["seeds"]["smoke"]
    rng = generator(smoke, STREAM_D3)
    entries = {e.get("mechanism"): e for e in record.get("D3_v1_settings", [])}
    results, report, exact = {}, {}, True
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        if m not in D3_MECHANISMS:
            continue
        entry = entries.get(m, {})
        if not entry or "error" in entry or "skipped" in entry or f"D3_{m}_cov_block" not in d.files:
            # A diagnostic that did not run; whether it drew from the stream is unknown.
            exact = False
            results[m] = {"pass": False, "oracle": False}
            report[m] = {"pass": False,
                         "not_run": entry.get("error") or entry.get("skipped") or "no entry"}
            checks.add(f"replay D3 {m} (diagnostic): recorded as not run",
                       bool(entry) and entry.get("pass") is False)
            continue
        truth = regenerate(cfg, mechanism, smoke)
        pilot = truth["order"][: design["pilot"]]
        rows, scores = d[f"D3_{m}_candidate_rows"], d[f"D3_{m}_scores"]
        positions, block = d[f"D3_{m}_positions"], d[f"D3_{m}_cov_block"]
        n_ref, hashes = design["n_reference"], entry["hashes"]
        agrees, detail = oracle_agrees(block, positions, d[f"D3_{m}_raw0"], d[f"D3_{m}_raw1"])
        separate = bool(len(set(hashes.values())) == 3
                        and entry["covariance_shape"][0] == 2 * (len(rows) + n_ref))
        removed = bool(not np.isin(pilot, rows).any())
        ok = bool(agrees and separate and removed and entry["charges"] == design["pilot"]
                  and entry["tabpfn"]["device"] == "cuda")
        drawn = checked_positions(scores, rng, D3_TOP, D3_EXTRA)
        batch = softmax_draw(scores, D3_BATCH, np.random.RandomState(smoke))
        seen = smoke_data.get(m, {})
        problems = []
        if not np.array_equal(rows, np.setdiff1d(np.arange(design["n_pool"]), pilot)):
            problems.append("candidates are not the pool without the shared pilot")
        if (hashes["reference"], hashes["eval"]) != (digest(truth["reference_X"]),
                                                    digest(truth["eval_X"])):
            problems.append("reference or scoring sample differs from its regeneration")
        if mechanism["kind"] == "structural" and hashes["pool"] != truth["pool_X_sha256"]:
            problems.append("pool differs from its regeneration")
        if (seen.get("reference_X_sha256"), seen.get("eval_X_sha256"),
                seen.get("pool_X_sha256")) != (hashes["reference"], hashes["eval"], hashes["pool"]):
            problems.append("samples differ from the smoke record's")
        if exact and not np.array_equal(positions, drawn):
            problems.append(f"checked positions differ from stream {STREAM_D3}")
        if entry.get("example_batch_rows") != rows[batch].tolist():
            problems.append("example batch differs from its re-derivation")
        if ((entry.get("n_candidates"), entry.get("n_reference")) != (len(rows), n_ref)
                or len(scores) != len(rows)
                or block.shape != (2 * (len(positions) + n_ref),) * 2
                or entry["covariance_shape"] != [2 * (len(rows) + n_ref)] * 2):
            problems.append("counts or shapes differ")
        if ((entry.get("oracle", {}).get("pass"), entry.get("reference_is_separate"),
             entry.get("pilot_rows_removed"), entry.get("pass")) != (agrees, separate, removed, ok)):
            problems.append("recorded oracle, reference, pilot or pass differs")
        checks.add(f"replay D3 {m} (diagnostic): records equal the arrays", not problems, problems)
        results[m] = {"pass": ok, "oracle": agrees}
        report[m] = {**detail, "reference_separate": separate, "pilot_removed": removed,
                     "exact_positions_checked": exact, "pass": ok}
    return results, report


def check_replay(cfg: dict, run: Path, checks: Checks, identity: dict,
                 smoke_data: dict) -> dict:
    """Re-derive every replay part, the admission and the V1-settings flags."""
    replay = run / "replay"
    admission = json.loads((replay / "admission.json").read_text())
    parts = {p: (json.loads((replay / p / "record.json").read_text()),
                 np.load(replay / p / "arrays.npz")) for p in "ABCD"}
    ident = admission["identity"]
    checks.add("admission record schema", admission.get("schema") == "rdesign_stage0_admission_v1")
    checks.add("replay identity equals the units'", ident["harness"] == identity["harness"]
               and ident.get("code_id") == identity.get("code_id")
               and ident["upstream"]["commit"] == pins.COMMIT
               and ident["upstream"]["files"] == pins.SOURCE_SHA256
               and ident["upstream"].get("tar_sha256") == pins.TAR_SHA256)
    passes, report = {}, {}

    def rounds_of(label, record, arrays, prefix, rounds, temperature, batch, mode, stage1):
        ok, rows, problems = rederive_rounds(record, arrays, prefix, rounds, temperature,
                                             batch, mode, stage1)
        report[label] = {"pass": ok, "rounds": rows}
        checks.add(f"replay {label}: records equal the arrays", not problems, problems)
        return ok

    a_record, a = parts["A"]
    passes["A"] = rounds_of("A", a_record, a, "", A_ROUNDS, 1.0, A_BATCH, "topk", True)
    checks.add("replay A: recorded pass re-derived", a_record.get("pass") == passes["A"])
    b_record, b = parts["B"]
    passes["B"] = True
    for temperature, rounds in B_ROUNDS.items():
        record = b_record.get(f"temperature_{temperature}", {})
        ok = rounds_of(f"B T={temperature}", record, b, f"T{temperature}_", rounds, temperature,
                       B_BATCH, "softmax", True)
        checks.add(f"replay B T={temperature}: recorded pass re-derived", record.get("pass") == ok)
        passes["B"] = passes["B"] and ok
    checks.add("replay B: recorded pass re-derived", b_record.get("pass") == passes["B"])
    c_record, c = parts["C"]
    if "error" in c_record or "skipped" in c_record:
        passes["C"] = False
        report["C"] = {"pass": False, "not_run": c_record.get("error") or c_record.get("skipped")}
    else:
        ok = rounds_of("C", c_record, c, "", C_ROUNDS, 1.0, C_BATCH, "topk", False)
        passes["C"] = bool(ok and c_record.get("tabpfn", {}).get("device") == "cuda")
    checks.add("replay C (diagnostic): recorded pass re-derived",
               c_record.get("pass") == passes["C"])

    d_record, d = parts["D"]
    passes["D1"], report["D1"] = rederive_d1(d_record, d, checks)
    passes["D2"], report["D2"] = rederive_d2(cfg, d_record, d, a, checks)
    d3, report["D3"] = rederive_d3(cfg, d_record, d, smoke_data, checks)

    criteria = {"A_example_replay": passes["A"], "B_softmax_branch": passes["B"],
                "D1_known_fixture": passes["D1"], "D2_example_oracle": passes["D2"]}
    verdict = "pass" if all(criteria.values()) else "fail"
    checks.add("admission re-derived", admission.get("admission") == verdict
               and admission.get("criteria") == criteria,
               {"recorded": admission.get("criteria"), "re_derived": criteria})
    d3_pass = [v["pass"] for v in d3.values()]
    flags = {"tabpfn_v25_offset": bool(passes["C"] and all(d3_pass)),
             "independent_target_reference": bool(d3_pass) and all(d3_pass),
             "softmax_batch_sampling": passes["B"],
             "shared_pilot_in_source_loop": False, "temperature": False}
    recorded = {k: v.get("verified") for k, v in admission.get("v1_settings", {}).items()}
    checks.add("V1-settings flags re-derived", recorded == flags,
               {"recorded": recorded, "re_derived": flags})
    diagnostics = admission.get("diagnostics", {})
    checks.add("admission diagnostics C and D3 oracle re-derived",
               diagnostics.get("C_tabpfn_offset_replay") == passes["C"]
               and diagnostics.get("D3_oracle") == all(v["oracle"] for v in d3.values()))
    return {"admission": verdict, "criteria": criteria, "v1_settings": flags,
            "parts": {**passes, **{f"D3_{m}": v["pass"] for m, v in d3.items()}},
            "report": report}


# ----------------------------------------------------------------------------
# smoke gate, units, identity, analysis
# ----------------------------------------------------------------------------

def check_seed_decision(cfg: dict, config_path: Path, run: Path,
                        checks: Checks) -> tuple[list[int], set, dict]:
    """Re-derive the smoke gate and the seed-count rule; smoke records hold no metric."""
    smoke = cfg["seeds"]["smoke"]
    seconds, gate, keys, data = {}, [], set(), {}
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        path = run / "smoke" / "units" / m / f"seed-{smoke}.json"
        if not path.exists():
            gate.append(f"{m}:missing")
            continue
        unit = json.loads(path.read_text())
        seconds[m], data[m] = unit["timing"]["unit_seconds"], unit["data"]
        keys.add(identity_key(unit["identity"]))
        gate += [f"{m}:{f['model']}@{f['budget']}" for f in unit["fits"] if f["status"] != "ok"]
        gate += [f"{m}:pehe_crosscheck:{c['model']}@{c['budget']}"
                 for c in unit["diagnostics"]["pehe_crosscheck"] if c.get("finite") is not True]
        checks.add(f"smoke record {m} header", unit["schema"] == UNIT_SCHEMA
                   and unit["smoke"] is True and unit["status"] == "complete"
                   and unit["mechanism"] == m and unit["seed"] == smoke)
        checks.add(f"smoke record {m} holds no prediction or metric",
                   not path.with_suffix(".npz").exists()
                   and all(not {"mse", "sqrt_pehe", "cmgp"} & set(f) for f in unit["fits"])
                   and all(set(c) <= {"model", "budget", "finite", "error"}
                           for c in unit["diagnostics"]["pehe_crosscheck"])
                   and "pureobs_minus_tsr_stage1_max_abs" not in unit["diagnostics"]
                   and unit["data"].get("eval_tau_sha256") is None)
    checks.add("smoke gate: every smoke fit and cross-check succeeded", not gate, gate)
    decision = json.loads((run / "seed_decision.json").read_text())
    start, count = cfg["seeds"]["main_start"], cfg["seeds"]["main_count"]
    full = list(range(start, start + count))
    expected = (full if seconds and np.mean(list(seconds.values()))
                <= cfg["seeds"]["max_mean_smoke_unit_seconds"]
                else full[: cfg["seeds"]["fallback_count"]])
    checks.add("seed decision follows the smoke timing rule", decision["status"] == "decided"
               and decision["seeds"] == expected
               and decision.get("smoke_unit_seconds") == seconds)
    checks.add("seeds avoid 70000-99999", all(not 70000 <= s < 100000 for s in expected))
    return decision["seeds"], keys, data


def check_units(cfg: dict, run: Path, seeds: list[int],
                checks: Checks) -> tuple[dict, dict, dict | None]:
    design = cfg["design"]
    mse, stage1, keys, versions = {}, {}, set(), set()
    identity = None
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        structural = mechanism["kind"] == "structural"
        for seed in seeds:
            name = f"{m}:{seed}"
            jpath = run / "units" / m / f"seed-{seed}.json"
            npath = jpath.with_suffix(".npz")
            if not checks.add(f"present {name}", jpath.exists() and npath.exists()):
                continue
            unit = json.loads(jpath.read_text())
            arrays = np.load(npath)
            checks.add(f"unit header {name}", unit["schema"] == UNIT_SCHEMA
                       and unit["status"] == "complete" and unit["smoke"] is False
                       and unit["mechanism"] == m and unit["seed"] == seed)
            identity = unit["identity"]
            keys.add(identity_key(identity))
            versions.add(json.dumps(identity["versions"], sort_keys=True))
            checks.add(f"upstream identity {name}",
                       identity["upstream"]["commit"] == pins.COMMIT
                       and identity["upstream"]["files"] == pins.SOURCE_SHA256
                       and identity["upstream"].get("tar_sha256") == pins.TAR_SHA256)
            checks.add(f"checkpoint {name}",
                       identity["tabpfn_cache"]["sha256"] == pins.CHECKPOINT_SHA256
                       and identity["versions"]["tabpfn"] == cfg["tabpfn"]["package"]
                       and identity["device"]["cuda_available"])
            truth = regenerate(cfg, mechanism, seed)
            top, data = design["budgets"][-1], unit["data"]
            checks.add(f"recruitment {name}",
                       data["order_sha256"] == digest(truth["order"])
                       and np.array_equal(arrays["acquired_rows"], truth["order"][:top])
                       and np.array_equal(arrays["acquired_arms"],
                                          truth["arms"][truth["order"][:top]])
                       and data["pilot_rows"] == truth["order"][:design["pilot"]].tolist()
                       and data["pool_arms_sha256"] == digest(truth["arms"])
                       and unit["diagnostics"]["charges"] == top)
            sampled = (data["eval_X_sha256"] == digest(truth["eval_X"])
                       and data["reference_X_sha256"] == digest(truth["reference_X"])
                       and (data["n_obs"], data["n_pool"], data["n_eval"])
                       == (design["n_obs"], design["n_pool"], design["n_eval"]))
            if structural:
                sampled = (sampled and data["obs_sha256"] == truth["obs_sha256"]
                           and data["pool_X_sha256"] == truth["pool_X_sha256"])
            checks.add(f"samples {name}", sampled)
            if structural:  # the same generator: exact
                same_truth = (np.array_equal(arrays["eval_tau"], truth["eval_tau"])
                              and data["eval_tau_sha256"] == digest(truth["eval_tau"]))
            else:  # the authors' compute_tau_general against the formula written out
                same_truth = np.allclose(arrays["eval_tau"], truth["eval_tau"], rtol=0, atol=1e-12)
            checks.add(f"scoring truth {name}", same_truth)
            for fit in unit["fits"]:
                label = f"{name} {fit['model']}@{fit['budget']}"
                key = f"tau_hat__{fit['model']}__{fit['budget'] or 'obs'}"
                if fit["model"] in ("TSR", "PureObs") and fit["status"] == "ok":
                    checks.add(f"tabpfn on cuda {label}", fit["tabpfn"]["device"] == "cuda")
                if fit["budget"] is not None:
                    n0 = int(np.sum(truth["arms"][truth["order"][:fit["budget"]]] == 0))
                    checks.add(f"arm counts {label}", fit["arm_counts"] == [n0, fit["budget"] - n0])
                if fit["status"] != "ok":
                    checks.add(f"failed fit has no score {label}",
                               "mse" not in fit and key not in arrays.files)
                    continue
                value = float(np.mean((arrays[key].astype(np.float64) - truth["eval_tau"]) ** 2))
                checks.add(f"mse {label}", math.isclose(value, fit["mse"], rel_tol=1e-12),
                           {"recomputed": value, "recorded": fit["mse"]})
                mse[(m, seed, fit["model"], fit["budget"])] = value
            recorded = unit["diagnostics"].get("pureobs_minus_tsr_stage1_max_abs")
            if "tsr_stage1_tau" in arrays.files and "tau_hat__PureObs__obs" in arrays.files:
                gap = float(np.max(np.abs(arrays["tau_hat__PureObs__obs"].astype(np.float64)
                                          - arrays["tsr_stage1_tau"])))
                checks.add(f"stage-1 diagnostic {name}", recorded is not None
                           and close(gap, recorded), {"recomputed": gap, "recorded": recorded})
                stage1[(m, seed)] = gap
            else:
                checks.add(f"stage-1 diagnostic {name} absent with its arrays", recorded is None)
                stage1[(m, seed)] = None
            if seed in design["crosscheck_seeds"]:
                entries = unit["diagnostics"]["pehe_crosscheck"]
                keyed = {(e["model"], e["budget"]): e for e in entries}
                ok_fits = [(f["model"], f["budget"]) for f in unit["fits"] if f["status"] == "ok"]
                agree = len(keyed) == len(entries) == len(ok_fits) and set(keyed) == set(ok_fits)
                worst = 0.0
                for fit_key in ok_fits:
                    entry = keyed.get(fit_key, {})
                    pehe, own = entry.get("upstream_pehe_test"), math.sqrt(mse[(m, seed, *fit_key)])
                    if pehe is None or not math.isfinite(pehe):
                        agree = False
                        continue
                    rel = abs(pehe - own) / max(own, 1e-12)
                    worst = max(worst, rel)
                    agree = (agree and rel <= 1e-5 and math.isclose(
                        entry.get("relative_difference", -1.0), rel, rel_tol=1e-9, abs_tol=1e-15))
                checks.add(f"upstream compute_pehe agrees {name}", agree,
                           {"max_relative_difference": worst})
    checks.add("one harness identity and code id across units", len(keys) == 1, sorted(keys))
    checks.add("one package set across units", len(versions) == 1)
    return mse, stage1, identity


def check_identity(cfg: dict, config_path: Path, identity: dict, smoke_keys: set,
                   checks: Checks, code_id: str | None) -> None:
    """The config, scripts and code id the run recorded must be the ones analyzed here."""
    harness = identity["harness"]
    checks.add("config equals the run's", harness.get("config") == pins.sha256_file(config_path))
    for name in SCRIPTS:
        checks.add(f"{name} equals the run's", harness.get(name) == pins.sha256_file(HERE / name))
    checks.add("config pins equal rdesign_upstream's",
               cfg["upstream"]["commit"] == pins.COMMIT
               and cfg["upstream"]["archive_sha256"] == pins.TAR_SHA256
               and cfg["tabpfn"]["checkpoint_sha256"] == pins.CHECKPOINT_SHA256)
    recorded = identity.get("code_id")
    checks.add("code id is a full commit SHA", isinstance(recorded, str)
               and re.fullmatch(r"[0-9a-f]{40}", recorded) is not None, recorded)
    if code_id is not None:
        checks.add("code id equals the analyzed snapshot", recorded == code_id)
    checks.add("smoke records come from the same code and config",
               smoke_keys == {identity_key(identity)})


def check_analysis(cfg: dict, run: Path, seeds: list[int], mse: dict, stage1: dict,
                   checks: Checks, admission: dict) -> None:
    analysis = run / "analysis"
    with (analysis / "scores.csv").open() as handle:
        scored = {(r["mechanism"], int(r["seed"]), r["model"],
                   int(r["budget"]) if r["budget"] else None): float(r["mse"])
                  for r in csv.DictReader(handle) if r["status"] == "ok"}
    checks.add("scores.csv lists every recomputed MSE", set(scored) == set(mse) and all(
        math.isclose(scored[k], mse[k], rel_tol=1e-12) for k in mse))
    with (analysis / "descriptives.csv").open() as handle:
        described = {r["mechanism"]: r for r in csv.DictReader(handle)}
    for mechanism in cfg["mechanisms"]:
        m = mechanism["id"]
        units = [v for (mm, _), v in stage1.items() if mm == m]
        gaps = [v for v in units if v is not None]
        row = described.get(m)
        ok = (row is not None and int(row["n_units"]) == len(units)
              and int(row["stage1_diff_missing"]) == len(units) - len(gaps))
        if ok and gaps:
            ok = (close(float(row["stage1_diff_max"]), max(gaps))
                  and close(float(row["stage1_diff_median"]), float(np.median(gaps))))
        elif ok:
            ok = row["stage1_diff_max"] == row["stage1_diff_median"] == ""
        checks.add(f"descriptives {m}: stage-1 differences re-derived", ok)
    with (analysis / "contrasts.csv").open() as handle:
        written = {(r["family"], r["mechanism"], r["budget"]): r for r in csv.DictReader(handle)}
    mine = recompute_contrasts(cfg, mse, seeds)
    for row in mine:
        key = (row["family"], row["mechanism"], str(row["budget"]))
        other = written.get(key)
        if not checks.add(f"contrast present {key}", other is not None):
            continue
        ok = (int(other["n_pairs"]) == row["n_pairs"] and other["label"] == row["label"]
              and math.isclose(float(other["p_raw"]), row["p_raw"], rel_tol=1e-9, abs_tol=1e-15))
        if "p_holm" in row:
            ok = ok and math.isclose(float(other["p_holm"]), row["p_holm"], rel_tol=1e-9,
                                     abs_tol=1e-15)
        if "mean_diff" in row:
            ok = ok and math.isclose(float(other["mean_diff"]), row["mean_diff"],
                                     rel_tol=1e-12, abs_tol=1e-15)
        checks.add(f"contrast {key}", ok)
    decision = json.loads((analysis / "decision.json").read_text())
    wins = sorted((r["mechanism"], r["budget"]) for r in mine
                  if r["family"] == "primary" and r["label"] == "better")
    if admission.get("admission") != "pass":
        expected = "admission_failed"
    else:
        expected = "positive_control_found" if wins else "no_positive_control"
    checks.add("decision follows the re-derived admission and contrasts",
               decision["decision"] == expected
               and decision["admission"] == admission.get("admission")
               and decision["missing_units"] == []
               and sorted((w["mechanism"], w["budget"])
                          for w in decision["tsr_better_than_purerct"]) == wins,
               {"expected": expected, "wins": wins})


def plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--code-id", default=None,
                        help="full commit SHA of the analyzed code snapshot")
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text())
    checks = Checks()
    gate = checks.run("smoke gate and seed decision", check_seed_decision, cfg, args.config,
                      args.run, checks)
    seeds, smoke_keys, smoke_data = gate or (None, set(), {})
    units = checks.run("units", check_units, cfg, args.run, seeds, checks) if seeds else None
    mse, stage1, identity = units or ({}, {}, None)
    admission = {"admission": None}
    if identity is None:
        checks.add("at least one complete unit", False)
    else:
        checks.run("identity", check_identity, cfg, args.config, identity, smoke_keys, checks,
                   args.code_id)
        admission = checks.run("replay", check_replay, cfg, args.run, checks, identity,
                               smoke_data) or admission
    if seeds:
        checks.run("analysis", check_analysis, cfg, args.run, seeds, mse, stage1, checks,
                   admission)
    failed = [c for c in checks.items if not c["pass"]]
    kinds = collections.Counter(c["check"].split(" ")[0] for c in checks.items if c["pass"])
    report = {"pass": checks.ok, "n_checks": len(checks.items), "n_failed": len(failed),
              "passed_by_kind": dict(sorted(kinds.items())),
              "admission_re_derived": {k: admission.get(k)
                                       for k in ("admission", "criteria", "v1_settings", "parts")},
              "replay_re_derivation": admission.get("report"), "failed": failed}
    output = args.run / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    (output / "verification.json").write_text(json.dumps(report, indent=1, default=plain) + "\n")
    print(json.dumps({"pass": report["pass"], "n_checks": report["n_checks"],
                      "n_failed": len(failed), "admission": admission.get("admission")}))
    return 0 if checks.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
