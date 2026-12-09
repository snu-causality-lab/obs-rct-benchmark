"""Independently check adaptive v1 scoring with synthetic records outside the main seeds.

Run with PYTHONPATH=src python scripts/verify_adaptive_v1_analysis.py.
The specification is V1_ADAPTIVE_PROTOCOL.md dated 2026-11-20.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

from scipy.special import betainc


CASES = tuple(f"M{i}" for i in range(12))
BUDGETS = (128, 512)
SEEDS = tuple(range(91900, 91964))
POLICIES = ("uniform", "geometry", "abc3", "abc3_subject", "rdesign", "rdesign_zero_offset")
COMMON = ("rct_t_ridge", "rct_t_extra_trees", "cornet_raw", "tsr_tabpfn_v25")
EXTRAS = {
    "uniform": ("abc3_gp", "rdesign_tsr", "rct_selected"),
    "abc3": ("abc3_gp",),
    "abc3_subject": ("abc3_gp",),
    "rdesign": ("rdesign_tsr",),
    "rdesign_zero_offset": ("rdesign_tsr",),
}
ENDPOINTS = tuple((p, e) for p in POLICIES for e in COMMON + EXTRAS.get(p, ()))
FAMILIES = {
    ("common_estimator", (p, e), ("uniform", e))
    for p, e in product(POLICIES[1:], COMMON)
} | {
    ("author_estimator", ("abc3", "abc3_gp"), ("uniform", "abc3_gp")),
    ("author_estimator", ("rdesign", "rdesign_tsr"), ("uniform", "rdesign_tsr")),
    ("complete_procedure", ("abc3", "abc3_gp"), ("uniform", "rct_selected")),
    ("complete_procedure", ("rdesign", "rdesign_tsr"), ("uniform", "rct_selected")),
    ("policy_component", ("abc3", "abc3_gp"), ("abc3_subject", "abc3_gp")),
    ("policy_component", ("rdesign", "rdesign_tsr"), ("rdesign_zero_offset", "rdesign_tsr")),
}


def _keyed(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise AssertionError(f"duplicate row {identity!r}")
        result[identity] = row
    return result


def _scored_rows(fits, truth, seeds):
    def fit_key(row):
        return row["case"], row["budget"], row["seed"], (row["policy"], row["estimator"])

    scores = _keyed(fits, fit_key)
    target = _keyed(truth, lambda row: (row["case"], row["seed"]))
    assert scores.keys() <= set(product(CASES, BUDGETS, seeds, ENDPOINTS))
    assert target.keys() == set(product(CASES, seeds))
    for (case, budget, seed, endpoint), row in scores.items():
        status = row["status"]
        assert status in {"complete", "failed", "unavailable"}
        if status != "complete":
            continue
        actual = row["prediction"]
        expected = target[case, seed]["cate"]
        assert actual and len(actual) == len(expected)
        squared = [(predicted - true) ** 2 for predicted, true in zip(actual, expected)]
        mse = math.fsum(squared) / len(squared)
        assert math.isfinite(mse) and math.isclose(
            mse, row["metrics"]["cate_mse"], rel_tol=1e-12, abs_tol=1e-13,
        ), f"MSE mismatch for {(case, budget, seed, endpoint)}"
        scores[case, budget, seed, endpoint] = {**row, "mse": mse}
    return scores


def _paired(scores, seeds, case, budget, alternative, reference):
    deltas = []
    missing = failed = 0
    for seed in seeds:
        pair = tuple(scores.get((case, budget, seed, endpoint))
                     for endpoint in (alternative, reference))
        if None in pair:
            missing += 1
        elif any(row["status"] != "complete" for row in pair):
            failed += 1
        else:
            deltas.append({"seed": seed, "delta": pair[0]["mse"] - pair[1]["mse"]})
    return {
        "pairs_requested": len(seeds), "pairs_complete": len(deltas),
        "pairs_missing": missing, "pairs_failed": failed,
    }, deltas


def _quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (position - low) * (values[high] - values[low])


def _oracle(fits, truth, seeds):
    scores = _scored_rows(fits, truth, seeds)
    result = {}
    for kind, alternative, reference in FAMILIES:
        conditions, m11 = {}, {}
        for case, budget in product(CASES, BUDGETS):
            counts, pairs = _paired(scores, seeds, case, budget, alternative, reference)
            differences = [row["delta"] for row in pairs]
            if case == "M11":
                m11[case, budget] = {
                    **counts,
                    "median_delta": _quantile(differences, 0.5),
                    "q1_delta": _quantile(differences, 0.25),
                    "q3_delta": _quantile(differences, 0.75),
                }
                continue

            mean = statistics.mean(differences) if differences else None
            complete = len(differences) == len(seeds)
            p, reason = 1.0, None
            if not complete:
                reason = "incomplete_pairs"
            elif len(differences) < 2:
                reason = "insufficient_pairs"
            else:
                deviation = statistics.stdev(differences)
                if deviation == 0:
                    reason = "zero_paired_variance"
                else:
                    degrees = len(differences) - 1
                    t = math.sqrt(len(differences)) * mean / deviation
                    p = float(betainc(degrees / 2, 0.5, degrees / (degrees + t * t)))
            conditions[case, budget] = {
                **counts, "paired_deltas": pairs, "mean_delta": mean,
                "mean_scope": "complete" if complete else "conditional" if pairs else None,
                "p_raw": p, "reason": reason,
            }

        probabilities = [row["p_raw"] for row in conditions.values()]
        assert len(probabilities) == 22
        for row in conditions.values():
            # The first Holm multiplier for a tie uses the number strictly below it.
            adjusted = max(
                p * sum(other >= p for other in probabilities)
                for p in probabilities if p <= row["p_raw"]
            )
            row["p_holm"] = min(1.0, adjusted)
            if row["reason"] == "incomplete_pairs":
                decision = "untested"
            elif row["reason"] or row["p_holm"] > 0.05:
                decision = "unresolved"
            else:
                decision = "better" if row["mean_delta"] < 0 else "worse"
            row["decision"] = decision
        result[kind, alternative, reference] = conditions, m11
    return result


def _assert_values(actual, expected, identity):
    for name, value in expected.items():
        got = actual[name]
        if name == "paired_deltas":
            keyed = _keyed(got, lambda row: row["seed"])
            assert keyed.keys() == {row["seed"] for row in value}, (identity, name)
            for row in value:
                _assert_values(keyed[row["seed"]], row, identity)
        elif isinstance(value, float):
            assert isinstance(got, (float, int)) and math.isclose(
                got, value, rel_tol=1e-10, abs_tol=1e-12,
            ), (identity, name, got, value)
        else:
            assert got == value, (identity, name, got, value)


def _check_report(expected, actual):
    def endpoint(row, field):
        return row[field]["policy"], row[field]["estimator"]

    families = _keyed(actual["comparisons"], lambda row: (
        row["kind"], endpoint(row, "alternative"), endpoint(row, "reference"),
    ))
    assert families.keys() == expected.keys(), "comparison coverage differs from the protocol"
    for family, (conditions, m11) in expected.items():
        for field, wanted in (("conditions", conditions), ("m11", m11)):
            rows = _keyed(families[family][field], lambda row: (row["case"], row["budget"]))
            assert rows.keys() == wanted.keys(), (family, field, "condition coverage")
            for key, values in wanted.items():
                if field == "m11":
                    assert not ({"p_raw", "p_holm", "decision", "mean_delta"} & rows[key].keys())
                _assert_values(rows[key], values, (family, *key))


def _fixture():
    fits, truth = [], []
    for case, seed in product(CASES, SEEDS):
        case_index, seed_index = int(case[1:]), seed - SEEDS[0]
        cate = [value + (case_index // 2 + seed_index % 3) / 4
                for value in (-1.0, 0.5, 1.25, 2.0)]
        truth.append({"case": case, "seed": seed, "cate": cate})
        for budget, (policy, estimator) in product(BUDGETS, ENDPOINTS):
            default_ridge = estimator == "rct_t_ridge"
            geometry = policy == "geometry" and default_ridge
            uniform = policy == "uniform" and default_ridge
            status = "complete"
            if case == "M6" and budget == 128:
                if (geometry and seed_index == 2) or (uniform and seed_index == 17):
                    continue
                if (geometry and seed_index == 9) or (uniform and seed_index == 19):
                    status = "failed"
                if geometry and seed_index == 17:
                    status = "unavailable"
            if (case, budget) == ("M10", 512):
                if (geometry and seed_index >= 32) or (uniform and seed_index < 32):
                    continue
            if case == "M11" and budget == 128 and geometry and seed_index == 11:
                continue
            row = {"case": case, "seed": seed, "budget": budget, "policy": policy,
                   "estimator": estimator, "status": status}
            if status == "complete":
                if (case, budget) == ("M2", 128) and (geometry or uniform):
                    errors = [2.0 if geometry else 3.0] * 4
                else:
                    shift = (0.75, 0.75, -0.54, -0.48, 0.43, -0.4299, 0.375, -0.32,
                             0.24, -0.13, 0.01, 0.42)[case_index]
                    if budget == 512:
                        shift *= -0.9
                    baseline = 24 + (seed_index * 13 % 31) / 4
                    estimator_bias = (COMMON + ("abc3_gp", "rdesign_tsr", "rct_selected")).index(estimator)
                    loss = (baseline + estimator_bias / 8
                            + POLICIES.index(policy) * (shift + (-1) ** seed_index))
                    errors = [2 * math.sqrt(loss - 0.5), -1.0, 1.0, 0.0]
                row["prediction"] = [value + error for value, error in zip(cate, errors)]
                row["metrics"] = {"cate_mse": sum(error ** 2 for error in errors) / 4}
            fits.append(row)
    random.Random(1387).shuffle(fits)
    random.Random(815).shuffle(truth)
    return fits, truth


def _expect_rejection(check, name):
    try:
        check()
    except AssertionError:
        return
    raise AssertionError(f"verification accepted {name}")


def _shard_fixture(config, digest, seed):
    acquisitions, fits, eval_truth = [], [], []
    for case in CASES:
        cate = [0.0, 1.0, 2.0, 3.0]
        eval_truth.append({"case": case, "seed": seed, "cate": cate})
        for policy, budget in product(POLICIES, BUDGETS):
            key = {"case": case, "seed": seed, "policy": policy, "budget": budget}
            failed = (case, policy, budget, seed) == ("M0", "geometry", 512, config.seeds[0])
            spent = 128 if failed else budget
            pilot = config.pilot_size
            randomized = [True] * pilot + [policy in {"uniform", "geometry", "abc3_subject"}] * (spent - pilot)
            acquisitions.append({
                **key, "status": "failed" if failed else "complete", "spent": spent,
                "query_indices": list(range(spent)), "assigned_arms": [0, 1] * (spent // 2),
                "randomized": randomized, "known_propensity": [0.5 if value else None for value in randomized],
                "acquisition_rounds": [0] * pilot + list(range(1, spent - pilot + 1)),
                "arm_counts_by_sign": {"negative": [spent // 4] * 2, "nonnegative": [spent // 4] * 2},
            })
            for estimator in COMMON + EXTRAS.get(policy, ()):
                fit = {**key, "estimator": estimator, "status": "unavailable" if failed else "complete"}
                if not failed:
                    fit.update(prediction=cate, metrics={"cate_mse": 0.0}, n_train=budget - 16)
                fits.append(fit)
    return {
        "schema_version": 1, "config_sha256": digest,
        "config": {**asdict(config), "seeds": [seed]},
        "source": {"aggregate_sha256": "fixture-code"}, "environment": {"python": "fixture"},
        "external_methods": {"tsr_tabpfn_v25": {"checkpoint": "fixture-checkpoint"}},
        "rdesign": {"settings_sha256": "fixture-settings"},
        "acquisitions": acquisitions, "fits": fits, "eval_truth": eval_truth,
        "counts": {
            "trajectories_requested": 72,
            "trajectories_complete": 72 - int(seed == config.seeds[0]),
            "acquisition_prefixes_requested": 144,
            "acquisition_prefixes_complete": 144 - int(seed == config.seeds[0]),
            "fits_requested": 744,
            "fits_complete": 744 - 4 * int(seed == config.seeds[0]),
        },
    }


def _check_ingestion():
    from obs_rct_benchmark.adaptive_comparison import load_config
    from obs_rct_benchmark.adaptive_v1_analysis import _audit_shards, _bound_fits

    with TemporaryDirectory() as temp:
        directory = Path(temp)
        config_path = directory / "fixture.toml"
        config_path.write_text("\n".join([
            "schema_version = 1", f"cases = {json.dumps(CASES)}", "seeds = [92900, 92901]",
            f"budgets = {json.dumps(BUDGETS)}", f"policies = {json.dumps(POLICIES)}",
            f"estimators = {json.dumps(COMMON)}", "n_obs = 4", "pool_size = 512",
            "target_size = 4", "eval_size = 4", "pilot_size = 32", "tune_size = 16",
            "retain_predictions = true", 'rdesign_settings = "rdesign_v1_temperature.toml"',
            "[policy_estimators]", *(f"{policy} = {json.dumps(estimators)}"
                                     for policy, estimators in EXTRAS.items()), "",
        ]))
        config = load_config(config_path)
        digest = sha256(config_path.read_bytes()).hexdigest()
        first, second = [_shard_fixture(config, digest, seed) for seed in config.seeds]
        one, two = directory / "one.json", directory / "two.json"
        one.write_text(json.dumps(first))
        two.write_text(json.dumps(second))

        bound, producer, acquisitions, metadata = _audit_shards(config, digest, [two, one])
        assert len(acquisitions) == 288 and len(metadata) == 1488
        assert len(list(_bound_fits(bound))) == 1488
        assert producer["source"] == first["source"]
        output = directory / "report.json"
        cli = [sys.executable, "-m", "obs_rct_benchmark.adaptive_v1_analysis",
               "--config", str(config_path), "--output", str(output), "--runs"]
        result = subprocess.run([*cli, str(two), str(one)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        report = json.loads(output.read_text())
        assert report["fit_counts"] == {
            "requested": 1488, "terminal": 1488, "missing": 0,
            "complete": 1484, "failed": 0, "unavailable": 4,
        }
        assert report["shards"] == [
            {"file": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}
            for path in (two, one)
        ]

        def reject(paths, phrase):
            try:
                _audit_shards(config, digest, paths)
            except ValueError as exc:
                assert phrase in str(exc), str(exc)
            else:
                raise AssertionError(f"shard audit accepted input expected to report {phrase}")

        reject([one], "missing shards for 12 case/seed cells")
        missing = deepcopy(second)
        for group in ("acquisitions", "fits", "eval_truth"):
            missing[group] = [row for row in missing[group] if row["case"] != "M3"]
        duplicate = deepcopy(second)
        duplicate["fits"].append(duplicate["fits"][0])
        mismatch = deepcopy(first)
        next(row for row in mismatch["fits"] if row["status"] == "unavailable")["status"] = "failed"
        duplicate_purchase = deepcopy(second)
        ids = duplicate_purchase["acquisitions"][0]["query_indices"]
        ids[1] = ids[0]
        fake_propensity = deepcopy(second)
        joint = next(row for row in fake_propensity["acquisitions"] if row["policy"] == "abc3")
        joint["known_propensity"][config.pilot_size] = 0.5
        provenance = deepcopy(second)
        provenance["external_methods"]["tsr_tabpfn_v25"]["checkpoint"] = "other-checkpoint"
        altered = directory / "altered.json"
        for payload, prefix, phrase in (
            (missing, one, "missing 12 terminal records"),
            (duplicate, one, "unexpected or duplicate record"),
            (duplicate_purchase, one, "invalid or duplicate purchased candidate"),
            (fake_propensity, one, "propensity disagrees"),
            (mismatch, two, "availability does not match acquisition prefix"),
            (provenance, one, "producer provenance differs across shards"),
        ):
            altered.write_text(json.dumps(payload))
            reject([prefix, altered], phrase)

        output.unlink()
        result = subprocess.run([*cli, str(one)], capture_output=True, text=True)
        assert result.returncode == 2 and "missing shards" in result.stderr and not output.exists()
        wrong_score = deepcopy(second)
        next(row for row in wrong_score["fits"] if row["status"] == "complete")["metrics"]["cate_mse"] = 1.0
        altered.write_text(json.dumps(wrong_score))
        result = subprocess.run([*cli, str(one), str(altered)], capture_output=True, text=True)
        assert result.returncode == 2 and "MSE from retained predictions disagrees" in result.stderr
        assert not output.exists()
        two.write_text(json.dumps(provenance))
        try:
            list(_bound_fits(bound))
        except ValueError as exc:
            assert "shard changed after the coverage audit" in str(exc)
        else:
            raise AssertionError("analysis read changed scores after coverage audit")
        return 9


def main():
    from obs_rct_benchmark.adaptive_v1_analysis import analyze_v1

    fits, truth = _fixture()
    requested = len(CASES) * len(BUDGETS) * len(SEEDS) * len(ENDPOINTS)
    assert requested == 47_616
    assert requested - len(fits) == 67
    expected = _oracle(fits, truth, SEEDS)
    report = analyze_v1(fits, seeds=SEEDS, budgets=BUDGETS)
    _check_report(expected, report)

    family = next(row for row in report["comparisons"]
                  if row["kind"] == "common_estimator"
                  and row["alternative"] == {"policy": "geometry", "estimator": "rct_t_ridge"})
    rows = _keyed(family["conditions"], lambda row: (row["case"], row["budget"]))
    tied = rows["M0", 128], rows["M1", 128]
    assert tied[0]["p_raw"] == tied[1]["p_raw"] and tied[0]["p_holm"] == tied[1]["p_holm"]
    first, second = rows["M4", 128], rows["M5", 128]
    assert first["p_raw"] < second["p_raw"] and first["p_holm"] == second["p_holm"]
    assert {row["decision"] for row in rows.values()} == {"better", "worse", "untested", "unresolved"}
    assert rows["M2", 128]["reason"] == "zero_paired_variance"
    assert rows["M6", 128]["pairs_missing"] == rows["M6", 128]["pairs_failed"] == 2
    assert rows["M10", 512]["pairs_complete"] == 0
    assert any(row["p_raw"] < 0.05 < row["p_holm"] for row in rows.values())

    record = next(row for row in fits if row["status"] == "complete")
    unmodified_mse = record["metrics"]["cate_mse"]
    record["metrics"]["cate_mse"] += 0.125
    _expect_rejection(lambda: _scored_rows(fits, truth, SEEDS), "incorrect reported MSE")
    record["metrics"]["cate_mse"] = unmodified_mse

    mutations = (
        (tied[0], "p_raw", 1.0, "incorrect paired t-test"),
        (tied[0], "p_holm", 1.0, "incorrect Holm adjustment"),
        (tied[0], "decision", "better", "reversed effect direction"),
        (rows["M6", 128], "pairs_missing", 0, "ignored missing pairs"),
        (rows["M6", 128], "pairs_failed", 0, "ignored failed pairs"),
        (family["m11"][0], "q1_delta", 1e6, "incorrect M11 quartile"),
    )
    for row, field, value, description in mutations:
        original = row[field]
        row[field] = value
        _expect_rejection(lambda: _check_report(expected, report), description)
        row[field] = original

    deltas = deepcopy(tied[0]["paired_deltas"])
    first = next(row for row in deltas if row["seed"] == SEEDS[0])
    second = next(row for row in deltas if row["seed"] == SEEDS[1])
    first["delta"], second["delta"] = second["delta"], first["delta"]
    tied[0]["paired_deltas"] = deltas
    _expect_rejection(lambda: _check_report(expected, report), "permuted seed pairing")
    report["comparisons"].pop()
    _expect_rejection(lambda: _check_report(expected, report), "missing comparison family")

    print(json.dumps({"families": len(expected), "primary_conditions": 26 * 22,
                      "descriptive_conditions": 26 * 2, "fit_rows_requested": requested,
                      "fixture_fit_rows": len(fits),
                      "detected_mutations": len(mutations) + 3,
                      "ingestion_rejections": _check_ingestion()}))


if __name__ == "__main__":
    main()
