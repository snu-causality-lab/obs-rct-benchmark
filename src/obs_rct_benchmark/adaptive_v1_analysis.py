"""Analyze the frozen adaptive V1 paired CATE-MSE comparisons.

    python -m obs_rct_benchmark.adaptive_v1_analysis --config CONFIG \
        --runs SHARD.json [SHARD.json ...] --output ANALYSIS.json

The CLI checks the complete declared record matrix before computing any scores.
``analyze_v1`` also accepts partial collections for coverage diagnostics.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, quantiles, stdev
from typing import Any


CASES = tuple(f"M{i}" for i in range(12))
POLICIES = ("uniform", "geometry", "abc3", "abc3_subject", "rdesign", "rdesign_zero_offset")
COMMON_ESTIMATORS = ("rct_t_ridge", "rct_t_extra_trees", "cornet_raw", "tsr_tabpfn_v25")
COMPARISONS = (
    *(("common_estimator", (policy, method), ("uniform", method))
      for policy in POLICIES[1:] for method in COMMON_ESTIMATORS),
    ("author_estimator", ("abc3", "abc3_gp"), ("uniform", "abc3_gp")),
    ("author_estimator", ("rdesign", "rdesign_tsr"), ("uniform", "rdesign_tsr")),
    ("complete_procedure", ("abc3", "abc3_gp"), ("uniform", "rct_selected")),
    ("complete_procedure", ("rdesign", "rdesign_tsr"), ("uniform", "rct_selected")),
    ("policy_component", ("abc3", "abc3_gp"), ("abc3_subject", "abc3_gp")),
    ("policy_component", ("rdesign", "rdesign_tsr"), ("rdesign_zero_offset", "rdesign_tsr")),
)
FIT_RECIPES = frozenset(side for _, alternative, reference in COMPARISONS for side in (alternative, reference))
FIT_STATUSES = ("complete", "failed", "unavailable")
ACQUISITION_STATUSES = ("complete", "failed")
ALPHA = 0.05
Side = tuple[str, str]
PrefixKey = tuple[str, int, str, int]
FitKey = tuple[str, int, str, int, str]


def _integer_axis(values: Iterable[int], name: str, minimum: int) -> tuple[int, ...]:
    items = tuple(values)
    if not items or any(type(value) is not int or value < minimum for value in items) or len(set(items)) != len(items):
        raise ValueError(f"{name} must contain distinct integers >= {minimum}")
    return items


def _prefix_key(row: Mapping[str, Any]) -> PrefixKey:
    if not isinstance(row, Mapping):
        raise ValueError("each record must be an object")
    case, seed, policy, budget = (row.get(name) for name in ("case", "seed", "policy", "budget"))
    if not isinstance(case, str) or type(seed) is not int or not isinstance(policy, str) or type(budget) is not int:
        raise ValueError("invalid case, seed, policy or budget in record")
    return case, seed, policy, budget


def _fit_key(row: Mapping[str, Any]) -> FitKey:
    prefix = _prefix_key(row)
    estimator = row.get("estimator")
    if not isinstance(estimator, str):
        raise ValueError(f"{prefix}: invalid estimator")
    return (*prefix, estimator)


def _nonnegative(value: Any, label: str) -> float:
    if type(value) not in (float, int) or value < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite nonnegative number") from exc
    if not isfinite(result):
        raise ValueError(f"{label} must be a finite nonnegative number")
    return result


def _fit_scores(fits: Iterable[Mapping[str, Any]], seeds: set[int], budgets: set[int]) -> tuple[dict, Counter]:
    scores = {}
    statuses: Counter = Counter()
    for row in fits:
        key = _fit_key(row)
        case, seed, policy, budget, estimator = key
        if case not in CASES or seed not in seeds or budget not in budgets or (policy, estimator) not in FIT_RECIPES:
            raise ValueError(f"unexpected V1 fit {key}")
        if key in scores:
            raise ValueError(f"duplicate V1 fit {key}")
        status, metrics = row.get("status"), row.get("metrics")
        if status not in FIT_STATUSES:
            raise ValueError(f"{key}: fit status must be terminal")
        if status == "complete":
            if not isinstance(metrics, Mapping):
                raise ValueError(f"{key}: complete fit requires metrics")
            scores[key] = _nonnegative(metrics.get("cate_mse"), f"{key}: cate_mse")
        else:
            if metrics is not None:
                raise ValueError(f"{key}: unsuccessful fit must not carry metrics")
            scores[key] = None
        statuses[status] += 1
    return scores, statuses


def _count_statuses(statuses: Counter, requested: int, allowed: tuple[str, ...]) -> dict:
    terminal = sum(statuses.values())
    return {"requested": requested, "terminal": terminal, "missing": requested - terminal,
            **{status: statuses[status] for status in allowed}}


def _pairs(scores: Mapping[FitKey, float | None], seeds: tuple[int, ...], case: str, budget: int,
           alternative: Side, reference: Side) -> tuple[dict, list[dict]]:
    paired, missing, failed = [], 0, 0
    for seed in seeds:
        a = (case, seed, alternative[0], budget, alternative[1])
        b = (case, seed, reference[0], budget, reference[1])
        if a not in scores or b not in scores:
            missing += 1
        elif scores[a] is None or scores[b] is None:
            failed += 1
        else:
            paired.append({"seed": seed, "delta": scores[a] - scores[b]})
    return {"case": case, "budget": budget, "pairs_requested": len(seeds), "pairs_complete": len(paired),
            "pairs_missing": missing, "pairs_failed": failed}, paired


def _test(values: list[float], complete: bool) -> tuple[float, str | None]:
    if not complete:
        return 1.0, "incomplete_pairs"
    if len(values) < 2:
        return 1.0, "insufficient_pairs"
    if min(values) == max(values):
        return 1.0, "zero_paired_variance"

    from scipy.stats import t

    # Scaling leaves the test statistic invariant and avoids overflow in the
    # variance for unusually large finite discrepancies.
    scale = max(abs(value) for value in values)
    scaled = [value / scale for value in values]
    statistic = abs(mean(scaled)) * sqrt(len(scaled)) / stdev(scaled)
    return float(2 * t.sf(statistic, df=len(scaled) - 1)), None


def _descriptive_quartiles(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    if min(values) == max(values):
        return (values[0],) * 3
    scale = max(abs(value) for value in values)
    q1, median, q3 = quantiles([value / scale for value in values], n=4, method="inclusive")
    return q1 * scale, median * scale, q3 * scale


def _holm(rows: list[dict]) -> None:
    running = 0.0
    for index, row in enumerate(sorted(rows, key=lambda item: item["p_raw"])):
        running = max(running, min(1.0, (len(rows) - index) * row["p_raw"]))
        row["p_holm"] = running
        if row["reason"] in ("incomplete_pairs", "insufficient_pairs"):
            row["decision"] = "untested"
        elif row["reason"] == "zero_paired_variance" or running > ALPHA:
            row["decision"] = "unresolved"
        else:
            row["decision"] = "better" if row["mean_delta"] < 0 else "worse"


def analyze_v1(fits: Iterable[Mapping[str, Any]], *, seeds: Iterable[int], budgets: Iterable[int]) -> dict:
    """Return the 26 frozen families, retaining incomplete conditions in Holm."""
    seed_ids = _integer_axis(seeds, "seeds", 0)
    budget_ids = _integer_axis(budgets, "budgets", 1)
    if len(budget_ids) != 2 or budget_ids[0] > budget_ids[1]:
        raise ValueError("V1 requires two increasing budgets")
    scores, statuses = _fit_scores(fits, set(seed_ids), set(budget_ids))
    comparisons = []
    for kind, alternative, reference in COMPARISONS:
        conditions, m11 = [], []
        for case in CASES:
            for budget in budget_ids:
                row, pairs = _pairs(scores, seed_ids, case, budget, alternative, reference)
                values = [pair["delta"] for pair in pairs]
                if case == "M11":
                    q1, median, q3 = _descriptive_quartiles(values)
                    m11.append({**row, "median_delta": median, "q1_delta": q1, "q3_delta": q3})
                else:
                    complete = len(values) == len(seed_ids)
                    p, reason = _test(values, complete)
                    scope = "complete" if complete else "conditional" if values else None
                    conditions.append({**row, "paired_deltas": pairs, "mean_delta": mean(values) if values else None,
                                       "mean_scope": scope, "p_raw": p, "reason": reason})
        _holm(conditions)
        decisions = Counter(row["decision"] for row in conditions)
        comparisons.append({
            "kind": kind, "alternative": dict(zip(("policy", "estimator"), alternative)),
            "reference": dict(zip(("policy", "estimator"), reference)),
            "conditions": conditions, "m11": m11,
            "decision_counts": {name: decisions[name] for name in ("better", "worse", "unresolved", "untested")},
        })
    requested = len(CASES) * len(seed_ids) * len(budget_ids) * len(FIT_RECIPES)
    return {"schema_version": 1, "metric": "cate_mse", "difference": "alternative minus reference",
            "alpha": ALPHA, "seeds": list(seed_ids), "budgets": list(budget_ids),
            "fit_counts": _count_statuses(statuses, requested, FIT_STATUSES), "comparisons": comparisons}


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON constant: {value}")


def _shard(path: Path) -> tuple[dict, str]:
    contents = path.read_bytes()
    data = json.loads(contents, parse_constant=_reject_constant)
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError(f"{path}: expected a schema 1 comparison shard")
    return data, sha256(contents).hexdigest()


def _terminal_records(rows: Any, expected: set, key_for, statuses: tuple[str, ...], label: str) -> dict:
    if not isinstance(rows, list):
        raise ValueError(f"{label}: records must be an array")
    indexed = {}
    for row in rows:
        key = key_for(row)
        if key not in expected or key in indexed:
            raise ValueError(f"{label}: unexpected or duplicate record {key}")
        if row.get("status") not in statuses:
            raise ValueError(f"{label}: nonterminal record {key}")
        indexed[key] = row
    if missing := expected - indexed.keys():
        raise ValueError(f"{label}: missing {len(missing)} terminal records, including {min(missing)}")
    return indexed


def _audit_truth(rows: Any, scope: set, eval_size: int, path: Path) -> None:
    if not isinstance(rows, list):
        raise ValueError(f"{path}: missing evaluation truth records")
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("case"), str)
                or type(row.get("seed")) is not int or not isinstance(row.get("cate"), list)
                or len(row["cate"]) != eval_size):
            raise ValueError(f"{path}: malformed evaluation truth record")
        key = row["case"], row["seed"]
        if key not in scope or key in seen:
            raise ValueError(f"{path}: unexpected or duplicate evaluation truth record {key}")
        seen.add(key)
    if scope != seen:
        raise ValueError(f"{path}: evaluation truth coverage differs from the shard")


def _audit_prefixes(records: dict, config, path: Path) -> None:
    fields = ("query_indices", "assigned_arms", "randomized", "known_propensity", "acquisition_rounds")
    pilot = config.pilot_size
    for key, row in records.items():
        case, seed, policy, budget = key
        spent = row.get("spent")
        if (type(spent) is not int or not pilot <= spent <= budget
                or (row["status"] == "complete" and spent != budget)):
            raise ValueError(f"{path}: invalid spent budget for {key}")
        history = tuple(row.get(name) for name in fields)
        if any(not isinstance(values, list) or len(values) != spent for values in history):
            raise ValueError(f"{path}: malformed purchase history for {key}")
        ids, arms, randomized, propensities, rounds = history
        if any(type(i) is not int or not 0 <= i < config.pool_size for i in ids) or len(set(ids)) != spent:
            raise ValueError(f"{path}: invalid or duplicate purchased candidate for {key}")
        if any(type(a) is not int or a not in (0, 1) for a in arms):
            raise ValueError(f"{path}: invalid treatment assignments for {key}")
        expected_randomization = policy in ("uniform", "geometry", "abc3_subject")
        if (any(type(value) is not bool for value in randomized) or not all(randomized[:pilot])
                or any(value != expected_randomization for value in randomized[pilot:])
                or propensities != [0.5 if value else None for value in randomized]):
            raise ValueError(f"{path}: acquisition randomization or propensity disagrees for {key}")
        if (any(type(i) is not int for i in rounds) or rounds[:pilot] != [0] * pilot
                or any(i < 1 for i in rounds[pilot:]) or rounds != sorted(rounds)):
            raise ValueError(f"{path}: invalid acquisition rounds for {key}")
        last = records[(case, seed, policy, config.budgets[-1])]
        control = records[(case, seed, "uniform", budget)]
        for name, values in zip(fields, history, strict=True):
            if values != (last.get(name) or [])[:spent] or values[:pilot] != (control.get(name) or [])[:pilot]:
                raise ValueError(f"{path}: acquisition prefix or shared pilot differs for {key}")


def _audit_shards(config, config_sha256: str, paths: list[Path]) -> tuple[list, dict, list, list]:
    expected_config = json.loads(json.dumps(asdict(config)))
    # Cases and seeds may be subset by the runner. Everything else is fixed.
    fixed = {name: val for name, val in expected_config.items() if name not in ("cases", "seeds")}
    requested = {(case, seed) for case in CASES for seed in config.seeds}
    seen, bound, acquisitions, fit_metadata = set(), [], [], []
    shared = None
    for path in paths:
        data, digest = _shard(path)
        part = data.get("config")
        if (data.get("config_sha256") != config_sha256 or not isinstance(part, dict)
                or {name: val for name, val in part.items() if name not in ("cases", "seeds")} != fixed):
            raise ValueError(f"{path}: shard settings do not match the V1 config")
        cases, seeds = part.get("cases"), part.get("seeds")
        if (not isinstance(cases, list) or not cases or any(case not in CASES for case in cases)
                or len(set(cases)) != len(cases) or not isinstance(seeds, list)):
            raise ValueError(f"{path}: invalid shard cases or seeds")
        seeds = _integer_axis(seeds, "shard seeds", 0)
        scope = {(case, seed) for case in cases for seed in seeds}
        if scope - requested or scope & seen:
            raise ValueError(f"{path}: unexpected or overlapping case and seed scope")
        seen.update(scope)

        identity = {name: data.get(name) for name in ("source", "environment", "external_methods", "rdesign")}
        if any(not isinstance(value, dict) for value in identity.values()):
            raise ValueError(f"{path}: incomplete producer provenance")
        if shared is not None and identity != shared:
            raise ValueError(f"{path}: producer provenance differs across shards")
        shared = identity

        prefixes = {(case, seed, policy, budget) for case, seed in scope
                    for policy in POLICIES for budget in config.budgets}
        fit_keys = {(*prefix, estimator) for prefix in prefixes for estimator in config.estimators_for(prefix[2])}
        a = _terminal_records(data.get("acquisitions"), prefixes, _prefix_key, ACQUISITION_STATUSES, str(path))
        f = _terminal_records(data.get("fits"), fit_keys, _fit_key, FIT_STATUSES, str(path))
        _audit_prefixes(a, config, path)
        if config.retain_predictions:
            _audit_truth(data.get("eval_truth"), scope, config.eval_size, path)
        for key, row in f.items():
            if (row["status"] == "unavailable") != (a[key[:-1]]["status"] == "failed"):
                raise ValueError(f"{path}: availability does not match acquisition prefix {key}")
            if row["status"] == "complete":
                if row.get("n_train") != row["budget"] - config.tune_size:
                    raise ValueError(f"{path}: training row count disagrees with paid prefix {key}")
                if config.retain_predictions and (not isinstance(row.get("prediction"), list)
                                                  or len(row["prediction"]) != config.eval_size):
                    raise ValueError(f"{path}: missing retained prediction for {key}")
        counts = data.get("counts")
        expected_counts = {
            "trajectories_requested": len(scope) * len(POLICIES),
            "trajectories_complete": sum(row["budget"] == config.budgets[-1] and row["status"] == "complete"
                                         for row in a.values()),
            "acquisition_prefixes_requested": len(prefixes),
            "acquisition_prefixes_complete": sum(row["status"] == "complete" for row in a.values()),
            "fits_requested": len(fit_keys),
            "fits_complete": sum(row["status"] == "complete" for row in f.values()),
        }
        if not isinstance(counts, dict) or any(type(counts.get(name)) is not int or counts[name] != count
                                               for name, count in expected_counts.items()):
            raise ValueError(f"{path}: producer counts disagree with terminal records")
        bound.append((path, digest))
        acquisitions.extend({name: row[name] for name in ("case", "seed", "policy", "budget", "status", "spent",
                                                         "arm_counts_by_sign", "standardized_arm_mean_difference",
                                                         "error", "elapsed_seconds") if name in row}
                            for row in a.values())
        fit_metadata.extend({name: row[name] for name in ("case", "seed", "policy", "budget", "estimator", "status",
                                                          "error", "elapsed_seconds") if name in row}
                            for row in f.values())
        # Only compact metadata survive until the next shard is decoded.
        del data, a, f
    if missing := requested - seen:
        raise ValueError(f"missing shards for {len(missing)} case/seed cells, including {min(missing)}")
    return bound, shared, acquisitions, fit_metadata


def _bound_fits(bound: list) -> Iterable[dict]:
    for path, expected in bound:
        data, digest = _shard(path)
        if digest != expected:
            raise ValueError(f"{path}: shard changed after the coverage audit")
        truth = {(row["case"], row["seed"]): row["cate"] for row in data["eval_truth"]}
        for row in data["fits"]:
            if row["status"] == "complete":
                key = _fit_key(row)
                observed = truth[key[:2]]
                predicted = row["prediction"]
                if any(type(value) not in (float, int) or not isfinite(value)
                       for vector in (observed, predicted) for value in vector):
                    raise ValueError(f"{path}: nonfinite or nonnumeric retained prediction or truth for {key}")
                try:
                    actual = fsum((estimate - target)**2
                                  for estimate, target in zip(predicted, observed, strict=True)) / len(observed)
                except OverflowError as exc:
                    raise ValueError(f"{path}: MSE overflow for {key}") from exc
                metrics = row.get("metrics")
                if not isinstance(metrics, Mapping):
                    raise ValueError(f"{path}: missing stored score for {key}")
                stored = _nonnegative(metrics.get("cate_mse"), f"{path}: {key} cate_mse")
                if not isclose(actual, stored, rel_tol=2e-14, abs_tol=0.0):
                    raise ValueError(f"{path}: MSE from retained predictions disagrees for {key}")
            yield row
        del data


def _runtime(rows: list[dict]) -> dict:
    seconds, errors = [], Counter()
    for row in rows:
        if "elapsed_seconds" in row:
            seconds.append(_nonnegative(row["elapsed_seconds"], "elapsed_seconds"))
        if row["status"] != "complete":
            error = row.get("error")
            errors[error.split(":", 1)[0] if isinstance(error, str) else row["status"]] += 1
    return {"elapsed_seconds_total": sum(seconds), "elapsed_seconds_records": len(seconds),
            "failure_counts": dict(sorted(errors.items()))}


def _allocation(rows: list[dict]) -> dict:
    totals = {"negative": [0, 0], "nonnegative": [0, 0]}
    labels, imbalance, standardized = [], [], []
    for row in rows:
        spent, counts = row.get("spent"), row.get("arm_counts_by_sign")
        if (type(spent) is not int or not 0 <= spent <= row["budget"]
                or (row["status"] == "complete" and spent != row["budget"]) or not isinstance(counts, dict)):
            raise ValueError(f"{_prefix_key(row)}: invalid purchased label counts")
        for sign, total in totals.items():
            pair = counts.get(sign)
            if not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int or n < 0 for n in pair):
                raise ValueError(f"{_prefix_key(row)}: invalid arm counts by sign")
            for arm, n in enumerate(pair):
                total[arm] += n
        arm_counts = [sum(counts[sign][arm] for sign in totals) for arm in (0, 1)]
        if sum(arm_counts) != spent:
            raise ValueError(f"{_prefix_key(row)}: arm counts do not match purchased labels")
        if all(arm_counts):
            imbalance.append(abs(counts["nonnegative"][1] / arm_counts[1] - counts["nonnegative"][0] / arm_counts[0]))
        balance = row.get("standardized_arm_mean_difference")
        if balance is not None:
            if not isinstance(balance, list) or not balance or not all(
                type(value) in (int, float) and isfinite(value) for value in balance
            ):
                raise ValueError(f"{_prefix_key(row)}: invalid standardized arm means")
            standardized.append(max(abs(value) for value in balance))
        labels.append(spent)
    return {"labels_purchased_total": sum(labels), "arm_counts_by_sign": totals,
            "mean_abs_nonnegative_fraction_difference": mean(imbalance) if imbalance else None,
            "prefixes_with_both_arms": len(imbalance),
            "mean_max_abs_standardized_arm_mean_difference": mean(standardized) if standardized else None}


def _acquisition_report(acquisitions: list, fits: list, config) -> dict:
    groups, fit_groups = defaultdict(list), defaultdict(list)
    for row in acquisitions:
        groups[row["policy"], row["budget"]].append(row)
    for row in fits:
        fit_groups[row["policy"], row["budget"]].append(row)
    per_policy_budget = []
    n_replicates = len(config.cases) * len(config.seeds)
    for policy in POLICIES:
        for budget in config.budgets:
            prefixes, fit_records = groups[policy, budget], fit_groups[policy, budget]
            per_policy_budget.append({
                "policy": policy, "budget": budget,
                "acquisition_prefixes": {**_count_statuses(Counter(row["status"] for row in prefixes),
                                                           n_replicates, ACQUISITION_STATUSES),
                                         **_runtime(prefixes), **_allocation(prefixes)},
                "fits": {**_count_statuses(Counter(row["status"] for row in fit_records),
                                           n_replicates * len(config.estimators_for(policy)), FIT_STATUSES),
                         **_runtime(fit_records)},
            })
    trajectories = Counter(row["status"] for row in acquisitions if row["budget"] == config.budgets[-1])
    requested = n_replicates * len(POLICIES)
    return {"trajectories": _count_statuses(trajectories, requested, ACQUISITION_STATUSES),
            "acquisition_prefixes": _count_statuses(Counter(row["status"] for row in acquisitions),
                                                     requested * len(config.budgets), ACQUISITION_STATUSES),
            "by_policy_budget": per_policy_budget}


def main() -> None:
    from .adaptive_comparison import load_config

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        config_digest = sha256(args.config.read_bytes()).hexdigest()
        config = load_config(args.config)
        if sha256(args.config.read_bytes()).hexdigest() != config_digest:
            raise ValueError("comparison config changed during analysis setup")
        recipes = {(policy, estimator) for policy in config.policies for estimator in config.estimators_for(policy)}
        if (set(config.cases) != set(CASES) or set(config.policies) != set(POLICIES)
                or recipes != FIT_RECIPES or len(config.budgets) != 2 or not config.retain_predictions):
            raise ValueError("config does not declare the frozen adaptive V1 comparison matrix")
        bound, producer, acquisitions, fits = _audit_shards(config, config_digest, args.runs)
        acquisition_report = _acquisition_report(acquisitions, fits, config)
        report = analyze_v1(_bound_fits(bound), seeds=config.seeds, budgets=config.budgets)
        report.update(config_sha256=config_digest, producer=producer, acquisition_report=acquisition_report,
                      shards=[{"file": path.name, "sha256": digest} for path, digest in bound])
        output = json.dumps(report, allow_nan=False, indent=2) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(output)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
