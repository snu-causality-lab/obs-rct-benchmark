"""Analyze the R-Design Stage-0 preflight (docs/RDESIGN_STAGE0.md).

Reads the unit records of the decided seed set and writes scores.csv (one
row per fit), cells.csv, contrasts.csv, descriptives.csv, decision.json and
SUMMARY.md. It refuses units recorded under a different config. The primary family is the
seed-paired difference in target CATE MSE, TSR minus PureRCT, at every
mechanism and primary budget: two-sided paired t-tests, Holm at alpha within
the family. A missing or failed pair keeps its condition in Holm with p = 1
and the label "untested"; zero paired variance gives p = 1 and "unresolved".

Usage:
  python analyze_rdesign_stage0.py --config C --run OUT --admission OUT/replay/admission.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tomllib
from pathlib import Path

import numpy as np
from scipy import stats

UNIT_SCHEMA = "rdesign_stage0_unit_v1"
FAMILIES = (
    ("primary", "TSR", "PureRCT"),
    ("secondary_tsr_vs_pureobs", "TSR", "PureObs"),
    ("secondary_purerct_vs_pureobs", "PureRCT", "PureObs"),
)
MODELS = ("TSR", "PureRCT", "PureObs")
SCORE_FIELDS = ("mechanism", "seed", "model", "budget", "status", "mse", "fit_seconds",
                "predict_seconds", "error_type", "cmgp_log_likelihood",
                "cmgp_optimizer_status")
CELL_FIELDS = ("mechanism", "model", "budget", "n_expected", "n_ok", "n_failed",
               "n_missing", "mean_mse", "sd_mse", "median_mse", "q25_mse", "q75_mse")
DESCRIPTIVE_FIELDS = ("mechanism", "n_units", "stage1_diff_missing", "stage1_diff_median",
                      "stage1_diff_max", "unit_seconds_median", "unit_seconds_max")
CONTRAST_FIELDS = ("family", "alternative", "reference", "mechanism", "budget",
                   "n_expected", "n_pairs", "mean_alternative", "mean_reference",
                   "mean_diff", "sd_diff", "ci_low", "ci_high", "t", "df", "p_raw",
                   "p_holm", "status", "label", "wins")


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, monotone and capped at 1."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def load_table(cfg: dict, run: Path, seeds: list[int], config_sha256: str):
    """Map (mechanism, seed, model, budget) to its fit record; list absent units.

    Also returns, per unit, the PureObs-minus-TSR-Stage-1 diagnostic and the unit time.
    """
    table, missing, extras = {}, [], {}
    for mechanism in cfg["mechanisms"]:
        for seed in seeds:
            path = run / "units" / mechanism["id"] / f"seed-{seed}.json"
            if not path.exists():
                missing.append(f"{mechanism['id']}:{seed}")
                continue
            unit = json.loads(path.read_text())
            if (unit["schema"] != UNIT_SCHEMA or unit["smoke"] or unit["status"] != "complete"
                    or unit["mechanism"] != mechanism["id"] or unit["seed"] != seed):
                raise ValueError(f"{path} is not a complete main-run unit")
            if unit["identity"]["harness"]["config"] != config_sha256:
                raise ValueError(f"{path} was run with a different config")
            for fit in unit["fits"]:
                table[(mechanism["id"], seed, fit["model"], fit["budget"])] = fit
            extras[(mechanism["id"], seed)] = {
                "stage1_diff": unit["diagnostics"].get("pureobs_minus_tsr_stage1_max_abs"),
                "unit_seconds": unit["timing"]["unit_seconds"]}
    return table, missing, extras


def descriptive_rows(cfg, extras, seeds) -> list[dict]:
    """Per mechanism: max |PureObs - TSR Stage-1| CATE over the scoring sample, and unit time."""
    rows = []
    for mechanism in cfg["mechanisms"]:
        units = [extras[(mechanism["id"], s)] for s in seeds if (mechanism["id"], s) in extras]
        diffs = np.array([u["stage1_diff"] for u in units if u["stage1_diff"] is not None])
        seconds = np.array([u["unit_seconds"] for u in units])
        row = {"mechanism": mechanism["id"], "n_units": len(units),
               "stage1_diff_missing": len(units) - len(diffs)}
        if len(diffs):
            row.update(stage1_diff_median=float(np.median(diffs)),
                       stage1_diff_max=float(diffs.max()))
        if len(seconds):
            row.update(unit_seconds_median=float(np.median(seconds)),
                       unit_seconds_max=float(seconds.max()))
        rows.append(row)
    return rows


def mse(table: dict, mechanism: str, seed: int, model: str, budget: int):
    fit = table.get((mechanism, seed, model, None if model == "PureObs" else budget))
    return fit["mse"] if fit is not None and fit["status"] == "ok" else None


def score_rows(cfg, table, seeds) -> list[dict]:
    """One row per recorded fit: status, MSE, timing and the CMGP optimizer outcome."""
    rows = []
    for mechanism in cfg["mechanisms"]:
        for seed in seeds:
            for model in MODELS:
                for budget in ([None] if model == "PureObs" else cfg["design"]["budgets"]):
                    fit = table.get((mechanism["id"], seed, model, budget))
                    if fit is None:
                        continue
                    cmgp = fit.get("cmgp") or {}
                    rows.append({
                        "mechanism": mechanism["id"], "seed": seed, "model": model,
                        "budget": "" if budget is None else budget, "status": fit["status"],
                        "mse": fit.get("mse"), "fit_seconds": fit.get("fit_seconds"),
                        "predict_seconds": fit.get("predict_seconds"),
                        "error_type": (fit.get("error") or {}).get("type"),
                        "cmgp_log_likelihood": cmgp.get("log_likelihood"),
                        "cmgp_optimizer_status": (cmgp.get("optimizer") or {}).get("status")})
    return rows


def cell_rows(cfg, table, seeds) -> list[dict]:
    rows = []
    for mechanism in cfg["mechanisms"]:
        for model in MODELS:
            for budget in ([None] if model == "PureObs" else cfg["design"]["budgets"]):
                fits = [table.get((mechanism["id"], s, model, budget)) for s in seeds]
                values = np.array([f["mse"] for f in fits if f and f["status"] == "ok"])
                row = {"mechanism": mechanism["id"], "model": model,
                       "budget": "" if budget is None else budget, "n_expected": len(seeds),
                       "n_ok": len(values),
                       "n_failed": sum(1 for f in fits if f and f["status"] != "ok"),
                       "n_missing": sum(1 for f in fits if f is None)}
                if len(values):
                    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
                    row.update(mean_mse=values.mean(), median_mse=median, q25_mse=q25,
                               q75_mse=q75,
                               sd_mse=values.std(ddof=1) if len(values) > 1 else None)
                rows.append(row)
    return rows


def paired(alternative: list, reference: list, n_expected: int) -> dict:
    pairs = [(a, r) for a, r in zip(alternative, reference) if a is not None and r is not None]
    out = {"n_expected": n_expected, "n_pairs": len(pairs)}
    if pairs:
        a, r = np.array(pairs).T
        diff = a - r
        out.update(mean_alternative=a.mean(), mean_reference=r.mean(), mean_diff=diff.mean(),
                   wins=int(np.sum(diff < 0)))
        if len(diff) > 1:
            out["sd_diff"] = diff.std(ddof=1)
    if len(pairs) < n_expected:
        out.update(status="untested", p_raw=1.0)
    elif len(pairs) < 2 or out["sd_diff"] == 0:
        out.update(status="unresolved", p_raw=1.0)
    else:
        n, se = len(pairs), out["sd_diff"] / math.sqrt(len(pairs))
        t = out["mean_diff"] / se
        half = stats.t.ppf(0.975, n - 1) * se
        out.update(status="tested", t=t, df=n - 1, p_raw=float(2 * stats.t.sf(abs(t), n - 1)),
                   ci_low=out["mean_diff"] - half, ci_high=out["mean_diff"] + half)
    return out


def contrast_rows(cfg, table, seeds) -> list[dict]:
    design, rows = cfg["design"], []
    for family, alternative, reference in FAMILIES:
        tested = []
        for budget in design["budgets"]:
            for mechanism in cfg["mechanisms"]:
                m = mechanism["id"]
                row = {"family": family if budget in design["primary_budgets"] else
                       f"descriptive_{family}", "alternative": alternative,
                       "reference": reference, "mechanism": m, "budget": budget}
                row.update(paired([mse(table, m, s, alternative, budget) for s in seeds],
                                  [mse(table, m, s, reference, budget) for s in seeds],
                                  len(seeds)))
                rows.append(row)
                if budget in design["primary_budgets"]:
                    tested.append(row)
        for row, p in zip(tested, holm([row["p_raw"] for row in tested])):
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


def decide(contrasts: list[dict], admission: dict, missing: list[str]) -> dict:
    """The fixed Stage-0 decision rule (HANDOFF, docs/RDESIGN_STAGE0.md)."""
    primary = [r for r in contrasts if r["family"] == "primary"]
    wins = [{"mechanism": r["mechanism"], "budget": r["budget"], "mean_diff": r["mean_diff"],
             "p_holm": r["p_holm"]} for r in primary if r["label"] == "better"]
    result = {"admission": admission.get("admission"), "missing_units": missing,
              "tsr_better_than_purerct": wins,
              "primary_labels": {f"{r['mechanism']}@{r['budget']}": r["label"]
                                 for r in primary}}
    if admission.get("admission") != "pass":
        result["decision"] = "admission_failed"
        result["next"] = "record the blocker and report to the user"
    elif wins:
        result["decision"] = "positive_control_found"
        result["next"] = "write the Step 2 trust addendum protocol with these settings"
    else:
        result["decision"] = "no_positive_control"
        result["next"] = ("report to the user before Step 2: move the positive control to the "
                          "paper's DGP family, or study trust updating inside Causal-ICM")
    return result


def fmt(value) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return format(value, ".17g")
    return str(value)


def write_csv(path: Path, fields, rows) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(row.get(k)) for k in fields})


def summary(cfg, cells, contrasts, decision, seeds, descriptives) -> str:
    def num(v, digits=4):
        return "" if v is None or v == "" else f"{v:.{digits}g}"

    lines = [
        "# R-Design Stage 0: official-code model comparison",
        "",
        "Preflight/exploratory, not confirmatory. Protocol: docs/RDESIGN_STAGE0.md. "
        f"{len(seeds)} fixture seeds ({seeds[0]}-{seeds[-1]}); target CATE MSE on "
        f"{cfg['design']['n_eval']} scoring rows; uniform recruitment.",
        "",
        f"Decision: **{decision['decision']}** (admission: {decision['admission']}).",
        "",
        "## Mean target CATE MSE",
        "",
        "| Mechanism | Budget | TSR | PureRCT | PureObs | TSR - PureRCT [95% CI] | Holm p | Label |",
        "|---|---:|---:|---:|---:|---|---:|---|",
    ]
    cell = {(c["mechanism"], c["model"], c["budget"]): c for c in cells}
    for row in contrasts:
        if row["alternative"] != "TSR" or row["reference"] != "PureRCT":
            continue
        m, b = row["mechanism"], row["budget"]
        ci = (f"{num(row.get('mean_diff'))} [{num(row.get('ci_low'))}, "
              f"{num(row.get('ci_high'))}]" if row.get("ci_low") is not None
              else num(row.get("mean_diff")))
        if row["status"] == "untested" and row.get("mean_diff") is not None:
            ci += f" (conditional, {row['n_pairs']}/{row['n_expected']} pairs)"
        lines.append(
            f"| {m} | {b} | {num(cell[(m, 'TSR', b)].get('mean_mse'))} | "
            f"{num(cell[(m, 'PureRCT', b)].get('mean_mse'))} | "
            f"{num(cell[(m, 'PureObs', '')].get('mean_mse'))} | {ci} | "
            f"{num(row.get('p_holm'), 3)} | {row['label']} |")
    lines += ["", "Budget 32 rows are descriptive (no Holm family).", "",
              "## Secondary contrasts (own Holm families)", "",
              "| Contrast | Mechanism | Budget | Mean diff | Holm p | Label |",
              "|---|---|---:|---:|---:|---|"]
    for row in contrasts:
        if row["family"].startswith("secondary"):
            lines.append(f"| {row['alternative']} - {row['reference']} | {row['mechanism']} | "
                         f"{row['budget']} | {num(row.get('mean_diff'))} | "
                         f"{num(row.get('p_holm'), 3)} | {row['label']} |")
    lines += ["", "## Descriptives", "",
              "Max |PureObs - TSR Stage-1| CATE over the scoring sample (both are the same "
              "TabPFN-2.5 S-learner fit on the OBS sample), and unit time in seconds.", "",
              "| Mechanism | Units | Stage-1 diff median | Stage-1 diff max | Missing | "
              "Unit s median | Unit s max |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in descriptives:
        lines.append(f"| {row['mechanism']} | {row['n_units']} | "
                     f"{num(row.get('stage1_diff_median'))} | {num(row.get('stage1_diff_max'))} | "
                     f"{row['stage1_diff_missing']} | {num(row.get('unit_seconds_median'))} | "
                     f"{num(row.get('unit_seconds_max'))} |")
    failed = [c for c in cells if c["n_failed"] or c["n_missing"]]
    lines += ["", "## Failures and missing fits", ""]
    lines += ([f"- {c['mechanism']} {c['model']} {c['budget']}: {c['n_failed']} failed, "
               f"{c['n_missing']} missing" for c in failed] or ["- none"])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text())
    decision = json.loads((args.run / "seed_decision.json").read_text())
    if decision["status"] != "decided":
        raise SystemExit("seed decision is not final")
    seeds = decision["seeds"]
    config_sha256 = hashlib.sha256(args.config.read_bytes()).hexdigest()
    table, missing, extras = load_table(cfg, args.run, seeds, config_sha256)
    descriptives = descriptive_rows(cfg, extras, seeds)
    cells = cell_rows(cfg, table, seeds)
    contrasts = contrast_rows(cfg, table, seeds)
    result = decide(contrasts, json.loads(args.admission.read_text()), missing)
    output = args.output or args.run / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "scores.csv", SCORE_FIELDS, score_rows(cfg, table, seeds))
    write_csv(output / "cells.csv", CELL_FIELDS, cells)
    write_csv(output / "contrasts.csv", CONTRAST_FIELDS, contrasts)
    write_csv(output / "descriptives.csv", DESCRIPTIVE_FIELDS, descriptives)
    (output / "decision.json").write_text(json.dumps(result, indent=1) + "\n")
    (output / "SUMMARY.md").write_text(
        summary(cfg, cells, contrasts, result, seeds, descriptives))
    print(json.dumps({"decision": result["decision"], "missing_units": len(missing)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
