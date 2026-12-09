"""Compare recruitment policies through a single paid-outcome evaluator."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, fields, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter
import tomllib
from typing import Any

import numpy as np

from .adaptive import RecruitmentView, _indices, _positive_integer, make_policy, region_metrics
from .adaptive_followup import CASES as ADDITIONAL_CASES, _training_prefix
from .data import SimulationProblem
from .design_recruitment import BudgetedActiveRecruitment, LeverageRecruitment
from .evaluation import cate_metrics
from .gp_recruitment import GP_POLICIES, GPRecruitment
from .joint_recruitment import JointRecruitmentSession, JointRecruitmentView
from .methods import make_method, method_names
from .recruitment_baselines import MacKayRecruitment, OverlapRecruitment
from .runner import (
    _write_json, _write_text, environment_provenance, external_method_provenance, method_seed,
    source_provenance,
)
from .structural_dgp import (
    STRUCTURAL_MECHANISMS,
    generate_joint_structural_problem,
    make_structural_config,
)


CASES = {name: (name, 0.0, None) for name in STRUCTURAL_MECHANISMS} | ADDITIONAL_CASES
FIXED_POLICIES = ("uniform", "geometry", "outcome_residual", "obs_overlap", "leverage")
RDESIGN_POLICIES = ("rdesign", "rdesign_zero_offset")
BATCH_POLICIES = ("budgeted_active", *RDESIGN_POLICIES)
POLICIES = (*FIXED_POLICIES, "mackay", "mackay_subject", *BATCH_POLICIES, *GP_POLICIES)
NATIVE_ESTIMATORS = ("abc3_gp", "rdesign_tsr")
SHARED_POLICY_SEEDS = {
    "mackay_subject": "mackay", "abc3_subject": "abc3", "abc3_paper": "abc3",
    "ace_e": "ace", "rdesign_zero_offset": "rdesign",
}
PINNED_RDESIGN_SETTINGS = Path("rdesign_v1_temperature.toml")


@dataclass(frozen=True)
class ComparisonConfig:
    schema_version: int
    cases: tuple[str, ...]
    seeds: tuple[int, ...]
    budgets: tuple[int, ...]
    policies: tuple[str, ...]
    estimators: tuple[str, ...]
    n_obs: int
    pool_size: int
    target_size: int
    eval_size: int
    pilot_size: int
    tune_size: int
    batch_sizes: dict[str, int]
    policy_estimators: dict[str, tuple[str, ...]]
    rdesign_settings: str | None = None
    retain_predictions: bool = False
    method_options: dict[str, dict[str, Any]] = field(default_factory=dict)

    def estimators_for(self, policy: str) -> tuple[str, ...]:
        return self.estimators + self.policy_estimators.get(policy, ())

    @property
    def needs_rdesign(self) -> bool:
        return any(p in RDESIGN_POLICIES or "rdesign_tsr" in self.estimators_for(p)
                   for p in self.policies)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("expected comparison schema_version = 1")
        for name in ("n_obs", "pool_size", "target_size", "eval_size", "pilot_size", "tune_size"):
            _positive_integer(getattr(self, name), name)
        for name in ("n_obs", "pool_size", "target_size", "eval_size"):
            if getattr(self, name) < 4:
                raise ValueError(f"{name} must be at least 4 for structural presets")
        for name, values, allowed in (
            ("cases", self.cases, CASES), ("policies", self.policies, POLICIES),
            ("estimators", self.estimators, (*method_names(), *NATIVE_ESTIMATORS)),
        ):
            if not values or len(set(values)) != len(values) or any(v not in allowed for v in values):
                raise ValueError(f"{name} must contain distinct, recognized names")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(
            type(seed) is not int or seed < 0 for seed in self.seeds
        ):
            raise ValueError("seeds must contain distinct nonnegative integers")
        for b in self.budgets:
            _positive_integer(b, "budget")
        if not self.budgets or self.budgets != tuple(sorted(set(self.budgets))):
            raise ValueError("budgets must be distinct and increasing")
        if not 0 < self.tune_size < self.pilot_size < self.budgets[0] <= self.budgets[-1] <= self.pool_size:
            raise ValueError("require tune_size < pilot_size < each budget <= pool_size")
        for policy, count in self.batch_sizes.items():
            if policy not in self.policies or policy not in BATCH_POLICIES:
                raise ValueError(f"batch size supplied for a non-batched policy: {policy}")
            _positive_integer(count, f"batch size for {policy}")
        for policy in self.policy_estimators:
            selected = self.estimators_for(policy)
            if (policy not in self.policies or len(set(selected)) != len(selected)
                    or any(m not in (*method_names(), *NATIVE_ESTIMATORS) for m in selected)):
                raise ValueError(f"invalid additional estimators for {policy}")
        requested = {estimator for p in self.policies for estimator in self.estimators_for(p)}
        for estimator, options in self.method_options.items():
            if (estimator not in requested or estimator in NATIVE_ESTIMATORS
                    or not isinstance(options, dict)):
                raise ValueError(f"invalid method options for {estimator}")
            make_method(estimator, **options)
        if self.needs_rdesign != (self.rdesign_settings is not None):
            raise ValueError("provide rdesign_settings for runs using author-code R-Design")
        if self.rdesign_settings is not None and Path(self.rdesign_settings) != PINNED_RDESIGN_SETTINGS:
            raise ValueError(f"rdesign_settings must name {PINNED_RDESIGN_SETTINGS} beside the config")
        if not isinstance(self.retain_predictions, bool):
            raise ValueError("retain_predictions must be a boolean")


def load_config(path: Path) -> ComparisonConfig:
    raw = tomllib.loads(path.read_text())
    allowed = {f.name for f in fields(ComparisonConfig)}
    if unknown := raw.keys() - allowed:
        raise ValueError(f"unknown comparison options: {sorted(unknown)}")
    for name in ("cases", "seeds", "budgets", "policies", "estimators"):
        if not isinstance(raw.get(name), list):
            raise ValueError(f"{name} must be a TOML array")
        raw[name] = tuple(raw[name])
    for name in ("batch_sizes", "policy_estimators", "method_options"):
        if not isinstance(raw.setdefault(name, {}), dict):
            raise ValueError(f"{name} must be a TOML table")
    for name, estimators in raw["policy_estimators"].items():
        if not isinstance(estimators, list):
            raise ValueError(f"additional estimators for {name} must be a TOML array")
        raw["policy_estimators"][name] = tuple(estimators)
    return ComparisonConfig(**raw)


@dataclass(frozen=True)
class RDesignRuntime:
    upstream: Path
    workdir: Path
    settings: dict[str, Any]
    provenance: dict[str, Any]

    @classmethod
    def from_config(cls, config_path: Path, settings_name: str, upstream: Path,
                    workdir: Path, *, needs_tabpfn: bool) -> RDesignRuntime:
        from .rdesign_recruitment import rdesign_source_identity, rdesign_tabpfn_identity

        contents = (config_path.parent / settings_name).read_bytes()
        settings = tomllib.loads(contents.decode())
        if (settings.get("schema_version") != 1 or settings.get("temperature") != 1.0
                or settings.get("score_transform") != "raw"):
            raise ValueError("R-Design V1 requires the bound T=1 raw-score setting")
        source = rdesign_source_identity(upstream)
        checkpoint = rdesign_tabpfn_identity() if needs_tabpfn else None
        if settings.get("upstream_commit") != source["commit"]:
            raise ValueError("R-Design source does not match the settings commit")
        if checkpoint is not None and (settings.get("tabpfn_version") != checkpoint["tabpfn"]
                or settings.get("tabpfn_checkpoint_sha256") != checkpoint["checkpoint_sha256"]):
            raise ValueError("TabPFN runtime does not match the settings pin")
        workdir.mkdir()
        return cls(upstream, workdir, settings, {
            "settings_sha256": hashlib.sha256(contents).hexdigest(),
            "settings": settings,
            "source": source,
            "tabpfn": checkpoint,
        })


def _make_selector(name, obs, reference, pool, seed, rdesign):
    """Construct one policy using only its permitted initial inputs."""
    if name in ("uniform", "geometry"):
        policy = make_policy(name)
        return lambda view, n, seed: (policy.select(view, n, seed=seed), None)
    if name == "outcome_residual":
        def select(view, n, seed):
            legacy = RecruitmentView(obs, view.pool_X, view.revealed_indices,
                                     view.revealed, view.remaining_budget)
            return make_policy(name).select(legacy, n, seed=seed), None
        return select
    if name == "obs_overlap":
        policy = OverlapRecruitment(obs.X, obs.T, reference, seed=seed)
        return lambda view, n, seed: (policy.select(view, n, seed=seed), None)
    if name in ("mackay", "mackay_subject"):
        policy = MacKayRecruitment()

        def select(view, n, seed):
            row, arm = policy.select(view, seed=seed)
            return [row], [arm] if name == "mackay" else None
        return select
    if name == "budgeted_active":
        return BudgetedActiveRecruitment(obs.X, obs.T, pool, seed=seed).select
    if name == "leverage":
        return LeverageRecruitment(pool).select
    if name in GP_POLICIES:
        return GPRecruitment(name).select
    if name in RDESIGN_POLICIES:
        from .rdesign_recruitment import RDesignRecruitment

        if rdesign is None:
            raise ValueError("R-Design requires a configured upstream runtime")
        visible_obs = obs if name == "rdesign" else None
        return RDesignRecruitment(rdesign.upstream, rdesign.workdir, visible_obs,
                                  temperature=rdesign.settings["temperature"], seed=seed).select
    raise ValueError(f"unknown recruitment policy: {name}")


def _plan(selector, view: JointRecruitmentView, size: int, seed: int):
    rows, arms = selector(view, size, seed=seed)
    rows = _indices(rows, size=len(view.pool_X), n=size)
    if np.isin(rows, view.revealed_indices).any():
        raise ValueError("policy proposed an already purchased candidate")
    if arms is not None:
        arms = np.array(arms, copy=True)
        if arms.shape != rows.shape or arms.dtype.kind not in "iu" or not np.isin(arms, (0, 1)).all():
            raise ValueError("policy must propose one integer arm per candidate")
    owner = getattr(selector, "__self__", None)
    return rows, arms, getattr(owner, "last_diagnostics", None)


def _final_predict(name, training, eval_X, pool_X, seed, rdesign, **options):
    if name == "abc3_gp":
        from .gp_recruitment import abc3_gp_predict

        return abc3_gp_predict(training.rct_train, pool_X, eval_X)
    if name == "rdesign_tsr":
        from .rdesign_recruitment import RDesignFinalEstimator

        if rdesign is None:
            raise ValueError("R-Design TSR requires a configured upstream runtime")
        return RDesignFinalEstimator(rdesign.upstream, rdesign.workdir).fit_predict(
            training, eval_X, seed=seed,
        )
    return make_method(name, **options).fit_predict(training, eval_X, seed=seed)


def compare_problem(problem: SimulationProblem, outcomes, *, config: ComparisonConfig,
                    case: str, seed: int, rdesign: RDesignRuntime | None = None,
                    tsr_worker=None) -> tuple[list, list]:
    """Score charged prefixes of each policy trajectory on a shared hidden sample."""
    mechanism, _, region = CASES[case]
    pool = problem.rct_train.X
    pool_scale = pool.std(axis=0)
    reference = problem.target_reference
    if reference is None or len(pool) != config.pool_size:
        raise ValueError("comparison requires the configured pool and an independent target reference")

    def seed_for(label: str) -> int:
        return method_seed(mechanism, seed, f"adaptive_comparison/{label}")

    pilot = np.random.default_rng(seed_for("pilot_candidates")).permutation(len(pool))[:config.pilot_size]
    acquisitions, fits = [], []
    for policy in config.policies:
        seed_label = SHARED_POLICY_SEEDS.get(policy, policy)
        session = JointRecruitmentSession(pool, outcomes, budget=config.budgets[-1],
                                          target_reference=reference)
        session.randomize(pilot, rng=np.random.default_rng(seed_for("pilot_arms")))
        arm_rng = np.random.default_rng(seed_for("post_pilot_arms"))
        pending, pending_arms = np.empty(0, dtype=np.int64), None
        round_number, round_history, diagnostics = 0, [0] * config.pilot_size, []
        failure = None
        acquisition_seconds = 0.0
        for budget in config.budgets:
            start = perf_counter()
            try:
                if failure is None and round_number == 0:
                    selector = _make_selector(policy, problem.obs_train, reference, pool,
                                              seed_for(f"{seed_label}/init"), rdesign)
                while failure is None and session.cost < budget:
                    if not len(pending):
                        remaining = config.budgets[-1] - session.cost
                        if policy in FIXED_POLICIES:
                            size = remaining
                        elif policy in BATCH_POLICIES:
                            size = min(remaining, config.batch_sizes.get(policy, 16))
                        else:
                            size = 1
                        round_number += 1
                        pending, pending_arms, details = _plan(
                            selector, session.view(), size, seed_for(f"{seed_label}/round/{round_number}"),
                        )
                        if details is not None:
                            diagnostics.append({"round": round_number, "history_size": session.cost,
                                                "planned": size, **details})
                    take = min(len(pending), budget - session.cost)
                    if pending_arms is None:
                        session.randomize(pending[:take], rng=arm_rng)
                    else:
                        session.reveal(pending[:take], pending_arms[:take])
                        pending_arms = pending_arms[take:]
                    pending = pending[take:]
                    round_history.extend([round_number] * take)
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
            acquisition_seconds += perf_counter() - start
            view = session.view()
            sample = view.revealed
            assert sample is not None
            arms = sample.T.astype(int)
            positive = sample.X[:, 0] >= 0.0
            imbalance = None
            if np.unique(arms).size == 2:
                difference = sample.X[arms == 1].mean(axis=0) - sample.X[arms == 0].mean(axis=0)
                imbalance = np.divide(difference, pool_scale, out=np.zeros_like(difference),
                                      where=pool_scale > 0).tolist()
            key = {"case": case, "seed": seed, "policy": policy, "budget": budget}
            acquisition = {
                **key, "status": "complete" if failure is None else "failed",
                "spent": session.cost, "query_indices": view.revealed_indices.tolist(),
                "assigned_arms": arms.tolist(), "randomized": view.randomized.tolist(),
                "known_propensity": [0.5 if randomized else None for randomized in view.randomized],
                "acquisition_rounds": list(round_history), "diagnostics": list(diagnostics),
                "elapsed_seconds": acquisition_seconds,
                "standardized_arm_mean_difference": imbalance,
                "arm_counts_by_sign": {
                    "negative": np.bincount(arms[~positive], minlength=2).tolist(),
                    "nonnegative": np.bincount(arms[positive], minlength=2).tolist(),
                },
            }
            if failure is not None:
                acquisition["error"] = failure
            acquisitions.append(acquisition)
            for estimator in config.estimators_for(policy):
                fit = {**key, "estimator": estimator}
                fits.append(fit)
                if failure is not None:
                    fit.update(status="unavailable", error="acquisition did not reach this budget")
                    continue
                start = perf_counter()
                try:
                    training = _training_prefix(problem, view, config.tune_size)
                    fit_seed = seed_for(f"{estimator}/{budget}")
                    options = config.method_options.get(estimator, {})
                    if tsr_worker is not None and estimator == "tsr_tabpfn_v25":
                        prediction = tsr_worker.fit_predict(training, problem.eval_X,
                                                            seed=fit_seed, options=options)
                    else:
                        prediction = _final_predict(estimator, training, problem.eval_X, pool,
                                                    fit_seed, rdesign, **options)
                    fit["metrics"] = cate_metrics(prediction, problem.eval_tau)
                    if region is not None:
                        fit["region_metrics"] = region_metrics(prediction, problem, region)
                    if config.retain_predictions:
                        fit["prediction"] = np.asarray(prediction).tolist()
                    fit.update(status="complete", n_train=training.rct_train.n)
                except Exception as exc:
                    fit.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                fit["elapsed_seconds"] = perf_counter() - start
    return acquisitions, fits


def run_comparison(config: ComparisonConfig, rdesign: RDesignRuntime | None = None,
                   *, tsr_worker=None) -> dict:
    estimators = tuple(sorted({method for policy in config.policies
                               for method in config.estimators_for(policy)
                               if method not in NATIVE_ESTIMATORS}))
    source = source_provenance()
    external = external_method_provenance(estimators)
    if tsr_worker is not None:
        external["tsr_tabpfn_v25"] = tsr_worker.provenance
    acquisitions, fits, eval_truth = [], [], []
    for case in config.cases:
        mechanism, noise_contrast, _ = CASES[case]
        dgp = make_structural_config(
            name=mechanism, mechanism=mechanism, n_obs=config.n_obs, n_rct_train=config.pool_size,
            n_rct_tune=4, n_rct_test=4, n_eval=config.eval_size, n_target_reference=config.target_size,
        )
        for seed in config.seeds:
            problem, outcomes = generate_joint_structural_problem(
                dgp, seed, arm_noise_contrast=noise_contrast,
            )
            case_acquisitions, case_fits = compare_problem(
                problem, outcomes, config=config, case=case, seed=seed, rdesign=rdesign,
                tsr_worker=tsr_worker,
            )
            acquisitions.extend(case_acquisitions)
            fits.extend(case_fits)
            if config.retain_predictions:
                eval_truth.append({"case": case, "seed": seed, "cate": problem.eval_tau.tolist()})
    return {
        "schema_version": 1,
        "config": asdict(config),
        "source": source,
        "environment": environment_provenance(),
        "external_methods": external,
        "rdesign": None if rdesign is None else rdesign.provenance,
        "counts": {
            "trajectories_requested": len(config.cases) * len(config.seeds) * len(config.policies),
            "trajectories_complete": sum(row["budget"] == config.budgets[-1]
                                        and row["status"] == "complete" for row in acquisitions),
            "acquisition_prefixes_requested": len(config.cases) * len(config.seeds)
                                              * len(config.policies) * len(config.budgets),
            "acquisition_prefixes_complete": sum(row["status"] == "complete" for row in acquisitions),
            "fits_requested": len(config.cases) * len(config.seeds) * len(config.budgets)
                              * sum(len(config.estimators_for(policy)) for policy in config.policies),
            "fits_complete": sum(row["status"] == "complete" for row in fits),
        },
        "acquisitions": acquisitions,
        "fits": fits,
        "eval_truth": eval_truth,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--status-output", type=Path, help="write a receipt with counts and statuses only")
    parser.add_argument("--case", action="append", help="select cases from the configured matrix")
    parser.add_argument("--seed", type=int, action="append", help="select seeds from the configured matrix")
    parser.add_argument("--rdesign-upstream", type=Path)
    parser.add_argument("--rdesign-workdir", type=Path)
    parser.add_argument("--tsr-python", type=Path, help="Python with the pinned common TSR runtime")
    args = parser.parse_args()
    for path in (args.output, args.status_output):
        if path is not None and path.exists():
            parser.error(f"output already exists: {path}")
    if args.status_output is not None and args.status_output.resolve() == args.output.resolve():
        parser.error("output and status-output must be separate files")
    try:
        config_sha256 = hashlib.sha256(args.config.read_bytes()).hexdigest()
        config = load_config(args.config)
        if args.case is not None or args.seed is not None:
            if (set(args.case or ()) - set(config.cases)
                    or set(args.seed or ()) - set(config.seeds)):
                parser.error("case and seed selections must belong to the configured matrix")
            config = replace(
                config,
                cases=tuple(case for case in config.cases if args.case is None or case in args.case),
                seeds=tuple(seed for seed in config.seeds if args.seed is None or seed in args.seed),
            )
        has_common_tsr = any("tsr_tabpfn_v25" in config.estimators_for(p) for p in config.policies)
        has_native_tsr = ("rdesign" in config.policies
                          or any("rdesign_tsr" in config.estimators_for(p) for p in config.policies))
        worker = nullcontext()
        if args.tsr_python is not None:
            from ._adaptive_tsr_worker import TSRWorker

            if not has_common_tsr:
                parser.error("--tsr-python requires tsr_tabpfn_v25 in the comparison")
            opts = config.method_options.get("tsr_tabpfn_v25", {})
            if opts.get("device") != "cuda" or not opts.get("model_sha256"):
                parser.error("--tsr-python requires a pinned common TSR CUDA recipe")
            worker = TSRWorker(args.tsr_python.absolute(), model_sha256=opts["model_sha256"])
        elif has_common_tsr and has_native_tsr:
            parser.error("common and author TSR use different TabPFN versions; provide --tsr-python")
        rdesign = None
        if config.needs_rdesign:
            if args.rdesign_upstream is None or args.rdesign_workdir is None:
                parser.error("R-Design needs --rdesign-upstream and --rdesign-workdir")
            rdesign = RDesignRuntime.from_config(
                args.config, config.rdesign_settings, args.rdesign_upstream, args.rdesign_workdir,
                needs_tabpfn=has_native_tsr,
            )
        elif args.rdesign_upstream is not None or args.rdesign_workdir is not None:
            parser.error("R-Design arguments require an R-Design policy or estimator")
        with worker as separate_tsr:
            result = run_comparison(config, rdesign, tsr_worker=separate_tsr)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if hashlib.sha256(args.config.read_bytes()).hexdigest() != config_sha256:
        parser.error("comparison config changed during the run")
    result["config_sha256"] = config_sha256
    contents = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.status_output is None:
        with args.output.open("x") as stream:
            stream.write(contents)
    else:
        _write_text(args.output, contents)
        fields = ("case", "seed", "policy", "budget", "estimator", "status", "spent", "error")
        receipt = {key: value for key, value in result.items()
                   if key not in ("acquisitions", "fits", "eval_truth")}
        for name in ("acquisitions", "fits"):
            receipt[name] = [{key: row[key] for key in fields if key in row} for row in result[name]]
        receipt["output_sha256"] = hashlib.sha256(contents.encode()).hexdigest()
        _write_json(args.status_output, receipt)
    if result["counts"]["fits_complete"] != result["counts"]["fits_requested"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
