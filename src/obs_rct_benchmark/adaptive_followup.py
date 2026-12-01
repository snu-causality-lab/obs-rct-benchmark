"""Development comparisons for recruitment under weak overlap and arm-specific noise."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .adaptive import _positive_integer, region_metrics
from .data import SimulationProblem, SourceSample, TrainingView
from .evaluation import cate_metrics
from .joint_recruitment import JointRecruitmentSession, JointRecruitmentView
from .methods import make_method
from .recruitment_baselines import MacKayRecruitment, OverlapRecruitment
from .runner import method_seed
from .structural_dgp import generate_joint_structural_problem, make_structural_config


# The two M0 cases deliberately share mechanism, sample sizes and seeds.
CASES = {
    "M12": ("M12", 0.0, "deficient_support"),
    "M13": ("M13", 0.0, "obs_absent"),
    "M0_constant_noise": ("M0", 0.0, None),
    "M0_switched_arm_noise": ("M0", 0.75, None),
}
POLICIES = ("uniform", "obs_overlap", "mackay", "mackay_subject")
ESTIMATOR = "rct_t_ridge"


def _training_prefix(problem: SimulationProblem, view: JointRecruitmentView,
                     tune_size: int) -> TrainingView:
    sample = view.revealed
    if sample is None or tune_size >= sample.n:
        raise ValueError("the tuning prefix must leave acquired training outcomes")

    def trial(rows: slice, role: str) -> SourceSample:
        return SourceSample(sample.X[rows], sample.T[rows], sample.Y[rows], "rct", role,
                            policy_assigned=not bool(view.randomized[rows].all()))

    return TrainingView(problem.obs_train, trial(slice(tune_size, None), "rct_train"),
                        trial(slice(tune_size), "rct_tune"), problem.target_reference)


def run_followup_case(
    case: str,
    seed: int,
    *,
    n_obs: int,
    pool_size: int,
    target_size: int,
    eval_size: int,
    pilot_size: int,
    tune_size: int,
    budgets: Sequence[int],
) -> list[dict]:
    """Compare four policies on one shared pool and report each charged prefix."""
    if case not in CASES:
        raise ValueError(f"unknown recruitment follow-up case: {case}")
    for value, name in ((pilot_size, "pilot_size"), (tune_size, "tune_size"),
                        (target_size, "target_size")):
        _positive_integer(value, name)
    budgets = tuple(budgets)
    if not budgets or tuple(sorted(set(budgets))) != budgets:
        raise ValueError("budgets must be distinct and increasing")
    for budget in budgets:
        _positive_integer(budget, "budget")
    if not 0 < tune_size < pilot_size < budgets[0] <= budgets[-1] <= pool_size:
        raise ValueError("require tune_size < pilot_size < each budget <= pool size")

    mechanism, noise_contrast, region = CASES[case]
    config = make_structural_config(
        name=mechanism, mechanism=mechanism, n_obs=n_obs, n_rct_train=pool_size,
        n_rct_tune=4, n_rct_test=4, n_eval=eval_size, n_target_reference=target_size,
    )
    problem, outcomes = generate_joint_structural_problem(
        config, seed, arm_noise_contrast=noise_contrast,
    )
    reference = problem.target_reference
    if reference is None:
        raise ValueError("the follow-up requires a separate target-reference sample")

    def seed_for(part: str) -> int:
        return method_seed(mechanism, seed, f"adaptive_followup/{part}")

    pilot = np.random.default_rng(seed_for("pilot_candidates")).permutation(pool_size)[:pilot_size]
    overlap = OverlapRecruitment(problem.obs_train.X, problem.obs_train.T, reference,
                                 seed=seed_for("overlap_fit"))
    mackay = MacKayRecruitment()
    records = []
    for policy in POLICIES:
        session = JointRecruitmentSession(problem.rct_train.X, outcomes,
                                          budget=budgets[-1], target_reference=reference)
        session.randomize(pilot, rng=np.random.default_rng(seed_for("pilot_arms")))
        arm_rng = np.random.default_rng(seed_for("post_pilot_arms"))
        # The fixed-order policies can plan their whole acquisition sequence
        # without observing any further outcomes. The sequential policies update
        # after each purchase and use the same candidate scoring rule.
        if policy == "uniform":
            order = np.random.default_rng(seed_for("uniform_order")).permutation(
                session.view().available_indices)
        elif policy == "obs_overlap":
            order = overlap.select(session.view(), budgets[-1] - pilot_size,
                                   seed=seed_for("overlap_order"))
        else:
            order = None

        for budget in budgets:
            if order is not None:
                session.randomize(order[session.cost - pilot_size:budget - pilot_size], rng=arm_rng)
            else:
                while session.cost < budget:
                    candidate, arm = mackay.select(session.view(), seed=seed_for(f"mackay/{session.cost}"))
                    if policy == "mackay":
                        session.reveal([candidate], [arm])
                    else:
                        session.randomize([candidate], rng=arm_rng)
            view = session.view()
            training = _training_prefix(problem, view, tune_size)
            prediction = make_method(ESTIMATOR).fit_predict(
                training, problem.eval_X, seed=seed_for(f"estimator/{ESTIMATOR}/{budget}"),
            )
            arms = view.revealed.T.astype(int)
            positive = view.revealed.X[:, 0] >= 0.0
            record = {
                "case": case,
                "seed": seed,
                "policy": policy,
                "estimator": ESTIMATOR,
                "budget": budget,
                "query_indices": view.revealed_indices.tolist(),
                "assigned_arms": arms.tolist(),
                "randomized": view.randomized.tolist(),
                "arm_counts_by_sign": {
                    "negative": np.bincount(arms[~positive], minlength=2).tolist(),
                    "nonnegative": np.bincount(arms[positive], minlength=2).tolist(),
                },
                "metrics": cate_metrics(prediction, problem.eval_tau),
            }
            if region is not None:
                record["region_metrics"] = region_metrics(prediction, problem, region)
            records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small joint recruitment development check.")
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--seed", type=int, default=91000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    settings = {"n_obs": 128, "pool_size": 64, "target_size": 40, "eval_size": 64,
                "pilot_size": 12, "tune_size": 4, "budgets": (24, 32)}
    records = [
        row for case in (args.case or CASES)
        for row in run_followup_case(case, args.seed, **settings)
    ]
    with args.output.open("x") as stream:
        json.dump({"purpose": "smoke", "settings": settings, "records": records},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
