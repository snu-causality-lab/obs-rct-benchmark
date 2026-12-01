"""Independent query/cost calculations and observed-information boundaries."""

from copy import deepcopy
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from obs_rct_benchmark import adaptive
from obs_rct_benchmark.adaptive import (
    GeometryPolicy, OutcomeResidualPolicy, RecruitmentError, RecruitmentSession,
    RecruitmentView, acquired_training, recruit, replay_adaptive_records,
    run_adaptive_problem,
)
from obs_rct_benchmark.adaptive_runner import (
    AdaptiveConfig, load_adaptive_config, run_adaptive_benchmark, verify_adaptive_run,
)
from obs_rct_benchmark.data import SourceSample
from obs_rct_benchmark.runner import ScenarioConfig
from obs_rct_benchmark.structural_dgp import generate_structural_problem, make_structural_config


def problem():
    return generate_structural_problem(make_structural_config(
        name="M0", mechanism="M0", n_obs=24, n_rct_train=48,
        n_rct_tune=4, n_rct_test=4, n_eval=8), 5)


def config():
    return AdaptiveConfig((ScenarioConfig("structural", "M0", {"n_obs": 24, "n_eval": 8}),),
                          seeds=(5,), policies=("uniform", "geometry"),
                          estimators=("rct_t_ridge",), budgets=(16, 24),
                          pilot_size=8, tune_size=4, pool_size=48)


def test_query_boundary_no_replacement_and_exact_charges():
    p = problem()
    session = RecruitmentSession(p.obs_train, p.rct_train, budget=8)
    initial = session.view()
    assert initial.revealed is None and len(initial.revealed_indices) == 0
    assert not hasattr(initial, "T") and not hasattr(initial, "Y")
    assert not hasattr(initial, "eval_X") and not hasattr(initial, "eval_tau")
    assert not hasattr(initial, "truth") and not hasattr(initial, "rct_test")
    assert not initial.pool_X.flags.writeable
    got = session.reveal([3, 1])
    assert session.cost == 2
    np.testing.assert_array_equal(got.Y, p.rct_train.Y[[3, 1]])
    assert session.view().remaining_budget == 6
    assert len(initial.revealed_indices) == 0  # Earlier views do not mutate.
    for bad in ([1], [2, 2], [True], [0.5], [-1], [48]):
        with pytest.raises(ValueError):
            session.reveal(bad)
    assert session.cost == 2
    with pytest.raises(ValueError):
        session.reveal([0, 2, 4, 5, 6, 7, 8])
    assert session.cost == 2


def test_policies_share_pilot_and_fixed_budget_prefixes():
    p = problem()
    orders = [recruit(p, adaptive.make_policy(name), budget=24, pilot_size=8, seed=seed)
              for name, seed in zip(adaptive.POLICY_NAMES, (10, 20, 30))]
    for order in orders:
        assert len(order) == len(set(order.tolist())) == 24
        np.testing.assert_array_equal(order[:8], orders[0][:8])
    for name in adaptive.POLICY_NAMES:
        short = recruit(p, adaptive.make_policy(name), budget=16, pilot_size=8, seed=19)
        long = recruit(p, adaptive.make_policy(name), budget=24, pilot_size=8, seed=19)
        np.testing.assert_array_equal(short, long[:16])


def test_outcome_priority_changes_from_purchased_outcomes_only():
    # Independent symmetric four-candidate example. Zero OBS predictions make
    # a pilot Y=10 yield squared pseudo-outcome residual 400 at p=1/2.
    X = np.array([[-1.], [-.9], [.9], [1.]])
    obs = SourceSample(np.zeros((4, 1)), [0, 0, 1, 1], [0, 0, 0, 0], "obs", "obs_train")
    def view(outcomes):
        trial = SourceSample(X[[0, 3]], [0, 1], outcomes, "rct", "rct_train")
        return RecruitmentView(obs, X, np.array([0, 3]), trial, 2)
    left, right = view([10, 0]), view([0, 10])
    assert OutcomeResidualPolicy().select(left, 1, seed=3).tolist() == [1]
    assert OutcomeResidualPolicy().select(right, 1, seed=3).tolist() == [2]
    np.testing.assert_array_equal(GeometryPolicy().select(left, 2, seed=3),
                                  GeometryPolicy().select(right, 2, seed=3))


def test_policy_never_receives_unqueried_assignments_or_outcomes():
    p = problem()
    class Spy:
        def select(self, view, n, *, seed):
            assert isinstance(view, RecruitmentView)
            assert view.revealed.n == 8
            assert set(view.__dict__) == {"obs_train", "pool_X", "revealed_indices", "revealed", "remaining_budget"}
            assert not hasattr(view, "eval_X") and not hasattr(view, "rct_test")
            np.testing.assert_array_equal(view.revealed.Y, p.rct_train.Y[view.revealed_indices])
            return view.available_indices[:n]
    order = recruit(p, Spy(), budget=16, pilot_size=8, seed=4)
    assert len(order) == 16
    training = acquired_training(p, order, tune_size=4)
    assert training.rct_train.n == 12 and training.rct_tune.n == 4
    assert len(set(order[:4]) & set(order[4:])) == 0


def test_metric_and_cost_replay_match_independent_constant_prediction(monkeypatch):
    class Constant:
        def fit_predict(self, training, eval_X, *, seed):
            assert training.rct_train.n + training.rct_tune.n == 16
            assert training.rct_tune.n == 4
            return np.full(len(eval_X), 2.)
    monkeypatch.setattr(adaptive, "make_method", lambda *a, **k: Constant())
    p = problem()
    rows = run_adaptive_problem(p, budgets=(16,), pilot_size=8, tune_size=4,
                               policies=("uniform",), estimators=("rct_t_ridge",), seed=5)
    assert len(rows) == 1 and rows[0]["status"] == "ok"
    expected = sum((2.-float(t))**2 for t in p.eval_tau)/len(p.eval_tau)
    assert rows[0]["metrics"]["cate_mse"] == pytest.approx(expected)
    assert rows[0]["query_cost"] == rows[0]["train_cost"]+rows[0]["tune_cost"] == 16
    replay_adaptive_records(p, rows, pilot_size=8, tune_size=4)
    altered = dict(rows[0], query_cost=15)
    with pytest.raises(ValueError, match="cost"):
        replay_adaptive_records(p, [altered], pilot_size=8, tune_size=4)
    false_success = dict(rows[0], stage="recruitment", query_indices=rows[0]["query_indices"][:8],
                         query_cost=8, pilot_cost=8, tune_cost=4, train_cost=4)
    with pytest.raises(ValueError, match="recruitment"):
        replay_adaptive_records(p, [false_success], pilot_size=8, tune_size=4)


def test_recruitment_failure_preserves_purchased_pilot_and_failed_cost_checks(monkeypatch):
    class Broken:
        def select(self, view, n, *, seed):
            assert view.revealed.n == 8
            raise RuntimeError("do not export this /private/path")
    monkeypatch.setattr(adaptive, "make_policy", lambda name: Broken())
    p = problem()
    with pytest.raises(RecruitmentError) as info:
        recruit(p, Broken(), budget=16, pilot_size=8, seed=4)
    assert len(info.value.query_indices) == 8
    rows = run_adaptive_problem(p, budgets=(16,), pilot_size=8, tune_size=4,
                               policies=("uniform",), estimators=("rct_t_ridge",), seed=5)
    row = rows[0]
    assert row["status"] == "failed" and row["stage"] == "recruitment"
    assert row["query_cost"] == row["pilot_cost"] == 8
    assert row["train_cost"] == row["tune_cost"] == 4
    assert row["metrics"] is None and "/private" not in json.dumps(row)
    replay_adaptive_records(p, rows, pilot_size=8, tune_size=4)
    with pytest.raises(ValueError, match="cost"):
        replay_adaptive_records(p, [dict(row, train_cost=12)], pilot_size=8, tune_size=4)


def test_terminal_final_method_failure_retains_budget_and_replay_checks_cost(monkeypatch):
    class Broken:
        def fit_predict(self, *a, **k):
            raise RuntimeError("method failed")
    monkeypatch.setattr(adaptive, "make_method", lambda *a, **k: Broken())
    p = problem()
    rows = run_adaptive_problem(p, budgets=(16,), pilot_size=8, tune_size=4,
                               policies=("uniform",), estimators=("rct_t_ridge",), seed=5)
    row = rows[0]
    assert row["stage"] == "method_or_metric" and row["query_cost"] == 16
    replay_adaptive_records(p, rows, pilot_size=8, tune_size=4)
    with pytest.raises(ValueError, match="cost"):
        replay_adaptive_records(p, [dict(row, query_cost=15)], pilot_size=8, tune_size=4)


def test_adaptive_runner_resume_and_independent_replay(tmp_path):
    output = tmp_path/"run"
    c = config()
    result = run_adaptive_benchmark(c, output)
    assert result["status"] == "complete"
    assert result["coverage"]["successful"] == 4
    original = (output/"records.jsonl").read_bytes()
    run_adaptive_benchmark(c, output, resume=True)
    assert (output/"records.jsonl").read_bytes() == original
    verified = verify_adaptive_run(c, output)
    assert verified == {"records": 4, "successful_replayed": 4, "terminal_failures": 0}
    manifest = json.loads((output/"run_manifest.json").read_text())
    assert manifest["config"]["track"] == "adaptive_fixed_pool_v1"
    assert "within_estimator_policy_comparisons" in result
    assert str(tmp_path) not in "".join(x.read_text() for x in output.iterdir())
    with pytest.raises(ValueError, match="provenance"):
        run_adaptive_benchmark(replace(c, budgets=(16,)), output, resume=True)
    rows = (output/"records.jsonl").read_text()
    parsed = [json.loads(line) for line in rows.splitlines()]
    parsed[0].update(stage="recruitment", query_indices=parsed[0]["query_indices"][:8],
                     query_cost=8, pilot_cost=8, tune_cost=4, train_cost=4)
    (output/"records.jsonl").write_text("".join(json.dumps(row)+"\n" for row in parsed))
    with pytest.raises(ValueError, match="recruitment"):
        run_adaptive_benchmark(c, output, resume=True)
    (output/"records.jsonl").write_text(rows+rows.splitlines()[0]+"\n")
    with pytest.raises(ValueError, match="duplicate"):
        run_adaptive_benchmark(c, output, resume=True)


def test_failed_cells_are_not_retried_or_used_for_comparison(tmp_path, monkeypatch):
    class Broken:
        calls = 0
        def fit_predict(self, *a, **k):
            Broken.calls += 1
            raise ValueError("fail")
    monkeypatch.setattr(adaptive, "make_method", lambda *a, **k: Broken())
    output = tmp_path/"failed"
    result = run_adaptive_benchmark(config(), output)
    assert result["coverage"]["failed"] == 4 and Broken.calls == 4
    assert not result["paired_comparisons"]["geometry__rct_t_ridge"]["overall"]["eligible_for_comparison"]
    run_adaptive_benchmark(config(), output, resume=True)
    assert Broken.calls == 4


def test_reference_configuration_and_invalid_contracts():
    from pathlib import Path
    c = load_adaptive_config(Path(__file__).parents[1]/"configs/adaptive_reference.toml")
    assert len(c.seeds) == 32 and len(c.scenarios) == 3
    assert len(c.scenario_keys)*len(c.seeds)*len(c.methods) == 1152
    assert c.purpose == "reference"
    for kwargs in ({"budgets": (True,)}, {"budgets": (16, 16)},
                   {"pilot_size": 16}, {"tune_size": 8}, {"pool_size": 12},
                   {"policies": ("geometry",)}, {"purpose": "scientific_winner"}):
        with pytest.raises(ValueError):
            replace(config(), **kwargs)


def test_support_configuration_declares_regions_without_changing_reference_hash():
    from pathlib import Path
    root = Path(__file__).parents[1]/"configs"
    c = load_adaptive_config(root/"adaptive_support.toml")
    assert c.evaluation_regions == {"structural:M12": "deficient_support", "structural:M13": "obs_absent"}
    assert [x.get("evaluation_region") for x in c.payload()["scenarios"]] == ["deficient_support", "obs_absent"]
    reference = load_adaptive_config(root/"adaptive_reference.toml")
    assert reference.evaluation_regions == {}
    assert all("evaluation_region" not in x for x in reference.payload()["scenarios"])
    assert reference.config_hash == "e0cc99e44cd26d1ba39198aa2ca98e297c67a66bb008af2bf4c0a14a921c0fe7"
    with pytest.raises(ValueError):
        replace(config(), evaluation_regions={"structural:M0": "elsewhere"})
    with pytest.raises(ValueError):
        replace(config(), evaluation_regions={"structural:M3": "obs_absent"})


def _support_problem(mechanism, seed=3, n_obs=400, n_eval=400):
    return generate_structural_problem(make_structural_config(
        name=mechanism, mechanism=mechanism, n_obs=n_obs, n_rct_train=400,
        n_rct_tune=4, n_rct_test=4, n_eval=n_eval), seed)


def test_m12_obs_sees_one_arm_in_its_deficient_support_region():
    from obs_rct_benchmark.structural_dgp import structural_truth_at
    p = _support_problem("M12")
    e = p.truth.eval["obs_propensity"]
    mask = adaptive.evaluation_region_mask(p, "deficient_support")
    np.testing.assert_array_equal(mask, (e < 0.01) | (e > 0.99))
    assert 0.2 < mask.mean() < 0.4
    cfg = make_structural_config(name="M12", mechanism="M12")
    e_obs = structural_truth_at(p.obs_train.X, cfg)["obs_propensity"]
    T = p.obs_train.T
    assert T[e_obs < 0.01].mean() < 0.05 and T[e_obs > 0.99].mean() > 0.95
    # No hidden confounding; the target effect equals M0's.
    m0 = make_structural_config(name="M0", mechanism="M0")
    np.testing.assert_allclose(p.eval_tau, structural_truth_at(p.eval_X, m0)["tau_target"])
    # The canonical floor clips every OBS probability into [0.01, 0.99].
    assert not adaptive.evaluation_region_mask(problem(), "deficient_support").any()


def test_m13_obs_avoids_a_target_region_that_the_trial_covers():
    from obs_rct_benchmark.structural_dgp import structural_truth_at
    p = _support_problem("M13", n_obs=2000)
    cfg = make_structural_config(name="M13", mechanism="M13")
    inside = adaptive.evaluation_region_mask(p, "obs_absent")
    assert 0.2 < inside.mean() < 0.4
    assert structural_truth_at(p.obs_train.X, cfg)["region_score"].sum() <= 3
    assert structural_truth_at(p.rct_train.X, cfg)["region_score"].mean() > 0.2
    m0 = make_structural_config(name="M0", mechanism="M0")
    a, b = structural_truth_at(p.eval_X, m0), structural_truth_at(p.eval_X, cfg)
    for key in ("mu0_target", "mu1_target", "tau_target", "obs_propensity", "confounding_cate_bias"):
        np.testing.assert_allclose(a[key], b[key])
    # Constant geometry marks every row; the outside side is then empty, not an error.
    assert adaptive.evaluation_region_mask(problem(), "obs_absent").all()
    empty = adaptive.region_metrics(problem().eval_tau, problem(), "obs_absent")["outside"]
    assert empty == {"n_eval": 0, "cate_mse": None, "root_pehe": None}
    with pytest.raises(ValueError):
        adaptive.evaluation_region_mask(problem(), "elsewhere")


def test_region_metrics_partition_whole_target_error():
    p = problem()
    prediction = np.linspace(-1.0, 1.0, len(p.eval_tau))
    mask = np.zeros(len(p.eval_tau), dtype=bool)
    mask[:3] = True
    original = adaptive.evaluation_region_mask
    try:
        adaptive.evaluation_region_mask = lambda problem, region: mask
        got = adaptive.region_metrics(prediction, p, "obs_absent")
    finally:
        adaptive.evaluation_region_mask = original
    squared = (prediction - p.eval_tau)**2
    assert got["inside"]["n_eval"] == 3 and got["outside"]["n_eval"] == len(mask)-3
    assert np.isclose(got["inside"]["cate_mse"], squared[:3].mean())
    assert np.isclose(got["outside"]["cate_mse"], squared[3:].mean())
    whole = (3*got["inside"]["cate_mse"]+(len(mask)-3)*got["outside"]["cate_mse"])/len(mask)
    assert np.isclose(whole, squared.mean())


def test_region_run_records_summarizes_and_replays(tmp_path):
    scenario = ScenarioConfig("structural", "M12", {"n_obs": 24, "n_eval": 16})
    c = replace(config(), scenarios=(scenario,), evaluation_regions={scenario.key: "deficient_support"})
    output = tmp_path/"region"
    summary = run_adaptive_benchmark(c, output)
    assert summary["status"] == "complete"
    records = [json.loads(x) for x in (output/"records.jsonl").read_text().splitlines()]
    assert all(r["region_metrics"]["region"] == "deficient_support" for r in records)
    assert set(summary["region_metrics"]["scenarios"]) == set(c.scenario_keys)
    assert "Region-restricted error" in (output/"README.md").read_text()
    assert verify_adaptive_run(c, output)["successful_replayed"] == len(records)
    tampered = dict(records[0], region_metrics=dict(records[0]["region_metrics"], region="obs_absent"))
    p = generate_structural_problem(make_structural_config(
        name="M12", mechanism="M12", n_obs=24, n_rct_train=48, n_rct_tune=4, n_rct_test=4, n_eval=16), 5)
    with pytest.raises(ValueError, match="region metrics"):
        replay_adaptive_records(p, [tampered], pilot_size=8, tune_size=4,
                                evaluation_region="deficient_support")


def test_region_resume_rejects_malformed_metrics_before_rewriting_summary(tmp_path):
    scenario = ScenarioConfig("structural", "M12", {"n_obs": 24, "n_eval": 16})
    c = replace(config(), scenarios=(scenario,), policies=("uniform",), budgets=(16,),
                evaluation_regions={scenario.key: "deficient_support"})
    run_adaptive_benchmark(c, tmp_path)
    records_path = tmp_path/"records.jsonl"
    original = json.loads(records_path.read_text())
    assert 0 < original["region_metrics"]["inside"]["n_eval"] < 16
    assert run_adaptive_benchmark(c, tmp_path, resume=True)["status"] == "complete"
    summary = (tmp_path/"summary.json").read_text()

    for update, reason in (
        ({"n_eval": True}, "nonnegative integer"),
        ({"n_eval": -1}, "nonnegative integer"),
        ({"n_eval": 1.5}, "nonnegative integer"),
        ({"n_eval": 17}, "sum to 16"),
        ({"n_eval": 10**400}, "sum to 16"),
        ({"n_eval": 0}, "null scores"),
        ({"cate_mse": None}, "finite nonnegative"),
        ({"root_pehe": -1.0}, "finite nonnegative"),
        ({"root_pehe": True}, "finite nonnegative"),
        ({"cate_mse": "overflowing"}, "finite nonnegative"),
        ({"root_pehe": original["region_metrics"]["inside"]["root_pehe"] + 1}, "square root"),
    ):
        tampered = deepcopy(original)
        tampered["region_metrics"]["inside"].update(update)
        records_path.write_text(json.dumps(tampered).replace('"overflowing"', "1e309") + "\n")
        with pytest.raises(ValueError, match=f"region metrics.*{reason}"):
            run_adaptive_benchmark(c, tmp_path, resume=True)

    tampered = deepcopy(original)
    inside = tampered["region_metrics"]["inside"]
    inside["cate_mse"] += 1
    inside["root_pehe"] = math.sqrt(inside["cate_mse"])
    records_path.write_text(json.dumps(tampered) + "\n")
    with pytest.raises(ValueError, match="region metrics.*whole-target MSE"):
        run_adaptive_benchmark(c, tmp_path, resume=True)
    assert (tmp_path/"summary.json").read_text() == summary


def test_region_resume_accepts_explicit_null_scores_for_an_empty_side(tmp_path):
    c = replace(config(), policies=("uniform",), budgets=(16,),
                evaluation_regions={"structural:M0": "deficient_support"})
    run_adaptive_benchmark(c, tmp_path)
    records_path = tmp_path/"records.jsonl"
    row = json.loads(records_path.read_text())
    assert row["region_metrics"]["inside"] == {"n_eval": 0, "cate_mse": None, "root_pehe": None}
    assert run_adaptive_benchmark(c, tmp_path, resume=True)["status"] == "complete"

    del row["region_metrics"]["inside"]["cate_mse"]
    records_path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="region metrics.*require both scores"):
        run_adaptive_benchmark(c, tmp_path, resume=True)
