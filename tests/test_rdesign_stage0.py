"""Hand-checked tests for the R-Design Stage-0 scripts (docs/RDESIGN_STAGE0.md).

They need neither the authors' code nor a GPU; the GSDS jobs exercise those.
"""
from __future__ import annotations

import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import analyze_rdesign_stage0 as analysis  # noqa: E402
import rdesign_stage0_replay as replay  # noqa: E402
import rdesign_stage0_run as harness  # noqa: E402
import rdesign_upstream as ru  # noqa: E402
import verify_rdesign_stage0 as checker  # noqa: E402

CONFIG = ROOT / "configs" / "rdesign_stage0.toml"


def test_config_uses_fixture_seeds_and_nested_budgets():
    cfg = harness.load_config(CONFIG)
    assert cfg["_main_seeds"] == list(range(61000, 61064))
    assert cfg["_fallback_seeds"] == list(range(61000, 61032))
    assert cfg["design"]["budgets"] == [32, 64, 128]
    assert [m["id"] for m in cfg["mechanisms"]] == ["M0", "M3", "M7", "PC"]


def test_config_rejects_main_study_seeds(tmp_path):
    text = CONFIG.read_text().replace("main_start = 61000", "main_start = 90000")
    path = tmp_path / "bad.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="fixture seeds"):
        harness.load_config(path)


def test_uniform_order_is_seeded_and_prefix_nested():
    first, again = harness.uniform_order(61000, 2048), harness.uniform_order(61000, 2048)
    assert np.array_equal(first, again)
    assert sorted(first.tolist()) == list(range(2048))
    assert not np.array_equal(first, harness.uniform_order(61001, 2048))


def test_pool_shim_hides_unrevealed_outcomes_and_counts_charges():
    secret = np.arange(6, dtype=np.float32)
    arms = np.array([0, 1, 0, 1, 1, 0])

    def reveal(rows, assigned):
        assert np.array_equal(assigned, arms[rows])
        return secret[rows]

    problem = harness.Problem(
        mechanism="X", seed=1, obs_X=np.zeros((3, 2), np.float32),
        obs_A=np.zeros(3, np.float32), obs_Y=np.zeros(3, np.float32),
        pool_X=np.zeros((6, 2), np.float32), pool_arms=arms, eval_X=np.zeros((2, 2)),
        eval_tau=np.zeros(2), reference_X=np.zeros((2, 2)), reveal=reveal)
    shim = harness.PoolShim(problem)
    assert np.isnan(shim.y0).all() and np.isnan(shim.y1).all() and np.isnan(shim.tau).all()
    assert np.isnan(shim.obs_data["tau"]).all()
    assert shim.get_trial_outcome([4, 1], [1, 1]).tolist() == [4.0, 1.0]
    assert shim.charges == 2


def test_holm_hand_example():
    assert analysis.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert checker.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_paired_rules_for_missing_pairs_and_zero_variance():
    missing = analysis.paired([1.0, 2.0, None], [0.5, 1.0, 1.0], 3)
    assert missing["status"] == "untested" and missing["p_raw"] == 1.0
    flat = analysis.paired([1.0, 2.0, 3.0], [0.5, 1.5, 2.5], 3)
    assert flat["status"] == "unresolved" and flat["p_raw"] == 1.0
    tested = analysis.paired([1.0, 2.0, 4.0], [1.5, 2.0, 3.0], 3)
    diff = np.array([-0.5, 0.0, 1.0])
    t = diff.mean() / (diff.std(ddof=1) / math.sqrt(3))
    assert tested["t"] == pytest.approx(t)


def test_decision_rule():
    rows = [{"family": "primary", "mechanism": "PC", "budget": 64, "label": "better",
             "mean_diff": -0.2, "p_holm": 0.01},
            {"family": "primary", "mechanism": "M0", "budget": 64, "label": "worse",
             "mean_diff": 0.3, "p_holm": 0.001}]
    assert analysis.decide(rows, {"admission": "pass"}, [])["decision"] == "positive_control_found"
    assert analysis.decide(rows, {"admission": "fail"}, [])["decision"] == "admission_failed"
    rows[0]["label"] = "not significant"
    assert analysis.decide(rows, {"admission": "pass"}, [])["decision"] == "no_positive_control"


def test_analyzer_and_checker_agree_on_synthetic_mse():
    cfg = tomllib.loads(CONFIG.read_text())
    rng = np.random.default_rng(3)
    seeds = list(range(8))
    table, mse = {}, {}
    for m in ("M0", "M3", "M7", "PC"):
        for s in seeds:
            obs = float(rng.uniform(0.5, 1.0))
            table[(m, s, "PureObs", None)] = {"status": "ok", "mse": obs}
            mse[(m, s, "PureObs", None)] = obs
            for b in (32, 64, 128):
                for model, shift in (("TSR", -0.1 if m == "PC" else 0.2), ("PureRCT", 0.0)):
                    value = float(1.0 + shift + rng.normal(0, 0.05))
                    table[(m, s, model, b)] = {"status": "ok", "mse": value}
                    mse[(m, s, model, b)] = value
    table[("M3", 2, "PureRCT", 64)] = {"status": "failed"}
    del mse[("M3", 2, "PureRCT", 64)]
    mine = analysis.contrast_rows(cfg, table, seeds)
    theirs = {(r["family"], r["mechanism"], r["budget"]): r
              for r in checker.recompute_contrasts(cfg, mse, seeds)}
    for row in mine:
        other = theirs[(row["family"], row["mechanism"], row["budget"])]
        assert row["label"] == other["label"]
        assert row["p_raw"] == pytest.approx(other["p_raw"], rel=1e-9, abs=1e-15)
        if "p_holm" in row:
            assert row["p_holm"] == pytest.approx(other["p_holm"], rel=1e-9, abs=1e-15)
    labels = {(r["mechanism"], r["budget"]): r["label"] for r in mine if r["family"] == "primary"}
    assert labels[("PC", 64)] == "better" and labels[("M0", 128)] == "worse"
    assert labels[("M3", 64)] == "untested"


def test_oracle_matches_projection_on_known_fixture():
    cov = replay.fixture_covariance()
    mine = replay.oracle_scores(cov, 4, 3, np.arange(4))
    assert np.allclose(mine, checker.oracle_by_projection(cov, 4), rtol=1e-12, atol=1e-14)
    # The fixture's candidate 3 has zero loadings, so neither arm informs any contrast.
    assert mine[3].tolist() == pytest.approx([0.0, 0.0], abs=1e-14)


def test_softmax_batch_reproduces_upstream_expression():
    scores = np.random.default_rng(5).uniform(0, 0.05, size=40).astype(np.float32)
    np.random.seed(11)
    state = np.random.get_state()
    scores_safe = scores - np.max(scores)
    scores_exp = np.exp(scores_safe)
    p = scores_exp / scores_exp.sum()
    expected = np.random.choice(range(len(p)), replace=False, p=p, size=16)
    chosen, probabilities = replay.softmax_batch(scores, 16, state)
    assert np.array_equal(chosen, expected) and np.array_equal(probabilities, p)


def test_lcm_kernel_matches_elementwise_definition():
    rng = np.random.default_rng(2)
    X, o = rng.normal(size=(5, 3)), np.array([0, 1, 1, 0, 1])
    kernels = [{"variance": 1.3, "lengthscale": np.array([0.5, 1.0, 2.0]),
                "B": np.array([[1.0, 0.3], [0.3, 0.8]])},
               {"variance": 0.4, "lengthscale": np.array([3.0, 0.7, 1.1]),
                "B": np.array([[0.2, -0.1], [-0.1, 0.5]])}]
    K = replay.lcm_kernel(X, o, X, o, kernels)
    for i in range(5):
        for j in range(5):
            value = sum(k["variance"] * math.exp(-0.5 * float(np.sum(((X[i] - X[j])
                        / k["lengthscale"]) ** 2))) * k["B"][o[i], o[j]] for k in kernels)
            assert K[i, j] == pytest.approx(value, rel=1e-12)


def test_posterior_covariance_conditions_on_training_inputs():
    rng = np.random.default_rng(4)
    parts = {"X": rng.normal(size=(6, 2)), "o": np.array([0, 0, 1, 1, 0, 1]),
             "kernels": [{"variance": 1.0, "lengthscale": np.array([1.0, 1.0]),
                          "B": np.array([[1.0, 0.5], [0.5, 1.0]])}],
             "noise": np.array([0.1, 0.2])}
    test_X, test_o = rng.normal(size=(3, 2)), np.array([0, 1, 1])
    cov = replay.posterior_covariance(parts, test_X, test_o)
    joint_X = np.vstack([parts["X"], test_X])
    joint_o = np.concatenate([parts["o"], test_o])
    prior = replay.lcm_kernel(joint_X, joint_o, joint_X, joint_o, parts["kernels"])
    prior += np.diag(parts["noise"][joint_o])
    prior[:6, :6] += replay.GPY_JITTER * np.eye(6)  # GPy's jitter on the training diagonal
    # Gaussian conditioning through the precision matrix of the joint prior.
    precision = np.linalg.inv(prior)
    expected = np.linalg.inv(precision[6:, 6:])
    assert np.allclose(cov, expected, rtol=1e-9, atol=1e-12)


def test_infrastructure_faults_are_rerun_not_scored():
    for exc in (MemoryError(), OSError("disk quota"), harness.InfrastructureError("x"),
                RuntimeError("CUDA error: an illegal memory access was encountered"),
                RuntimeError("cuBLAS status not initialized")):
        assert harness.is_infrastructure(exc), exc
    for exc in (ValueError("bad shape"), np.linalg.LinAlgError("not positive definite")):
        assert not harness.is_infrastructure(exc), exc
    record = {"status": "ok"}
    harness.method_failure(record, np.linalg.LinAlgError("not positive definite"))
    assert record["status"] == "failed" and record["error"]["type"] == "LinAlgError"
    with pytest.raises(harness.InfrastructureError):
        harness.method_failure({"status": "ok"}, MemoryError())


def smoke_unit(mechanism, seconds, fit_status="ok", finite=True):
    return {"schema": harness.UNIT_SCHEMA, "mechanism": mechanism, "seed": 61999, "smoke": True,
            "status": "complete", "timing": {"unit_seconds": seconds},
            "fits": [{"model": "TSR", "budget": 32, "status": fit_status}],
            "diagnostics": {"pehe_crosscheck": [{"model": "TSR", "budget": 32,
                                                 "finite": finite}]}}


def test_smoke_gate_incomplete_blocked_and_decided(tmp_path):
    cfg = harness.load_config(CONFIG)
    out = tmp_path / "out"
    harness.write_unit(out / "smoke", smoke_unit("M0", 100.0), {})
    assert harness.decide_seeds(cfg, out / "smoke") == {
        "status": "incomplete", "missing_smoke_units": ["M3", "M7", "PC"]}
    for m in ("M3", "M7"):
        harness.write_unit(out / "smoke", smoke_unit(m, 100.0), {})
    harness.write_unit(out / "smoke", smoke_unit("PC", 100.0, finite=False), {})
    argv = ["decide-seeds", "--config", str(CONFIG), "--output", str(out)]
    assert harness.main(argv) == 1
    blocked = (out / "smoke" / "gate_blocked.json").read_text()
    assert "PC:pehe_crosscheck:TSR@32" in blocked
    assert not (out / "seed_decision.json").exists()
    # Every fit succeeded but the mean exceeds 900 s: the fallback seeds.
    harness.write_unit(out / "smoke", smoke_unit("PC", 3700.0), {})  # mean 1000 s
    assert harness.main(argv) == 0
    decision = json.loads((out / "seed_decision.json").read_text())
    assert decision["status"] == "decided" and decision["seeds"] == cfg["_fallback_seeds"]
    with pytest.raises(SystemExit):
        harness.main(argv)


def test_jsonable_maps_non_finite_values_to_none():
    value = {"a": float("inf"), "b": np.float32("nan"), "d": np.array([1.0, -np.inf]),
             "c": [np.float64(1.5), np.int64(2), np.bool_(True)]}
    converted = ru.jsonable(value)
    assert converted == {"a": None, "b": None, "d": [1.0, None], "c": [1.5, 2, True]}
    json.dumps(converted, allow_nan=False)


def fake_round(seed, temperature, batch, mode, n=40, i=3):
    """A source round, the adapter's identical recomputation and the source's batch."""
    rng = np.random.default_rng(seed)
    raw = [rng.uniform(0, 0.05, n), rng.uniform(0, 0.05, n)]
    raw[1][4] = raw[0][4]  # an exact arm tie
    scores, t_rec = replay.transformed(raw, temperature)
    candidate_rows = np.sort(rng.choice(1000, n, replace=False))
    np.random.seed(seed)
    state = np.random.get_state()
    if mode == "topk":
        positions = np.argsort(scores)[-batch:]
    else:
        positions, _ = replay.softmax_batch(scores, batch, state)
    entry = {"round": i, "temperature": temperature, "candidate_rows": candidate_rows,
             "scores": scores, "t_rec": t_rec, "raw": raw, "rng_state": state,
             "n_reference": 100}
    adapted = {"rows": candidate_rows.copy(), "raw": [r.copy() for r in raw],
               "scores": replay.transformed(raw, 1.0)[0]}
    acquired = {"positions": positions, "rows": candidate_rows[positions],
                "arms": t_rec[positions].astype(np.int64)}
    return entry, adapted, acquired


@pytest.mark.parametrize("temperature,batch,mode", [(1.0, 5, "topk"), (1.0, 16, "softmax"),
                                                     (0.5, 16, "softmax")])
def test_checker_re_derives_every_replay_round_field(temperature, batch, mode):
    entry, adapted, acquired = fake_round(17, temperature, batch, mode)
    row, arrays = replay.round_record(entry, adapted, acquired, batch=batch, mode=mode)
    mine = checker.replay_round(arrays, "round3", temperature, batch, mode)
    assert row["pass"] and row["arm_ties"] >= 1 and mine["adapter_arrays_consistent"]
    assert {k: row[k] for k in checker.ROUND_FIELDS} == {k: mine[k] for k in checker.ROUND_FIELDS}
    # A per-arm difference beyond 1e-12 fails both, with the same recorded values.
    adapted["raw"][1][7] += 1e-9
    row, arrays = replay.round_record(entry, adapted, acquired, batch=batch, mode=mode)
    mine = checker.replay_round(arrays, "round3", temperature, batch, mode)
    assert not row["pass"] and not mine["pass"]
    assert {k: row[k] for k in checker.ROUND_FIELDS} == {k: mine[k] for k in checker.ROUND_FIELDS}


def test_checker_and_replay_share_constants_streams_and_fixture():
    assert (checker.SCORE_ATOL, checker.ORACLE_RTOL, checker.EPS) == (
        replay.SCORE_ATOL, replay.ORACLE_RTOL, replay.EPS)
    assert tuple(checker.D2_ROUNDS) == replay.D2_ROUNDS and checker.KEY == harness.STAGE0_KEY
    assert (checker.STREAM_D2, checker.STREAM_D3) == (
        replay.STREAM_D2_POSITIONS, replay.STREAM_D3_POSITIONS)
    assert np.array_equal(checker.fixture_covariance(), replay.fixture_covariance())
    scores = np.random.default_rng(1).uniform(size=300).astype(np.float32)
    for top, extra in ((10, 20), (16, 48)):
        assert np.array_equal(
            replay.check_positions(scores, harness.stream(61500, 9), top, extra),
            checker.checked_positions(scores, checker.generator(61500, 9), top, extra))
    raw = [np.array([0.01, 0.02, 0.0]), np.array([0.02, 0.01, 0.0])]
    for temperature in (1.0, 0.5):
        theirs, mine = replay.transformed(raw, temperature), checker.transform(raw, temperature)
        assert np.array_equal(theirs[0], mine[0]) and np.array_equal(theirs[1] == 1, mine[1])


def test_projection_oracle_matches_replay_oracle_on_a_random_block():
    rng = np.random.default_rng(8)
    n_cand, n_ref = 5, 7
    loadings = rng.normal(size=(2 * (n_cand + n_ref), 4))
    cov = loadings @ loadings.T + np.diag(rng.uniform(0.2, 1.0, 2 * (n_cand + n_ref)))
    assert np.allclose(replay.oracle_scores(cov, n_cand, n_ref, np.arange(n_cand)),
                       checker.oracle_by_projection(cov, n_cand), rtol=1e-12, atol=1e-14)


def test_checker_regenerates_the_harness_problem():
    cfg = harness.load_config(CONFIG)
    m3 = next(m for m in cfg["mechanisms"] if m["id"] == "M3")
    problem = harness.structural_problem(m3, cfg["design"], 61500)
    truth = checker.regenerate(cfg, m3, 61500)
    assert np.array_equal(truth["order"], harness.uniform_order(61500, 2048))
    assert np.array_equal(truth["arms"], problem.pool_arms)
    assert np.array_equal(truth["eval_tau"], problem.eval_tau)
    assert truth["obs_sha256"] == harness.array_sha256(problem.obs_X, problem.obs_A, problem.obs_Y)
    assert truth["pool_X_sha256"] == harness.array_sha256(problem.pool_X)
    assert checker.digest(truth["eval_X"]) == harness.array_sha256(problem.eval_X)
    assert checker.digest(truth["reference_X"]) == harness.array_sha256(problem.reference_X)
    pc = next(m for m in cfg["mechanisms"] if m["id"] == "PC")
    truth = checker.regenerate(cfg, pc, 61500)
    assert np.array_equal(truth["arms"], (harness.stream(61500, harness.STREAM_PC_ARMS)
                                          .random(2048) < 0.5).astype(np.int64))
    assert np.array_equal(truth["eval_X"], harness.stream(61500, harness.STREAM_PC_EVAL)
                          .uniform(-2.0, 2.0, size=(2048, 6)))
    assert np.array_equal(truth["reference_X"], harness.stream(61500, harness.STREAM_PC_REFERENCE)
                          .uniform(-2.0, 2.0, size=(512, 6)))
