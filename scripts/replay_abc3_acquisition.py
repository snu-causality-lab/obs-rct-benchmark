"""Compare ABC3 acquisition and final predictions against the pinned authors' code.

Run in an environment with this package, scikit-learn, SciPy, PyTorch and CUDA:

    python -B scripts/replay_abc3_acquisition.py /path/to/ActiveBayesianCausal
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from obs_rct_benchmark.gp_recruitment import GPRecruitment, abc3_gp_predict
from obs_rct_benchmark.joint_recruitment import JointRecruitmentSession


UPSTREAM_REVISION = "b5476d3e93bbafec42c928067d05b60ae59f7a8d"
AGENT_SHA256 = "3708c60f73cd2b130de196d62670ffddc44807b9ee98a2a1d8e919f53e44a012"
ATOL = 1e-10
RTOL = 1e-8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_checkout", type=Path)
    args = parser.parse_args()
    path = args.upstream_checkout / "src" / "agent.py"
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != AGENT_SHA256:
        parser.error(f"expected src/agent.py from ABC3 revision {UPSTREAM_REVISION}")

    import sklearn
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    import torch

    if not torch.cuda.is_available():
        parser.error("the pinned authors' score requires CUDA")
    spec = importlib.util.spec_from_file_location("abc3_author_reference", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load pinned ABC3 code from {path}")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)

    fixtures = {
        "distinct_scores": np.array([[-3.0, 0.0], [0.0, 20.0], [1.0, 30.0],
                                     [2.0, 10.0], [5.0, 5.0], [1.0, 50.0], [-10.0, 1.0]]),
        "exact_ties": np.ones((6, 2)),
    }
    evaluation = np.array([[-1.0, 3.0], [0.5, 24.0], [7.0, -10.0]])
    records = []
    for label, pool in fixtures.items():
        author = upstream.ABC3Agent(pool, evaluation, ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1.0), RBF(1.0))
        row_number = np.arange(len(pool), dtype=float)
        outcomes = np.column_stack((1.5 + row_number**2 / 3, 5 - row_number / 5 + row_number % 2))
        session = JointRecruitmentSession(pool, outcomes, budget=5)
        histories = ([0, 1, 2, 3], [0, 1, 1, 0])
        training = session.reveal(*histories)
        for row, arm in zip(*histories):
            author.update(arm, pool[row], outcomes[row, arm], row)

        view = session.view()
        policy = GPRecruitment("abc3")
        expected = author.compute_variance_reduction()
        actual = policy._scores(view, view.available_indices)
        np.testing.assert_array_equal(view.available_indices, author.unseen)
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL, err_msg=label)
        candidate, arm = author.pick_subject()
        ids, arms = policy.select(view, 1, seed=12)
        np.testing.assert_array_equal(ids, [candidate], err_msg=label)
        np.testing.assert_array_equal(arms, [arm], err_msg=label)
        record = {"fixture": label, "candidate": int(candidate), "arm": int(arm),
                  "max_absolute_score_error": float(np.max(np.abs(actual - expected)))}
        if label == "distinct_scores":
            author.fit()
            expected_prediction, _ = author.cate_credible_interval()
            actual_prediction = abc3_gp_predict(training, pool, evaluation)
            np.testing.assert_allclose(actual_prediction, expected_prediction, atol=ATOL, rtol=RTOL)
            record["max_absolute_prediction_error"] = float(np.max(np.abs(actual_prediction - expected_prediction)))
        records.append(record)

    print(json.dumps({"upstream_revision": UPSTREAM_REVISION, "agent_sha256": AGENT_SHA256,
                      "python": sys.version.split()[0], "numpy": np.__version__,
                      "sklearn": sklearn.__version__, "torch": torch.__version__,
                      "cuda_device": torch.cuda.get_device_name(), "fixtures": records}, indent=2))


if __name__ == "__main__":
    main()
