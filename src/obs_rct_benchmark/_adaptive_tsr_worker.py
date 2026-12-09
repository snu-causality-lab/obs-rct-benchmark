"""Run the common TSR recipe in its pinned environment on the paid fit inputs."""

from __future__ import annotations

from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .data import SourceSample, TrainingView
from .methods import MethodUnavailableError, make_method
from .runner import environment_provenance, source_provenance
from .tsr import (
    RELEASE_TABPFN_VERSION, TABPFN_RELEASES, WEIGHTS_DIR_ENV, _file_sha256, tsr_provenance,
)


NAME = "tsr_tabpfn_v25"


def _identity() -> dict:
    provenance = tsr_provenance()
    if provenance["tabpfn_version"] != RELEASE_TABPFN_VERSION:
        raise MethodUnavailableError(f"{NAME} requires tabpfn=={RELEASE_TABPFN_VERSION}")
    from tabpfn.constants import ModelVersion
    import torch

    release, filename = TABPFN_RELEASES["v2.5"]
    ModelVersion(release)
    directory = os.environ.get(WEIGHTS_DIR_ENV)
    if not directory or not (Path(directory) / filename).is_file():
        raise MethodUnavailableError(f"{WEIGHTS_DIR_ENV} must contain {filename}")
    torch.ones(1, device="cuda").item()
    return {
        **provenance, "execution": "separate_interpreter",
        "source_sha256": source_provenance()["aggregate_sha256"],
        "environment": environment_provenance(),
        "device": torch.cuda.get_device_name(0),
        "checkpoint_sha256": _file_sha256(Path(directory) / filename),
    }


class TSRWorker:
    """One child per run; preserve Stage 1 caching within the common estimator."""

    def __init__(self, python: Path, *, model_sha256: str):
        self.python = python
        self.model_sha256 = model_sha256
        self.process = None

    def _receive(self) -> dict:
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError("common TSR worker closed its response stream")
        data = json.loads(response)
        if "error" in data:
            raise RuntimeError(data["error"])
        return data

    def __enter__(self):
        self.process = subprocess.Popen(
            [str(self.python.absolute()), "-u", "-m", __name__],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
        )
        try:
            self.provenance = self._receive()["identity"]
            if self.provenance["source_sha256"] != source_provenance()["aggregate_sha256"]:
                raise ValueError("common TSR worker loaded a different benchmark source tree")
            if self.provenance["checkpoint_sha256"] != self.model_sha256:
                raise ValueError("common TSR worker loaded a different TabPFN checkpoint")
        except BaseException:
            self.__exit__()
            raise
        return self

    def fit_predict(self, training: TrainingView, eval_X, *, seed: int, options: dict):
        samples = []
        for s in (training.obs_train, training.rct_train, training.rct_tune):
            samples.append({
                "X": s.X.tolist(), "T": s.T.tolist(), "Y": s.Y.tolist(),
                "source": s.source, "role": s.role, "policy_assigned": s.policy_assigned,
                "known_propensity": None if s.known_propensity is None else s.known_propensity.tolist(),
            })
        payload = {"samples": samples, "eval_X": eval_X.tolist(), "seed": seed, "options": options}
        print(json.dumps(payload, allow_nan=False), file=self.process.stdin, flush=True)
        return np.asarray(self._receive()["prediction"], dtype=float)

    def __exit__(self, *_):
        if self.process is not None:
            self.process.stdin.close()
            self.process.stdout.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def _fit(payload: dict) -> list[float]:
    training = TrainingView(*(SourceSample(**sample) for sample in payload["samples"]))
    estimator = make_method(NAME, **payload["options"])
    return estimator.fit_predict(
        training, np.asarray(payload["eval_X"], dtype=float), seed=payload["seed"],
    ).tolist()


def main() -> None:
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            response = {"identity": _identity()}
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=output, flush=True)
            raise SystemExit(1) from exc
        print(json.dumps(response, allow_nan=False), file=output, flush=True)
        for line in sys.stdin:
            try:
                response = json.dumps({"prediction": _fit(json.loads(line))}, allow_nan=False)
            except Exception as exc:
                response = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            print(response, file=output, flush=True)


if __name__ == "__main__":
    main()
