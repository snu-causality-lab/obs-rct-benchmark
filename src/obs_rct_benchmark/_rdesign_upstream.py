"""Bind the R-Design definitions used in the benchmark to checked upstream bytes."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
from threading import RLock
from types import SimpleNamespace

import numpy as np


# Same upstream commit, source identities and checkpoint as the Stage 0 replay.
COMMIT = "4a65a15d4d5a4751bb136ffd9835587ef58e1159"
SOURCE_SHA256 = {
    "src/library/acquisitions.py": "791f5213c8af07c5e3c0e2af14e9dc793b40a0617d58b6a2c65f2588b529dab9",
    "src/library/models/tsr.py": "6ca4a7e133fd4cda2805aef14d50c11703090dfa34145f832ea88b8b7ecaf316",
    "src/library/modules/cmgp.py": "8db75d2e28905e703a4379b24bb3e220fded8a27034c1dd47ed611758390c159",
    "src/library/modules/pfn.py": "126736691c7b8ec6526da974a0694b7da2f9a0cb7fdb708de8ce444699a84249",
    "src/library/utils.py": "9c6870f43d2755951ef6558c931ac92082908f78b8132866ab96f2c145d7ef01",
}
TABPFN_VERSION = "6.0.5"
CHECKPOINT_NAME = "tabpfn-v2.5-regressor-v2.5_default.ckpt"
CHECKPOINT_SHA256 = "6e0308b7e5f3a8325b798b96d986b2b282c3608b1cda6e2991425a2a261d40b8"
_RNG_LOCK = RLock()


def _checked_sources(root: Path) -> dict[str, bytes]:
    sources = {}
    for name, expected in SOURCE_SHA256.items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"R-Design source escapes its pinned checkout: {name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"R-Design source differs from {COMMIT}: {name}")
        sources[name] = data
    return sources


def source_identity(root: str | Path) -> dict:
    _checked_sources(Path(root).resolve())
    return {"commit": COMMIT, "files": dict(SOURCE_SHA256)}


def _definitions(source: bytes, name: str, names: tuple[str, ...], **bindings):
    """Load selected author definitions without unrelated eager imports."""
    tree = ast.parse(source, filename=name)
    selected = [node for node in tree.body
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise ValueError(f"R-Design definitions absent from {name}")
    scope = {"__name__": f"rdesign_upstream.{Path(name).stem}", "__file__": name, **bindings}
    exec(compile(ast.Module(body=selected, type_ignores=[]), name, "exec"), scope)
    return {key: scope[key] for key in names}


def _load_score(root: Path, sources: dict[str, bytes]):
    from scipy.linalg import LinAlgError, cho_factor, cho_solve

    utils = "src/library/utils.py"
    cholesky = _definitions(sources[utils], str(root / utils),
                            ("stable_logdet", "stable_cho_factor"), np=np,
                            LinAlgError=LinAlgError, cho_factor=cho_factor)
    scores = "src/library/acquisitions.py"
    return _definitions(sources[scores], str(root / scores),
                        ("causal_epig_tau_close_form", "repig_tau"),
                        np=np, _eps=1e-7, cho_solve=cho_solve, **cholesky)["repig_tau"]


@lru_cache(maxsize=2)
def load_upstream(root: Path):
    sources = _checked_sources(root)
    import torch

    gp = "src/library/modules/cmgp.py"
    scope = {"__name__": "rdesign_upstream.cmgp", "__file__": str(root / gp)}
    exec(compile(sources[gp], scope["__file__"], "exec"), scope)
    cmgp = scope["CMGP"]
    tsr = "src/library/models/tsr.py"
    model = _definitions(sources[tsr], str(root / tsr), ("TSR",),
                         np=np, CMGP=cmgp, json=json)["TSR"]
    return SimpleNamespace(CMGP=cmgp, TSR=model, repig_tau=_load_score(root, sources), torch=torch)


@lru_cache(maxsize=2)
def load_pfn(root: Path):
    sources = _checked_sources(root)
    import torch
    from tabpfn import TabPFNRegressor

    pfn = "src/library/modules/pfn.py"
    return _definitions(sources[pfn], str(root / pfn), ("PFN",),
                        np=np, torch=torch, TabPFNRegressor=TabPFNRegressor)["PFN"]


@lru_cache(maxsize=4)
def _checkpoint_digest(path: Path, _stat_key: tuple[int, ...]) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tabpfn_identity() -> dict:
    for name, value in (("HF_HUB_OFFLINE", "1"), ("TABPFN_DISABLE_TELEMETRY", "1")):
        if os.environ.get(name) != value:
            raise RuntimeError(f"R-Design requires {name}={value}")
    if not os.environ.get("TABPFN_STATE_DIR") or not os.environ.get("TABPFN_MODEL_CACHE_DIR"):
        raise RuntimeError("R-Design needs run-local TABPFN_STATE_DIR and TABPFN_MODEL_CACHE_DIR")
    if version("tabpfn") != TABPFN_VERSION:
        raise RuntimeError(f"R-Design requires tabpfn=={TABPFN_VERSION}")
    cache = Path(os.environ["TABPFN_MODEL_CACHE_DIR"]).resolve()
    checkpoint = cache / CHECKPOINT_NAME
    if sorted(path.name for path in cache.glob("*.ckpt")) != [CHECKPOINT_NAME]:
        raise RuntimeError(f"R-Design cache must contain only the pinned {CHECKPOINT_NAME} checkpoint")
    stat = checkpoint.stat()
    stat_key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if _checkpoint_digest(checkpoint, stat_key) != CHECKPOINT_SHA256:
        raise RuntimeError("R-Design TabPFN checkpoint SHA-256 differs from the Stage 0 pin")

    import torch
    from tabpfn.model_loading import get_cache_dir

    if Path(get_cache_dir()).resolve() != cache:
        raise RuntimeError("TabPFN resolves a different model cache directory")
    if not torch.cuda.is_available():
        raise RuntimeError("R-Design's pinned TabPFN acquisition requires a working CUDA device")
    return {"tabpfn": TABPFN_VERSION, "device": "cuda", "checkpoint": CHECKPOINT_NAME,
            "checkpoint_sha256": CHECKPOINT_SHA256}


@contextmanager
def native_random_state(torch, seed: int, *, cuda: bool = False):
    """Seed author code using legacy global RNGs and restore caller streams."""
    devices = [torch.cuda.current_device()] if cuda else []
    with _RNG_LOCK, torch.random.fork_rng(devices=devices):
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(seed)
            random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if cuda:
                torch.cuda.manual_seed(seed)
            yield
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
