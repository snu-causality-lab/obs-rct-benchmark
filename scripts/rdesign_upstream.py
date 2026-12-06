"""Load the pinned official R-Design source for the Stage-0 preflight.

The authors' code (Gao et al., https://github.com/ErdunGAO/R-Design, commit
``4a65a15``) stays in a separate checkout outside this package. This module
checks the archived files by SHA-256 and loads only the definitions Stage 0
calls. Model classes are compiled from their own source text, so learners the
study never uses (BART, BCF, CEVAE, CMDE, deep-kernel GP) are not imported.
See docs/RDESIGN_STAGE0.md.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import random
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

COMMIT = "4a65a15d4d5a4751bb136ffd9835587ef58e1159"
TAR_SHA256 = "3109eca1892bc3b62dfc6cd3351b44fe26e59a2c5aae7c8c00adef1fba78673a"
SOURCE_SHA256 = {
    "run_example.sh": "6f564a3ba2cadb6dca17d47fb9c2b31b4241e0808865e10080d24973e8253fdc",
    "src/application/main.py": "fc989fe8635c24647e0b575807781b4bab08c498971ba1632ecbf357bac70a94",
    "src/application/workflows/active_learning.py": "a062998c913731e55228286a1390f2781569ac815dc9db4777bca7a3edc0968c",
    "src/application/workflows/utils.py": "fcc65d2de92f4579f666d4aa0db8356f5ad82de4124e2912d8ee08ce4ffe7eb6",
    "src/library/acquisitions.py": "791f5213c8af07c5e3c0e2af14e9dc793b40a0617d58b6a2c65f2588b529dab9",
    "src/library/datasets/CausalICM.py": "21ff53be714522407520134cc09434f46a8bc68d5b51e041c92dd08e28498ab4",
    "src/library/datasets/active_learning.py": "9a15348c56f40a3a1a80598a9eb611b1b825efc91233d3eedc92175257be8145",
    "src/library/models/pureobs.py": "e18b12523c5e2449ff9633024abfbdd9321b71ba8b3d4791593c18cb93afedec",
    "src/library/models/purerct.py": "ba9e89f5e83c027037843371096db4dba9bf3c70015142fe981360df321d3729",
    "src/library/models/tsr.py": "6ca4a7e133fd4cda2805aef14d50c11703090dfa34145f832ea88b8b7ecaf316",
    "src/library/modules/cmgp.py": "8db75d2e28905e703a4379b24bb3e220fded8a27034c1dd47ed611758390c159",
    "src/library/modules/pfn.py": "126736691c7b8ec6526da974a0694b7da2f9a0cb7fdb708de8ce444699a84249",
    "src/library/utils.py": "9c6870f43d2755951ef6558c931ac92082908f78b8132866ab96f2c145d7ef01",
}  # 13 files: 11 are loaded; run_example.sh and main.py are pinned as the example's reference
CHECKPOINT_NAME = "tabpfn-v2.5-regressor-v2.5_default.ckpt"
CHECKPOINT_SHA256 = "6e0308b7e5f3a8325b798b96d986b2b282c3608b1cda6e2991425a2a261d40b8"
PACKAGES = (
    "numpy", "scipy", "pandas", "scikit-learn", "torch", "GPy", "paramz", "gpytorch",
    "linear-operator", "tabpfn", "tabpfn-common-utils", "huggingface-hub", "PyYAML",
    "matplotlib",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source(root: Path, tar: Path | None = None) -> dict:
    """Check every loaded upstream file, and the archive when given."""
    root = Path(root).resolve()
    found = {rel: sha256_file(root / rel) for rel in SOURCE_SHA256}
    wrong = sorted(rel for rel, value in found.items() if value != SOURCE_SHA256[rel])
    if wrong:
        raise ValueError(f"upstream files differ from commit {COMMIT}: {wrong}")
    identity = {"commit": COMMIT, "files": found}
    if tar is not None:
        tar_sha = sha256_file(tar)
        if tar_sha != TAR_SHA256:
            raise ValueError(f"upstream archive SHA-256 {tar_sha} != {TAR_SHA256}")
        with Path(tar).open("rb") as handle:
            commit = subprocess.run(
                ["git", "get-tar-commit-id"], stdin=handle, capture_output=True,
                text=True, check=True,
            ).stdout.strip()
        if commit != COMMIT:
            raise ValueError(f"upstream archive carries commit {commit}")
        identity["tar_sha256"] = tar_sha
    return identity


def load_definitions(source: Path, names, bindings: dict) -> dict:
    """Compile the named top-level classes or functions from one source file."""
    tree = ast.parse(Path(source).read_bytes(), filename=str(source))
    selected = [node for node in tree.body
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if sorted(node.name for node in selected) != sorted(names):
        raise ValueError(f"requested definitions absent from {source}: {names}")
    scope = {"__name__": f"rdesign_upstream.{Path(source).stem}", **bindings}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), scope)
    return {name: scope[name] for name in names}


def _require_inside(path: str, root: Path) -> None:
    if not Path(path).resolve().is_relative_to(root):
        raise ImportError(f"{path} was not loaded from the pinned upstream at {root}")


def load_upstream(root: Path) -> SimpleNamespace:
    """Return the upstream definitions Stage 0 uses, bound to their real dependencies."""
    import numpy as np
    import scipy.stats  # noqa: F401  (active_learner uses scipy.stats)
    import torch
    from torch.utils import data as torch_data

    root = Path(root).resolve()
    verify_source(root)
    lib = root / "src/library"
    flow = root / "src/application/workflows"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    acquisitions = importlib.import_module("src.library.acquisitions")
    _require_inside(acquisitions.__file__, root)

    cmgp_scope = runpy.run_path(str(lib / "modules/cmgp.py"))
    pfn_scope = runpy.run_path(str(lib / "modules/pfn.py"))
    if pfn_scope.get("TabPFNRegressor") is None:
        raise ImportError("tabpfn is not importable; upstream PFN would fail later")
    CMGP, PFN = cmgp_scope["CMGP"], pfn_scope["PFN"]
    roots = {"np": np, "torch": torch, "json": json, "torch_data": torch_data,
             "CMGP": CMGP, "PFN": PFN}
    TSR = load_definitions(lib / "models/tsr.py", ["TSR"], roots)["TSR"]
    rct = load_definitions(lib / "models/purerct.py", ["RCTRegressor", "PureRCT"],
                           {**roots, "Path": Path})
    PureObs = load_definitions(lib / "models/pureobs.py", ["PureObs"], roots)["PureObs"]
    icm = runpy.run_path(str(lib / "datasets/CausalICM.py"))
    active = runpy.run_path(str(lib / "datasets/active_learning.py"))
    models = SimpleNamespace(TSR=TSR, PureRCT=rct["PureRCT"], PureObs=PureObs)
    helpers = load_definitions(
        flow / "utils.py",
        ["set_seed", "directory", "train_pureobs", "train_purerct", "train_tsr",
         "predict_purerct", "predict_tsr"],
        {"np": np, "torch": torch, "Path": Path, "models": models, "os": os,
         "random": random},
    )
    return SimpleNamespace(
        root=root, acquisitions=acquisitions, CMGP=CMGP, PFN=PFN, TSR=TSR,
        RCTRegressor=rct["RCTRegressor"], PureRCT=rct["PureRCT"], PureObs=PureObs,
        CausalICMSim=icm["CausalICMSim"], compute_tau_general=icm["_compute_tau_general"],
        ActiveLearningDataset=active["ActiveLearningDataset"], models=models, **helpers,
    )


def load_active_learner(up: SimpleNamespace, utils, datasets, acquisitions):
    """Compile the authors' active-learning loop against the given namespaces."""
    import numpy as np
    import scipy
    import scipy.stats  # noqa: F401

    flow = up.root / "src/application/workflows"
    return load_definitions(
        flow / "active_learning.py", ["active_learner"],
        {"np": np, "json": json, "scipy": scipy, "shutil": shutil, "utils": utils,
         "datasets": datasets, "acquisitions": acquisitions, "time": time},
    )["active_learner"]


def package_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    found = {"python": sys.version.split()[0]}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def device_record() -> dict:
    import torch

    record = {"cuda_available": bool(torch.cuda.is_available()),
              "torch_cuda": torch.version.cuda}
    if record["cuda_available"]:
        record["device_name"] = torch.cuda.get_device_name(0)
        record["device_count"] = torch.cuda.device_count()
    return record


def verify_tabpfn_cache() -> dict:
    """Check that TabPFN can only load the pinned TabPFN-2.5 regressor, offline."""
    for name, value in (("HF_HUB_OFFLINE", "1"), ("TABPFN_DISABLE_TELEMETRY", "1")):
        if os.environ.get(name) != value:
            raise RuntimeError(f"{name} must be {value!r} for Stage 0")
    if not os.environ.get("TABPFN_STATE_DIR"):
        raise RuntimeError("TABPFN_STATE_DIR must point into the run directory")
    cache = os.environ.get("TABPFN_MODEL_CACHE_DIR")
    if not cache:
        raise RuntimeError("TABPFN_MODEL_CACHE_DIR is not set")
    cache_dir = Path(cache).resolve()
    checkpoint = cache_dir / CHECKPOINT_NAME
    digest = sha256_file(checkpoint)
    if digest != CHECKPOINT_SHA256:
        raise RuntimeError(f"{checkpoint} SHA-256 {digest} != {CHECKPOINT_SHA256}")
    others = sorted(p.name for p in cache_dir.iterdir() if p.name != CHECKPOINT_NAME)
    if any(name.endswith(".ckpt") for name in others):
        raise RuntimeError(f"unexpected checkpoints in {cache_dir}: {others}")
    from tabpfn.model_loading import get_cache_dir

    if Path(get_cache_dir()).resolve() != cache_dir:
        raise RuntimeError("tabpfn resolves a different model cache directory")
    return {"checkpoint": CHECKPOINT_NAME, "sha256": digest, "other_files": others}


def jsonable(value):
    """Convert numpy scalars and arrays inside records to JSON values.

    Non-finite floats (NaN or +-inf, Python or numpy) become None, so a record
    can always be written with allow_nan=False.
    """
    import math

    import numpy as np

    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value
