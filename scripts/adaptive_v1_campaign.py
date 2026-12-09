"""Freeze the public adaptive V1 campaign and bind its installed runtimes."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src/obs_rct_benchmark")
PREFLIGHT_JOB = 961000
CASES = [f"M{i}" for i in range(12)]
SEEDS = list(range(90000, 90064))
POLICIES = ["uniform", "geometry", "abc3", "abc3_subject", "rdesign", "rdesign_zero_offset"]
ESTIMATORS = ["rct_t_ridge", "rct_t_extra_trees", "cornet_raw", "tsr_tabpfn_v25"]
NATIVE_FITS = {
    "uniform": ["abc3_gp", "rdesign_tsr", "rct_selected"],
    "abc3": ["abc3_gp"], "abc3_subject": ["abc3_gp"],
    "rdesign": ["rdesign_tsr"], "rdesign_zero_offset": ["rdesign_tsr"],
}
RESOURCES = {
    "cluster": "GSDS", "partition": "P2", "gpu_model": "RTX3090",
    "gpus_per_task": 1, "cpus_per_task": 4, "memory_gib_per_task": 16,
    "wall_minutes_per_task": 60, "max_concurrent_gpus": 4, "scheduler_requeue": False,
}
THRESHOLDS = {"max_elapsed_seconds_per_task": 3600, "max_rss_kib_per_task": 16_777_216,
              "max_concurrent_gpu_tasks": 4}
RUNTIME_VERSIONS = {"rdesign": "6.0.5", "common_tsr": "10.0.0"}
RECOVERY = {
    "max_additional_attempts": 2,
    "rules": [
        {"id": "retain_terminal", "action": "accept_terminal",
         "text": "Retain validated terminal outputs, including optimizer, coverage and other method failures. Do not rerun them."},
        {"id": "retry_infrastructure", "action": "retry_fresh",
         "text": "When score-free diagnostics and Slurm establish node, driver, CUDA initialization or I/O interruption before an accepted terminal output, preserve the attempt and allow up to two extra attempts in fresh directories. Keep the same task ID, case, seed, source, hardware class, options and resource bounds."},
        {"id": "quarantine_resource", "action": "quarantine",
         "text": "Quarantine allocation out-of-memory and timeout attempts for resource-bound review. Preserve the attempt and its diagnostics."},
        {"id": "hold_unclassified", "action": "hold",
         "text": "Hold every other interruption and exhausted retry for review. Decide from score-free diagnostics and Slurm before inspecting scientific scores."},
    ],
}


def _digest(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise argparse.ArgumentTypeError("expected a lowercase SHA-256 hex digest")
    return value


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _repo_input(path: Path) -> dict:
    return {"path": path.as_posix(), "sha256": sha256((ROOT / path).read_bytes()).hexdigest()}


def _source_sha256() -> str:
    # Same package-file binding used by adaptive_comparison.source_provenance.
    files = {path.name: sha256(path.read_bytes()).hexdigest()
             for path in sorted((ROOT / PACKAGE).glob("*.py"))}
    canonical = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(canonical).hexdigest()


def _freeze(args: argparse.Namespace) -> None:
    if args.manifest.resolve() == args.tasks.resolve():
        raise ValueError("manifest and task table need distinct output files")
    if args.manifest.exists() or args.tasks.exists():
        raise ValueError("manifest and task table must be new files")
    config_bytes = args.config.read_bytes()
    config = tomllib.loads(config_bytes.decode())
    expected = {
        "schema_version": 1, "cases": CASES, "seeds": SEEDS, "budgets": [128, 512],
        "policies": POLICIES, "estimators": ESTIMATORS, "policy_estimators": NATIVE_FITS,
        "n_obs": 2048, "pool_size": 2048, "target_size": 512, "eval_size": 2048,
        "pilot_size": 32, "tune_size": 16, "batch_sizes": {"rdesign": 16, "rdesign_zero_offset": 16},
        "retain_predictions": True, "rdesign_settings": "rdesign_v1_temperature.toml",
    }
    if config.keys() != expected.keys() | {"method_options"} or any(config.get(name) != value for name, value in expected.items()):
        raise ValueError("config differs from the frozen adaptive V1 design")
    if _source_sha256() != args.source_sha256:
        raise ValueError("source SHA-256 differs from the package bytes beside this script")
    settings_path = args.config.parent / config["rdesign_settings"]
    settings_bytes = settings_path.read_bytes()
    settings = tomllib.loads(settings_bytes.decode())
    if (settings.get("upstream_commit") != "4a65a15d4d5a4751bb136ffd9835587ef58e1159"
            or settings.get("temperature") != 1.0 or settings.get("score_transform") != "raw"
            or settings.get("tabpfn_version") != RUNTIME_VERSIONS["rdesign"]):
        raise ValueError("R-Design settings differ from the bound V1 recipe")
    checkpoint = _digest(settings["tabpfn_checkpoint_sha256"])
    if config.get("method_options") != {"tsr_tabpfn_v25": {
        "device": "cuda", "gp_maxiter": 1000, "model_sha256": checkpoint,
    }}:
        raise ValueError("common TSR must use the bound CUDA recipe and checkpoint")

    tasks = [(case, seed) for case in config["cases"] for seed in config["seeds"]]
    task_bytes = "".join(f"{index}\t{case}\t{seed}\n" for index, (case, seed) in enumerate(tasks)).encode()
    seed_bytes = "".join(f"{seed}\n" for seed in config["seeds"]).encode()
    policies, budgets = len(config["policies"]), len(config["budgets"])
    fits = sum(len(config["estimators"]) + len(config["policy_estimators"].get(policy, ()))
               for policy in config["policies"])
    counts = {"tasks": len(tasks), "trajectories": len(tasks) * policies,
              "acquisition_prefixes": len(tasks) * policies * budgets,
              "final_fits": len(tasks) * fits * budgets}
    preflight_counts = {"trajectories": policies, "acquisition_prefixes": policies * budgets,
                        "final_fits": fits * budgets}
    manifest = {
        "schema_version": 1, "campaign": "adaptive_v1", "expected_counts": counts,
        "resources": RESOURCES, "thresholds": THRESHOLDS, "recovery": RECOVERY,
        "inputs": {
            "private_protocol_sha256": args.protocol_sha256, "source_sha256": args.source_sha256,
            "producer_archive_sha256": args.producer_archive_sha256,
            "config": {"path": args.config.name, "relative_to": "config_directory",
                       "sha256": sha256(config_bytes).hexdigest()},
            "rdesign_settings": {"path": settings_path.name, "relative_to": "config_directory",
                                 "sha256": sha256(settings_bytes).hexdigest(), **settings},
            "tabpfn_checkpoint_sha256": checkpoint,
            "campaign_script": _repo_input(Path("scripts/adaptive_v1_campaign.py")),
            "runner": _repo_input(PACKAGE / "adaptive_comparison.py"),
            "analysis": _repo_input(PACKAGE / "adaptive_v1_analysis.py"),
            "seed_derivation": _repo_input(PACKAGE / "runner.py"),
            "tsr_worker": _repo_input(PACKAGE / "_adaptive_tsr_worker.py"),
            "seed_axis": {"first": config["seeds"][0], "last": config["seeds"][-1],
                          "count": len(config["seeds"]), "encoding": "one decimal integer per LF-terminated line",
                          "sha256": sha256(seed_bytes).hexdigest()},
        },
        "task_manifest": {"path": os.path.relpath(args.tasks, args.manifest.parent),
                          "sha256": sha256(task_bytes).hexdigest(), "columns": ["task_id", "case", "seed"],
                          "header": False, "order": "config case, then config seed", "first_task_id": 0,
                          "last_task_id": len(tasks) - 1},
        "preflight": {
            "job_id": args.preflight_job, "fixtures": [
                {"array_task_id": 0, "case": "M0", "seed": 92003},
                {"array_task_id": 1, "case": "M11", "seed": 92004},
            ],
            "required_per_fixture": {key: {"terminal": n, "complete": n} for key, n in preflight_counts.items()},
            "runtime_checks": ["RTX3090", "package runtime receipt", "checkpoint SHA-256", "producer identity"],
        },
        "expected_runtime_versions": {name: {"tabpfn": version} for name, version in RUNTIME_VERSIONS.items()},
    }
    manifest_bytes = _json_bytes(manifest)
    with args.tasks.open("xb") as target:
        target.write(task_bytes)
    try:
        with args.manifest.open("xb") as target:
            target.write(manifest_bytes)
    except OSError:
        args.tasks.unlink()
        raise
    print(json.dumps({"manifest_sha256": sha256(manifest_bytes).hexdigest(),
                      "tasks_sha256": sha256(task_bytes).hexdigest(), "expected_counts": counts}, sort_keys=True))


_RUNTIME_PROBE = """
from hashlib import file_digest, sha256
from importlib.metadata import distribution, distributions
from pathlib import Path
import json
import sys

KEY_FILES = {
    'numpy': {'numpy/__init__.py', 'numpy/linalg/_linalg.py', 'numpy/linalg/linalg.py', 'numpy/random/__init__.py'},
    'scipy': {'scipy/__init__.py', 'scipy/linalg/_basic.py', 'scipy/stats/_distn_infrastructure.py'},
    'scikit-learn': {'sklearn/__init__.py', 'sklearn/gaussian_process/_gpr.py',
                     'sklearn/gaussian_process/kernels.py', 'sklearn/preprocessing/_data.py',
                     'sklearn/ensemble/_forest.py', 'sklearn/linear_model/_ridge.py'},
    'torch': {'torch/__init__.py', 'torch/version.py', 'torch/cuda/__init__.py',
              'torch/nn/functional.py', 'torch/nn/modules/module.py'},
    'tabpfn': {'tabpfn/__init__.py', 'tabpfn/regressor.py', 'tabpfn/inference.py',
               'tabpfn/constants.py', 'tabpfn/model/loading.py', 'tabpfn/model_loading.py'},
    'GPy': {'GPy/__init__.py', 'GPy/core/gp.py', 'GPy/models/gp_coregionalized_regression.py'},
    'paramz': {'paramz/__init__.py', 'paramz/model.py', 'paramz/optimization/optimization.py'},
}

def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()

required = json.loads(sys.argv[1])
# CUDA wheels may live outside the torch distribution.
cuda_wheels = sorted({d.metadata['Name'] for d in distributions()
                      if (d.metadata.get('Name') or '').lower().startswith('nvidia-')})
packages = {}
for package in required + cuda_wheels:
    dist = distribution(package)
    if dist.files is None:
        raise ValueError(f'{package}: no installed file inventory')
    files = {}
    for relative in sorted(dist.files):
        name = relative.as_posix()
        metadata = any(part.endswith(('.dist-info', '.egg-info')) for part in relative.parts)
        if not metadata and name not in KEY_FILES.get(package, ()):
            continue
        actual = dist.locate_file(relative)
        if not actual.is_file():
            raise ValueError(f'{package}: missing installed file {name}')
        files[name] = digest(actual)
    if not any(name.endswith(('/RECORD', '/installed-files.txt')) for name in files):
        raise ValueError(f'{package}: no installed RECORD or installed-files.txt to bind')
    if package in KEY_FILES and not any(name in files for name in KEY_FILES[package]):
        raise ValueError(f'{package}: no key Python file to bind')
    canonical = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    packages[package] = {'version': dist.version, 'files': files, 'sha256': sha256(canonical).hexdigest()}
print(json.dumps({'python': sys.version.split()[0], 'python_sha256': digest(Path(sys.executable)), 'packages': packages}))
"""


def _pin_runtime(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise ValueError("runtime receipt must be a new file")
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    expected = manifest.get("expected_runtime_versions")
    if (manifest.get("campaign") != "adaptive_v1" or manifest.get("schema_version") != 1
            or expected != {name: {"tabpfn": version} for name, version in RUNTIME_VERSIONS.items()}):
        raise ValueError("expected a frozen adaptive V1 manifest")
    common = ["numpy", "scipy", "scikit-learn", "torch", "tabpfn"]
    runtimes = {}
    for name, python, packages in (("rdesign", args.author_python, common + ["GPy", "paramz"]),
                                    ("common_tsr", args.tsr_python, common)):
        result = subprocess.run([str(python.absolute()), "-B", "-c", _RUNTIME_PROBE, json.dumps(packages)],
                                check=True, capture_output=True, text=True)
        identity = json.loads(result.stdout)
        if identity["packages"]["tabpfn"]["version"] != expected[name]["tabpfn"]:
            raise ValueError(f"{name}: installed TabPFN version differs from the frozen recipe")
        runtimes[name] = identity
    contents = _json_bytes({"schema_version": 1, "manifest_sha256": sha256(manifest_bytes).hexdigest(),
                            "coverage": "Python executable, distribution metadata including RECORD, and named Python files",
                            "runtimes": runtimes})
    with args.output.open("xb") as target:
        target.write(contents)
    print(json.dumps({"runtime_receipt_sha256": sha256(contents).hexdigest()}, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="write the immutable campaign manifest and task table")
    freeze.add_argument("--config", type=Path, required=True)
    freeze.add_argument("--protocol-sha256", type=_digest, required=True)
    freeze.add_argument("--source-sha256", type=_digest, required=True)
    freeze.add_argument("--producer-archive-sha256", type=_digest, required=True)
    freeze.add_argument("--preflight-job", type=int, choices=(PREFLIGHT_JOB,), default=PREFLIGHT_JOB)
    freeze.add_argument("--manifest", type=Path, required=True)
    freeze.add_argument("--tasks", type=Path, required=True)
    freeze.set_defaults(action=_freeze)
    runtime = commands.add_parser("pin-runtime", help="hash actual installed files in both V1 Python runtimes")
    runtime.add_argument("--manifest", type=Path, required=True)
    runtime.add_argument("--author-python", type=Path, required=True)
    runtime.add_argument("--tsr-python", type=Path, required=True)
    runtime.add_argument("--output", type=Path, required=True)
    runtime.set_defaults(action=_pin_runtime)
    args = parser.parse_args()
    try:
        args.action(args)
    except subprocess.CalledProcessError as exc:
        parser.error(exc.stderr.strip() or f"runtime probe failed with exit {exc.returncode}")
    except (OSError, ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
