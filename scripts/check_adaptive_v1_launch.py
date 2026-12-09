"""Check development receipts and publish only authenticated terminal shards."""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path

from obs_rct_benchmark.adaptive_comparison import load_config
from obs_rct_benchmark.runner import _write_json, source_provenance


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/adaptive_comparison_v1.toml"
SETTINGS = ROOT / "configs/rdesign_v1_temperature.toml"
PREFLIGHT = (("M0", 92003), ("M11", 92004))
DEVICE = "NVIDIA GeForce RTX 3090"

# A fitted model may fail scientifically. Lost workers, hardware or files
# require a new allocation and produce no accepted scientific shard.
INFRASTRUCTURE = (
    "worker closed its response stream", "brokenpipeerror", "stale file handle",
    "input/output error", "cuda initialization", "cuda unknown error",
    "driver version is insufficient", "no cuda-capable device",
    "uncorrectable ecc error", "device has been lost", "cuda error: unknown error",
)
RESOURCE = ("out of memory", "memoryerror", "cublas_status_alloc_failed")
NONFITTING_SOURCE = {"adaptive_v1_analysis.py", "adaptive_comparison.py"}


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _object(path: Path) -> dict:
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return result


def _numerics(tree: Path) -> list[str]:
    module = ast.parse((tree / "adaptive_comparison.py").read_bytes())
    return [ast.dump(node) for node in module.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name != "main"]


def _fit_source(fixture: Path) -> None:
    package = ROOT / "src/obs_rct_benchmark"
    profiled = fixture / "code/src/obs_rct_benchmark"
    for path in package.glob("*.py"):
        if path.name not in NONFITTING_SOURCE and _sha(path) != _sha(profiled / path.name):
            raise ValueError(f"{fixture}: the measured source differs for {path.name}")
    if _numerics(package) != _numerics(profiled):
        raise ValueError(f"{fixture}: preflight fitting functions differ from launch code")


def _runtime(record: dict) -> dict:
    external, native = record["external_methods"], record["rdesign"]
    checkpoint = native["settings"]["tabpfn_checkpoint_sha256"]
    worker = external["tsr_tabpfn_v25"]
    if (native["settings_sha256"] != _sha(SETTINGS)
            or (native["settings"]["temperature"], native["settings"]["score_transform"]) != (1.0, "raw")
            or native["tabpfn"]["tabpfn"] != "6.0.5"
            or native["tabpfn"]["checkpoint_sha256"] != checkpoint
            or worker["tabpfn_version"] != "10.0.0" or worker["device"] != DEVICE
            or worker["checkpoint_sha256"] != checkpoint or not external["cornet_raw"]["verified"]):
        raise ValueError("runtime, checkpoint, temperature or CorNet provenance mismatch")
    return {"author": native, "author_env": record["environment"], "common": worker,
            "cornet": external["cornet_raw"]}


def _stable_runtime(identity: dict) -> dict:
    return {**identity, "common": {k: v for k, v in identity["common"].items() if k != "source_sha256"}}


def _measure(fixture: Path) -> dict:
    lines = (fixture / "time.txt").read_text().splitlines()
    elapsed = next(line for line in lines if "Elapsed (wall clock)" in line).rsplit(": ", 1)[1]
    duration = 0.0
    for component in elapsed.split(":"):
        duration = 60 * duration + float(component)
    rss = int(next(line for line in lines if "Maximum resident set size" in line).rsplit(": ", 1)[1])
    gpu = [(int(used), int(total)) for line in (fixture / "gpu-memory.csv").read_text().splitlines()
           for _, used, total in (line.split(","),)]
    if not (math.isfinite(duration) and 0 < duration < 3600 and 0 < rss <= 16 * 1024**2
            and gpu and all(0 <= used <= total == 24576 for used, total in gpu)):
        raise ValueError(f"{fixture}: missing or out-of-bound resources")
    return {"wall_seconds": duration, "maximum_process_rss_kib": rss,
            "sampled_device_memory_mib": max(used for used, _ in gpu)}


def admit(manifest: Path, fixtures: list[Path], certificate: Path) -> None:
    runtime_receipt = manifest.with_name("runtime.json")
    runtime_digest = _sha(runtime_receipt)
    manifest_digest = _sha(manifest)
    pin = _object(runtime_receipt)
    if pin["manifest_sha256"] != manifest_digest:
        raise ValueError("the installed runtime receipt belongs to a different manifest")
    if _object(manifest)["inputs"]["source_sha256"] != source_provenance()["aggregate_sha256"]:
        raise ValueError("the manifest does not pin the packaged producer source")
    runtimes, observations = [], []
    full = load_config(CONFIG)
    for location, (case, seed) in zip(fixtures, PREFLIGHT, strict=True):
        if seed in full.seeds:
            raise ValueError("preflight overlaps a main-run seed")
        diag = location / "diagnostics.json"
        data = _object(diag)
        if (data["cases"] != [case] or data["seeds"] != [seed] or data["run_exit"] != 0
                or data["failures"] or data["counts"] != {
                    "trajectories_requested": 6, "trajectories_complete": 6,
                    "acquisition_prefixes_requested": 12, "acquisition_prefixes_complete": 12,
                    "fits_requested": 62, "fits_complete": 62,
                }):
            raise ValueError(f"{diag}: development matrix did not complete")
        selected = load_config(location / "preflight.toml")
        if selected != replace(full, cases=(case,), seeds=(seed,)):
            raise ValueError(f"{location}: preflight settings differ from the frozen experiment")
        _fit_source(location)
        runtimes.append(_stable_runtime(_runtime(data)))
        observations.append({"case": case, "seed": seed, "diagnostics_sha256": _sha(diag),
                             **_measure(location)})
    if runtimes[0] != runtimes[1]:
        raise ValueError("the two development fixtures used different runtime identities")
    if certificate.exists():
        raise FileExistsError(certificate)
    _write_json(certificate, {"manifest_sha256": manifest_digest, "preflight": observations,
                              "runtime_receipt_sha256": runtime_digest, "runtime": runtimes[0]})


def publish(manifest: Path, admission: Path, case: str, seed: int, receipt: Path,
            result: Path, destination: Path) -> None:
    decision = _object(admission)
    if (decision["manifest_sha256"] != _sha(manifest)
            or decision["runtime_receipt_sha256"] != _sha(manifest.with_name("runtime.json"))):
        raise ValueError("preflight admission is for a different manifest")
    data = _object(receipt)
    if _stable_runtime(_runtime(data)) != decision["runtime"]:
        raise ValueError("shard runtime differs from the admitted runtime")
    if (data["source"] != source_provenance()
            or data["source"]["aggregate_sha256"] != _object(manifest)["inputs"]["source_sha256"]
            or data["external_methods"]["tsr_tabpfn_v25"]["source_sha256"] != data["source"]["aggregate_sha256"]
            or data["config_sha256"] != _sha(CONFIG)):
        raise ValueError("shard code or configuration differs from the executing snapshot")
    config = load_config(CONFIG)
    resolved = json.loads(json.dumps(asdict(replace(config, cases=(case,), seeds=(seed,)))))
    if data["config"] != resolved or case not in config.cases or seed not in config.seeds:
        raise ValueError("shard scope differs from the scheduled case and seed")
    prefixes = {(p, b) for p in config.policies for b in config.budgets}
    fits = {(p, b, m) for p, b in prefixes for m in config.estimators_for(p)}
    acquisitions = {(row["policy"], row["budget"]): row for row in data["acquisitions"]}
    fitted = {(row["policy"], row["budget"], row["estimator"]): row for row in data["fits"]}
    if (set(acquisitions) != prefixes or len(acquisitions) != len(data["acquisitions"])
            or set(fitted) != fits or len(fitted) != len(data["fits"])
            or any(row["case"] != case or row["seed"] != seed for row in (*acquisitions.values(), *fitted.values()))):
        raise ValueError("missing, duplicate or unexpected terminal records")
    for key, row in fitted.items():
        acquisition = acquisitions[key[:2]]
        if (row["status"] not in ("complete", "failed", "unavailable")
                or acquisition["status"] not in ("complete", "failed")
                or (row["status"] == "unavailable") != (acquisition["status"] == "failed")):
            raise ValueError(f"invalid terminal status for {key}")
    for label, causes in (("infrastructure", INFRASTRUCTURE), ("resource limit", RESOURCE)):
        if any(term in row.get("error", "").lower()
               for row in (*acquisitions.values(), *fitted.values()) for term in causes):
            raise ValueError(f"quarantined shard with {label} failure")
    if data["output_sha256"] != _sha(result):
        raise ValueError("stored result bytes do not match the score-free receipt")
    if destination.exists():
        raise FileExistsError(destination)
    staging = result.parent / "accepted"
    staging.mkdir()
    receipt.chmod(0o400)
    result.chmod(0o400)
    os.link(receipt, staging / "status.json")
    os.link(result, staging / "result.json")
    staging.rename(destination)
    print(json.dumps({"case": case, "seed": seed, "terminal_prefixes": len(prefixes),
                      "terminal_fits": len(fits), "counts": data["counts"]}, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    before = sub.add_parser("admit")
    before.add_argument("manifest", type=Path)
    before.add_argument("certificate", type=Path)
    before.add_argument("fixtures", nargs=2, type=Path)
    after = sub.add_parser("publish")
    after.add_argument("manifest", type=Path)
    after.add_argument("admission", type=Path)
    after.add_argument("case")
    after.add_argument("seed", type=int)
    after.add_argument("receipt", type=Path)
    after.add_argument("result", type=Path)
    after.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "admit":
        admit(args.manifest, args.fixtures, args.certificate)
    else:
        publish(args.manifest, args.admission, args.case, args.seed,
                args.receipt, args.result, args.destination)


if __name__ == "__main__":
    main()
