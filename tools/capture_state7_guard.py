#!/usr/bin/env python3
"""Read-only checks for the operator-selected capture baseline and worker."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTION = Path.home() / ".cache/embodied-hand-lab/health-repair-20261127-selected.json"


def manifest_path(root, value=None):
    path = Path(value or os.environ.get("JAKA_CAPTURE_MANIFEST") or "tools/capture_state7_baseline.json")
    return (path if path.is_absolute() else Path(root) / path).resolve()


def selection_path(root, value=None):
    path = Path(value or os.environ.get("JAKA_CAPTURE_WORKER_SELECTION") or DEFAULT_SELECTION)
    return (path if path.is_absolute() else Path(root) / path).resolve()


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify_baseline(root, manifest):
    failures = []
    for relative, expected in manifest["files"].items():
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("baseline path escapes project")
        if not path.is_file() or digest(path) != expected:
            failures.append(relative)
    if failures:
        raise ValueError("baseline files changed or missing: " + ", ".join(failures))
    return len(manifest["files"])


def verify_worker(path, expected):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"missing selected worker: {path}")
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"selected worker SHA256 mismatch: {actual}")
    if b"JAKA_DH_FEEDBACK_CACHE" not in path.read_bytes():
        raise ValueError("selected worker lacks DH feedback cache support")
    if b"controller_health_monitor_async" not in path.read_bytes():
        raise ValueError("selected worker lacks asynchronous controller health support")
    return actual


def verify_selected_worker(root, manifest_file, selected_file):
    root = Path(root).resolve()
    manifest_file = Path(manifest_file).resolve()
    count = verify_baseline(root, json.loads(manifest_file.read_text(encoding="utf-8")))
    selected = json.loads(Path(selected_file).read_text(encoding="utf-8"))
    if Path(selected["project"]).resolve() != root:
        raise ValueError("selected worker belongs to another project checkout")
    if selected.get("offline_health_tests_passed") is not True:
        raise ValueError("selected worker has no successful offline health validation")
    if selected.get("source_manifest_sha256") != digest(manifest_file):
        raise ValueError("selected worker source manifest SHA256 mismatch; register this checkout again")
    worker = Path(selected["worker"]).resolve()
    worker_sha256 = verify_worker(worker, selected["worker_sha256"])
    return worker, worker_sha256, count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, help="source manifest; defaults to JAKA_CAPTURE_MANIFEST or this checkout")
    parser.add_argument("--worker-selection", type=Path, help="registration file; defaults to JAKA_CAPTURE_WORKER_SELECTION or the standard cache")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="verify source only; never contact devices")
    mode.add_argument("--print-worker", action="store_true", help="validate registration and print only the worker path to stdout")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    manifest_file = manifest_path(root, args.manifest)
    if args.offline:
        count = verify_baseline(root, json.loads(manifest_file.read_text(encoding="utf-8")))
        print(f"CAPTURE_BASELINE_UNCHANGED=PASS FILES={count}")
        return 0
    worker, worker_sha256, count = verify_selected_worker(
        root, manifest_file, selection_path(root, args.worker_selection))
    print(f"CAPTURE_BASELINE_UNCHANGED=PASS FILES={count}",
          file=sys.stderr if args.print_worker else sys.stdout)
    if args.print_worker:
        print(worker)
    else:
        print("SELECTED_WORKER_SHA256=" + worker_sha256)
        for name in ("numpy", "yaml", "cv2", "h5py", "pyarrow", "mujoco", "pyrealsense2"):
            importlib.import_module(name)
        print("STATE7_CAPTURE_PREFLIGHT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
