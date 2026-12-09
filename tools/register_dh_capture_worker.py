#!/usr/bin/env python3
"""Register a locally built DH worker only after Linux fake-backend health tests."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.capture_state7_guard import (
    ROOT, digest, manifest_path, selection_path, verify_baseline, verify_worker,
)

HEALTH_TESTS = (
    "test_cycle_telemetry_uses_current_emitted_command_for_tracking",
    "test_async_health_query_block_does_not_extend_servo_cycle",
    "test_async_health_snapshot_expiry_is_a_hard_stop",
    "test_async_health_alarm_is_a_hard_stop",
    "test_connected_health_monitor_uses_only_audited_sdk_calls",
)


def require_linux():
    if not sys.platform.startswith("linux"):
        raise ValueError("worker registration requires Linux; Windows can run source-only validation")


def register_worker(root, worker, manifest_file, selected_file, *, python=sys.executable):
    require_linux()
    root = Path(root).resolve()
    worker = Path(worker).resolve()
    manifest_file = Path(manifest_file).resolve()
    selected_file = Path(selected_file).resolve()
    source_manifest_sha256 = digest(manifest_file)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    verify_baseline(root, manifest)
    worker_sha256 = verify_worker(worker, digest(worker))
    command = [str(python), "-m", "pytest", "-q", "--color=no", "-o", "addopts="]
    command.extend("tests/test_native_jaka_servo_worker.py::" + name for name in HEALTH_TESTS)
    environment = dict(os.environ, JAKA_SERVO_WORKER=str(worker), PYTEST_ADDOPTS="")
    environment["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root)
    result = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True)
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    passed = re.search(r"\b([1-9][0-9]*) passed\b", result.stdout)
    if result.returncode != 0 or passed is None or int(passed.group(1)) != len(HEALTH_TESTS):
        raise ValueError("all required Linux fake-backend health tests must pass; no registration written")
    # Bind the test result to the exact source release and executable just tested.
    if digest(manifest_file) != source_manifest_sha256:
        raise ValueError("source manifest changed during worker validation")
    verify_baseline(root, manifest)
    verify_worker(worker, worker_sha256)
    selected = {
        "schema": "jaka.dh.capture_worker_selection.v1",
        "project": str(root),
        "worker": str(worker),
        "worker_sha256": worker_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "offline_health_tests_passed": True,
        "offline_health_tests": {
            "command": command, "passed": len(HEALTH_TESTS), "returncode": result.returncode,
        },
    }
    selected_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=selected_file.parent,
                                         prefix=selected_file.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(selected, stream, indent=2)
            stream.write("\n")
        os.replace(temporary, selected_file)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print("DH_CAPTURE_WORKER_REGISTERED=" + str(selected_file))
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--worker", type=Path, help="built worker; defaults to JAKA_SERVO_WORKER or build/state7_native_cache/jaka_servo_worker")
    parser.add_argument("--manifest", type=Path, help="source manifest; defaults to JAKA_CAPTURE_MANIFEST or this checkout")
    parser.add_argument("--worker-selection", type=Path, help="registration; defaults to JAKA_CAPTURE_WORKER_SELECTION or the standard cache")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter with project test dependencies")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    worker = Path(args.worker or os.environ.get("JAKA_SERVO_WORKER") or "build/state7_native_cache/jaka_servo_worker")
    if not worker.is_absolute():
        worker = root / worker
    register_worker(root, worker, manifest_path(root, args.manifest),
                    selection_path(root, args.worker_selection), python=args.python)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
