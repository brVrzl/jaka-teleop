from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "build" / "jaka_servo_worker" / "jaka_servo_worker"
pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the real-time JAKA worker requires Linux scheduling and procfs",
)


def run_worker(
    tmp_path: Path,
    *,
    cycles: int,
    threshold: int | None = None,
    servo_period_ms: int | None = None,
) -> tuple[subprocess.CompletedProcess[bytes], dict]:
    suffix = f"{cycles}-{threshold}-{servo_period_ms}"
    metrics = tmp_path / f"timing-{suffix}.json"
    target = tmp_path / f"timing-{suffix}.sock"
    command = [
        str(WORKER),
        "--mode",
        "joint-shadow-dry-run",
        "--duration-s",
        "0.20",
        "--startup-timing-grace-cycles",
        "1",
        "--fake-start-delay-repeating-us",
        "5000",
        "--fake-start-delay-repeating-cycles",
        str(cycles),
    ]
    if servo_period_ms is not None:
        command.extend(
            ["--servo-period-ms", str(servo_period_ms), "--servo-step-num", "1"]
        )
    if threshold is not None:
        command.extend(
            ["--maximum-consecutive-timing-warnings", str(threshold)]
        )
    command.extend(
        ["--target-socket", str(target), "--metrics-file", str(metrics)]
    )
    result = subprocess.run(command, check=False)
    return result, json.loads(metrics.read_text(encoding="utf-8"))


def test_default_8ms_keeps_legacy_two_warning_fault(
    tmp_path: Path,
) -> None:
    result, payload = run_worker(tmp_path, cycles=3)
    assert result.returncode == 2
    assert payload["outcome"] == "consecutive_start_timing_misses"
    assert payload["maximum_consecutive_timing_warnings"] == 2
    assert payload["maximum_consecutive_timing_warnings_explicit"] is False
    assert payload["terminal_timing_fault"]["consecutive_warning_count"] == 2


def test_default_24ms_tolerates_transient_subperiod_jitter(
    tmp_path: Path,
) -> None:
    result, payload = run_worker(
        tmp_path,
        cycles=3,
        servo_period_ms=24,
    )
    assert result.returncode == 0
    assert payload["outcome"] == "completed"
    assert payload["maximum_consecutive_timing_warnings"] == 20
    assert payload["maximum_consecutive_timing_warnings_explicit"] is False
    assert payload["timing_warning_events"] >= 3
    assert payload["schedule_realignments"] >= 3
    assert payload["terminal_timing_fault"] is None


def test_explicit_threshold_still_recovers_two_warnings(
    tmp_path: Path,
) -> None:
    result, payload = run_worker(tmp_path, cycles=2, threshold=3)
    assert result.returncode == 0
    assert payload["outcome"] == "completed"
    assert payload["timing_warning_events"] >= 2
    assert payload["schedule_realignments"] >= 2
    assert payload["hard_timing_misses"] == 0
    assert payload["terminal_timing_fault"] is None
    assert payload["maximum_consecutive_timing_warnings"] == 3
    assert payload["maximum_consecutive_timing_warnings_explicit"] is True


def test_explicit_threshold_still_escalates_persistent_warnings(
    tmp_path: Path,
) -> None:
    result, payload = run_worker(tmp_path, cycles=3, threshold=3)
    assert result.returncode == 2
    assert payload["outcome"] == "consecutive_start_timing_misses"
    assert payload["hard_timing_misses"] == 1
    terminal = payload["terminal_timing_fault"]
    assert terminal["phase"] == "cycle_start"
    assert terminal["consecutive_warning_count"] == 3


def test_severe_start_lateness_still_faults_immediately(
    tmp_path: Path,
) -> None:
    metrics = tmp_path / "severe-start.json"
    target = tmp_path / "severe-start.sock"
    result = subprocess.run(
        [
            str(WORKER),
            "--mode",
            "joint-shadow-dry-run",
            "--duration-s",
            "0.20",
            "--fake-start-delay-once-us",
            "9000",
            "--target-socket",
            str(target),
            "--metrics-file",
            str(metrics),
        ],
        check=False,
    )
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert result.returncode == 2
    assert payload["outcome"] == "hard_start_timing_miss"
    assert payload["hard_timing_misses"] == 1
    terminal = payload["terminal_timing_fault"]
    assert terminal["phase"] == "cycle_start"
    assert (
        terminal["actual_cycle_period_ns"] > 16_000_000
        or terminal["wake_lateness_ns"] >= 8_000_000
    )
