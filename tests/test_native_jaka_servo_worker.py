from __future__ import annotations

import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from teleoperation.wire import (
    FrameId,
    LatestTargetPublisher,
    TargetFlags,
    TargetKind,
    TargetPacket,
    heartbeat_target_packet,
    hold_current_target_packet,
    stop_target_packet,
)


ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(
    os.environ.get(
        "JAKA_SERVO_WORKER",
        ROOT / "build" / "jaka_servo_worker" / "jaka_servo_worker",
    )
)
pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the real-time JAKA worker requires Linux scheduling and procfs",
)


def test_native_control_cpu_affinity_is_applied_and_reported(tmp_path) -> None:
    control_cpu = min(os.sched_getaffinity(0))
    metrics = tmp_path / "cpu-affinity.json"
    target = tmp_path / "cpu-affinity.sock"
    result = subprocess.run(
        [
            str(WORKER),
            "--mode", "dry-run",
            "--duration-s", "0.05",
            "--control-cpu", str(control_cpu),
            "--target-socket", str(target),
            "--metrics-file", str(metrics),
        ],
        check=False,
    )
    payload = json.loads(metrics.read_text())
    assert result.returncode == 0
    assert payload["configured_control_cpu"] == control_cpu
    assert payload["configured_control_realtime_priority"] == -1
    assert payload["worker_placement"]["migration_count"] == 0
    assert payload["worker_placement"]["events"][0]["affinity_mask"] == str(
        control_cpu
    )


def test_native_rejects_unbounded_control_realtime_priority(tmp_path) -> None:
    result = subprocess.run(
        [
            str(WORKER),
            "--mode", "dry-run",
            "--duration-s", "0.05",
            "--control-realtime-priority", "11",
            "--target-socket", str(tmp_path / "invalid-rt.sock"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 64
    assert "control realtime priority must be" in result.stderr


def test_five_minute_cycle_telemetry_configuration_is_bounded(tmp_path) -> None:
    metrics = tmp_path / "five-minute-metrics.json"
    cycles = tmp_path / "five-minute-cycles.jsonl"
    accepted = subprocess.run(
        [
            str(WORKER),
            "--mode", "joint-zero-motion-dry-run",
            "--duration-s", "302",
            "--fake-fail-after", "1",
            "--target-socket", str(tmp_path / "five-minute.sock"),
            "--metrics-file", str(metrics),
            "--cycle-telemetry-file", str(cycles),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert accepted.returncode == 2
    assert metrics.exists()
    assert "cycle telemetry is bounded" not in accepted.stderr

    rejected = subprocess.run(
        [
            str(WORKER),
            "--mode", "joint-zero-motion-dry-run",
            "--duration-s", "305.001",
            "--target-socket", str(tmp_path / "too-long.sock"),
            "--metrics-file", str(tmp_path / "too-long.json"),
            "--cycle-telemetry-file", str(tmp_path / "too-long.jsonl"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert rejected.returncode == 64
    assert "at most 305 seconds" in rejected.stderr


def test_native_control_cpu_is_reserved_only_after_backend_setup(tmp_path) -> None:
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        pytest.skip("backend/control affinity separation requires two CPUs")
    setup_cpu, control_cpu = allowed[:2]
    metrics = tmp_path / "deferred-cpu-affinity.json"
    target = tmp_path / "deferred-cpu-affinity.sock"
    process = subprocess.Popen(
        [
            "taskset", "-c", str(setup_cpu),
            str(WORKER),
            "--mode", "dry-run",
            "--duration-s", "0.15",
            "--fake-connect-delay-us", "300000",
            "--control-cpu", str(control_cpu),
            "--target-socket", str(target),
            "--metrics-file", str(metrics),
        ]
    )
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert target.exists()
    assert os.sched_getaffinity(process.pid) == {setup_cpu}

    while time.monotonic() < deadline:
        if os.sched_getaffinity(process.pid) == {control_cpu}:
            break
        time.sleep(0.005)
    else:
        pytest.fail("native control thread was not pinned after backend setup")

    assert process.wait(timeout=3) == 0
    payload = json.loads(metrics.read_text())
    assert payload["configured_control_cpu"] == control_cpu
    assert payload["worker_placement"]["events"][0]["affinity_mask"] == str(
        control_cpu
    )


def packet(sequence: int) -> TargetPacket:
    now = time.monotonic_ns()
    return TargetPacket(TargetKind.CARTESIAN_POSE, TargetFlags.NONE, FrameId.ROBOT_BASE,
                        sequence, now, now, now, now, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0))


def relative_packet(sequence: int, *, allow_motion: bool) -> TargetPacket:
    now = time.monotonic_ns()
    return TargetPacket(
        TargetKind.CARTESIAN_POSE,
        TargetFlags.ALLOW_MOTION if allow_motion else TargetFlags.NONE,
        FrameId.STARTUP_TCP_RELATIVE,
        sequence,
        0,
        now,
        now,
        now,
        (0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    )


def joint_packet(sequence: int, joints: tuple[float, ...], *, allow_motion: bool) -> TargetPacket:
    now = time.monotonic_ns()
    return TargetPacket(
        TargetKind.JOINT_POSITION,
        TargetFlags.ALLOW_MOTION if allow_motion else TargetFlags.NONE,
        FrameId.NONE,
        sequence,
        0,
        now,
        now,
        now,
        (*joints, 0.0, 0.0),
    )


def heartbeat_packet(sequence: int) -> TargetPacket:
    now = time.monotonic_ns()
    return heartbeat_target_packet(
        sequence=sequence,
        input_sequence=sequence,
        local_receive_ns=now,
        processing_ns=now,
        dispatch_ns=now,
        last_accepted_target_sequence=1,
        control_state_code=1,
        allow_motion=True,
    )


@pytest.fixture(scope="module", autouse=True)
def build_worker() -> None:
    if os.environ.get("JAKA_SERVO_WORKER"):
        assert WORKER.is_file(), f"JAKA_SERVO_WORKER does not exist: {WORKER}"
        return
    build = ROOT / "build/jaka_servo_worker"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(ROOT / "native/jaka_servo_worker"),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build), "-j2"], check=True)


def run_dry(tmp_path: Path, *extra: str) -> tuple[subprocess.CompletedProcess[str], dict]:
    metrics = tmp_path / "metrics.json"
    target = tmp_path / "target.sock"
    result = subprocess.run([str(WORKER), "--mode", "dry-run", "--duration-s", "0.25",
                             "--target-socket", str(target), "--metrics-file", str(metrics), *extra],
                            text=True, capture_output=True)
    return result, json.loads(metrics.read_text())


def test_native_worker_startup_shutdown_and_timing(tmp_path) -> None:
    result, metrics = run_dry(tmp_path)
    assert result.returncode == 0
    assert metrics["mode"] == "native_no_robot"
    assert metrics["requested_period_ns"] == 8_000_000
    assert metrics["maximum_intentional_command_delta_rad"] == 0.0
    assert metrics["error_code"] == 0
    assert metrics["cleanup_error_code"] == 0
    assert metrics["statistics"]["actual_cycle_period"]["count"] > 10


def test_native_worker_supports_configured_step_two_period(tmp_path) -> None:
    result, metrics = run_dry(tmp_path, "--servo-step-num", "2")
    assert result.returncode == 0
    assert metrics["requested_period_ns"] == 16_000_000
    assert metrics["edg_step_num"] == 2
    assert metrics["transport_hz"] == pytest.approx(62.5)
    assert metrics["statistics"]["actual_cycle_period"]["count"] > 5


@pytest.mark.parametrize(
    ("period_ms", "expected_period_ns", "expected_transport_hz"),
    (
        (16, 16_000_000, 62.5),
        (24, 24_000_000, 125.0 / 3.0),
    ),
)
def test_native_worker_supports_validated_step_one_periods(
    tmp_path,
    period_ms,
    expected_period_ns,
    expected_transport_hz,
) -> None:
    result, metrics = run_dry(
        tmp_path,
        "--servo-step-num",
        "1",
        "--servo-period-ms",
        str(period_ms),
    )
    assert result.returncode == 0
    assert metrics["requested_period_ns"] == expected_period_ns
    assert metrics["edg_step_num"] == 1
    assert metrics["transport_hz"] == pytest.approx(expected_transport_hz)
    assert metrics["statistics"]["actual_cycle_period"]["count"] > 5


def test_native_worker_rejects_24ms_period_with_step_two(tmp_path) -> None:
    result = subprocess.run(
        [
            str(WORKER),
            "--mode",
            "dry-run",
            "--duration-s",
            "0.25",
            "--servo-step-num",
            "2",
            "--servo-period-ms",
            "24",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 64
    assert "restricted to 16 ms or 24 ms with servo step 1" in result.stderr


def test_native_worker_failure_injection_cleans_up(tmp_path) -> None:
    result, metrics = run_dry(tmp_path, "--fake-fail-after", "4")
    assert result.returncode == 2
    assert metrics["outcome"].startswith("fault: injected fake SDK failure")


@pytest.mark.parametrize("response_fraction", ("-0.01", "1.01", "nan"))
def test_fake_tracking_response_fraction_is_bounded(
    tmp_path, response_fraction
) -> None:
    result = subprocess.run(
        [
            str(WORKER),
            "--mode",
            "joint-teleop-dry-run",
            "--duration-s",
            "0.05",
            "--fake-tracking-response-fraction",
            response_fraction,
            "--target-socket",
            str(tmp_path / f"invalid-{response_fraction}.sock"),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 64
    assert "fake tracking response fraction" in result.stderr


def test_connected_modes_are_hardware_gated(tmp_path) -> None:
    result = subprocess.run([str(WORKER), "--mode", "zero-motion", "--robot-ip", "127.0.0.1"],
                            text=True, capture_output=True)
    assert result.returncode == 64
    assert "requires --hardware" in result.stderr


def test_minimal_motion_requires_explicit_workspace_before_connection() -> None:
    result = subprocess.run([
        str(WORKER), "--mode", "minimal-motion", "--hardware", "--robot-ip", "192.0.2.1",
    ], text=True, capture_output=True)
    assert result.returncode == 64
    assert "workspace" in result.stderr


def test_process_signal_produces_metrics_and_cleanup(tmp_path) -> None:
    metrics = tmp_path / "metrics.json"
    target = tmp_path / "target.sock"
    process = subprocess.Popen([str(WORKER), "--mode", "dry-run", "--duration-s", "10",
                                "--target-socket", str(target), "--metrics-file", str(metrics)])
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=3) == 0
    assert json.loads(metrics.read_text())["outcome"] == "completed"


def test_latest_sequence_wins_and_disconnect_times_out(tmp_path) -> None:
    metrics = tmp_path / "metrics.json"
    target = tmp_path / "target.sock"
    process = subprocess.Popen([str(WORKER), "--mode", "dry-run", "--duration-s", "1",
                                "--fatal-timeout-ms", "700", "--controlled-stop-ms", "400",
                                "--hold-ms", "250", "--warning-ms", "20",
                                "--target-socket", str(target), "--metrics-file", str(metrics)])
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.02)
    # This test intentionally sends a burst.  The production publisher keeps
    # a bounded non-blocking queue; use enough test-only buffer space for five
    # datagrams so drops in the sender cannot be mistaken for worker behavior.
    with LatestTargetPublisher(
        target,
        send_buffer_bytes=64 * 1024,
    ) as publisher:
        published = []
        for sequence in (1, 2, 4, 3, 4):
            published.append(publisher.publish(packet(sequence)))
            time.sleep(0.04)
    assert all(published)
    assert publisher.sent == 5
    assert publisher.dropped == 0
    assert process.wait(timeout=3) == 0
    payload = json.loads(metrics.read_text())
    accepted = payload["accepted_targets"]
    rejected = payload["rejected_targets"]
    # The five datagrams may be split across control cycles.  Accepting a
    # monotonic prefix and then sequence 4 is valid; sequence 3 and the second
    # sequence 4 must still be rejected.  Assert the protocol invariant rather
    # than assuming all five datagrams are drained in one cycle.
    assert accepted == 3
    assert rejected == 2
    assert payload["target_age_warning_cycles"] > 0
    assert payload["loop_rate_hz"] > 0
    assert payload["accepted_target_rate_hz"] > 0
    assert payload["outcome"] == "controlled_stop_target_timeout"


def test_malformed_command_forces_controlled_exit(tmp_path) -> None:
    metrics = tmp_path / "metrics.json"
    target = tmp_path / "target.sock"
    process = subprocess.Popen([str(WORKER), "--mode", "dry-run", "--duration-s", "1",
                                "--target-socket", str(target), "--metrics-file", str(metrics)])
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sender.sendto(b"invalid", str(target))
    sender.close()
    assert process.wait(timeout=3) == 0
    payload = json.loads(metrics.read_text())
    assert payload["outcome"] == "invalid_command"
    assert payload["rejected_targets"] == 1


def run_new_mode(tmp_path: Path, mode: str, target_packet) -> tuple[subprocess.CompletedProcess[str], dict]:
    metrics = tmp_path / f"{mode}.json"
    target = tmp_path / f"{mode}.sock"
    process = subprocess.Popen(
        [str(WORKER), "--mode", mode, "--duration-s", "0.25",
         "--target-socket", str(target), "--metrics-file", str(metrics)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    # Let the Worker finish its startup q_hold initialization before the
    # target timestamp is created.  A packet created before process startup is
    # stale by construction and would test timestamp rejection instead of the
    # intended mode behavior.
    time.sleep(0.03)
    packet = target_packet() if callable(target_packet) else target_packet
    with LatestTargetPublisher(target) as publisher:
        assert publisher.publish(packet)
    stdout, stderr = process.communicate(timeout=3)
    result = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
    return result, json.loads(metrics.read_text())



def run_tracking_response(
    tmp_path: Path, response_fraction: float
) -> tuple[subprocess.CompletedProcess[str], dict, list[dict]]:
    metrics = tmp_path / "tracking-metrics.json"
    telemetry = tmp_path / "tracking-cycles.jsonl"
    target = tmp_path / "tracking.sock"
    process = subprocess.Popen(
        [
            str(WORKER),
            "--mode",
            "joint-teleop-dry-run",
            "--duration-s",
            "1.0",
            "--servo-period-ms",
            "24",
            "--servo-step-num",
            "1",
            "--warning-ms",
            "80",
            "--hold-ms",
            "200",
            "--controlled-stop-ms",
            "300",
            "--fatal-timeout-ms",
            "500",
            "--recover-output-acceleration-transition",
            "--fake-tracking-response-fraction",
            str(response_fraction),
            "--target-socket",
            str(target),
            "--metrics-file",
            str(metrics),
            "--cycle-telemetry-file",
            str(telemetry),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 2.0
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert target.exists()
    with LatestTargetPublisher(target) as publisher:
        time.sleep(0.03)
        assert publisher.publish(
            joint_packet(1, (0.0,) * 6, allow_motion=True)
        )
        time.sleep(0.03)
        assert publisher.publish(
            joint_packet(
                2,
                (0.0, 0.0, 0.8, 0.0, 0.82, 0.84),
                allow_motion=True,
            )
        )
        for sequence in range(3, 40):
            time.sleep(0.02)
            if not publisher.publish(heartbeat_packet(sequence)):
                # The stationary-response case intentionally trips a hard
                # fault and closes the worker socket before this loop ends.
                break
    stdout, stderr = process.communicate(timeout=3)
    result = subprocess.CompletedProcess(
        process.args, process.returncode, stdout, stderr
    )
    rows = [
        json.loads(line)
        for line in telemetry.read_text().splitlines()
        if line
    ]
    return result, json.loads(metrics.read_text()), rows


def test_j6_closing_lag_is_observable_without_false_tracking_fault(
    tmp_path,
) -> None:
    result, metrics, rows = run_tracking_response(tmp_path, 0.005)

    assert result.returncode == 0, result.stderr
    assert "tracking" not in metrics["outcome"]
    assert metrics["tracking_lagging_cycles"] > 0
    assert metrics["tracking_lead_limited_points"] > 0
    assert metrics["tracking_error_abort_rad"] == pytest.approx(0.35)
    assert metrics["tracking_error_consecutive_cycles"] == 2

    lagging = [row for row in rows if row["tracking_state"] == "lagging"]
    assert lagging
    assert any(row["tracking_error_max_joint_one_based"] == 6 for row in lagging)
    assert any(abs(row["raw_tracking_lead_rad"][5]) > 0.14 for row in lagging)
    assert any(abs(row["measured_velocity_rad_s"][5]) >= 0.01 for row in lagging)
    assert all(
        math.isfinite(row["tracking_error_velocity_rad_s"][5])
        for row in lagging
    )
    lead_limited = [row for row in rows if row["tracking_lead_limited"]]
    assert lead_limited
    for joint in (2, 4, 5):
        deltas = [
            abs(row["emitted_minus_measured_tracking_difference_rad"][joint])
            for row in lead_limited
        ]
        assert all(delta <= 0.15 for delta in deltas)


def test_slow_closing_j6_lag_still_limits_lead_without_false_fault(
    tmp_path,
) -> None:
    result, metrics, rows = run_tracking_response(tmp_path, 0.0005)

    assert result.returncode == 0, result.stderr
    assert "tracking stalled or diverging" not in metrics["outcome"]
    assert metrics["tracking_lead_limited_points"] > 0
    assert metrics["tracking_stalled_cycles"] == 0
    assert metrics["tracking_diverging_cycles"] <= 1

    limited = [row for row in rows if row["tracking_lead_limited"]]
    assert limited
    for joint in (2, 4, 5):
        deltas = [
            abs(row["emitted_minus_measured_tracking_difference_rad"][joint])
            for row in limited
        ]
        assert all(delta <= 0.15 for delta in deltas)


def test_responsive_fake_backend_does_not_engage_tracking_backpressure(
    tmp_path,
) -> None:
    result, metrics, rows = run_tracking_response(tmp_path, 1.0)

    assert result.returncode == 0, result.stderr
    assert "tracking" not in metrics["outcome"]
    assert metrics["tracking_lead_limited_points"] == 0
    assert not any(row["tracking_lead_limited"] for row in rows)
    assert all(row["tracking_state"] == "normal" for row in rows)


def test_stationary_j6_tracking_stall_still_trips_hard_fault(
    tmp_path,
) -> None:
    result, metrics, rows = run_tracking_response(tmp_path, 0.0)

    assert result.returncode == 2
    assert "tracking backpressure no measurable progress" in metrics["outcome"]
    assert metrics["tracking_lead_limited_points"] > 0
    assert metrics["tracking_stalled_cycles"] >= 1
    assert any(
        row["tracking_error_max_joint_one_based"] == 6
        and abs(row["raw_tracking_lead_rad"][5]) > 0.14
        and row["consecutive_tracking_adverse_cycles"] > 0
        for row in rows
    )


def test_command_shadow_generates_constrained_ik_without_edg_or_commands(tmp_path) -> None:
    result, metrics = run_new_mode(
        tmp_path, "command-shadow-dry-run", relative_packet(1, allow_motion=False)
    )
    assert result.returncode == 0
    assert metrics["mode"] == "command_shadow_fake_no_edg"
    assert metrics["ik_calls"] == 1
    assert metrics["maximum_ik_joint_step_rad"] == pytest.approx(0.01)
    assert metrics["maximum_intentional_command_delta_rad"] == 0.0
    assert metrics["statistics"]["command_write_duration"]["max_ns"] == 0
    assert metrics["cleanup_error_code"] == 0


def test_bounded_teleop_fake_uses_jerk_limited_joint_commands(tmp_path) -> None:
    result, metrics = run_new_mode(
        tmp_path, "bounded-teleop-dry-run", relative_packet(1, allow_motion=True)
    )
    assert result.returncode == 0
    assert metrics["mode"] == "bounded_teleop_fake"
    assert metrics["ik_calls"] == 1
    assert metrics["maximum_intentional_command_delta_rad"] > 0.0
    assert metrics["maximum_joint_velocity_rad_s"] <= 0.03 + 1e-12
    assert metrics["maximum_joint_acceleration_rad_s2"] <= 0.15 + 1e-12
    assert metrics["maximum_joint_jerk_rad_s3"] <= 1.5 + 1e-9
    assert metrics["tracking_hard_crossings"] == 0
    assert metrics["cleanup_error_code"] == 0
    assert metrics["outcome"] == "maximum_session_duration"
    assert abs(metrics["final_joint_velocity_max_rad_s"]) <= 1e-4
    assert abs(metrics["final_joint_acceleration_max_rad_s2"]) <= 1e-3


def test_bounded_mode_rejects_target_without_motion_flag(tmp_path) -> None:
    result, metrics = run_new_mode(
        tmp_path, "bounded-teleop-dry-run", relative_packet(1, allow_motion=False)
    )
    assert result.returncode == 2
    assert "motion flag" in metrics["outcome"]
    assert metrics["maximum_intentional_command_delta_rad"] == 0.0


def test_quest_joint_shadow_accepts_shared_solution_without_ik_edg_or_command(tmp_path) -> None:
    result, metrics = run_new_mode(
        tmp_path,
        "joint-shadow-dry-run",
        joint_packet(1, (0.1, -0.2, 0.3, -0.4, 0.5, -0.6), allow_motion=False),
    )
    assert result.returncode == 0
    assert metrics["mode"] == "quest_joint_shadow_fake_no_edg"
    assert metrics["ik_calls"] == 0
    assert metrics["last_ik_target_rad"] == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5, -0.6])
    assert metrics["maximum_intentional_command_delta_rad"] == 0.0
    assert metrics["statistics"]["command_write_duration"]["max_ns"] == 0


def test_stream_timing_starts_after_connection_setup(tmp_path) -> None:
    metrics = tmp_path / "delayed-connect.json"
    target = tmp_path / "delayed-connect.sock"
    process = subprocess.Popen(
        [
            str(WORKER),
            "--mode", "joint-shadow-dry-run",
            "--duration-s", "0.20",
            "--fake-connect-delay-us", "50000",
            "--target-socket", str(target),
            "--metrics-file", str(metrics),
        ]
    )
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    with LatestTargetPublisher(target) as publisher:
        assert publisher.publish(joint_packet(1, (0.0,) * 6, allow_motion=False))
    assert process.wait(timeout=3) == 0
    payload = json.loads(metrics.read_text())
    assert payload["outcome"] == "completed"
    assert payload["hard_timing_misses"] == 0
    assert payload["statistics"]["actual_cycle_period"]["max_ns"] < 12_000_000


def test_single_subperiod_start_delay_realigns_without_fault(tmp_path) -> None:
    metrics = tmp_path / "recoverable-start-delay.json"
    target = tmp_path / "recoverable-start-delay.sock"
    result = subprocess.run(
        [
            str(WORKER),
            "--mode", "joint-shadow-dry-run",
            "--duration-s", "0.20",
            "--fake-start-delay-once-us", "5000",
            "--target-socket", str(target),
            "--metrics-file", str(metrics),
        ],
        check=False,
    )
    payload = json.loads(metrics.read_text())
    assert result.returncode == 0
    assert payload["outcome"] == "completed"
    assert payload["hard_timing_misses"] == 0
    assert payload["timing_warning_events"] >= 1
    assert payload["schedule_realignments"] >= 1
    assert payload["terminal_timing_fault"] is None
    placement_reasons = [
        event["reason"] for event in payload["worker_placement"]["events"]
    ]
    assert "first_timing_warning" in placement_reasons
    assert [
        snapshot["trigger"]
        for snapshot in payload["system_boundary_observer"]["snapshots"]
    ] == ["worker_start", "timing_warning", "worker_shutdown"]
    assert 12_000_000 < payload["statistics"]["actual_cycle_period"]["max_ns"] < 16_000_000


def test_completion_realign_waits_a_full_period_before_next_command(tmp_path) -> None:
    metrics = tmp_path / "completion-realign.json"
    cycles = tmp_path / "completion-realign-cycles.jsonl"
    result = subprocess.run(
        [
            str(WORKER),
            "--mode", "joint-zero-motion-dry-run",
            "--duration-s", "0.12",
            "--fake-pre-command-delay-once-us", "9000",
            "--target-socket", str(tmp_path / "completion-realign.sock"),
            "--metrics-file", str(metrics),
            "--cycle-telemetry-file", str(cycles),
        ],
        check=False,
    )
    payload = json.loads(metrics.read_text())
    rows = [json.loads(line) for line in cycles.read_text().splitlines()]
    late_index = next(
        index
        for index, row in enumerate(rows[:-1])
        if row["completion_lateness_ns"] > 8_000_000
    )
    assert result.returncode == 0
    assert payload["hard_timing_misses"] == 0
    assert payload["schedule_realignments"] >= 1
    assert (
        rows[late_index + 1]["command_start_ns"]
        - rows[late_index]["command_end_ns"]
        >= 7_500_000
    )


def test_full_period_start_delay_is_a_nonzero_hard_fault(tmp_path) -> None:
    metrics = tmp_path / "hard-start-delay.json"
    target = tmp_path / "hard-start-delay.sock"
    result = subprocess.run(
        [
            str(WORKER),
            "--mode", "joint-shadow-dry-run",
            "--duration-s", "0.20",
            "--fake-start-delay-once-us", "9000",
            "--target-socket", str(target),
            "--metrics-file", str(metrics),
        ],
        check=False,
    )
    payload = json.loads(metrics.read_text())
    assert result.returncode == 2
    assert payload["outcome"] == "hard_start_timing_miss"
    assert payload["hard_timing_misses"] == 1
    assert payload["error_code"] == 1
    terminal = payload["terminal_timing_fault"]
    assert terminal["phase"] == "cycle_start"
    assert terminal["monotonic_ns"] > 0
    assert (
        terminal["actual_cycle_period_ns"] > 16_000_000
        or terminal["wake_lateness_ns"] >= 8_000_000
    )
    assert terminal["completion_lateness_ns"] == 0
    assert terminal["consecutive_warning_count"] >= 1
    assert terminal["cpu"] >= 0
    assert not target.exists()
    placement = payload["worker_placement"]
    assert placement["dropped_events"] == 0
    assert [event["reason"] for event in placement["events"]] == [
        "worker_start",
        "terminal_timing_fault",
        "worker_shutdown",
    ]
    assert all(event["process_id"] > 0 for event in placement["events"])
    assert all(event["thread_id"] > 0 for event in placement["events"])
    assert placement["events"][0]["affinity_mask"]
    observer = payload["system_boundary_observer"]
    assert observer["startup_error"] == ""
    assert observer["runtime_error"] == ""
    assert observer["dropped_requests"] == 0
    assert [snapshot["trigger"] for snapshot in observer["snapshots"]] == [
        "worker_start",
        "terminal_timing_fault",
        "worker_shutdown",
    ]


def test_stream_timing_rearms_after_explicit_edg_activation(tmp_path) -> None:
    metrics = tmp_path / "delayed-edg.json"
    target = tmp_path / "delayed-edg.sock"
    process = subprocess.Popen(
        [
            str(WORKER),
            "--mode", "joint-teleop-dry-run",
            "--duration-s", "0.30",
            "--fake-edg-delay-us", "50000",
            "--target-socket", str(target),
            "--metrics-file", str(metrics),
        ]
    )
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.06)
    with LatestTargetPublisher(target) as publisher:
        assert publisher.publish(joint_packet(1, (0.0,) * 6, allow_motion=True))
    assert process.wait(timeout=3) == 0
    payload = json.loads(metrics.read_text())
    assert payload["outcome"] == "command_stream_timeout"
    assert payload["accepted_targets"] == 1
    assert payload["hard_timing_misses"] == 0
    assert payload["maximum_intentional_command_delta_rad"] == 0.0
    assert payload["statistics"]["actual_cycle_period"]["max_ns"] < 12_000_000


def test_joint_teleop_startup_q_hold_grace_recovers_one_completion_warning(tmp_path) -> None:
    metrics = tmp_path / "startup-grace.json"
    result = subprocess.run(
        [
            str(WORKER), "--mode", "joint-teleop-dry-run", "--duration-s", "0.12",
            "--fake-write-delay-us", "9000", "--startup-timing-grace-cycles", "100",
            "--target-socket", str(tmp_path / "startup-grace.sock"),
            "--metrics-file", str(metrics),
        ],
        check=False,
    )
    payload = json.loads(metrics.read_text())
    assert result.returncode == 0
    assert payload["hard_timing_misses"] == 0
    assert payload["timing_warning_events"] >= 1
    assert payload["accepted_targets"] == 0


def test_joint_teleop_startup_grace_escalates_persistent_misses(tmp_path) -> None:
    metrics = tmp_path / "startup-grace-hard.json"
    result = subprocess.run(
        [
            str(WORKER), "--mode", "joint-teleop-dry-run", "--duration-s", "0.12",
            "--fake-write-delay-us", "9000", "--startup-timing-grace-cycles", "3",
            "--target-socket", str(tmp_path / "startup-grace-hard.sock"),
            "--metrics-file", str(metrics),
        ],
        check=False,
    )
    payload = json.loads(metrics.read_text())
    assert result.returncode == 2
    assert payload["hard_timing_misses"] >= 1
    assert payload["accepted_targets"] == 0
    assert [
        snapshot["trigger"]
        for snapshot in payload["system_boundary_observer"]["snapshots"]
    ] == [
        "worker_start",
        "timing_warning",
        "terminal_timing_fault",
        "worker_shutdown",
    ]


def test_quest_joint_teleop_time_resamples_latest_target_without_ik_or_endpoint_change(tmp_path) -> None:
    metrics = tmp_path / "joint-teleop.json"
    target = tmp_path / "joint-teleop.sock"
    process = subprocess.Popen(
        [
            str(WORKER),
            "--mode", "joint-teleop-dry-run",
            "--duration-s", "0.35",
            "--warning-ms", "40",
            "--hold-ms", "120",
            "--controlled-stop-ms", "200",
            "--fatal-timeout-ms", "300",
            "--target-socket", str(target),
            "--metrics-file", str(metrics),
        ]
    )
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.02)
    with LatestTargetPublisher(target) as publisher:
        assert publisher.publish(joint_packet(1, (0.0,) * 6, allow_motion=True))
        time.sleep(0.025)
        expected = (0.04, -0.04, 0.032, -0.032, 0.024, -0.024)
        assert publisher.publish(joint_packet(2, expected, allow_motion=True))
    assert process.wait(timeout=3) == 0
    payload = json.loads(metrics.read_text())
    assert payload["mode"] == "quest_joint_teleop_fake"
    assert payload["ik_calls"] == 0
    assert payload["last_ik_target_rad"] == pytest.approx(expected)
    assert payload["maximum_intentional_command_delta_rad"] == pytest.approx(0.04)
    assert payload["maximum_joint_velocity_rad_s"] == 0.0
    assert payload["maximum_joint_acceleration_rad_s2"] == 0.0
    assert payload["maximum_joint_jerk_rad_s3"] == 0.0
    assert payload["resampler_emitted_points"] > payload["accepted_targets"]
    assert payload["resampler_destination_switches"] == 1
    assert payload["final_resampler_endpoint_error_rad"] == pytest.approx([0.0] * 6)
    assert max(payload["output_maximum_velocity_rad_s"]) <= math.pi + 1e-12
    assert payload["outcome"] == "command_stream_timeout"


def test_recoverable_hold_heartbeat_keeps_last_safe_target_live(tmp_path) -> None:
    metrics = tmp_path / "heartbeat-hold.json"
    target = tmp_path / "heartbeat-hold.sock"
    emitted = tmp_path / "heartbeat-hold.jsonl"
    process = subprocess.Popen(
        [
            str(WORKER),
            "--mode", "joint-teleop-dry-run",
            "--duration-s", "0.50",
            "--warning-ms", "40",
            "--hold-ms", "100",
            "--controlled-stop-ms", "200",
            "--fatal-timeout-ms", "300",
            "--target-socket", str(target),
            "--metrics-file", str(metrics),
            "--emitted-points-file", str(emitted),
        ]
    )
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.02)
    with LatestTargetPublisher(target) as publisher:
        assert publisher.publish(joint_packet(1, (0.0,) * 6, allow_motion=True))
        for sequence in range(2, 8):
            time.sleep(0.04)
            assert publisher.publish(heartbeat_packet(sequence))
        time.sleep(0.02)
        now = time.monotonic_ns()
        assert publisher.publish(stop_target_packet(sequence=8, monotonic_ns=now))
    assert process.wait(timeout=3) == 0
    payload = json.loads(metrics.read_text())
    assert payload["outcome"] == "operator_stop_command"
    assert payload["producer_heartbeat_packets"] == 6
    assert payload["ik_calls"] == 0
    assert payload["last_ik_target_rad"] == pytest.approx([0.0] * 6)
    assert payload["resampler_destination_switches"] == 0
    assert payload["output_maximum_adjacent_delta_rad"] == pytest.approx([0.0] * 6)
    rows = [json.loads(line) for line in emitted.read_text().splitlines()]
    assert rows
    assert all(row["joint_position_rad"] == pytest.approx([0.0] * 6) for row in rows)


def test_joint_teleop_hold_current_pauses_without_terminating_and_resumes(tmp_path) -> None:
    metrics = tmp_path / "pause-resume.json"
    target = tmp_path / "pause-resume.sock"
    process = subprocess.Popen(
        [
            str(WORKER),
            "--mode", "joint-teleop-dry-run",
            "--duration-s", "0.8",
            "--warning-ms", "40",
            "--hold-ms", "100",
            "--controlled-stop-ms", "200",
            "--fatal-timeout-ms", "300",
            "--target-socket", str(target),
            "--metrics-file", str(metrics),
            "--recover-output-acceleration-transition",
        ]
    )
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.02)
    with LatestTargetPublisher(target) as publisher:
        assert publisher.publish(joint_packet(1, (0.0,) * 6, allow_motion=True))
        time.sleep(0.03)
        assert publisher.publish(
            joint_packet(2, (0.003, 0.0, 0.0, 0.0, 0.0, 0.0), allow_motion=True)
        )
        time.sleep(0.03)
        now = time.monotonic_ns()
        assert publisher.publish(
            hold_current_target_packet(sequence=3, monotonic_ns=now)
        )
        for sequence in range(4, 12):
            time.sleep(0.025)
            assert publisher.publish(heartbeat_packet(sequence))
        assert publisher.publish(
            joint_packet(12, (0.003, 0.0, 0.0, 0.0, 0.0, 0.0), allow_motion=True)
        )
        time.sleep(0.03)
        now = time.monotonic_ns()
        assert publisher.publish(stop_target_packet(sequence=13, monotonic_ns=now))
    assert process.wait(timeout=3) == 0
    payload = json.loads(metrics.read_text())
    assert payload["outcome"] == "operator_stop_command"
    assert payload["producer_heartbeat_packets"] >= 7
    assert payload["ik_calls"] == 0
    assert "motion flag" not in payload["outcome"]


def test_cycle_telemetry_uses_current_emitted_command_for_tracking(tmp_path) -> None:
    metrics = tmp_path / "metrics.json"
    telemetry = tmp_path / "cycles.jsonl"
    target = tmp_path / "target.sock"
    process = subprocess.Popen([
        str(WORKER), "--mode", "joint-teleop-dry-run", "--duration-s", "0.3",
        "--target-socket", str(target), "--metrics-file", str(metrics),
        "--cycle-telemetry-file", str(telemetry),
        "--monitor-controller-health-each-cycle",
    ])
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.02)
    with LatestTargetPublisher(target) as publisher:
        assert publisher.publish(joint_packet(1, (0.0,) * 6, allow_motion=True))
        time.sleep(0.04)
        now = time.monotonic_ns()
        assert publisher.publish(stop_target_packet(sequence=2, monotonic_ns=now))
    assert process.wait(timeout=3) == 0
    payload = json.loads(metrics.read_text())
    rows = [json.loads(line) for line in telemetry.read_text().splitlines()]
    assert rows
    assert payload["controller_health_monitor_async"] is True
    assert payload["controller_health_samples"] > 0
    assert payload["controller_alarm_events"] == 0
    assert payload["joint_specific_servo_alarm_code_available"] is False
    for row in rows:
        assert row["cpu"] >= 0
        assert row["cpu_migration_count"] >= 0
        assert row["controller_health_age_ns"] < 30_000_000
        expected = [
            math.remainder(command - measured, 2.0 * math.pi)
            for command, measured in zip(
                row["emitted_command_rad"], row["measured_joint_rad"], strict=True
            )
        ]
        assert row["emitted_minus_measured_tracking_difference_rad"] == pytest.approx(expected)


def test_async_health_query_block_does_not_extend_servo_cycle(tmp_path) -> None:
    metrics = tmp_path / "blocking-health-metrics.json"
    target = tmp_path / "blocking-health.sock"
    process = subprocess.Popen(
        [
            str(WORKER),
            "--mode",
            "joint-teleop-dry-run",
            "--duration-s",
            "0.50",
            "--target-socket",
            str(target),
            "--metrics-file",
            str(metrics),
            "--monitor-controller-health-each-cycle",
            "--controller-health-max-age-ms",
            "80",
        ],
        env=dict(os.environ, JAKA_FAKE_HEALTH_DELAY_MS="40"),
    )
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    with LatestTargetPublisher(target) as publisher:
        assert publisher.publish(joint_packet(1, (0.0,) * 6, allow_motion=True))
        for sequence in range(2, 8):
            time.sleep(0.025)
            assert publisher.publish(heartbeat_packet(sequence))
        now = time.monotonic_ns()
        assert publisher.publish(
            stop_target_packet(sequence=8, monotonic_ns=now)
        )
    assert process.wait(timeout=4) == 0
    payload = json.loads(metrics.read_text())
    assert payload["outcome"] == "operator_stop_command"
    assert payload["hard_timing_misses"] == 0
    assert payload["controller_health_monitor_async"] is True
    assert payload["controller_health_maximum_age_ns"] == 80_000_000
    assert payload["controller_health_samples"] > 0


def test_async_health_snapshot_expiry_is_a_hard_stop(tmp_path) -> None:
    metrics = tmp_path / "stale-health-metrics.json"
    target = tmp_path / "stale-health.sock"
    process = subprocess.Popen(
        [
            str(WORKER),
            "--mode",
            "joint-teleop-dry-run",
            "--duration-s",
            "0.50",
            "--target-socket",
            str(target),
            "--metrics-file",
            str(metrics),
            "--monitor-controller-health-each-cycle",
            "--controller-health-max-age-ms",
            "60",
        ],
        env=dict(os.environ, JAKA_FAKE_HEALTH_DELAY_MS="120"),
    )
    assert process.wait(timeout=4) == 2
    payload = json.loads(metrics.read_text())
    assert "controller health snapshot is stale" in payload["outcome"]
    assert payload["hard_timing_misses"] == 0
    assert payload["controller_health_monitor_async"] is True


def test_async_health_alarm_is_a_hard_stop(tmp_path) -> None:
    metrics = tmp_path / "alarm-health-metrics.json"
    result = subprocess.run(
        [
            str(WORKER),
            "--mode",
            "joint-teleop-dry-run",
            "--duration-s",
            "0.20",
            "--target-socket",
            str(tmp_path / "alarm-health.sock"),
            "--metrics-file",
            str(metrics),
            "--monitor-controller-health-each-cycle",
        ],
        env=dict(os.environ, JAKA_DH_FAKE_STATUS="collision"),
        check=False,
    )
    assert result.returncode == 2
    payload = json.loads(metrics.read_text())
    assert "controller collision alarm asserted" in payload["outcome"]
    assert payload["controller_alarm_events"] == 1
    assert payload["controller_health_monitor_async"] is True


def test_diagnostic_acceleration_abort_occurs_before_fake_sdk_call(tmp_path) -> None:
    metrics = tmp_path / "metrics.json"
    emitted = tmp_path / "emitted.jsonl"
    target = tmp_path / "target.sock"
    process = subprocess.Popen([
        str(WORKER), "--mode", "joint-teleop-dry-run", "--duration-s", "0.3",
        "--target-socket", str(target), "--metrics-file", str(metrics),
        "--emitted-points-file", str(emitted),
        "--diagnostic-joint-acceleration-boundary-rad-s2", str(4.0 * math.pi),
        "--abort-on-diagnostic-acceleration-boundary",
    ])
    deadline = time.monotonic() + 2
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.02)
    with LatestTargetPublisher(target) as publisher:
        assert publisher.publish(joint_packet(1, (0.0,) * 6, allow_motion=True))
        time.sleep(0.025)
        assert publisher.publish(joint_packet(2, (0.004,) + (0.0,) * 5, allow_motion=True))
    assert process.wait(timeout=3) == 2
    payload = json.loads(metrics.read_text())
    assert "acceleration boundary crossed before SDK call" in payload["outcome"]
    assert sum(payload["output_acceleration_boundary_rejections"]) >= 1
    rows = [json.loads(line) for line in emitted.read_text().splitlines()]
    assert rows
    assert all(row["joint_position_rad"][0] == pytest.approx(0.0) for row in rows)


def test_connected_health_monitor_uses_only_audited_sdk_calls() -> None:
    source = (ROOT / "native/jaka_servo_worker/main.cpp").read_text()
    assert "get_robot_status_simple(&status)" in source
    assert "is_in_estop(&estop)" in source
    assert "is_in_collision(&collision)" in source
    assert "get_joint_servo_alarm" not in source
    assert "class AsyncControllerHealthMonitor" in source
    assert "std::unique_ptr<AsyncControllerHealthMonitor>" in source
    assert "(samples.count % 2) == 0" not in source
    assert "cycle_health = backend->read_controller_health()" not in source
    assert "health_monitor->latest(cycle_start)" in source
    assert "controller health snapshot is stale" in source
    real_backend = source.split("class RealBackend final : public Backend", 1)[1]
    health_method = real_backend.split(
        "ControllerHealth read_controller_health() override", 1
    )[1].split("void classify_controller_fault", 1)[0]
    assert "get_robot_status_simple(&status)" in health_method
    assert "is_in_estop" not in health_method
    assert "is_in_collision" not in health_method
    classify_method = real_backend.split(
        "void classify_controller_fault(ControllerHealth& health) override", 1
    )[1].split("void solve_ik", 1)[0]
    assert "is_in_estop" in classify_method
    assert "is_in_collision" in classify_method


def test_quest_joint_teleop_rejects_excessive_startup_jump(tmp_path) -> None:
    result, metrics = run_new_mode(
        tmp_path,
        "joint-teleop-dry-run",
        lambda: joint_packet(
            1,
            (0.30, 0.0, 0.0, 0.0, 0.0, 0.0),
            allow_motion=True,
        ),
    )
    assert result.returncode == 2
    assert "exceeds bounded startup alignment offset" in metrics["outcome"]

    # joint-teleop 启动后会先发送当前 q0 的保持命令，因此 ServoJ
    # 调用次数不为零是正常现象。真正要验证的是：收到过大的外部
    # 启动跳变后，拒绝它在 q0 保持状态之上产生任何有意位移。
    assert metrics["maximum_intentional_command_delta_rad"] == 0.0
    assert metrics["maximum_joint_velocity_rad_s"] == 0.0
    assert metrics["maximum_observed_joint_delta_rad"] == 0.0
