#!/usr/bin/env python3
"""Inspect and optionally replay J1..J6 commands from Native Worker telemetry."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import signal
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from teleoperation.contracts import ControllerState
from teleoperation.wire import (
    LatestTargetPublisher,
    StatusFlags,
    WorkerStatusReceiver,
    joint_position_target_packet,
    stop_target_packet,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKER = ROOT / "build/jaka_servo_worker/jaka_servo_worker"
TAU = 2.0 * math.pi


def _worker_environment() -> dict[str, str]:
    environment = os.environ.copy()
    architecture = {"aarch64": "aarch64", "x86_64": "x86_64"}.get(
        platform.machine()
    )
    if architecture is None:
        return environment
    sdk_dir = (
        ROOT
        / "third_party"
        / "jaka_sdk"
        / "v2.2.7"
        / "linux"
        / "python3"
        / f"{architecture}-linux-gnu"
    )
    if (sdk_dir / "libjakaAPI.so").is_file():
        current = environment.get("LD_LIBRARY_PATH", "")
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(sdk_dir), *[item for item in current.split(os.pathsep) if item]]
        )
    return environment


def _six(value: Any, name: str, line_number: int) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        raise ValueError(f"line {line_number}: {name} must contain six values")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"line {line_number}: {name} contains non-finite values")
    return result


def load_commands(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    total_rows = 0
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        total_rows += 1
        record = json.loads(line)
        if "emitted_command_rad" not in record:
            continue
        measured = record.get("measured_joint_rad", [0.0] * 6)
        rows.append(
            {
                "command_ns": int(record.get("command_ns", 0) or 0),
                "event": str(record.get("output_event", "unknown")),
                "command": _six(
                    record["emitted_command_rad"],
                    "emitted_command_rad",
                    line_number,
                ),
                "measured": _six(
                    measured,
                    "measured_joint_rad",
                    line_number,
                ),
            }
        )
    if not rows:
        raise ValueError(f"no emitted_command_rad rows found in {path}")
    return rows, total_rows


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    first = rows[0]["command"]
    last = rows[-1]["command"]
    path_length = [0.0] * 6
    maximum_adjacent = [0.0] * 6
    reversals = [0] * 6
    previous_sign = [0] * 6

    for previous, current in zip(rows, rows[1:]):
        for joint in range(6):
            delta = math.remainder(
                current["command"][joint] - previous["command"][joint],
                TAU,
            )
            path_length[joint] += abs(delta)
            maximum_adjacent[joint] = max(
                maximum_adjacent[joint], abs(delta)
            )
            sign = 1 if delta > 1e-12 else (-1 if delta < -1e-12 else 0)
            if sign and previous_sign[joint] and sign != previous_sign[joint]:
                reversals[joint] += 1
            if sign:
                previous_sign[joint] = sign

    measured_first = rows[0]["measured"]
    measured_last = rows[-1]["measured"]
    observed_change = [
        abs(math.remainder(measured_last[i] - measured_first[i], TAU))
        for i in range(6)
    ]
    periods = [
        later["command_ns"] - earlier["command_ns"]
        for earlier, later in zip(rows, rows[1:])
        if earlier["command_ns"] > 0
        and later["command_ns"] >= earlier["command_ns"]
    ]

    return {
        "records": len(rows),
        "events": dict(Counter(row["event"] for row in rows)),
        "first_command_rad": first,
        "last_command_rad": last,
        "net_from_first_rad": [
            math.remainder(last[i] - first[i], TAU) for i in range(6)
        ],
        "path_length_rad": path_length,
        "maximum_adjacent_rad": maximum_adjacent,
        "direction_reversals": reversals,
        "first_measured_rad": measured_first,
        "last_measured_rad": measured_last,
        "rounded_observed_change_rad": observed_change,
        "command_period_median_ns": (
            sorted(periods)[len(periods) // 2] if periods else 0
        ),
    }


def wait_for_worker(
    process: subprocess.Popen[str],
    target_socket: Path,
    receiver: WorkerStatusReceiver,
    timeout_s: float,
) -> Any:
    deadline = time.monotonic() + timeout_s
    latest = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Worker exited during startup: {process.returncode}"
            )
        if target_socket.exists():
            latest = receiver.latest() or latest
            if latest is not None:
                state = tuple(ControllerState)[latest.state]
                if state in {
                    ControllerState.CONNECTED,
                    ControllerState.ARMED,
                    ControllerState.HOLDING,
                }:
                    return latest
        time.sleep(0.01)
    raise RuntimeError("Worker did not report a ready controller state")


def replay(args: argparse.Namespace, rows: list[dict[str, Any]]) -> int:
    if not args.execute:
        print("INSPECT_ONLY: hardware not started; add --execute to replay")
        return 0
    if args.speed <= 0.0:
        raise ValueError("--speed must be positive")
    if args.servo_period_ms <= 0.0:
        raise ValueError("--servo-period-ms must be positive")
    if not args.worker.is_file():
        raise FileNotFoundError(f"Worker not found: {args.worker}")
    if args.maximum_points is not None:
        if args.maximum_points <= 0:
            raise ValueError("--maximum-points must be positive")
        rows = rows[: args.maximum_points]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = args.log_dir.resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    prefix = log_dir / f"jaka-recorded-joints-replay-{stamp}"
    metrics = prefix.with_suffix(".metrics.json")
    cycles = prefix.with_suffix(".native_cycles.jsonl")
    period_ns = int(round(args.servo_period_ms * 1_000_000.0 / args.speed))
    duration_s = len(rows) * period_ns / 1e9 + 8.0

    with tempfile.TemporaryDirectory(prefix="jaka_recorded_replay_") as temporary:
        temp = Path(temporary)
        target_socket = temp / "target.sock"
        status_socket = temp / "status.sock"
        receiver = WorkerStatusReceiver(status_socket)
        publisher = LatestTargetPublisher(target_socket)
        command = [
            str(args.worker),
            "--mode",
            "joint-teleop",
            "--hardware",
            "--servo-transport",
            "legacy-servoj",
            "--robot-ip",
            args.robot_ip,
            "--edg-state-ip",
            args.edg_state_ip,
            "--target-socket",
            str(target_socket),
            "--status-socket",
            str(status_socket),
            "--metrics-file",
            str(metrics),
            "--cycle-telemetry-file",
            str(cycles),
            "--duration-s",
            f"{duration_s:.3f}",
            "--servo-step-num",
            "3",
            "--control-cpu",
            "6",
            "--status-every-cycles",
            "1",
            "--maximum-output-joint-velocity-rad-s",
            str(args.maximum_joint_velocity_rad_s),
            "--diagnostic-joint-acceleration-boundary-rad-s2",
            "0.03",
            "--maximum-output-joint-acceleration-rad-s2",
            "0.05",
            "--output-joint-jerk-limit-rad-s3",
            "0.5",
            "--monitor-controller-health-each-cycle",
        ]

        print(f"METRICS={metrics}")
        print(f"NATIVE_CYCLES={cycles}")
        process = subprocess.Popen(
            command,
            text=True,
            env=_worker_environment(),
        )
        sequence = 0

        def publish(joints: tuple[float, ...]) -> None:
            nonlocal sequence
            sequence += 1
            now_ns = time.monotonic_ns()
            packet = joint_position_target_packet(
                sequence=sequence,
                joint_position_rad=joints,
                local_receive_ns=now_ns,
                processing_ns=now_ns,
                dispatch_ns=now_ns,
                allow_motion=True,
            )
            if not publisher.publish(packet):
                raise RuntimeError(
                    f"target publish failed at sequence {sequence}"
                )

        try:
            status = wait_for_worker(
                process, target_socket, receiver, timeout_s=8.0
            )
            live_q = tuple(float(value) for value in status.joint_position_rad)
            if len(live_q) != 6 or not all(
                math.isfinite(value) for value in live_q
            ):
                raise RuntimeError("Worker returned an invalid live joint state")
            flags = StatusFlags(status.flags)
            if not flags & StatusFlags.CONNECTED:
                raise RuntimeError("Worker did not report a connected controller")

            original_first = rows[0]["command"]
            start_offset = tuple(
                math.remainder(original_first[i] - live_q[i], TAU)
                for i in range(6)
            )
            maximum_offset = max(abs(value) for value in start_offset)
            print(f"LIVE_Q0_RAD={list(live_q)}")
            print(f"START_ALIGNMENT_OFFSET_RAD={list(start_offset)}")
            print(f"MAXIMUM_START_OFFSET_RAD={maximum_offset:.12g}")
            if maximum_offset > args.maximum_start_offset_rad:
                raise RuntimeError(
                    "recorded trajectory starts too far from the current "
                    f"robot pose: {maximum_offset:.6f} rad > "
                    f"{args.maximum_start_offset_rad:.6f} rad"
                )

            aligned = [
                tuple(
                    live_q[i]
                    + math.remainder(row["command"][i] - original_first[i], TAU)
                    for i in range(6)
                )
                for row in rows
            ]

            print(
                f"REPLAY_POINTS={len(aligned)} PERIOD_NS={period_ns} "
                f"SPEED={args.speed}"
            )
            next_deadline = time.monotonic_ns()
            for joints in aligned:
                if process.poll() is not None:
                    raise RuntimeError(
                        "Worker exited during replay: "
                        f"{process.returncode}"
                    )
                publish(joints)
                next_deadline += period_ns
                remaining = (next_deadline - time.monotonic_ns()) / 1e9
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    next_deadline = time.monotonic_ns()

            hold_deadline = time.monotonic() + args.final_hold_s
            while time.monotonic() < hold_deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        "Worker exited during final hold: "
                        f"{process.returncode}"
                    )
                publish(aligned[-1])
                time.sleep(period_ns / 1e9)

            publisher.publish(
                stop_target_packet(
                    sequence=sequence + 1,
                    monotonic_ns=time.monotonic_ns(),
                )
            )
            print(f"WORKER_EXIT={process.wait(timeout=8.0)}")
        except KeyboardInterrupt:
            process.send_signal(signal.SIGINT)
            print(f"WORKER_EXIT={process.wait(timeout=8.0)}")
            return 130
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.0)
            publisher.close()
            receiver.close()

    if metrics.is_file():
        data = json.loads(metrics.read_text(encoding="utf-8"))
        print("REPLAY_METRICS")
        for key in (
            "servo_transport",
            "outcome",
            "error_code",
            "cleanup_error_code",
            "controller_error_code",
            "controller_enabled",
            "accepted_targets",
            "resampler_emitted_points",
            "maximum_intentional_command_delta_rad",
            "maximum_observed_joint_delta_rad",
            "maximum_observed_joint_delta_rad_per_joint",
            "maximum_tracking_difference_rad",
            "final_resampler_endpoint_error_rad",
            "missed_deadlines",
            "hard_timing_misses",
            "terminal_timing_fault",
        ):
            print(f"{key} = {data.get(key)!r}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--robot-ip", default="192.168.71.50")
    parser.add_argument("--edg-state-ip", default="192.168.71.19")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--servo-period-ms", type=float, default=24.0)
    parser.add_argument("--maximum-points", type=int)
    parser.add_argument("--maximum-start-offset-rad", type=float, default=0.01)
    parser.add_argument(
        "--maximum-joint-velocity-rad-s", type=float, default=0.05
    )
    parser.add_argument("--final-hold-s", type=float, default=1.0)
    args = parser.parse_args()

    if args.maximum_start_offset_rad < 0.0:
        parser.error("--maximum-start-offset-rad must be nonnegative")
    if args.final_hold_s < 0.0:
        parser.error("--final-hold-s must be nonnegative")

    rows, total_rows = load_commands(args.telemetry.resolve())
    print(f"TELEMETRY={args.telemetry.resolve()}")
    print(f"TOTAL_ROWS={total_rows} COMMAND_ROWS={len(rows)}")
    print(json.dumps(analyze(rows), indent=2, ensure_ascii=False))
    try:
        return replay(args, rows)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
