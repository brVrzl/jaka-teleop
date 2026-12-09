#!/usr/bin/env python3
"""Move one JAKA joint by a small visible amount and return to q0."""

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
from pathlib import Path

from teleoperation.contracts import ControllerState
from teleoperation.wire import (
    LatestTargetPublisher,
    WorkerStatusReceiver,
    joint_position_target_packet,
    stop_target_packet,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKER = ROOT / "build/jaka_servo_worker/jaka_servo_worker"
SERVO_PERIOD_NS = 24_000_000


def _worker_environment() -> dict[str, str]:
    environment = os.environ.copy()
    architecture = {"aarch64": "aarch64", "x86_64": "x86_64"}.get(
        platform.machine()
    )
    if architecture is not None:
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
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(ROOT / "src"),
            *[item for item in environment.get("PYTHONPATH", "").split(os.pathsep) if item],
        ]
    )
    return environment


def _smoothstep5(value: float) -> float:
    value = min(max(value, 0.0), 1.0)
    return value * value * value * (
        value * (value * 6.0 - 15.0) + 10.0
    )


def _motion_scale(
    elapsed_ns: int,
    *,
    initial_hold_ns: int,
    outward_ns: int,
    hold_ns: int,
    return_ns: int,
) -> float:
    if elapsed_ns < initial_hold_ns:
        return 0.0
    elapsed_ns -= initial_hold_ns
    if elapsed_ns < outward_ns:
        return _smoothstep5(elapsed_ns / outward_ns)
    elapsed_ns -= outward_ns
    if elapsed_ns < hold_ns:
        return 1.0
    elapsed_ns -= hold_ns
    if elapsed_ns < return_ns:
        return 1.0 - _smoothstep5(elapsed_ns / return_ns)
    return 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--robot-ip", default="192.168.71.50")
    parser.add_argument("--edg-state-ip", default="192.168.71.19")
    parser.add_argument("--joint", type=int, default=0, choices=range(6))
    parser.add_argument(
        "--additional-joints",
        type=int,
        nargs="*",
        default=(),
        choices=range(6),
    )
    parser.add_argument("--delta-rad", type=float, default=0.03)
    parser.add_argument("--outward-s", type=float, default=3.0)
    parser.add_argument("--hold-s", type=float, default=1.0)
    parser.add_argument("--return-s", type=float, default=3.0)
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs")
    args = parser.parse_args()

    if not 0.0 < abs(args.delta_rad) <= 0.05:
        parser.error("--delta-rad magnitude must be within (0, 0.05]")
    if args.outward_s <= 0.0 or args.return_s <= 0.0:
        parser.error("motion durations must be positive")
    if args.hold_s < 0.0:
        parser.error("--hold-s must be nonnegative")
    if not args.worker.is_file():
        raise SystemExit(f"missing Worker: {args.worker}")

    requested_joints = (args.joint, *args.additional_joints)
    if len(requested_joints) != len(set(requested_joints)):
        parser.error("joint indices must be unique")
    joints = tuple(requested_joints)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    metrics = args.log_dir / f"jaka-visible-probe-{stamp}.metrics.json"
    cycles = args.log_dir / f"jaka-visible-probe-{stamp}.native_cycles.jsonl"

    initial_hold_ns = 750_000_000
    outward_ns = int(args.outward_s * 1e9)
    hold_ns = int(args.hold_s * 1e9)
    return_ns = int(args.return_s * 1e9)
    final_hold_ns = 500_000_000
    total_ns = (
        initial_hold_ns
        + outward_ns
        + hold_ns
        + return_ns
        + final_hold_ns
    )
    worker_duration_s = total_ns / 1e9 + 4.0

    with tempfile.TemporaryDirectory(prefix="jaka_visible_probe_") as temporary:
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
            f"{worker_duration_s:.3f}",
            "--servo-step-num",
            "3",
            "--control-cpu",
            "6",
            "--status-every-cycles",
            "1",
            "--maximum-output-joint-velocity-rad-s",
            "0.02",
            "--diagnostic-joint-acceleration-boundary-rad-s2",
            "0.03",
            "--maximum-output-joint-acceleration-rad-s2",
            "0.05",
            "--output-joint-jerk-limit-rad-s3",
            "0.5",
        ]

        print(f"METRICS={metrics}")
        print(f"NATIVE_CYCLES={cycles}")
        print(
            f"JOINTS={[joint + 1 for joint in joints]} "
            f"DELTA_RAD={args.delta_rad} "
            f"DELTA_DEG={math.degrees(args.delta_rad):.4f}"
        )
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
            target_deadline = time.monotonic() + 8.0
            while not target_socket.exists():
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Worker exited during startup: {process.returncode}"
                    )
                if time.monotonic() >= target_deadline:
                    raise RuntimeError("Worker target socket did not appear")
                time.sleep(0.01)

            status = None
            status_deadline = time.monotonic() + 8.0
            while time.monotonic() < status_deadline:
                status = receiver.latest() or status
                if status is not None:
                    state = tuple(ControllerState)[status.state]
                    if state in {
                        ControllerState.CONNECTED,
                        ControllerState.ARMED,
                        ControllerState.HOLDING,
                    }:
                        break
                if process.poll() is not None:
                    raise RuntimeError(
                        "Worker exited before target submission: "
                        f"{process.returncode}"
                    )
                time.sleep(0.01)
            else:
                raise RuntimeError(
                    "Worker did not report connected/armed state"
                )

            q0 = tuple(float(value) for value in status.joint_position_rad)
            if len(q0) != 6 or not all(math.isfinite(value) for value in q0):
                raise RuntimeError("Worker reported an invalid live joint state")
            print(f"LIVE_Q0_RAD={list(q0)}")
            print(
                "EXPECTED_RETURN_RAD="
                f"{list(q0)}"
            )
            print(
                f"EXPECTED_MAX_ABS_RAD={abs(args.delta_rad):.12g}"
            )

            started_ns = time.monotonic_ns()
            next_deadline_ns = started_ns
            while True:
                elapsed_ns = time.monotonic_ns() - started_ns
                if elapsed_ns >= total_ns:
                    break
                if process.poll() is not None:
                    raise RuntimeError(
                        "Worker exited during trajectory: "
                        f"{process.returncode}"
                    )
                scale = _motion_scale(
                    elapsed_ns,
                    initial_hold_ns=initial_hold_ns,
                    outward_ns=outward_ns,
                    hold_ns=hold_ns,
                    return_ns=return_ns,
                )
                target = list(q0)
                for joint in joints:
                    target[joint] += args.delta_rad * scale
                publish(tuple(target))
                next_deadline_ns += SERVO_PERIOD_NS
                remaining_ns = next_deadline_ns - time.monotonic_ns()
                if remaining_ns > 0:
                    time.sleep(remaining_ns / 1e9)
                else:
                    next_deadline_ns = time.monotonic_ns()

            full_hold_deadline = time.monotonic() + final_hold_ns / 1e9
            while time.monotonic() < full_hold_deadline:
                publish(q0)
                time.sleep(SERVO_PERIOD_NS / 1e9)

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
        print("PROBE_METRICS")
        for key in (
            "servo_transport",
            "outcome",
            "error_code",
            "cleanup_error_code",
            "controller_error_code",
            "controller_enabled",
            "controller_emergency_stop",
            "controller_collision",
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


if __name__ == "__main__":
    raise SystemExit(main())
