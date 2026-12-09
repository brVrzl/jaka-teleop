#!/usr/bin/env python3
"""Send one bounded joint trajectory through the production Worker socket."""

from __future__ import annotations

import glob
import json
import math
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
WORKER = ROOT / "build/jaka_servo_worker/jaka_servo_worker"
ROBOT_IP = "192.168.71.50"
EDG_STATE_IP = "192.168.71.19"
SERVO_PERIOD_NS = 24_000_000
DELTA_RAD = 0.001


def _latest_direct_q0() -> tuple[float, ...]:
    paths = glob.glob(str(ROOT / "logs/jaka-direct-step3-*.json"))
    if not paths:
        raise RuntimeError(
            "missing logs/jaka-direct-step3-*.json; run the direct step3 test first"
        )
    data = json.loads(
        Path(max(paths, key=lambda path: Path(path).stat().st_mtime)).read_text(
            encoding="utf-8"
        )
    )
    joints = tuple(float(value) for value in data["pre_edg_measured_joint_position_rad"])
    if len(joints) != 6 or not all(math.isfinite(value) for value in joints):
        raise RuntimeError("latest direct-test joint state is invalid")
    return joints


def _smoothstep5(value: float) -> float:
    value = min(max(value, 0.0), 1.0)
    return value * value * value * (
        value * (value * 6.0 - 15.0) + 10.0
    )


def main() -> int:
    if not WORKER.is_file():
        raise SystemExit(f"missing Worker: {WORKER}")

    q0 = _latest_direct_q0()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    metrics = ROOT / f"logs/jaka-external-joint-{stamp}.json"

    with tempfile.TemporaryDirectory(prefix="jaka_external_joint_") as temporary:
        temp = Path(temporary)
        target_socket = temp / "target.sock"
        status_socket = temp / "status.sock"
        receiver = WorkerStatusReceiver(status_socket)
        publisher = LatestTargetPublisher(target_socket)

        arguments = [
            str(WORKER),
            "--mode",
            "joint-teleop",
            "--hardware",
            "--servo-transport",
            "legacy-servoj",
            "--robot-ip",
            ROBOT_IP,
            "--edg-state-ip",
            EDG_STATE_IP,
            "--target-socket",
            str(target_socket),
            "--status-socket",
            str(status_socket),
            "--metrics-file",
            str(metrics),
            "--duration-s",
            "10",
            "--servo-step-num",
            "3",
            "--control-cpu",
            "6",
            "--status-every-cycles",
            "1",
            "--maximum-output-joint-velocity-rad-s",
            "0.01",
            "--diagnostic-joint-acceleration-boundary-rad-s2",
            "0.03",
            "--maximum-output-joint-acceleration-rad-s2",
            "0.05",
            "--output-joint-jerk-limit-rad-s3",
            "0.5",
        ]

        print(f"q0={q0}", flush=True)
        print(f"metrics={metrics}", flush=True)
        print("Starting external-joint stream test", flush=True)
        process = subprocess.Popen(arguments)
        sequence = 0
        terminal_status = None

        def publish(joints: tuple[float, ...]) -> None:
            nonlocal sequence
            sequence += 1
            now = time.monotonic_ns()
            packet = joint_position_target_packet(
                sequence=sequence,
                joint_position_rad=joints,
                local_receive_ns=now,
                processing_ns=now,
                dispatch_ns=now,
                allow_motion=True,
            )
            if not publisher.publish(packet):
                raise RuntimeError(f"target publish failed at sequence {sequence}")

        try:
            target_socket_deadline = time.monotonic() + 5.0
            while not target_socket.exists():
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Worker exited during startup: {process.returncode}"
                    )
                if time.monotonic() >= target_socket_deadline:
                    raise RuntimeError("Worker target socket did not appear")
                time.sleep(0.01)

            state_deadline = time.monotonic() + 5.0
            while time.monotonic() < state_deadline:
                terminal_status = receiver.latest() or terminal_status
                if terminal_status is not None:
                    state = tuple(ControllerState)[terminal_status.state]
                    if state in {
                        ControllerState.CONNECTED,
                        ControllerState.ARMED,
                        ControllerState.HOLDING,
                    }:
                        break
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Worker exited before target submission: {process.returncode}"
                    )
                time.sleep(0.01)
            else:
                raise RuntimeError("Worker did not report connected/armed state")

            q0 = tuple(float(value) for value in terminal_status.joint_position_rad)
            if len(q0) != 6 or not all(math.isfinite(value) for value in q0):
                raise RuntimeError("Worker reported an invalid live joint state")
            print(f"live_q0={q0}", flush=True)

            started = time.monotonic_ns()
            next_deadline = started
            initial_hold_ns = 750_000_000
            motion_ns = 1_500_000_000
            middle_hold_ns = 3_000_000_000
            total_ns = initial_hold_ns + 2 * motion_ns + middle_hold_ns + 500_000_000

            while True:
                elapsed = time.monotonic_ns() - started
                if elapsed >= total_ns:
                    break

                scale = 0.0
                if elapsed < initial_hold_ns:
                    scale = 0.0
                elif elapsed < initial_hold_ns + motion_ns:
                    scale = _smoothstep5(
                        (elapsed - initial_hold_ns) / motion_ns
                    )
                elif elapsed < initial_hold_ns + motion_ns + middle_hold_ns:
                    scale = 1.0
                elif elapsed < initial_hold_ns + 2 * motion_ns + middle_hold_ns:
                    scale = 1.0 - _smoothstep5(
                        (
                            elapsed
                            - initial_hold_ns
                            - motion_ns
                            - middle_hold_ns
                        )
                        / motion_ns
                    )

                joints = list(q0)
                joints[0] += DELTA_RAD * scale
                publish(tuple(joints))

                terminal_status = receiver.latest() or terminal_status
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Worker exited during trajectory: {process.returncode}"
                    )

                next_deadline += SERVO_PERIOD_NS
                remaining = (next_deadline - time.monotonic_ns()) / 1e9
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    next_deadline = time.monotonic_ns()

            publish(q0)
            stop_sequence = sequence + 1
            publisher.publish(
                stop_target_packet(
                    sequence=stop_sequence,
                    monotonic_ns=time.monotonic_ns(),
                )
            )
            return_code = process.wait(timeout=5.0)
            print(f"worker_exit={return_code}", flush=True)
        except KeyboardInterrupt:
            process.send_signal(signal.SIGINT)
            return_code = process.wait(timeout=5.0)
            print(f"worker_exit={return_code}", flush=True)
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
        keys = (
            "servo_transport",
            "outcome",
            "error_code",
            "cleanup_error_code",
            "controller_error_code",
            "requested_period_ns",
            "accepted_targets",
            "resampler_emitted_points",
            "resampler_destination_switches",
            "maximum_intentional_command_delta_rad",
            "maximum_observed_joint_delta_rad",
            "maximum_observed_joint_delta_rad_per_joint",
            "maximum_tracking_difference_rad",
            "final_resampler_endpoint_error_rad",
            "missed_deadlines",
            "hard_timing_misses",
            "terminal_timing_fault",
        )
        for key in keys:
            print(f"{key} = {data.get(key)!r}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
