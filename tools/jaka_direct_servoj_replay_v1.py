#!/usr/bin/env python3
"""Replay recorded J1..J6 commands directly through JAKA servo_j.

This tool intentionally bypasses the Native Worker, IK, mapping, filtering,
and the joint resampler. It is a hardware diagnostic for comparing what the
JAKA controller does when it receives the exact recorded joint stream.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import signal
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TAU = 2.0 * math.pi
ABS_MOVE_MODE = 0


def _six(value: Any, name: str, line_number: int) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        raise ValueError(f"line {line_number}: {name} must contain six values")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"line {line_number}: {name} contains non-finite values")
    return result


def load_commands(path: Path) -> list[tuple[float, ...]]:
    commands: list[tuple[float, ...]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if "emitted_command_rad" not in row:
            continue
        commands.append(
            _six(row["emitted_command_rad"], "emitted_command_rad", line_number)
        )
    if not commands:
        raise ValueError(f"no emitted_command_rad rows found in {path}")
    return commands


def relative_commands(
    commands: list[tuple[float, ...]],
    live_q: tuple[float, ...],
    scale: float,
) -> list[tuple[float, ...]]:
    first = commands[0]
    result: list[tuple[float, ...]] = []
    for command in commands:
        result.append(
            tuple(
                live_q[joint]
                + scale * math.remainder(command[joint] - first[joint], TAU)
                for joint in range(6)
            )
        )
    return result


def densify_commands(
    commands: list[tuple[float, ...]],
    factor: int,
) -> list[tuple[float, ...]]:
    """Linearly interpolate points without changing trajectory duration."""
    if factor < 1:
        raise ValueError("densify factor must be at least one")
    if factor == 1 or len(commands) == 1:
        return list(commands)

    result: list[tuple[float, ...]] = []
    for start, end in zip(commands, commands[1:]):
        for step in range(factor):
            fraction = step / factor
            result.append(
                tuple(
                    start[joint] + fraction * (end[joint] - start[joint])
                    for joint in range(6)
                )
            )
    result.append(commands[-1])
    return result


def _smoothstep5(value: float) -> float:
    value = min(max(value, 0.0), 1.0)
    return value * value * value * (
        value * (value * 6.0 - 15.0) + 10.0
    )


def return_commands(
    start: tuple[float, ...],
    destination: tuple[float, ...],
    duration_ns: int,
    period_ns: int,
) -> list[tuple[float, ...]]:
    count = max(1, int(round(duration_ns / period_ns)))
    result: list[tuple[float, ...]] = []
    for index in range(1, count + 1):
        scale = _smoothstep5(index / count)
        result.append(
            tuple(
                start[joint]
                + scale * (destination[joint] - start[joint])
                for joint in range(6)
            )
        )
    return result


def summarize(
    commands: list[tuple[float, ...]],
    *,
    scale: float,
    period_ns: int,
) -> dict[str, Any]:
    first = commands[0]
    relative = [
        tuple(math.remainder(value - first[joint], TAU) for joint, value in enumerate(row))
        for row in commands
    ]
    maximum_excursion = [
        max(abs(row[joint]) for row in relative) for joint in range(6)
    ]
    maximum_adjacent = [0.0] * 6
    for previous, current in zip(relative, relative[1:]):
        for joint in range(6):
            maximum_adjacent[joint] = max(
                maximum_adjacent[joint],
                abs(math.remainder(current[joint] - previous[joint], TAU)),
            )

    return {
        "points": len(commands),
        "period_ms": period_ns / 1e6,
        "duration_s_without_final_hold": len(commands) * period_ns / 1e9,
        "scale": scale,
        "first_command_rad": first,
        "last_command_rad": commands[-1],
        "maximum_scaled_excursion_rad": [
            scale * value for value in maximum_excursion
        ],
        "maximum_scaled_adjacent_delta_rad": [
            scale * value for value in maximum_adjacent
        ],
        "maximum_scaled_adjacent_velocity_rad_s": [
            scale * value / (period_ns / 1e9) for value in maximum_adjacent
        ],
    }


def _result_code(result: Any) -> int:
    if isinstance(result, (tuple, list)) and result:
        return int(result[0])
    if isinstance(result, int):
        return result
    return 0


def _result_second(result: Any) -> Any:
    if isinstance(result, (tuple, list)) and len(result) > 1:
        return result[1]
    return None


def _require_success(result: Any, operation: str) -> Any:
    code = _result_code(result)
    if code != 0:
        raise RuntimeError(f"{operation} failed: {result!r}")
    return result


def _servo_move_enable(robot: Any, enabled: bool) -> Any:
    errors: list[str] = []
    for arguments in ((enabled, False), (enabled,)):
        try:
            return _require_success(
                robot.servo_move_enable(*arguments),
                f"servo_move_enable({arguments!r})",
            )
        except TypeError as exc:
            errors.append(str(exc))
    raise RuntimeError(
        "servo_move_enable accepted neither (enabled, False) nor (enabled): "
        + "; ".join(errors)
    )


def _actual_joint_position(robot: Any) -> tuple[float, ...]:
    result = _require_success(
        robot.get_actual_joint_position(), "get_actual_joint_position"
    )
    values = _result_second(result)
    return _six(values, "get_actual_joint_position", 0)


def _status(robot: Any) -> tuple[int, int, int, float, int, int]:
    result = _require_success(robot.get_robot_status(), "get_robot_status")
    values = _result_second(result)
    if not isinstance(values, (tuple, list)) or len(values) < 7:
        raise RuntimeError(f"unexpected get_robot_status result: {result!r}")
    return (
        int(values[0]),
        int(values[1]),
        int(values[3]),
        float(values[4]),
        int(values[5]),
        int(values[6]),
    )


def _motion_status(robot: Any) -> tuple[Any, dict[str, Any]]:
    result = _require_success(robot.get_motion_status(), "get_motion_status")
    values = _result_second(result)
    if not isinstance(values, tuple) or len(values) < 8:
        raise RuntimeError(f"unexpected get_motion_status result: {result!r}")
    parsed = {
        "motion_line": int(values[0]),
        "motion_line_sdk": int(values[1]),
        "inpos": int(values[2]),
        "err_add_line": int(values[3]),
        "queue": int(values[4]),
        "active_queue": int(values[5]),
        "queue_full": int(values[6]),
        "paused": int(values[7]),
    }
    return result, parsed


def replay(args: argparse.Namespace) -> int:
    period_ns = int(round(args.servo_period_ms * 1_000_000.0))
    if period_ns <= 0:
        raise ValueError("--servo-period-ms must be positive")
    if args.servo_step_num < 1:
        raise ValueError("--servo-step-num must be at least one")
    if args.densify_factor < 1:
        raise ValueError("--densify-factor must be at least one")
    if args.probe_every < 1:
        raise ValueError("--probe-every must be at least one")
    if args.queue_limit < 1:
        raise ValueError("--queue-limit must be at least one")

    commands = load_commands(args.telemetry.resolve())
    commands = densify_commands(commands, args.densify_factor)
    summary = summarize(commands, scale=args.scale, period_ns=period_ns)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    maximum_excursion = max(summary["maximum_scaled_excursion_rad"])
    if maximum_excursion > args.maximum_excursion_rad + 1e-12:
        raise RuntimeError(
            f"trajectory excursion {maximum_excursion:.6f} rad exceeds "
            f"safety gate {args.maximum_excursion_rad:.6f} rad"
        )

    architecture = platform.machine()
    sdk_dir = (
        args.sdk_root
        / f"{architecture}-linux-gnu"
    )
    if not (sdk_dir / "libjakaAPI.so").is_file():
        raise FileNotFoundError(f"JAKA SDK library not found under {sdk_dir}")
    sys.path.insert(0, str(sdk_dir))
    import jkrc  # type: ignore  # imported only when hardware is requested

    if not args.execute:
        print("INSPECT_ONLY: add --execute to enable ServoJ and replay")
        return 0

    if not args.yes:
        print(
            "\n确认工作区已清空、急停可触达。输入 YES 开始直接 ServoJ 重放：",
            end=" ",
            flush=True,
        )
        if sys.stdin.readline().strip() != "YES":
            print("已取消")
            return 0

    robot = jkrc.RC(args.robot_ip)
    _require_success(robot.login(), "login")
    servo_enabled = False
    stop_requested = False
    old_sigint = signal.getsignal(signal.SIGINT)

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)

    log_path = args.log_dir.resolve() / time.strftime(
        "jaka-direct-servoj-replay-%Y%m%d-%H%M%S.jsonl"
    )
    args.log_dir.mkdir(parents=True, exist_ok=True)

    try:
        errcode, inpos, enabled, rapidrate, protective_stop, emergency_stop = (
            _status(robot)
        )
        print(
            "STATE_BEFORE:",
            f"errcode={errcode}",
            f"inpos={inpos}",
            f"enabled={enabled}",
            f"rapidrate={rapidrate}",
            f"protective_stop={protective_stop}",
            f"emergency_stop={emergency_stop}",
        )
        if errcode != 0 or enabled != 1 or protective_stop != 0 or emergency_stop != 0:
            raise RuntimeError("controller is not in a safe enabled state")

        live_q = _actual_joint_position(robot)
        aligned = relative_commands(commands, live_q, args.scale)
        print(f"LIVE_Q0_RAD={list(live_q)}")
        print(
            f"OUTPUT_PERIOD_MS={args.servo_period_ms} "
            f"STEP_NUM={args.servo_step_num} "
            f"DENSIFY_FACTOR={args.densify_factor} "
            f"PROBE_EVERY={args.probe_every}"
        )

        _servo_move_enable(robot, True)
        servo_enabled = True
        in_servo = _require_success(robot.is_in_servomove(), "is_in_servomove")
        print(f"IS_IN_SERVOMOVE={_result_second(in_servo)!r}")
        if _result_second(in_servo) not in (True, 1):
            raise RuntimeError("SDK did not enter servo mode")

        maximum_queue = 0
        sequence = 0
        next_deadline_ns = time.monotonic_ns()
        last_measured = live_q
        _, last_motion_status = _motion_status(robot)

        def emit(target: tuple[float, ...], phase: str) -> None:
            nonlocal maximum_queue
            nonlocal last_measured
            nonlocal last_motion_status
            nonlocal next_deadline_ns
            nonlocal sequence

            command_start_ns = time.monotonic_ns()
            command_result = _require_success(
                robot.servo_j(target, ABS_MOVE_MODE, args.servo_step_num),
                "servo_j",
            )
            command_end_ns = time.monotonic_ns()
            queue_value = _result_second(command_result)
            queue_length = (
                int(queue_value)
                if isinstance(queue_value, (int, float))
                else None
            )
            if queue_length is not None:
                maximum_queue = max(maximum_queue, queue_length)

            sequence += 1
            should_probe = (
                args.probe_every == 1
                or sequence == 1
                or sequence % args.probe_every == 0
            )
            if should_probe:
                last_measured = _actual_joint_position(robot)
                motion_status_result, last_motion_status = _motion_status(robot)
                maximum_queue = max(maximum_queue, last_motion_status["queue"])
            else:
                motion_status_result = None

            output.write(
                json.dumps(
                    {
                        "sequence": sequence,
                        "phase": phase,
                        "command_start_ns": command_start_ns,
                        "command_end_ns": command_end_ns,
                        "command_duration_ns": command_end_ns - command_start_ns,
                        "queue_length": queue_length,
                        "servo_j_result": list(command_result)
                        if isinstance(command_result, tuple)
                        else command_result,
                        "motion_status_result": list(motion_status_result)
                        if isinstance(motion_status_result, tuple)
                        else motion_status_result,
                        "motion_status_probe": should_probe,
                        "motion_status": last_motion_status,
                        "command_rad": list(target),
                        "measured_joint_rad": list(last_measured),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            output.flush()

            effective_queue = (
                queue_length
                if queue_length is not None
                else last_motion_status["queue"]
            )
            if effective_queue > args.queue_limit:
                raise RuntimeError(
                    f"ServoJ queue reached {effective_queue} > {args.queue_limit}; "
                    "the command producer is outrunning the controller"
                )

            next_deadline_ns += period_ns
            remaining_ns = next_deadline_ns - time.monotonic_ns()
            if remaining_ns > 0:
                time.sleep(remaining_ns / 1e9)
            else:
                next_deadline_ns = time.monotonic_ns()

        with log_path.open("w", encoding="utf-8") as output:
            for target in aligned:
                if stop_requested:
                    break
                emit(target, "recorded")

            if not stop_requested and args.final_hold_s > 0.0:
                final_deadline_ns = (
                    time.monotonic_ns() + int(args.final_hold_s * 1e9)
                )
                while (
                    not stop_requested
                    and time.monotonic_ns() < final_deadline_ns
                ):
                    emit(aligned[-1], "recorded_final_hold")

            if not stop_requested and args.return_to_start_s > 0.0:
                for target in return_commands(
                    aligned[-1],
                    live_q,
                    int(args.return_to_start_s * 1e9),
                    period_ns,
                ):
                    if stop_requested:
                        break
                    emit(target, "return_to_start")

            if not stop_requested and args.return_hold_s > 0.0:
                return_deadline_ns = (
                    time.monotonic_ns() + int(args.return_hold_s * 1e9)
                )
                while (
                    not stop_requested
                    and time.monotonic_ns() < return_deadline_ns
                ):
                    emit(live_q, "return_final_hold")

        final_q = _actual_joint_position(robot)
        print(f"REPLAY_LOG={log_path}")
        print(f"POINTS_SENT={sequence}")
        print(f"MAXIMUM_SERVOJ_QUEUE={maximum_queue}")
        print(f"FINAL_Q_RAD={list(final_q)}")
        print(
            "FINAL_DELTA_FROM_START_RAD="
            f"{[math.remainder(final_q[i] - live_q[i], TAU) for i in range(6)]}"
        )
        return 130 if stop_requested else 0
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        if servo_enabled:
            try:
                print("SERVO_MOVE_ENABLE_FALSE =", robot.servo_move_enable(False))
            except Exception as exc:
                print("SERVO_MOVE_DISABLE_ERROR =", repr(exc))
        try:
            print("LOGOUT =", robot.logout())
        except Exception as exc:
            print("LOGOUT_ERROR =", repr(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--robot-ip", default="192.168.71.50")
    parser.add_argument(
        "--sdk-root",
        type=Path,
        default=(
            ROOT
            / "third_party"
            / "jaka_sdk"
            / "v2.2.7"
            / "linux"
            / "python3"
        ),
    )
    parser.add_argument("--servo-period-ms", type=float, default=24.0)
    parser.add_argument("--servo-step-num", type=int, default=3)
    parser.add_argument(
        "--densify-factor",
        type=int,
        default=1,
        help="linearly interpolate each recorded interval into this many points",
    )
    parser.add_argument(
        "--probe-every",
        type=int,
        default=1,
        help="read measured state after every Nth ServoJ command",
    )
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--maximum-excursion-rad", type=float, default=0.03)
    parser.add_argument("--queue-limit", type=int, default=20)
    parser.add_argument("--final-hold-s", type=float, default=0.0)
    parser.add_argument("--return-to-start-s", type=float, default=0.0)
    parser.add_argument("--return-hold-s", type=float, default=0.0)
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    if not 0.0 < args.scale <= 1.0:
        parser.error("--scale must be in (0, 1]")
    if args.maximum_excursion_rad <= 0.0:
        parser.error("--maximum-excursion-rad must be positive")
    if args.final_hold_s < 0.0:
        parser.error("--final-hold-s must be nonnegative")
    if args.return_to_start_s < 0.0:
        parser.error("--return-to-start-s must be nonnegative")
    if args.return_hold_s < 0.0:
        parser.error("--return-hold-s must be nonnegative")

    try:
        return replay(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
