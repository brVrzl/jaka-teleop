#!/usr/bin/env python3
"""Idempotent JAKA power/enable control without ServoJ or motion commands."""

from __future__ import annotations

import argparse
import importlib
import ipaddress
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable


State = tuple[int, int, int]
StatePredicate = Callable[[int, int, int], bool]


def checked(result: Any, operation: str) -> Any:
    """Return an SDK result only when its leading status code is success."""
    code = result.get(0) if isinstance(result, dict) else result[0]
    print(f"{operation}: {result}", flush=True)
    if code != 0:
        raise RuntimeError(f"{operation} failed: {result}")
    return result


def read_state(
    robot: Any,
    label: str,
    *,
    reject_estop: bool = False,
) -> State:
    """Read the controller's (estop, power, enabled) tuple."""
    result = checked(robot.get_robot_state(), label)
    value = result[1]
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise RuntimeError(f"{label} returned an invalid state: {value!r}")

    estop, power, enabled = (int(flag) for flag in value)
    if estop not in (0, 1) or power not in (0, 1) or enabled not in (0, 1):
        raise RuntimeError(f"{label} returned non-Boolean flags: {value!r}")
    if enabled and not power:
        raise RuntimeError(
            f"{label} returned an inconsistent state: "
            f"estop={estop} power={power} enabled={enabled}"
        )

    print(
        f"{label}_PARSED: "
        f"estop={estop} power={power} enabled={enabled}",
        flush=True,
    )
    if reject_estop and estop:
        raise RuntimeError("Emergency stop is active; refusing to enable or power on")
    return estop, power, enabled


def wait_for_state(
    robot: Any,
    predicate: StatePredicate,
    *,
    label: str,
    timeout_s: float,
    reject_estop: bool,
) -> State:
    """Poll until the requested state is observed."""
    deadline = time.monotonic() + timeout_s
    while True:
        state = read_state(robot, label, reject_estop=reject_estop)
        if predicate(*state):
            return state
        if time.monotonic() >= deadline:
            estop, power, enabled = state
            raise RuntimeError(
                "Timed out waiting for controller state: "
                f"estop={estop} power={power} enabled={enabled}"
            )
        time.sleep(0.5)


def prepare_sdk_environment() -> Path:
    """Return the SDK directory after loading it into the dynamic linker path."""
    root = Path(__file__).resolve().parents[1]
    arch = {"aarch64": "aarch64", "x86_64": "x86_64"}.get(platform.machine())
    if arch is None:
        raise RuntimeError(f"Unsupported host architecture: {platform.machine()}")

    sdk_dir = (
        root
        / "third_party"
        / "jaka_sdk"
        / "v2.2.7"
        / "linux"
        / "python3"
        / f"{arch}-linux-gnu"
    )
    required = (sdk_dir / "jkrc.so", sdk_dir / "libjakaAPI.so")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"JAKA SDK files not found: {missing}")

    configured = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    if str(sdk_dir) not in configured:
        environment = os.environ.copy()
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(sdk_dir), *[value for value in configured if value]]
        )
        os.execve(
            sys.executable,
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
            environment,
        )

    return sdk_dir


def load_robot(ip: str) -> Any:
    """Load the architecture-matched JAKA SDK and log in."""
    sdk_dir = prepare_sdk_environment()

    sys.path.insert(0, str(sdk_dir))
    jkrc = importlib.import_module("jkrc")
    robot = jkrc.RC(ip)
    checked(robot.login(), "LOGIN")
    return robot


def ensure_powered(robot: Any, timeout_s: float) -> State:
    """Ensure power=1; leave the existing enable state unchanged."""
    estop, power, enabled = read_state(
        robot,
        "POWER_BEFORE",
        reject_estop=True,
    )
    if power:
        print("POWER_ON: already powered", flush=True)
        return estop, power, enabled

    checked(robot.power_on(), "POWER_ON")
    return wait_for_state(
        robot,
        lambda e, p, en: p == 1,
        label="POWER_ON_POLL",
        timeout_s=timeout_s,
        reject_estop=True,
    )


def ensure_enabled(robot: Any, timeout_s: float) -> State:
    """Ensure enabled=1, powering the controller first when necessary."""
    _, power, enabled = read_state(
        robot,
        "ENABLE_BEFORE",
        reject_estop=True,
    )
    if not power:
        print("ENABLE: power is off; powering on first", flush=True)
        ensure_powered(robot, timeout_s)

    _, power, enabled = read_state(
        robot,
        "ENABLE_AFTER_POWER",
        reject_estop=True,
    )
    if enabled:
        print("ENABLE: already enabled", flush=True)
        return 0, power, enabled

    checked(robot.enable_robot(), "ENABLE_ROBOT")
    return wait_for_state(
        robot,
        lambda e, p, en: p == 1 and en == 1,
        label="ENABLE_POLL",
        timeout_s=timeout_s,
        reject_estop=True,
    )


def ensure_disabled(robot: Any, timeout_s: float) -> State:
    """Ensure enabled=0 without powering the controller on."""
    estop, power, enabled = read_state(
        robot,
        "DISABLE_BEFORE",
        reject_estop=False,
    )
    if not power:
        print("DISABLE: already powered off and disabled", flush=True)
        return estop, power, enabled
    if not enabled:
        print("DISABLE: already disabled; power remains on", flush=True)
        return estop, power, enabled

    checked(robot.disable_robot(), "DISABLE_ROBOT")
    return wait_for_state(
        robot,
        lambda e, p, en: p == 1 and en == 0,
        label="DISABLE_POLL",
        timeout_s=timeout_s,
        reject_estop=False,
    )


def ensure_powered_off(robot: Any, timeout_s: float) -> State:
    """Safely disable first when needed, then ensure power=0."""
    _, power, enabled = read_state(
        robot,
        "POWER_OFF_BEFORE",
        reject_estop=False,
    )
    if not power:
        print("POWER_OFF: already powered off", flush=True)
        return read_state(robot, "POWER_OFF_RESULT")
    if enabled:
        print("POWER_OFF: robot is enabled; disabling first", flush=True)
        ensure_disabled(robot, timeout_s)

    read_state(robot, "POWER_OFF_PRECONDITION")
    checked(robot.power_off(), "POWER_OFF")
    return wait_for_state(
        robot,
        lambda e, p, en: p == 0 and en == 0,
        label="POWER_OFF_POLL",
        timeout_s=timeout_s,
        reject_estop=False,
    )


def execute(robot: Any, operation: str, timeout_s: float) -> None:
    """Execute one state-aware operation."""
    if operation == "status":
        read_state(robot, "STATE")
        print(f"STATUS: {robot.get_robot_status_simple()}", flush=True)
        print("STATUS_ONLY: no write or motion command sent", flush=True)
        return

    if operation == "power-on":
        final = ensure_powered(robot, timeout_s)
    elif operation == "enable":
        final = ensure_enabled(robot, timeout_s)
    elif operation == "disable":
        final = ensure_disabled(robot, timeout_s)
    elif operation == "power-off":
        final = ensure_powered_off(robot, timeout_s)
    else:
        raise RuntimeError(f"Unsupported operation: {operation}")

    final = read_state(robot, "STATE_AFTER", reject_estop=False)
    print(f"STATUS_AFTER: {robot.get_robot_status_simple()}", flush=True)
    print(
        f"SUCCESS: operation={operation} "
        f"estop={final[0]} power={final[1]} enabled={final[2]}; "
        "no ServoJ or motion command was sent",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default="192.168.71.50")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument(
        "operation",
        choices=("status", "power-on", "enable", "disable", "power-off"),
        help=(
            "desired operation; commands are idempotent and may be repeated "
            "in any valid order"
        ),
    )
    args = parser.parse_args()

    ipaddress.IPv4Address(args.ip)
    if args.timeout_s <= 0.0:
        parser.error("--timeout-s must be positive")

    robot: Any | None = None
    try:
        robot = load_robot(args.ip)
        execute(robot, args.operation, args.timeout_s)
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    finally:
        if robot is not None:
            try:
                print(f"LOGOUT: {robot.logout()}", flush=True)
            except Exception as exc:
                print(
                    f"LOGOUT_ERROR: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )


if __name__ == "__main__":
    raise SystemExit(main())
