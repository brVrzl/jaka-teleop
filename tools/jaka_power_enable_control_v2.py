#!/usr/bin/env python3
"""Control JAKA power and enable state without ServoJ or motion commands."""

from __future__ import annotations

import argparse
import importlib
import ipaddress
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable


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
) -> tuple[int, int, int]:
    """Read the controller's (estop, power, enabled) tuple."""
    result = checked(robot.get_robot_state(), label)
    state = result[1]
    if not isinstance(state, (tuple, list)) or len(state) != 3:
        raise RuntimeError(f"{label} returned an invalid state: {state!r}")

    estop, power, enabled = (int(value) for value in state)
    if estop not in (0, 1) or power not in (0, 1) or enabled not in (0, 1):
        raise RuntimeError(f"{label} returned non-Boolean flags: {state!r}")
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
        raise RuntimeError("Emergency stop is active; refusing this operation")
    return estop, power, enabled


def wait_for_state(
    robot: Any,
    predicate: StatePredicate,
    *,
    label: str,
    timeout_s: float,
    reject_estop: bool,
) -> tuple[int, int, int]:
    """Poll until a state predicate is satisfied."""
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


def load_robot(ip: str) -> Any:
    """Load the architecture-matched JAKA SDK and log in."""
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
    if not (sdk_dir / "jkrc.so").is_file():
        raise RuntimeError(f"JAKA Python SDK not found: {sdk_dir}")

    sys.path.insert(0, str(sdk_dir))
    jkrc = importlib.import_module("jkrc")
    robot = jkrc.RC(ip)
    checked(robot.login(), "LOGIN")
    return robot


def execute(robot: Any, operation: str, timeout_s: float) -> None:
    """Execute exactly one requested power/enable state transition."""
    if operation == "status":
        read_state(robot, "STATE")
        print(f"STATUS: {robot.get_robot_status_simple()}", flush=True)
        print("STATUS_ONLY: no write or motion command sent", flush=True)
        return

    estop, power, enabled = read_state(
        robot,
        "STATE_BEFORE",
        reject_estop=operation in {"power-on", "enable"},
    )

    if operation == "power-on":
        if enabled:
            raise RuntimeError(
                "Robot is already enabled; power-on requires enabled=0"
            )
        if power:
            print("POWER_ON: robot is already powered", flush=True)
        else:
            checked(robot.power_on(), "POWER_ON")
            read_state(robot, "POWER_ON_ACK")
        wait_for_state(
            robot,
            lambda e, p, _: p == 1,
            label="POWER_ON_POLL",
            timeout_s=timeout_s,
            reject_estop=True,
        )

    elif operation == "enable":
        if not power:
            raise RuntimeError(
                "Robot is not powered; run the power-on operation first"
            )
        if enabled:
            print("ENABLE: robot is already enabled", flush=True)
        else:
            checked(robot.enable_robot(), "ENABLE_ROBOT")
            read_state(robot, "ENABLE_ACK")
        wait_for_state(
            robot,
            lambda e, p, en: p == 1 and en == 1,
            label="ENABLE_POLL",
            timeout_s=timeout_s,
            reject_estop=True,
        )

    elif operation == "disable":
        if not enabled:
            print("DISABLE: robot is already disabled", flush=True)
        else:
            checked(robot.disable_robot(), "DISABLE_ROBOT")
            read_state(robot, "DISABLE_ACK")
        wait_for_state(
            robot,
            lambda e, p, en: p == 1 and en == 0,
            label="DISABLE_POLL",
            timeout_s=timeout_s,
            reject_estop=False,
        )

    elif operation == "power-off":
        if enabled:
            raise RuntimeError(
                "Robot is still enabled; run the disable operation first"
            )
        if not power:
            print("POWER_OFF: robot is already powered off", flush=True)
        else:
            checked(robot.power_off(), "POWER_OFF")
            read_state(robot, "POWER_OFF_ACK")
        wait_for_state(
            robot,
            lambda e, p, en: p == 0 and en == 0,
            label="POWER_OFF_POLL",
            timeout_s=timeout_s,
            reject_estop=False,
        )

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
