#!/usr/bin/env python3
"""Read the JAKA controller's cached DH register values in a separate process."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import signal
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def feedback_record(feedback, query_start_ns: int, query_end_ns: int) -> dict:
    return {
        "schema": "jaka_dh_feedback_sidecar.v1",
        "query_start_ns": query_start_ns,
        "query_end_ns": query_end_ns,
        "sdk_result": 0,
        "valid": True,
        "initialization": feedback.initialization,
        "grip": feedback.grip,
        "position_permille": feedback.position_permille,
        "source": "controller_cache",
        "freshness_verified": False,
        "device_sample_ns": None,
    }


def run_feedback_loop(
    owner,
    output: Path,
    *,
    hz: float,
    stop: threading.Event,
    max_samples: int | None = None,
    clock=time.monotonic_ns,
    sleep=time.sleep,
) -> int:
    """Write read-only feedback rows until stopped."""
    if hz <= 0:
        raise ValueError("feedback rate must be positive")
    period_ns = int(1_000_000_000 / hz)
    next_ns = clock()
    count = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", buffering=1) as stream:
        while not stop.is_set() and (max_samples is None or count < max_samples):
            query_start_ns = clock()
            try:
                feedback = owner.read_feedback()
            except BaseException as exc:
                query_end_ns = clock()
                stream.write(
                    json.dumps(
                        {
                            "schema": "jaka_dh_feedback_sidecar.v1",
                            "query_start_ns": query_start_ns,
                            "query_end_ns": query_end_ns,
                            "sdk_result": -1,
                            "valid": False,
                            "error": str(exc),
                            "source": "controller_cache",
                            "freshness_verified": False,
                            "device_sample_ns": None,
                        }
                    )
                    + "\n"
                )
                raise
            query_end_ns = clock()
            stream.write(
                json.dumps(feedback_record(feedback, query_start_ns, query_end_ns))
                + "\n"
            )
            count += 1
            if max_samples is not None and count >= max_samples:
                break
            next_ns += period_ns
            delay_ns = next_ns - clock()
            if delay_ns > 0:
                sleep(delay_ns / 1_000_000_000)
    return count


def _tio_config(document: dict, sdk_library: Path):
    from dh_gripper.tio import TioConfig

    runtime = document.get("runtime", document)
    feedback = document.get("dh_feedback_sidecar", {})
    robot_ip = runtime.get("robot_ip")
    if not isinstance(robot_ip, str) or not robot_ip:
        raise ValueError("runtime.robot_ip is required")
    values = {
        "robot_ip": robot_ip,
        "model": "PGE-50-26-O-S-M1",
        "channel": 1,
        "slave_id": 1,
        "baudrate": 115200,
        "parity": 78,
        "signals": {
            "initialization": "init",
            "grip": "gripperstate",
            "position": "gripperpos",
        },
        "hardware_confirmed": True,
        "framing_confirmed": True,
        "firmware_version": "controller-cache-readonly",
    }
    values.update(feedback)
    return TioConfig.from_mapping(values)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--jaka-sdk",
        "--sdk",
        dest="jaka_sdk",
        type=Path,
        help="JAKA API library that exports the TIO controller-cache functions",
    )
    parser.add_argument("--hz", type=float, default=20.0)
    args = parser.parse_args(argv)

    import yaml
    from dh_gripper.tio import JakaTio, bundled_sdk

    document = yaml.safe_load(args.runtime_config.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("runtime config must be a YAML object")
    sdk_library = (
        args.jaka_sdk.resolve() if args.jaka_sdk is not None else bundled_sdk(ROOT)
    )
    if not sdk_library.is_file():
        raise FileNotFoundError(f"JAKA feedback SDK does not exist: {sdk_library}")
    config = _tio_config(document, sdk_library)
    stop = threading.Event()

    def request_stop(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    with JakaTio(config, sdk_library) as owner:
        count = run_feedback_loop(owner, args.output, hz=args.hz, stop=stop)
    print(
        json.dumps(
            {
                "status": "stopped",
                "samples": count,
                "output": str(args.output),
                "mode": "read_only_controller_cache",
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
