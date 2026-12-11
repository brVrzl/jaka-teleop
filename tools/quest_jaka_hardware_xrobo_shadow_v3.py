#!/usr/bin/env python3
# Native acceleration-transition faults are classified explicitly; the legacy
# accepted_target_transport_failure label is retained only for compatibility
# with older summaries and is never used for this event.
"""Run bounded Quest/JAKA teleoperation or the XRobo connected joint-shadow path.

The shared Python target-generation session feeds either the arm-only JAKA
adapter or the combined JAKA/RH56 path. Historical commissioning and research
stages are intentionally not part of this operator entry point.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from collections import deque
import json
import math
import os
from pathlib import Path
import queue
import resource
import signal
import subprocess
import sys
import tempfile
import threading
import time

from quest_jaka_sim import (
    ReplayConfig,
    SharedJakaTargetGenerator,
    with_physical_rh56_retarget,
)
from quest_jaka_sim.simulation import build_viewer_mjcf
from quest_jaka_sim.smooth_session_xrobo_shadow_v1 import SmoothQuestJakaSession
from quest_jaka_sim.live_controller import LiveQuestControllerRouter
from quest_jaka_sim.live_input import QuestDatagramReceiverWorker
from teleoperation.contracts import ControllerState
from teleoperation.jaka.quest_adapter import JakaAcceptedJointTargetAdapter
from teleoperation.runtime.arm_only import ArmOnlyRuntime, NativeWorkerProcess
from teleoperation.wire import LatestTargetPublisher, StatusFlags, WorkerStatusPacket, WorkerStatusReceiver
from teleoperation.output_feasibility import (
    NATIVE_DEFENSIVE_OUTPUT_JERK_LIMIT_RAD_S3,
)
from embodiment_core.config import load_yaml, validate_runtime_config
from embodiment_core.doctor import repository_root
from episode_dataset.collector import CaptureState
from episode_dataset.episode import (
    ControlSample,
    EpisodeStatus,
    PHYSICAL_SCHEMA_VERSION,
)
from episode_dataset.runtime import EpisodeDataRuntime
from rh56_driver.pc_direct_control import (
    HandOperation,
    RH56PcDirectControl,
    inspect_serial_device,
    require_serial_by_id_path,
)
from rh56_driver.pc_direct_worker import RH56PcDirectWorker
from rh56_driver.serial_backend import RH56SerialBackend
from rh56_driver.telemetry import AsyncJsonlRecorder, BoundedJsonlRecorder


COMBINED_CONTROL_REALTIME_PRIORITY = 10
RECOVERABLE_CLUTCH_STAGES = frozenset((
    "bounded-normal-teleop",
    "combined-normal-teleop",
))


def _servo_transport_worker_args(servo_transport: object) -> list[str]:
    """Preserve the worker's EDG default while supporting explicit ServoJ."""

    if servo_transport not in {"edg", "legacy-servoj"}:
        raise ValueError("servo_transport must be edg or legacy-servoj")
    if servo_transport == "edg":
        return []
    return ["--servo-transport", "legacy-servoj"]


class _AsyncEventLog:
    """Bounded event-log sink; producer publication is strictly non-blocking."""

    def __init__(self, path: Path, *, capacity: int = 256) -> None:
        self.path = path
        self._queue: queue.Queue[dict[str, object] | None] = queue.Queue(maxsize=capacity)
        self._stop = threading.Event()
        self.drop_count = 0
        self.error_count = 0
        self._file = None
        self._started = False
        self._thread = threading.Thread(target=self._run, name="teleop-event-log", daemon=True)

    def __enter__(self) -> "_AsyncEventLog":
        try:
            self._file = self.path.open("x", encoding="utf-8")
            self._thread.start()
            self._started = True
        except BaseException:
            self.error_count += 1
            if self._file is not None:
                try:
                    self._file.close()
                except BaseException:
                    self.error_count += 1
            self._file = None
        return self

    def write(self, record: dict[str, object]) -> None:
        if not self._started:
            return
        try:
            self._queue.put_nowait(dict(record))
        except queue.Full:
            self.drop_count += 1

    def __exit__(self, *_: object) -> None:
        if not self._started:
            return
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            self.drop_count += self._queue.qsize()
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            self.error_count += 1
        if self._file is not None:
            try:
                self._file.close()
            except BaseException:
                self.error_count += 1
            finally:
                self._file = None

    def _run(self) -> None:
        assert self._file is not None
        while True:
            record = self._queue.get()
            try:
                if record is None:
                    return
                self._file.write(json.dumps(record, sort_keys=True) + "\n")
                self._file.flush()
            except Exception:
                self.error_count += 1
            finally:
                self._queue.task_done()


def _timestamp_rate_hz(timestamps_ns: list[int]) -> float | None:
    if len(timestamps_ns) < 2 or timestamps_ns[-1] <= timestamps_ns[0]:
        return None
    return (len(timestamps_ns) - 1) * 1e9 / (
        timestamps_ns[-1] - timestamps_ns[0]
    )


def _control_compute_budget_summary(
    session: SmoothQuestJakaSession,
) -> dict[str, float | int | None]:
    """Return only budget counters maintained by the production session."""

    return {
        "control_compute_budget_ms": session.control_compute_budget_ms,
        "control_compute_budget_exhausted_count": (
            session.control_compute_budget_exhausted_count
        ),
    }


def _task_placement(
    *, component: str, process_id: int, thread_id: int, thread_name: str
) -> dict[str, object]:
    """Read one bounded /proc scheduling record outside command-critical work."""

    result: dict[str, object] = {
        "component": component,
        "process_id": process_id,
        "thread_id": thread_id,
        "thread_name": thread_name,
    }
    if not (
        sys.platform.startswith("linux")
        and hasattr(os, "sched_getaffinity")
        and hasattr(os, "sched_getscheduler")
        and hasattr(os, "sched_getparam")
    ):
        result.update(
            {
                "supported": False,
                "reason": "Linux procfs scheduling telemetry is unavailable",
            }
        )
        return result
    try:
        stat = Path(f"/proc/{process_id}/task/{thread_id}/stat").read_text(
            encoding="utf-8"
        )
        closing = stat.rfind(")")
        fields = stat[closing + 2 :].split()
        # The first split field is Linux task-stat field 3 (state), while
        # processor is field 39.
        result["current_cpu"] = int(fields[36])
        result["scheduler_policy"] = int(os.sched_getscheduler(thread_id))
        result["scheduler_priority"] = int(
            os.sched_getparam(thread_id).sched_priority
        )
        result["nice_value"] = int(os.getpriority(os.PRIO_PROCESS, thread_id))
        result["affinity_mask"] = sorted(os.sched_getaffinity(thread_id))
        result["supported"] = True
    except (IndexError, OSError, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _component_placement_snapshot(
    *,
    boundary: str,
    native: NativeWorkerProcess,
    receiver: QuestDatagramReceiverWorker | None,
    rh56_worker: RH56PcDirectWorker | None,
) -> dict[str, object]:
    """Capture bounded component placement without touching control locks."""

    process_id = os.getpid()
    known_threads: dict[int, tuple[str, str]] = {
        threading.get_native_id(): ("python_combined_wrapper", "main"),
    }
    if receiver is not None and receiver.thread.native_id is not None:
        known_threads[int(receiver.thread.native_id)] = (
            "quest_receiver",
            receiver.thread.name,
        )
    if rh56_worker is not None and rh56_worker.native_thread_id is not None:
        known_threads[int(rh56_worker.native_thread_id)] = (
            "rh56_serial_and_logging",
            "rh56-pc-direct",
        )
    tasks: list[dict[str, object]] = []
    try:
        task_ids = sorted(
            int(path.name) for path in Path(f"/proc/{process_id}/task").iterdir()
        )
    except OSError:
        task_ids = sorted(known_threads)
    for thread_id in task_ids:
        component, name = known_threads.get(
            thread_id, ("other_python_thread", "unknown")
        )
        tasks.append(
            _task_placement(
                component=component,
                process_id=process_id,
                thread_id=thread_id,
                thread_name=name,
            )
        )
    if native.process is not None:
        tasks.append(
            _task_placement(
                component="native_jaka_worker_process",
                process_id=native.process.pid,
                thread_id=native.process.pid,
                thread_name="native-main-control",
            )
        )
    return {
        "boundary": boundary,
        "monotonic_ns": time.monotonic_ns(),
        "tasks": tasks,
        "logging_execution": "diagnostic_async_only; production_disabled",
    }


def _validate_control_cpu(control_cpu: int | None) -> tuple[set[int], set[int]]:
    if hasattr(os, "sched_getaffinity"):
        allowed = set(os.sched_getaffinity(0))
    else:
        allowed = set(range(os.cpu_count() or 1))
    if control_cpu is None:
        return allowed, allowed
    if control_cpu not in allowed:
        raise SystemExit(
            f"native control CPU {control_cpu} is not in the allowed affinity "
            f"mask {sorted(allowed)}"
        )
    non_realtime = allowed - {control_cpu}
    if not non_realtime:
        raise SystemExit("CPU isolation requires at least two allowed CPUs")
    return allowed, non_realtime


def _require_realtime_priority_limit(priority: int) -> dict[str, int]:
    """Fail before hardware I/O unless the native child can enter SCHED_FIFO."""

    if not hasattr(resource, "RLIMIT_RTPRIO"):
        raise SystemExit(
            "combined teleoperation requires Linux RLIMIT_RTPRIO support"
        )
    soft, hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
    unlimited = resource.RLIM_INFINITY
    if soft != unlimited and soft < priority:
        raise SystemExit(
            "combined teleoperation requires inherited RLIMIT_RTPRIO >= "
            f"{priority} before any hardware I/O; current soft limit is {soft}"
        )
    return {
        "required_priority": priority,
        "soft_limit": soft,
        "hard_limit": hard,
    }


def _configure_cpu_isolation(control_cpu: int | None) -> dict[str, object]:
    """Reserve one CPU for native control and move current Python tasks away."""

    allowed, non_realtime = _validate_control_cpu(control_cpu)
    if control_cpu is None:
        return {
            "enabled": False,
            "native_control_cpu": None,
            "python_affinity_mask": sorted(allowed),
        }
    if not (
        sys.platform.startswith("linux")
        and hasattr(os, "sched_setaffinity")
        and hasattr(os, "sched_getaffinity")
    ):
        raise SystemExit(
            "native control CPU isolation requires Linux scheduling APIs"
        )
    process_id = os.getpid()
    try:
        task_ids = sorted(
            int(path.name) for path in Path(f"/proc/{process_id}/task").iterdir()
        )
        for thread_id in task_ids:
            try:
                os.sched_setaffinity(thread_id, non_realtime)
            except ProcessLookupError:
                continue
        failed = [
            thread_id
            for thread_id in task_ids
            if Path(f"/proc/{process_id}/task/{thread_id}").exists()
            and control_cpu in os.sched_getaffinity(thread_id)
        ]
    except OSError as exc:
        raise SystemExit(f"failed to configure non-real-time CPU affinity: {exc}") from exc
    if failed:
        raise SystemExit(
            "non-real-time CPU affinity verification failed for task ids "
            + ",".join(str(value) for value in failed)
        )
    return {
        "enabled": True,
        "native_control_cpu": control_cpu,
        "python_affinity_mask": sorted(non_realtime),
        "reassigned_existing_python_tasks": len(task_ids),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    # The live-demo YAML retains its target envelope for simulation/replay. A
    # physical collection runtime may explicitly disable only that
    # clutch-relative envelope; all other shared and native safety checks stay
    # enabled. This is intentionally not a command-line switch.
    parser.set_defaults(
        config=None,
        enforce_clutch_target_displacement_limit=True,
        episode_data_config=None,
        episode_preview=False,
        episode_root=None,
        event_extract=None,
        log=None,
        metrics=None,
        native_control_cpu=None,
        native_control_realtime_priority=None,
        native_telemetry=None,
        operator=None,
        output_generator=None,
        recover_output_acceleration_transition=False,
        collection_profile="production",
        native_status_every_cycles=4,
        rh56_config=None,
        rh56_device=None,
        rh56_log=None,
        robot_ip=None,
        run_output_joint_velocity_limits_rad_s=None,
        summary=None,
        task_name=None,
        worker=None,
        allowed_sender=None,
        bind=None,
        port=None,
        duration_sec=None,
        edg_state_ip=None,
        allow_direct_ch341_device=False,
        xrobo_sdk_path=None,
        xrobo_raw_log=None,
    )
    parser.add_argument(
        "stage",
        choices=(
            "bounded-normal-teleop",
            "combined-normal-teleop",
            "xrobo-joint-shadow",
        ),
    )
    parser.add_argument("--runtime-config", type=Path, help="host-specific runtime YAML for physical collection")
    parser.add_argument("--rh56-command-path-absent", action="store_true")
    parser.add_argument(
        "--xrobo-sdk",
        dest="xrobo_sdk_path",
        type=Path,
        help="absolute path to the XRobo native SDK shared library (xrobo-joint-shadow only)",
    )
    parser.add_argument(
        "--xrobo-raw-log",
        type=Path,
        help="optional raw XRobo callback JSONL path",
    )
    return parser


def _apply_target_displacement_policy(
    config: ReplayConfig, *, enabled: bool
) -> ReplayConfig:
    """Apply the explicit collection-only target-envelope policy."""

    if type(enabled) is not bool:
        raise ValueError("enforce_clutch_target_displacement_limit must be a boolean")
    if enabled:
        return config
    return replace(
        config,
        feasibility=replace(
            config.feasibility,
            target_displacement_limit_enabled=False,
        ),
    )


_RIGHT_TOUCH_REQUIRED_TOOL_FLAGS = (
    "identity_verified",
    "tcp_verified",
    "payload_verified",
    "installation_verified",
    "collision_geometry_verified",
    "model_verified",
)


def _resolve_repo_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def _end_effector_component(runtime_config: Path) -> str | None:
    """Name the DH tool model installed by the runtime config chain, if any.

    A machine profile points at a simulation/collection config through
    ``runtime.config``, which may itself refine ``base_config``; the DH tool
    model can be declared at any level of that chain.
    """
    root = repository_root()
    pending = [_resolve_repo_path(runtime_config, root)]
    seen: set[Path] = set()
    while pending and len(seen) < 5:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        try:
            current = load_yaml(path)
        except (OSError, ValueError):
            return None
        simulation = current.get("simulation")
        if isinstance(simulation, dict):
            component = simulation.get("end_effector_component")
            if isinstance(component, str) and component.strip():
                return str(_resolve_repo_path(component, root))
        runtime = current.get("runtime")
        parents = [current.get("base_config")]
        if isinstance(runtime, dict):
            parents.append(runtime.get("config"))
        pending.extend(
            _resolve_repo_path(parent, root)
            for parent in parents
            if isinstance(parent, str) and parent.strip()
        )
    return None


def _right_touch_commissioning_gaps(
    document: dict[str, object], runtime_config: Path
) -> list[str]:
    """Report every unverified tool fact; an empty list permits physical output.

    Verification booleans are accepted only together with an installed DH
    kinematic component: hand-editing a boolean cannot add a tool model.
    """
    gaps: list[str] = []
    end_effector = document.get("end_effector")
    if not isinstance(end_effector, dict):
        gaps.append("end_effector section is missing")
    else:
        if end_effector.get("type") != "dh":
            gaps.append("end_effector.type is not dh")
        gaps.extend(
            f"end_effector.{flag} is false"
            for flag in _RIGHT_TOUCH_REQUIRED_TOOL_FLAGS
            if end_effector.get(flag) is not True
        )
    gripper = document.get("dh_gripper")
    if not isinstance(gripper, dict):
        gaps.append("dh_gripper section is missing")
    else:
        gaps.extend(
            f"dh_gripper.{key} is false"
            for key in ("hardware_confirmed", "framing_confirmed")
            if gripper.get(key) is not True
        )
        version = gripper.get("firmware_version")
        if not isinstance(version, str) or not version.strip():
            gaps.append("dh_gripper.firmware_version is not recorded")
    component = _end_effector_component(runtime_config)
    if component is None:
        gaps.append("runtime.config installs no DH end-effector model")
    elif not Path(component).is_file():
        gaps.append(f"DH end-effector model is missing: {component}")
    return gaps


def _apply_runtime_config(args: argparse.Namespace) -> None:
    """Resolve stable host/collection values from one explicit YAML file."""

    if args.runtime_config is None:
        raise SystemExit(
            f"{args.stage} requires --runtime-config; "
            "device, control, and collection values are YAML-owned"
        )
    runtime: dict[str, object] = {}
    document: dict[str, object] = {}
    if args.runtime_config is not None:
        try:
            document = load_yaml(args.runtime_config)
        except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
            raise SystemExit(
                f"invalid runtime config before hardware I/O: {args.runtime_config}: {exc}"
            ) from exc
        candidate = document.get("runtime", document)
        if not isinstance(candidate, dict):
            raise SystemExit("runtime config must contain a mapping at root.runtime")
        runtime = candidate
    args.quest_input_mode = runtime.get("quest_input_mode", "hts-ctrl-v1")
    if args.quest_input_mode not in {
        "hts-ctrl-v1",
        "right-touch-v1",
        "xrobo-native-experimental",
    }:
        raise SystemExit("unknown runtime.quest_input_mode")
    args.servo_transport = runtime.get("servo_transport", "edg")
    try:
        _servo_transport_worker_args(args.servo_transport)
    except ValueError as exc:
        raise SystemExit(f"invalid runtime.servo_transport: {exc}") from exc
    is_xrobo_shadow = args.stage == "xrobo-joint-shadow"
    if is_xrobo_shadow and args.quest_input_mode != "xrobo-native-experimental":
        raise SystemExit(
            "xrobo-joint-shadow requires runtime.quest_input_mode="
            "xrobo-native-experimental"
        )
    if not is_xrobo_shadow and args.quest_input_mode == "xrobo-native-experimental":
        raise SystemExit(
            "xrobo-native-experimental input is restricted to the explicit "
            "xrobo-joint-shadow stage"
        )
    if args.quest_input_mode == "right-touch-v1":
        errors = validate_runtime_config(document)
        if errors:
            raise SystemExit("invalid runtime config before hardware I/O: " + "; ".join(errors))
        gaps = _right_touch_commissioning_gaps(document, args.runtime_config)
        if gaps:
            raise SystemExit(
                "right Touch physical output is not commissioned: " + "; ".join(gaps)
            )
    default_profile = "diagnostic" if is_xrobo_shadow else "production"
    profile = document.get(
        "collection_profile",
        runtime.get("collection_profile", default_profile),
    )
    if profile not in {"production", "diagnostic"}:
        raise SystemExit("collection_profile must be production or diagnostic")
    args.collection_profile = str(profile)

    duration_key = (
        "duration_sec"
        if args.stage == "combined-normal-teleop"
        else "bounded_duration_sec"
    )
    velocity_key = (
        "run_output_joint_velocity_limits_rad_s"
        if args.stage == "combined-normal-teleop"
        else "bounded_run_output_joint_velocity_limits_rad_s"
    )
    required_keys = [
        "config",
        "worker",
        "robot_ip",
        "edg_state_ip",
        duration_key,
        velocity_key,
    ]
    if not is_xrobo_shadow:
        required_keys.extend(("bind", "port"))
    elif args.xrobo_sdk_path is None:
        required_keys.append("xrobo_sdk_path")
    if args.stage == "combined-normal-teleop":
        required_keys.extend(
            (
                "rh56_device",
                "rh56_config",
                "native_control_cpu",
                "native_control_realtime_priority",
                "episode_data_config",
                "episode_root",
                "task_name",
                "operator",
            )
        )
    missing = [key for key in required_keys if key not in runtime]
    if missing:
        raise SystemExit(
            "runtime config is missing required keys: " + ", ".join(missing)
        )

    def resolve(name: str, key: str) -> object | None:
        value = runtime.get(key)
        if value is None and key not in runtime:
            return None
        return value

    for name, key in (
        ("config", "config"),
        ("worker", "worker"),
        ("robot_ip", "robot_ip"),
        ("edg_state_ip", "edg_state_ip"),
        ("bind", "bind"),
        ("port", "port"),
        ("duration_sec", duration_key),
        ("allowed_sender", "allowed_sender"),
    ):
        if is_xrobo_shadow and name in {"bind", "port", "allowed_sender"}:
            continue
        value = resolve(name, key)
        if value is not None:
            setattr(args, name, value)
    if is_xrobo_shadow and args.xrobo_sdk_path is None:
        value = resolve("xrobo_sdk_path", "xrobo_sdk_path")
        if value is not None:
            args.xrobo_sdk_path = value
    if is_xrobo_shadow and runtime.get("native_control_cpu") is not None:
        args.native_control_cpu = int(runtime["native_control_cpu"])
    if is_xrobo_shadow and runtime.get("native_control_realtime_priority") is not None:
        args.native_control_realtime_priority = int(
            runtime["native_control_realtime_priority"]
        )
    if args.stage == "combined-normal-teleop":
        for name in (
            "rh56_device",
            "rh56_config",
            "native_control_cpu",
            "native_control_realtime_priority",
            "episode_data_config",
            "episode_root",
            "task_name",
            "operator",
        ):
            setattr(args, name, runtime[name])

    velocity_limits = runtime[velocity_key]
    if args.run_output_joint_velocity_limits_rad_s is None:
        try:
            args.run_output_joint_velocity_limits_rad_s = tuple(
                float(value) for value in velocity_limits
            )
        except (TypeError, ValueError) as exc:
            raise SystemExit(
                f"runtime config {velocity_key} must contain six numbers"
            ) from exc

    args.allow_direct_ch341_device = bool(runtime.get("allow_direct_ch341_device", False))
    if bool(runtime.get("allow_direct_ch341_device", False)):
        args.allow_direct_ch341_device = True
    if args.collection_profile == "diagnostic" and bool(runtime.get("episode_preview", False)):
        args.episode_preview = True
    if bool(runtime.get("recover_output_acceleration_transition", False)):
        args.recover_output_acceleration_transition = True
    configured_status_period = runtime.get("native_status_every_cycles")
    if configured_status_period is None:
        configured_status_period = 4 if args.collection_profile == "production" else 13
    try:
        args.native_status_every_cycles = int(configured_status_period)
    except (TypeError, ValueError) as exc:
        raise SystemExit("native_status_every_cycles must be a positive integer") from exc
    if args.native_status_every_cycles <= 0:
        raise SystemExit("native_status_every_cycles must be positive")
    if "enforce_clutch_target_displacement_limit" in runtime:
        value = runtime["enforce_clutch_target_displacement_limit"]
        if type(value) is not bool:
            raise SystemExit(
                "runtime config enforce_clutch_target_displacement_limit must be boolean"
            )
        args.enforce_clutch_target_displacement_limit = value

    if args.config is not None and not isinstance(args.config, Path):
        args.config = Path(str(args.config))
    if args.worker is not None and not isinstance(args.worker, Path):
        args.worker = Path(str(args.worker))
    if args.rh56_config is not None and not isinstance(args.rh56_config, Path):
        args.rh56_config = Path(str(args.rh56_config))
    if args.xrobo_sdk_path is not None and not isinstance(args.xrobo_sdk_path, Path):
        args.xrobo_sdk_path = Path(str(args.xrobo_sdk_path))
    for name in (
        "episode_data_config",
        "episode_root",
        "runtime_config",
        "log",
        "summary",
        "metrics",
        "native_telemetry",
        "event_extract",
        "rh56_log",
        "xrobo_raw_log",
    ):
        value = getattr(args, name)
        if value is not None and not isinstance(value, Path):
            setattr(args, name, Path(str(value)))

    log_dir = Path(str(runtime.get("log_dir", "logs")))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = log_dir / f"quest_jaka_{args.stage}_{stamp}_{os.getpid()}"
    generated_outputs = {
        "log": f"{prefix}.events.jsonl",
        "summary": f"{prefix}.summary.json",
        "metrics": f"{prefix}.native_metrics.json",
        "native_telemetry": (
            f"{prefix}.native_cycles.jsonl"
            if args.collection_profile == "diagnostic"
            else None
        ),
        "event_extract": (
            f"{prefix}.event_extract.jsonl"
            if args.collection_profile == "diagnostic"
            else None
        ),
        "rh56_log": (
            f"{prefix}.rh56.jsonl"
            if args.collection_profile == "diagnostic"
            else None
        ),
        "xrobo_raw_log": (
            f"{prefix}.xrobo_raw.jsonl"
            if is_xrobo_shadow
            else None
        ),
    }
    for name, path in generated_outputs.items():
        if path is None:
            setattr(args, name, None)
        elif getattr(args, name) is None:
            setattr(args, name, Path(path))

    if args.robot_ip is None:
        raise SystemExit("runtime config must define robot_ip")


def _wait_status(runtime: ArmOnlyRuntime, native: NativeWorkerProcess, timeout_s: float = 8.0):
    required_flags = (
        StatusFlags.CONNECTED
        | StatusFlags.EDG_ACTIVE
        | StatusFlags.STARTUP_REFERENCE_READY
    )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = runtime.latest_status()
        if status is not None and (
            StatusFlags(status.flags) & required_flags
        ) == required_flags:
            return status
        if native.process is not None and native.process.poll() is not None:
            raise RuntimeError(
                "JAKA worker exited before reporting connected state: "
                f"return_code={native.process.returncode}"
            )
        time.sleep(0.005)
    raise RuntimeError("JAKA worker did not report startup reference ready state")


def _wait_joint_shadow_status(
    runtime: ArmOnlyRuntime,
    native: NativeWorkerProcess,
    timeout_s: float = 10.0,
) -> WorkerStatusPacket:
    """Wait for a connected, measured, explicitly non-EDG joint-shadow state."""

    required_flags = StatusFlags.CONNECTED
    holding_code = tuple(ControllerState).index(ControllerState.HOLDING)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = runtime.latest_status()
        if status is not None:
            flags = StatusFlags(status.flags)
            if flags & StatusFlags.EDG_ACTIVE:
                raise RuntimeError(
                    "joint-shadow startup reported EDG_ACTIVE; refusing to continue"
                )
            if flags & (
                StatusFlags.CONTROLLED_BRAKING | StatusFlags.OUTPUT_ACCELERATION_HOLD
            ):
                raise RuntimeError(
                    "joint-shadow startup reported braking/acceleration hold"
                )
            joints = tuple(float(value) for value in status.joint_position_rad)
            joints_valid = (
                len(joints) == 6
                and all(
                    math.isfinite(value) and abs(value) <= 2.0 * math.pi
                    for value in joints
                )
            )
            now_ns = time.monotonic_ns()
            if (
                flags & required_flags == required_flags
                and status.state == holding_code
                and status.error_code == 0
                and joints_valid
                and 0 < status.observation_monotonic_ns <= now_ns
                and 0 < status.worker_monotonic_ns <= now_ns
                and now_ns - status.observation_monotonic_ns <= 1_000_000_000
                and now_ns - status.worker_monotonic_ns <= 1_000_000_000
            ):
                return status
        if native.process is not None and native.process.poll() is not None:
            raise RuntimeError(
                "JAKA joint-shadow worker exited before reporting measured state"
            )
        time.sleep(0.005)
    raise RuntimeError(
        "JAKA joint-shadow worker did not report CONNECTED + HOLDING + "
        "a finite measured J1..J6 state with EDG inactive"
    )


def _validate_joint_shadow_status(
    status: WorkerStatusPacket,
    *,
    now_ns: int,
    maximum_age_ns: int,
    allow_stale_measured: bool = False,
) -> tuple[float, ...]:
    """Validate fresh measured feedback and prove the worker remains outside EDG."""

    flags = StatusFlags(status.flags)
    if not flags & StatusFlags.CONNECTED:
        raise RuntimeError("JAKA joint-shadow connection was lost")
    if flags & StatusFlags.EDG_ACTIVE:
        raise RuntimeError("EDG_ACTIVE became true during joint-shadow; stopping")
    if flags & (
        StatusFlags.CONTROLLED_BRAKING | StatusFlags.OUTPUT_ACCELERATION_HOLD
    ):
        raise RuntimeError("JAKA joint-shadow reported a braking/acceleration-hold state")
    if status.error_code != 0:
        raise RuntimeError(f"JAKA joint-shadow controller error: {status.error_code}")

    holding_code = tuple(ControllerState).index(ControllerState.HOLDING)
    running_code = tuple(ControllerState).index(ControllerState.RUNNING)
    if status.state not in {holding_code, running_code}:
        raise RuntimeError(
            f"JAKA joint-shadow entered unexpected controller state {status.state}"
        )

    observation_ns = int(status.observation_monotonic_ns)
    worker_ns = int(status.worker_monotonic_ns)
    if (
        observation_ns <= 0
        or worker_ns <= 0
        or observation_ns > now_ns
        or worker_ns > now_ns
        or (
            not allow_stale_measured
            and (
                now_ns - observation_ns > maximum_age_ns
                or now_ns - worker_ns > maximum_age_ns
            )
        )
    ):
        raise RuntimeError(
            "JAKA measured joint-state feedback became stale or invalid: "
            f"observation_age_ms={(now_ns - observation_ns) / 1e6:.3f}, "
            f"worker_age_ms={(now_ns - worker_ns) / 1e6:.3f}, "
            f"maximum_age_ms={maximum_age_ns / 1e6:.3f}, "
            f"last_sequence={status.last_sequence}, "
            f"loop_sequence={status.loop_sequence}"
        )

    joints = tuple(float(value) for value in status.joint_position_rad)
    if len(joints) != 6 or not all(
        math.isfinite(value) and abs(value) <= 2.0 * math.pi for value in joints
    ):
        raise RuntimeError("JAKA measured joint state is not six finite radians")
    return joints


def _automatic_reanchor_safe(
    status: WorkerStatusPacket | None, now_ns: int, stale_after_ns: int
) -> bool:
    """Use native measured-state freshness and stopped readiness, never SDK polling."""
    if status is None:
        return False
    required = StatusFlags.CONNECTED | StatusFlags.EDG_ACTIVE | StatusFlags.STOPPED_READY
    flags = StatusFlags(status.flags)
    return bool(
        status.state == tuple(ControllerState).index(ControllerState.HOLDING)
        and flags & required == required
        and not flags & (StatusFlags.CONTROLLED_BRAKING | StatusFlags.OUTPUT_ACCELERATION_HOLD)
        and status.error_code == 0
        and 0 < status.observation_monotonic_ns <= now_ns
        and now_ns - status.observation_monotonic_ns <= stale_after_ns
        and 0 < status.worker_monotonic_ns <= now_ns
        and now_ns - status.worker_monotonic_ns <= stale_after_ns
    )


def _control_output_failed(*, reason: str, output_applied: bool) -> bool:
    """Treat accepted-target or heartbeat transport failure as fatal, not disengagement."""

    return reason != "DISENGAGED" and not output_applied


def _producer_timing_summary(
    rows: list[dict[str, float]],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for name in sorted({key for row in rows for key in row}):
        values = sorted(float(row[name]) for row in rows if name in row)
        if not values:
            continue

        def percentile(percent: float) -> float:
            position = (len(values) - 1) * percent / 100.0
            lower = int(math.floor(position))
            upper = int(math.ceil(position))
            if lower == upper:
                return values[lower]
            fraction = position - lower
            return values[lower] * (1.0 - fraction) + values[upper] * fraction

        result[name] = {
            "count": len(values),
            "mean": sum(values) / len(values),
            "p50": percentile(50.0),
            "p95": percentile(95.0),
            "p99": percentile(99.0),
            "p99_9": percentile(99.9),
            "max": values[-1],
        }
    return result


def _synchronize_paused_stopped_reference(
    *,
    stage: str,
    status_flags: StatusFlags,
    target_generator: SharedJakaTargetGenerator,
    measured_joint_position_rad: tuple[float, ...],
) -> None:
    """Refresh the resume seed only after native braking is complete."""

    if stage in RECOVERABLE_CLUTCH_STAGES and status_flags & StatusFlags.STOPPED_READY:
        target_generator.synchronize_authoritative_arm_joints(
            list(measured_joint_position_rad)
        )


def _classify_worker_exit(metrics_path: Path, return_code: int | None) -> str:
    """Prefer the worker's typed terminal reason over a generic transport symptom."""

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return f"worker_exit:{return_code}"
    classification = metrics.get("stop_classification")
    return (
        str(classification)
        if classification
        else f"worker_exit:{return_code}"
    )


def _native_terminal_reason_if_ready(metrics_path: Path) -> str | None:
    """Read a typed native fault even during the process-reap race.

    The worker writes its metrics before the parent necessarily observes a
    non-None ``poll()`` result.  A transport send failure in that small window
    must not hide an already-authoritative native stop classification.
    """

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    classification = metrics.get("stop_classification")
    return str(classification) if classification else None


def _reconcile_terminal_transport_symptom(
    abort_reason: str | None,
    metrics: dict[str, object],
) -> tuple[str | None, str | None]:
    """Replace a secondary IPC symptom with a completed native fault record.

    A Unix-datagram send can fail after the worker has stopped but before
    ``poll()`` or the metrics file is observable in the producer loop. Cleanup
    waits for the worker and then loads its durable metrics, so this is the last
    point at which the primary stop can be classified without guessing. Keep
    the transport symptom separately for timeline/provenance.
    """

    transport_symptoms = frozenset((
        "control_heartbeat_transport_failure",
        "IPC_failure",
    ))
    if abort_reason not in transport_symptoms:
        return abort_reason, None
    try:
        error_code = int(metrics.get("error_code", 0))
    except (TypeError, ValueError):
        return abort_reason, None
    classification = metrics.get("stop_classification")
    if (
        error_code == 0
        or not classification
        or classification in {
            "normal_completion",
            "normal_clutch_release",
            "worker_exit",
        }
    ):
        return abort_reason, None
    return str(classification), abort_reason


def _resolve_output_jerk_limit(config: ReplayConfig) -> float:
    """Validate the YAML-owned jerk boundary before any I/O."""

    configured = config.command_limits.maximum_jerk_rad_s3
    value = configured
    if (
        not math.isfinite(value)
        or value <= 0.0
        or value > NATIVE_DEFENSIVE_OUTPUT_JERK_LIMIT_RAD_S3
    ):
        raise SystemExit(
            "output jerk shaper must be finite, positive, and no greater than "
            f"{NATIVE_DEFENSIVE_OUTPUT_JERK_LIMIT_RAD_S3:g} rad/s^3"
        )
    return value


def _native_velocity_limit_args(config: ReplayConfig) -> tuple[str, str]:
    """Serialize the exact shared output boundary for the native final gate."""

    contract = config.output_contract
    if contract.maximum_velocity_rad_s_per_joint is None:
        return (
            "--maximum-output-joint-velocity-rad-s",
            str(contract.maximum_velocity_rad_s),
        )
    return (
        "--maximum-output-joint-velocity-rad-s-per-joint",
        ",".join(str(value) for value in contract.velocity_boundaries_rad_s),
    )


def _configured_pwl_output_generator(config: ReplayConfig) -> str:
    """Return the operator label matching the configured ServoJ period."""

    period_ms = config.output_contract.servo_period_ns / 1e6
    return f"pwl-{period_ms:g}ms"


def _joint_shadow_reanchor_safe(
    status: WorkerStatusPacket,
    *,
    now_ns: int,
    stale_after_ns: int,
) -> bool:
    """Allow clutch capture only from fresh connected feedback with EDG inactive."""

    flags = StatusFlags(status.flags)
    holding_code = tuple(ControllerState).index(ControllerState.HOLDING)
    running_code = tuple(ControllerState).index(ControllerState.RUNNING)
    return bool(
        status.state in {holding_code, running_code}
        and flags & StatusFlags.CONNECTED
        and not flags & (
            StatusFlags.EDG_ACTIVE
            | StatusFlags.CONTROLLED_BRAKING
            | StatusFlags.OUTPUT_ACCELERATION_HOLD
        )
        and status.error_code == 0
        and 0 < status.observation_monotonic_ns <= now_ns
        and now_ns - status.observation_monotonic_ns <= stale_after_ns
        and 0 < status.worker_monotonic_ns <= now_ns
        and now_ns - status.worker_monotonic_ns <= stale_after_ns
    )


def _run_xrobo_joint_shadow(args: argparse.Namespace) -> int:
    """Run XRobo -> shared IK -> JAKA adapter -> connected joint-shadow.

    The controller is connected for measured-state feedback, but this stage
    never enters EDG. Every outgoing joint target is also marked allow_motion=False.
    """

    from motion_input.xrobo_process import XRoboProcessReceiver
    from quest_jaka_sim.xrobo_input import XRoboSimulationRouter

    class XRoboUnverifiedJointShadowRouter:
        """Accept the installed stock XRobo payload for no-motion diagnostics only.

        The current APK does not publish the explicit source-session, sequence,
        tracking-state, and recenter metadata required by XRoboHardwareRouter.
        This adapter deliberately preserves the existing experimental parser
        and marks all source-continuity/reference-space claims unverified. It
        is admitted only because this entry point hard-locks both the Python
        JAKA adapter (allow_motion=False) and native worker (joint-shadow).
        It must never be reused by a motion-enabled hardware stage.
        """

        def __init__(self, *, stale_after_s: float) -> None:
            self._router = XRoboSimulationRouter(stale_after_s=stale_after_s)
            self.stale_after_ns = int(self._router.input.stale_ns)
            self.accepted_tracking_frames = 0
            self.rejected_callbacks = 0
            self.last_reason = None

        def ingest(self, datagram, session) -> bool:
            accepted = bool(self._router.ingest(datagram, session))
            if accepted:
                self.accepted_tracking_frames += 1
            else:
                self.rejected_callbacks += 1
            self.last_reason = self._router.input.reason
            return accepted

        def poll(self, now_ns: int, session) -> None:
            self._router.poll(now_ns, session)
            self.last_reason = self._router.input.reason

        def telemetry(self) -> dict[str, object]:
            data = dict(self._router.telemetry())
            data.update({
                "input_mode": "xrobo-native-experimental",
                "accepted_tracking_frames": self.accepted_tracking_frames,
                "rejected_callbacks": self.rejected_callbacks,
                "last_reason": self.last_reason,
                "reference_space_verified": False,
                "continuity_verified": False,
                "hardware_authorized": False,
                "automatic_reanchor_enabled": False,
                "physical_motion_enabled": False,
            })
            return data

    if args.quest_input_mode != "xrobo-native-experimental":
        raise SystemExit("xrobo-joint-shadow requires the XRobo native input mode")
    if args.xrobo_sdk_path is not None:
        args.xrobo_sdk_path = Path(args.xrobo_sdk_path).expanduser()
    if args.xrobo_sdk_path is None or not Path(args.xrobo_sdk_path).is_file():
        raise SystemExit(
            "xrobo-joint-shadow requires --xrobo-sdk or runtime.xrobo_sdk_path "
            "pointing to the XRobo native shared library"
        )
    try:
        duration_s = float(args.duration_sec)
    except (TypeError, ValueError) as exc:
        raise SystemExit(
            "xrobo-joint-shadow requires a finite bounded_duration_sec"
        ) from exc
    if not math.isfinite(duration_s):
        raise SystemExit("xrobo-joint-shadow requires a finite bounded_duration_sec")
    if not 0.0 < duration_s <= 60.0:
        raise SystemExit("xrobo-joint-shadow duration must be in (0, 60] seconds")
    if args.config is None or args.worker is None:
        raise SystemExit("runtime config must define config and worker")
    if not args.robot_ip or not args.edg_state_ip:
        raise SystemExit("runtime config must define non-empty robot_ip and edg_state_ip")
    if not Path(args.worker).is_file():
        raise SystemExit(f"Native Worker executable does not exist: {args.worker}")
    if not os.access(args.worker, os.X_OK):
        raise SystemExit(f"Native Worker is not executable: {args.worker}")

    try:
        config = replace(ReplayConfig.load(args.config), engagement_schedule_s=())
        config = _apply_target_displacement_policy(
            config,
            enabled=args.enforce_clutch_target_displacement_limit,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(
            f"invalid Quest/JAKA shadow configuration before I/O: {exc}"
        ) from exc

    if config.raw.get("hand_retargeting", {}).get("enabled", False):
        raise SystemExit(
            "xrobo-joint-shadow is arm-only; disable hand_retargeting.enabled"
        )

    jerk_limit = _resolve_output_jerk_limit(config)
    if args.run_output_joint_velocity_limits_rad_s is not None:
        run_boundaries = tuple(
            float(value) for value in args.run_output_joint_velocity_limits_rad_s
        )
        hard_boundaries = config.output_contract.velocity_boundaries_rad_s
        if len(run_boundaries) != 6 or not all(
            math.isfinite(value) and 0.0 < value <= hard
            for value, hard in zip(run_boundaries, hard_boundaries, strict=True)
        ):
            raise SystemExit(
                "each shadow run velocity limit must be finite, positive, and "
                "no greater than its shared per-joint hard contract"
            )
        config = replace(
            config,
            output_contract=replace(
                config.output_contract,
                maximum_velocity_rad_s_per_joint=run_boundaries,
            ),
        )

    rates = config.raw["rates"]
    hardware = config.raw["hardware_adapter"]
    target_hz = float(rates["target_generation_hz"])
    if target_hz <= 0.0 or float(rates["ik_hz"]) != target_hz:
        raise SystemExit(
            "shared IK and target-generation rates must match and be positive"
        )
    if not math.isclose(
        float(hardware["servo_period_ms"]),
        1000.0 / float(rates["jaka_transport_hz"]),
        abs_tol=1e-12,
    ):
        raise SystemExit("JAKA transport rate and servo period disagree")

    native_hard_acceleration = float(
        config.output_contract.maximum_acceleration_rad_s2
    )
    hold_degraded_ms = float(hardware["output_acceleration_hold_degraded_ms"])
    hold_hard_stop_ms = float(hardware["output_acceleration_hold_hard_stop_ms"])
    maximum_hold_cycles = int(
        hardware["maximum_consecutive_output_acceleration_hold_cycles"]
    )
    if not (
        math.isfinite(native_hard_acceleration)
        and native_hard_acceleration > 0.0
        and 0.0 < hold_degraded_ms < hold_hard_stop_ms
        and 2 <= maximum_hold_cycles <= 10_000
    ):
        raise SystemExit("output acceleration recovery policy is invalid")

    if (
        args.native_control_realtime_priority is not None
        and args.native_control_cpu is None
    ):
        raise SystemExit(
            "native_control_realtime_priority requires native_control_cpu"
        )
    if args.native_control_realtime_priority is not None:
        priority = int(args.native_control_realtime_priority)
        if not 1 <= priority <= 10:
            raise SystemExit("native_control_realtime_priority must be in [1, 10]")
        _require_realtime_priority_limit(priority)

    for path in (
        args.log,
        args.summary,
        args.metrics,
        args.xrobo_raw_log,
        args.native_telemetry,
    ):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    cpu_isolation = _configure_cpu_isolation(args.native_control_cpu)
    servo_step_num = int(hardware.get("servo_step_num", 1))
    period_s = 1.0 / target_hz
    maximum_status_age_ns = max(
        200_000_000,
        int(4.0 * period_s * 1e9),
        int(2.0 * float(config.stale_after_s) * 1e9),
    )

    started = time.monotonic()
    stop_reason = "duration_complete"
    abort_reason: str | None = None
    native_started = False
    receiver: XRoboProcessReceiver | None = None
    status: WorkerStatusPacket | None = None
    initial_joint_position: tuple[float, ...] | None = None
    measured_joint_samples: deque[tuple[float, ...]] = deque(maxlen=512)
    accepted_targets = 0
    control_ticks = 0
    status_samples = 0
    edg_active_observed = False
    adapter: JakaAcceptedJointTargetAdapter | None = None
    native: NativeWorkerProcess | None = None
    runtime: ArmOnlyRuntime | None = None
    router = None
    session = None
    target_generator = None
    event_log_diagnostics: dict[str, int] = {
        "drop_count": 0,
        "error_count": 0,
    }
    native_metrics: dict[str, object] = {}
    native_metrics_error: str | None = None
    native_error_code = 0
    status_receiver_diagnostics: dict[str, int | None] = {}
    temporary_context: tempfile.TemporaryDirectory[str] | None = None

    try:
        temporary_context = tempfile.TemporaryDirectory(
            prefix="quest_jaka_xrobo_joint_shadow_"
        )
        temporary = Path(temporary_context.name)
        target_socket = temporary / "target.sock"
        status_socket = temporary / "status.sock"

        composed_mjcf = build_viewer_mjcf(
            config.mjcf_path,
            temporary / "model.xml",
            arm_only=True,
            end_effector_component=config.raw.get("simulation", {}).get(
                "end_effector_component"
            ),
            floor_height_m=config.raw.get("simulation", {}).get("floor_height_m"),
        )

        target_generator = SharedJakaTargetGenerator(
            config,
            mjcf_path=composed_mjcf,
        )
        runtime = ArmOnlyRuntime(
            LatestTargetPublisher(target_socket),
            WorkerStatusReceiver(status_socket),
        )
        adapter = JakaAcceptedJointTargetAdapter(
            runtime,
            allow_motion=False,
            joint_order=tuple(hardware["joint_order"]),
            joint_angle_unit=str(hardware["joint_angle_unit"]),
            command_mode=str(hardware["command_mode"]),
        )
        worker_args = [
            "--mode", "joint-shadow",
            "--hardware",
            "--robot-ip", str(args.robot_ip),
            "--edg-state-ip", str(args.edg_state_ip),
            "--duration-s", str(duration_s + 2.0),
            "--target-socket", str(target_socket),
            "--status-socket", str(status_socket),
            "--metrics-file", str(args.metrics),
            "--expected-tool-id", str(hardware["expected_tool_id"]),
            "--expected-user-frame-id", str(hardware["expected_user_frame_id"]),
            "--servo-step-num", str(servo_step_num),
            "--warning-ms", str(hardware["command_stream_warning_ms"]),
            "--hold-ms", str(hardware["command_stream_timeout_ms"]),
            "--controlled-stop-ms", str(hardware["controlled_stop_timeout_ms"]),
            "--fatal-timeout-ms", str(hardware["fatal_communication_timeout_ms"]),
            "--excessive-tracking-error-abort-rad",
            str(hardware["excessive_tracking_error_abort_rad"]),
            "--excessive-tracking-error-consecutive-cycles",
            str(hardware["excessive_tracking_error_consecutive_cycles"]),
            "--startup-alignment-tolerance-rad",
            str(hardware["startup_alignment_tolerance_rad"]),
            "--diagnostic-joint-acceleration-boundary-rad-s2",
            str(config.output_contract.maximum_acceleration_rad_s2),
            "--maximum-output-joint-acceleration-rad-s2",
            str(native_hard_acceleration),
            "--output-joint-jerk-limit-rad-s3",
            str(jerk_limit),
            "--output-acceleration-hold-degraded-ms",
            str(hold_degraded_ms),
            "--output-acceleration-hold-hard-stop-ms",
            str(hold_hard_stop_ms),
            "--maximum-consecutive-output-acceleration-hold-cycles",
            str(maximum_hold_cycles),
            "--startup-timing-grace-cycles",
            str(config.startup_timing_grace_cycles),
        ]
        if (
            hardware.get("transport_mode")
            in {
                "jaka_62_5hz_step1_controller_validated",
                "jaka_41_667hz_step1_controller_validated",
            }
        ):
            worker_args.extend(
                ("--servo-period-ms", str(hardware["servo_period_ms"]))
            )
        worker_args.extend(_native_velocity_limit_args(config))
        # Arm-only joint-shadow never enters EDG and emits no motion commands.
        # Its startup health is checked by the worker; repeating the multi-call
        # JAKA health query inside the 8 ms cycle can trip a false timing fault.
        worker_args.extend(
            ("--status-every-cycles", str(args.native_status_every_cycles))
        )
        if args.native_telemetry is not None:
            worker_args.extend(
                ("--cycle-telemetry-file", str(args.native_telemetry))
            )
        if args.recover_output_acceleration_transition:
            worker_args.append("--recover-output-acceleration-transition")
        if args.native_control_cpu is not None:
            worker_args.extend(("--control-cpu", str(args.native_control_cpu)))
        if args.native_control_realtime_priority is not None:
            worker_args.extend(
                (
                    "--control-realtime-priority",
                    str(args.native_control_realtime_priority),
                )
            )

        native = NativeWorkerProcess(args.worker, worker_args)
        print(
            "STAGE=xrobo-joint-shadow "
            "NATIVE_MODE=joint-shadow "
            "EDG=disabled "
            "TARGET_ALLOW_MOTION=false "
            "STOP=Ctrl+C; CLUTCH=release Grip, then press and hold",
            flush=True,
        )

        native.start()
        native_started = True
        status = _wait_joint_shadow_status(runtime, native)
        initial_joint_position = tuple(
            float(value) for value in status.joint_position_rad
        )
        target_generator.synchronize_authoritative_arm_joints(
            list(initial_joint_position)
        )
        measured_joint_samples.append(initial_joint_position)
        status_samples += 1

        # Construct the session only after the actual JAKA startup state has
        # seeded FK/IK, so its initial desired TCP is not the YAML placeholder.
        session = SmoothQuestJakaSession(
            config,
            target_generator,
            arm_output=adapter,
            control_compute_budget_ms=float(
                config.raw["shared_target_generation"]["control_compute_budget_ms"]
            ),
        )
        clutch = config.raw["clutches"]
        router = XRoboUnverifiedJointShadowRouter(
            stale_after_s=float(clutch["stale_after_ms"]) / 1000.0,
        )

        receiver = XRoboProcessReceiver(
            args.xrobo_sdk_path,
            args.xrobo_raw_log,
        )
        receiver.start()

        next_tick = time.monotonic()
        next_status_print = next_tick
        joint_shadow_feedback_grace_deadline_ns = (
            time.monotonic_ns() + 10_000_000_000
        )
        with _AsyncEventLog(args.log) as event_log:
            while time.monotonic() - started < duration_s:
                receiver.raise_if_failed()
                if native.process is None or native.process.poll() is not None:
                    return_code = (
                        None if native.process is None else native.process.returncode
                    )
                    abort_reason = _classify_worker_exit(args.metrics, return_code)
                    stop_reason = abort_reason
                    break

                now_ns = time.monotonic_ns()
                for packet in receiver.drain():
                    receive_ns = int(packet.receive_monotonic_ns)
                    if (
                        receive_ns <= 0
                        or receive_ns > now_ns
                        or now_ns - receive_ns > router.stale_after_ns
                    ):
                        session.arm_clutch.fault(
                            now_ns,
                            "XROBO_QUEUED_CALLBACK_EXPIRED",
                        )
                        session.buffer.clear()
                        continue
                    router.ingest(packet, session)

                now = time.monotonic()
                if now < next_tick:
                    time.sleep(min(0.001, next_tick - now))
                    continue

                now_ns = time.monotonic_ns()
                router.poll(now_ns, session)
                latest_status = runtime.latest_status()
                if latest_status is not None:
                    status = latest_status
                if status is None:
                    raise RuntimeError("JAKA joint-shadow status disappeared")
                # A new status datagram may have arrived after the timestamp
                # captured before router.poll(). Validate against a timestamp
                # taken after the receive so cross-process monotonic timestamps
                # cannot appear microscopically in the future.
                now_ns = time.monotonic_ns()
                edg_active_observed = edg_active_observed or bool(
                    StatusFlags(status.flags) & StatusFlags.EDG_ACTIVE
                )

                fresh_measured = _validate_joint_shadow_status(
                    status,
                    now_ns=now_ns,
                    maximum_age_ns=maximum_status_age_ns,
                    allow_stale_measured=(
                        now_ns < joint_shadow_feedback_grace_deadline_ns
                    ),
                )
                status_samples += 1
                if (
                    not measured_joint_samples
                    or fresh_measured != measured_joint_samples[-1]
                ):
                    measured_joint_samples.append(fresh_measured)

                tick = session.control_tick(
                    now_ns,
                    automatic_reanchor_safe=_joint_shadow_reanchor_safe(
                        status,
                        now_ns=now_ns,
                        stale_after_ns=maximum_status_age_ns,
                    ),
                    fresh_measured_joint_position_rad=fresh_measured,
                )
                control_ticks += 1
                latest_event = dict(session.latest_event_record)
                if latest_event.get("control_state") == "HARD_STOP":
                    raise RuntimeError(
                        f"shared Quest/IK control entered HARD_STOP: {tick.reason}"
                    )
                if _control_output_failed(
                    reason=tick.reason,
                    output_applied=tick.output_applied,
                ):
                    raise RuntimeError(
                        f"JAKA joint-shadow target transport failed: {tick.reason}"
                    )

                accepted_targets += int(
                    tick.accepted_target is not None and tick.output_applied
                )
                flags = StatusFlags(status.flags)
                edg_active_observed = edg_active_observed or bool(
                    flags & StatusFlags.EDG_ACTIVE
                )
                latest_event.update(
                    {
                        "shadow_only": True,
                        "native_worker_mode": "joint-shadow",
                        "edg_active": bool(flags & StatusFlags.EDG_ACTIVE),
                        "startup_reference_ready": bool(
                            flags & StatusFlags.STARTUP_REFERENCE_READY
                        ),
                        "hardware_authorized": False,
                        "target_allow_motion": False,
                        "measured_joint_position_rad": list(fresh_measured),
                        "measured_state_observation_monotonic_ns": (
                            status.observation_monotonic_ns
                        ),
                        "jaka_target_packets_sent": adapter.applied_count,
                        "xrobo_input": router.telemetry(),
                    }
                )
                event_log.write(latest_event)

                if now >= next_status_print:
                    input_state = router.telemetry()
                    print(
                        "SHADOW "
                        f"arm={session.arm_clutch.state.value} "
                        f"reason={tick.reason} "
                        f"input={router.last_reason} "
                        f"frames={input_state.get('accepted_tracking_frames', 0)} "
                        f"rejected={input_state.get('rejected_callbacks', 0)} "
                        f"targets={accepted_targets} "
                        f"measured_q={','.join(f'{v:.4f}' for v in fresh_measured)} "
                        "EDG=OFF",
                        flush=True,
                    )
                    next_status_print = now + 1.0

                next_tick += period_s
                if next_tick <= now:
                    next_tick = now + period_s

            event_log_diagnostics = {
                "drop_count": event_log.drop_count,
                "error_count": event_log.error_count,
            }

    except KeyboardInterrupt:
        stop_reason = "operator_interrupt"
    except BaseException as exc:
        if "EDG_ACTIVE" in str(exc):
            edg_active_observed = True
        abort_reason = f"{type(exc).__name__}: {exc}"
        stop_reason = "runtime_error"
        if runtime is not None:
            status_receiver_diagnostics = runtime.status_receiver.diagnostics()

    finally:
        if receiver is not None:
            try:
                receiver.close()
            except BaseException as exc:
                if abort_reason is None:
                    abort_reason = (
                        "XRobo receiver cleanup failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    stop_reason = "cleanup_error"
        if adapter is not None:
            try:
                adapter.stop()
            except BaseException as exc:
                if abort_reason is None:
                    abort_reason = (
                        "JAKA shadow adapter stop failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    stop_reason = "cleanup_error"
        if native is not None and native_started:
            try:
                native.stop(timeout_s=5.0)
            except BaseException as exc:
                if abort_reason is None:
                    abort_reason = (
                        "Native Worker cleanup failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    stop_reason = "cleanup_error"
        if runtime is not None:
            try:
                status_receiver_diagnostics = runtime.status_receiver.diagnostics()
                runtime.close()
            except BaseException as exc:
                if abort_reason is None:
                    abort_reason = (
                        "JAKA IPC cleanup failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    stop_reason = "cleanup_error"
        if temporary_context is not None:
            temporary_context.cleanup()

    try:
        loaded_metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
        if not isinstance(loaded_metrics, dict):
            raise ValueError("native metrics root must be a JSON object")
        native_metrics = loaded_metrics
        native_error_code = int(native_metrics.get("error_code", 0) or 0)
        if native_error_code != 0 and abort_reason is None:
            abort_reason = f"native_worker_error_code:{native_error_code}"
            stop_reason = "native_worker_error"
    except (FileNotFoundError, OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        native_metrics_error = f"{type(exc).__name__}: {exc}"
        if abort_reason is None:
            abort_reason = f"native_worker_metrics_unavailable:{native_metrics_error}"
            stop_reason = "native_metrics_error"

    final_joint_position = (
        None
        if status is None
        else tuple(float(value) for value in status.joint_position_rad)
    )
    input_telemetry = {} if router is None else router.telemetry()
    input_frames = int(input_telemetry.get("accepted_tracking_frames", 0) or 0)
    applied_count = 0 if adapter is None else int(adapter.applied_count)
    max_measured_delta = None
    if initial_joint_position is not None and measured_joint_samples:
        max_measured_delta = max(
            abs(value - initial_joint_position[index])
            for sample in measured_joint_samples
            for index, value in enumerate(sample)
        )

    pipeline_passed = bool(
        abort_reason is None
        and not edg_active_observed
        and input_frames > 0
        and accepted_targets > 0
        and applied_count > 0
        and status_samples > 0
        and native_metrics_error is None
        and native_error_code == 0
    )

    summary = {
        "stage": "xrobo-joint-shadow",
        "shadow_only": True,
        "hardware_authorized": False,
        "native_worker_mode": "joint-shadow",
        "native_worker_mode_label": "quest_joint_shadow_connected_no_edg",
        "edg_active_observed": edg_active_observed,
        "target_allow_motion": False,
        "pipeline_passed": pipeline_passed,
        "input_mode": args.quest_input_mode,
        "pose_semantics": "right_controller_pose_not_hand_wrist",
        "hand_skeleton_available": False,
        "hand_output_enabled": False,
        "input": input_telemetry,
        "input_accepted_frames": input_frames,
        "accepted_ik_targets": accepted_targets,
        "jaka_target_packets_sent": applied_count,
        "native_target_packets_sent": (
            0 if runtime is None else runtime.publisher.sent
        ),
        "measured_joint_state_samples": len(measured_joint_samples),
        "status_samples": status_samples,
        "initial_joint_position_rad": (
            None if initial_joint_position is None else list(initial_joint_position)
        ),
        "final_joint_position_rad": (
            None if final_joint_position is None else list(final_joint_position)
        ),
        "maximum_measured_joint_delta_from_initial_rad": max_measured_delta,
        "control_ticks": control_ticks,
        "elapsed_s": time.monotonic() - started,
        "stop_reason": stop_reason,
        "abort_reason": abort_reason,
        "event_log": str(args.log),
        "xrobo_raw_log": str(args.xrobo_raw_log),
        "native_metrics": str(args.metrics),
        "native_worker_metrics_available": native_metrics_error is None,
        "native_worker_metrics_error": native_metrics_error,
        "native_worker_error_code": native_error_code,
        "native_worker_stop_classification": native_metrics.get(
            "stop_classification"
        ),
        "native_telemetry": (
            None if args.native_telemetry is None else str(args.native_telemetry)
        ),
        "event_log_diagnostics": event_log_diagnostics,
        "status_receiver_diagnostics": status_receiver_diagnostics,
        "cpu_isolation": cpu_isolation,
    }
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0 if pipeline_passed else 2


def main() -> int:
    args = _parser().parse_args()
    _apply_runtime_config(args)
    if args.stage == "xrobo-joint-shadow":
        return _run_xrobo_joint_shadow(args)
    manual_stop = os.environ.get("JAKA_DH_MANUAL_STOP") == "1"
    if manual_stop and (args.stage != "bounded-normal-teleop"
                        or not os.environ.get("JAKA_DH_TARGET_SOCKET")
                        or args.episode_data_config is not None):
        raise SystemExit("manual stop requires DH joint teleop without RH56 episode capture")
    if args.duration_sec <= 0.0:
        raise SystemExit("duration must be positive")
    if args.episode_root is not None and args.episode_data_config is None:
        raise SystemExit("--episode-root requires --episode-data-config")
    try:
        config = replace(ReplayConfig.load(args.config), engagement_schedule_s=())
        config = _apply_target_displacement_policy(
            config,
            enabled=args.enforce_clutch_target_displacement_limit,
        )
        if args.stage == "combined-normal-teleop":
            config = with_physical_rh56_retarget(config)
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"invalid Quest/JAKA configuration before I/O: {exc}") from exc
    except FileNotFoundError as exc:
        raise SystemExit(f"missing physical RH56 calibration before I/O: {exc}") from exc
    jerk_limit = _resolve_output_jerk_limit(config)
    if args.run_output_joint_velocity_limits_rad_s is not None:
        run_boundaries = tuple(args.run_output_joint_velocity_limits_rad_s)
        hard_boundaries = config.output_contract.velocity_boundaries_rad_s
        if not all(
            math.isfinite(value)
            and 0.0 < value <= hard
            for value, hard in zip(
                run_boundaries, hard_boundaries, strict=True
            )
        ):
            raise SystemExit(
                "each run output velocity limit must be finite, positive, "
                "and no greater than its shared per-joint hard contract"
            )
        config = replace(
            config,
            output_contract=replace(
                config.output_contract,
                maximum_velocity_rad_s_per_joint=run_boundaries,
            ),
        )
    hardware = config.raw["hardware_adapter"]
    servo_step_num = int(hardware.get("servo_step_num", 1))
    configured_output_generator = _configured_pwl_output_generator(config)
    args.output_generator = configured_output_generator
    if args.stage == "bounded-normal-teleop" and not args.rh56_command_path_absent:
        raise SystemExit(
            "bounded arm-only teleoperation requires no-RH56-command confirmation"
        )
    maximum_duration_sec = (
        300.0 if args.stage == "combined-normal-teleop" else 60.0
    )
    if args.duration_sec > maximum_duration_sec:
        raise SystemExit(
            f"{args.stage} is limited to {maximum_duration_sec:g} seconds"
        )
    if not args.recover_output_acceleration_transition:
        raise SystemExit(
            "maintained teleoperation requires native recoverable output "
            "acceleration transitions"
        )
    hand_identity: dict[str, object] | None = None
    hand_config: dict[str, object] | None = None
    realtime_preflight: dict[str, int] | None = None
    if args.stage == "combined-normal-teleop":
        if args.native_control_cpu is None:
            raise SystemExit(
                "combined teleoperation requires --native-control-cpu; "
                "unisolated SCHED_OTHER operation does not satisfy the required gate"
            )
        if (
            args.native_control_realtime_priority
            != COMBINED_CONTROL_REALTIME_PRIORITY
        ):
            raise SystemExit(
                "combined teleoperation requires "
                "--native-control-realtime-priority "
                f"{COMBINED_CONTROL_REALTIME_PRIORITY}"
            )
        realtime_preflight = _require_realtime_priority_limit(
            args.native_control_realtime_priority
        )
        if args.rh56_device is None:
            raise SystemExit("combined teleoperation requires --rh56-device")
        try:
            require_serial_by_id_path(
                args.rh56_device,
                require_exists=True,
                allow_direct_ch341=args.allow_direct_ch341_device,
            )
        except (ValueError, PermissionError) as exc:
            raise SystemExit(f"invalid combined RH56 gate before any I/O: {exc}") from exc
        hand_identity = inspect_serial_device(
            args.rh56_device,
            allow_direct_ch341=args.allow_direct_ch341_device,
        )
        if args.allow_direct_ch341_device and not args.rh56_device.startswith(
            "/dev/serial/by-id/"
        ):
            if (
                hand_identity.get("usb_vid") != "1a86"
                or hand_identity.get("usb_pid") != "7523"
                or hand_identity.get("usb_driver") != "usb_ch341"
            ):
                raise SystemExit(
                    "direct CH341 identity mismatch before any hardware I/O"
                )
        hand_config = load_yaml(args.rh56_config)
        hand_config["mode"] = "real"
        hand_config["backend_type"] = "serial_protocol"
        hand_config.setdefault("serial", {})["port"] = args.rh56_device
        hand_config.setdefault("diagnostics", {})["enabled"] = (
            args.collection_profile == "diagnostic"
        )
    clutch_behavior = "release left-index to pause; press again to resume"
    if args.stage == "combined-normal-teleop" and args.episode_data_config is not None:
        print(
            "ENTRY=physical-collection CONTROL=combined-arm-rh56 "
            f"STOP=Ctrl+C; CLUTCH={clutch_behavior}"
        )
    else:
        print(f"STAGE={args.stage} STOP=Ctrl+C; CLUTCH={clutch_behavior}")

    rates = config.raw["rates"]
    target_hz = float(rates["target_generation_hz"])
    if target_hz <= 0.0:
        raise SystemExit("target_generation_hz must be positive")
    if float(rates["ik_hz"]) != target_hz:
        raise SystemExit("shared IK and target-generation rates must match")
    if not math.isclose(
        float(hardware["servo_period_ms"]),
        1000.0 / float(rates["jaka_transport_hz"]),
        abs_tol=1e-12,
    ):
        raise SystemExit("JAKA transport rate and servo period disagree")
    # The local configuration now has one output-acceleration authority under
    # shared_target_generation.  Use the already parsed contract for the
    # native final hard check instead of requiring a duplicate hardware key.
    native_hard_acceleration = float(
        config.output_contract.maximum_acceleration_rad_s2
    )
    hold_degraded_ms = float(
        hardware["output_acceleration_hold_degraded_ms"]
    )
    hold_hard_stop_ms = float(
        hardware["output_acceleration_hold_hard_stop_ms"]
    )
    maximum_hold_cycles = int(
        hardware["maximum_consecutive_output_acceleration_hold_cycles"]
    )
    if not (
        math.isfinite(native_hard_acceleration)
        and native_hard_acceleration > 0.0
        and 0.0 < hold_degraded_ms < hold_hard_stop_ms
        and 2 <= maximum_hold_cycles <= 10_000
    ):
        raise SystemExit("output acceleration recovery policy is invalid")
    allowed_cpus, non_realtime_cpus = _validate_control_cpu(
        args.native_control_cpu
    )
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    if args.native_telemetry is not None:
        args.native_telemetry.parent.mkdir(parents=True, exist_ok=True)
    if args.event_extract is not None:
        args.event_extract.parent.mkdir(parents=True, exist_ok=True)
    if args.rh56_log is not None:
        args.rh56_log.parent.mkdir(parents=True, exist_ok=True)
    cpu_isolation = _configure_cpu_isolation(args.native_control_cpu)

    with tempfile.TemporaryDirectory(prefix="quest_jaka_hardware_") as directory:
        temporary = Path(directory)
        target_generator = SharedJakaTargetGenerator(config, mjcf_path=config.mjcf_path)
        target_socket = temporary / "target.sock"
        status_socket = temporary / "status.sock"
        runtime = ArmOnlyRuntime(
            LatestTargetPublisher(target_socket),
            WorkerStatusReceiver(status_socket),
        )
        base_jaka_adapter = JakaAcceptedJointTargetAdapter(
            runtime,
            allow_motion=True,
            joint_order=tuple(hardware["joint_order"]),
            joint_angle_unit=str(hardware["joint_angle_unit"]),
            command_mode=str(hardware["command_mode"]),
        )
        jaka_adapter = base_jaka_adapter
        rh56_worker: RH56PcDirectWorker | None = None
        rh56_control: RH56PcDirectControl | None = None
        rh56_backend: RH56SerialBackend | None = None
        rh56_log = None
        rh56_recorder: AsyncJsonlRecorder | None = None
        if args.stage == "combined-normal-teleop":
            assert hand_config is not None
            rh56_backend = RH56SerialBackend(hand_config)
            rh56_control = RH56PcDirectControl(rh56_backend, hand_config)
            if args.collection_profile == "diagnostic":
                assert args.rh56_log is not None
                rh56_log = args.rh56_log.open("x", encoding="utf-8")
                rh56_diagnostics = hand_config.get("diagnostics", {})
                sync_recorder = BoundedJsonlRecorder(
                    rh56_log,
                    capacity=int(rh56_diagnostics.get("telemetry_buffer_capacity", 64)),
                    flush_every_records=int(
                        rh56_diagnostics.get("telemetry_flush_every_records", 16)
                    ),
                    flush_interval_sec=float(
                        rh56_diagnostics.get("telemetry_flush_interval_sec", 1.0)
                    ),
                )
                rh56_recorder = AsyncJsonlRecorder(
                    sync_recorder,
                    capacity=int(rh56_diagnostics.get("telemetry_buffer_capacity", 64)),
                )
                rh56_recorder.start()
            rh56_worker = RH56PcDirectWorker(
                rh56_control, record=rh56_recorder
            )
        session = SmoothQuestJakaSession(
            config,
            target_generator,
            arm_output=jaka_adapter,
            control_compute_budget_ms=float(
                config.raw["shared_target_generation"]["control_compute_budget_ms"]
            ),
            normalized_hand_output=rh56_worker,
        )
        clutch = config.raw["clutches"]
        router = LiveQuestControllerRouter(
            stale_after_s=float(clutch["stale_after_ms"]) / 1000.0,
            released_at=float(clutch["released_at"]),
            input_mode=args.quest_input_mode,
        )
        worker_mode = "joint-teleop"
        worker_args = [
            "--mode", worker_mode,
            "--hardware",
            "--robot-ip", args.robot_ip,
            "--edg-state-ip", args.edg_state_ip,
            "--duration-s", str(args.duration_sec + 2.0),
            "--target-socket", str(target_socket),
            "--status-socket", str(status_socket),
            "--metrics-file", str(args.metrics),
            "--expected-tool-id", str(hardware["expected_tool_id"]),
            "--expected-user-frame-id", str(hardware["expected_user_frame_id"]),
            "--servo-step-num", str(servo_step_num),
            "--warning-ms", str(hardware["command_stream_warning_ms"]),
            "--hold-ms", str(hardware["command_stream_timeout_ms"]),
            "--controlled-stop-ms", str(hardware["controlled_stop_timeout_ms"]),
            "--fatal-timeout-ms", str(hardware["fatal_communication_timeout_ms"]),
            "--excessive-tracking-error-abort-rad", str(hardware["excessive_tracking_error_abort_rad"]),
            "--excessive-tracking-error-consecutive-cycles", str(hardware["excessive_tracking_error_consecutive_cycles"]),
            "--startup-alignment-tolerance-rad", str(hardware["startup_alignment_tolerance_rad"]),
            # One authority: the EDG pass-through diagnostic consumes the
            # existing shared command contract rather than hardware-only copies.
            "--diagnostic-joint-acceleration-boundary-rad-s2", str(config.output_contract.maximum_acceleration_rad_s2),
            "--maximum-output-joint-acceleration-rad-s2", str(
                native_hard_acceleration
            ),
            "--output-joint-jerk-limit-rad-s3", str(jerk_limit),
            "--output-acceleration-hold-degraded-ms", str(
                hardware["output_acceleration_hold_degraded_ms"]
            ),
            "--output-acceleration-hold-hard-stop-ms", str(
                hardware["output_acceleration_hold_hard_stop_ms"]
            ),
            "--maximum-consecutive-output-acceleration-hold-cycles", str(
                hardware[
                    "maximum_consecutive_output_acceleration_hold_cycles"
                ]
            ),
            "--startup-timing-grace-cycles",
            str(config.startup_timing_grace_cycles),
        ]
        worker_args.extend(
            _servo_transport_worker_args(args.servo_transport)
        )
        if (
            hardware.get("transport_mode")
            in {
                "jaka_62_5hz_step1_controller_validated",
                "jaka_41_667hz_step1_controller_validated",
            }
        ):
            worker_args.extend(
                ("--servo-period-ms", str(hardware["servo_period_ms"]))
            )
        worker_args.extend(_native_velocity_limit_args(config))
        worker_args.append("--monitor-controller-health-each-cycle")
        worker_args.extend(
            ("--status-every-cycles", str(args.native_status_every_cycles))
        )
        if args.native_telemetry is not None:
            worker_args.extend(("--cycle-telemetry-file", str(args.native_telemetry)))
        if args.recover_output_acceleration_transition:
            worker_args.append("--recover-output-acceleration-transition")
        if args.native_control_cpu is not None:
            worker_args.extend(("--control-cpu", str(args.native_control_cpu)))
        if args.native_control_realtime_priority is not None:
            worker_args.extend(
                (
                    "--control-realtime-priority",
                    str(args.native_control_realtime_priority),
                )
            )
        native = NativeWorkerProcess(args.worker, worker_args)
        accepted = 0
        stop_reason = "duration_complete"
        abort_reason: str | None = None
        prior_engaged = False
        started = time.monotonic()
        next_tick = started
        status = None
        receiver: QuestDatagramReceiverWorker | None = None
        component_placement_snapshots: list[dict[str, object]] = []
        maximum_quest_displacement_m = 0.0
        minimum_continuation_fraction = 1.0
        clutch_release_monotonic_ns: int | None = None
        arm_clutch_pause_count = 0
        measured_joint_samples: deque[tuple[float, ...]] = deque(maxlen=256)
        native_output_acceleration_hold_status_count = 0
        native_output_acceleration_recovery_status_count = 0
        native_output_acceleration_hold_active = False
        producer_timing_rows: deque[dict[str, float]] = deque(maxlen=512)
        pending_receiver_drain_and_ingest_ns = 0
        arm_commands_while_index_released = 0
        native_started = False
        episode_runtime: EpisodeDataRuntime | None = None
        episode_capture_failed = False
        episode_capture_abort_reason: str | None = None
        episode_recorder_diagnostics: dict[str, object] | None = None
        episode_camera_diagnostics: dict[str, object] | None = None
        episode_quality_diagnostics: dict[str, object] | None = None
        episode_preview_diagnostics: dict[str, object] | None = None
        event_log_diagnostics: dict[str, int] = {"drop_count": 0, "error_count": 0}
        episode_capture_active = True
        episode_idle_started_ns: int | None = None
        episode_rotation_in_flight = False
        episode_rotation_count = 0
        episode_boundary_release_ns = 5_000_000_000
        event_health_next_ns: int | None = None
        event_boundary_pending = False
        rh56_full_diagnostics_next_ns: int | None = None
        previous_episode_q: tuple[float, ...] | None = None
        previous_episode_observation_ns: int | None = None

        def mark_episode_capture_failed(reason: str) -> None:
            nonlocal episode_capture_failed, episode_capture_abort_reason
            if not episode_capture_failed:
                episode_capture_failed = True
                episode_capture_abort_reason = reason

        try:
            if args.episode_data_config is not None:
                episode_runtime = EpisodeDataRuntime.start(
                    args.episode_data_config,
                    episode_root=args.episode_root,
                    task_name=args.task_name,
                    operator=args.operator,
                    control_config_path=args.config,
                    maximum_start_delta_rad=float(
                        hardware["startup_alignment_tolerance_rad"]
                    ),
                    schema_version=PHYSICAL_SCHEMA_VERSION,
                    preview_enabled=args.episode_preview,
                    forbidden_cpu=args.native_control_cpu,
                    metadata={
                        "units": {
                            "arm_q": "rad",
                            "arm_dq": "rad/s",
                            "tcp_translation": "m",
                            "tcp_orientation": "quaternion_xyzw",
                            "hand": "normalized_closure_0_to_1",
                            "rh56_angle_act": "raw_count",
                            "rh56_current": "raw_count",
                            "rh56_force_act": "raw_count",
                            "rh56_error": "raw_code",
                            "rh56_status": "raw_code",
                            "depth_raw": "device_units_uint16",
                            "timestamp": "host_monotonic_ns",
                        },
                        "raw_streams": {
                            "quest_raw_datagram": "unavailable",
                            "quest_decoded_input": "unavailable",
                            "accepted_arm_target_60hz": "commanded",
                            "emitted_arm_command_125hz": "measured_external_native_log",
                            "jaka_arm_q": "measured",
                            "jaka_arm_dq": "estimated_finite_difference",
                            "native_telemetry": (
                                "disabled_production"
                                if args.native_telemetry is None
                                else "measured_external_native_log"
                            ),
                            "rh56_target": "canonical_action.hand",
                            "rh56_feedback": "canonical_observation.hand_and_force",
                            "workspace_rgbd": "measured",
                            "wrist_rgbd": "measured",
                            "fault_events": "measured",
                        },
                        "simulation_only": False,
                        "physically_validated": False,
                        "physical_log_paths": {
                            "native_telemetry": (
                                None
                                if args.native_telemetry is None
                                else str(args.native_telemetry.resolve())
                            ),
                            "rh56_telemetry": (
                                None
                                if args.rh56_log is None
                                else str(args.rh56_log.resolve())
                            ),
                            "combined_events": str(args.log.resolve()),
                        },
                    },
                )
                # Publish compact source snapshots at the 60 Hz producer rate.
                # The recorder remains the sole fixed 30 Hz canonical selector,
                # which gives it phase margin without changing control output.
                print(
                    f"EPISODE_CAPTURE=IDLE id={episode_runtime.collector.writer.temporary_id} "
                    f"root={episode_runtime.collector.writer.root}",
                    flush=True,
                )
            if rh56_worker is not None:
                rh56_worker.start(HandOperation.COMBINED)
            native.start()
            native_started = True
            status = _wait_status(runtime, native)
            measured_joint_samples.append(tuple(status.joint_position_rad))
            target_generator.synchronize_authoritative_arm_joints(list(status.joint_position_rad))
            with _AsyncEventLog(args.log) as log:
                receiver = QuestDatagramReceiverWorker(
                    bind=args.bind,
                    port=args.port,
                    allowed_sender=args.allowed_sender,
                )
                receiver.start()
                component_placement_snapshots.append(
                    _component_placement_snapshot(
                        boundary="combined_workers_started",
                        native=native,
                        receiver=receiver,
                        rh56_worker=rh56_worker,
                    )
                )
                started = time.monotonic()
                next_tick = started
                try:
                    while manual_stop or time.monotonic() - started < args.duration_sec:
                        if rh56_worker is not None and rh56_worker.failed:
                            abort_reason = "rh56_transport_or_feedback_fault"
                            stop_reason = abort_reason
                            component_placement_snapshots.append(
                                _component_placement_snapshot(
                                    boundary=abort_reason,
                                    native=native,
                                    receiver=receiver,
                                    rh56_worker=rh56_worker,
                                )
                            )
                            jaka_adapter.stop()
                            break
                        if native.process is None or native.process.poll() is not None:
                            return_code = None if native.process is None else native.process.returncode
                            abort_reason = _classify_worker_exit(
                                args.metrics, return_code
                            )
                            stop_reason = abort_reason
                            component_placement_snapshots.append(
                                _component_placement_snapshot(
                                    boundary=abort_reason,
                                    native=native,
                                    receiver=receiver,
                                    rh56_worker=rh56_worker,
                                )
                            )
                            jaka_adapter.stop()
                            if rh56_worker is not None:
                                rh56_worker.arm_terminal_stop(abort_reason)
                            break
                        receiver.raise_if_failed()
                        receiver_started_ns = time.perf_counter_ns()
                        for datagram in receiver.drain(max_controller_packets=32):
                            router.ingest(datagram, session)
                        pending_receiver_drain_and_ingest_ns += (
                            time.perf_counter_ns() - receiver_started_ns
                        )
                        now = time.monotonic()
                        if now < next_tick:
                            time.sleep(min(0.001, next_tick - now))
                            continue
                        now_ns = time.monotonic_ns()
                        if (
                            episode_runtime is not None
                            and not episode_capture_failed
                        ):
                            collector = episode_runtime.collector
                            if (
                                collector.state is CaptureState.DONE
                                and collector.completion_status is not EpisodeStatus.COMPLETED
                            ):
                                mark_episode_capture_failed(
                                    collector.termination_reason
                                    or "episode_capture_failure"
                                )
                        outer_tick_started_ns = time.perf_counter_ns()
                        poll_started_ns = time.perf_counter_ns()
                        router.poll(now_ns, session)
                        router_poll_ns = time.perf_counter_ns() - poll_started_ns
                        status_started_ns = time.perf_counter_ns()
                        latest_status = runtime.latest_status()
                        if latest_status is not None:
                            status = latest_status
                            status_flags = StatusFlags(status.flags)
                            if (
                                status_flags
                                & StatusFlags.OUTPUT_ACCELERATION_HOLD
                                and not native_output_acceleration_hold_active
                            ):
                                native_output_acceleration_hold_status_count += 1
                                native_output_acceleration_hold_active = True
                            if (
                                status_flags
                                & StatusFlags.OUTPUT_ACCELERATION_RECOVERED
                            ):
                                native_output_acceleration_recovery_status_count += 1
                                native_output_acceleration_hold_active = False
                            sample = tuple(status.joint_position_rad)
                            if not measured_joint_samples or sample != measured_joint_samples[-1]:
                                measured_joint_samples.append(sample)
                            _synchronize_paused_stopped_reference(
                                stage=args.stage,
                                status_flags=status_flags,
                                target_generator=target_generator,
                                measured_joint_position_rad=sample,
                            )
                        status_sync_ns = time.perf_counter_ns() - status_started_ns
                        session_started_ns = time.perf_counter_ns()
                        tick = session.control_tick(
                            now_ns,
                            automatic_reanchor_safe=_automatic_reanchor_safe(
                                status, now_ns, session.arm_clutch.stale_after_ns
                            ),
                            fresh_measured_joint_position_rad=(
                                None
                                if status is None
                                else tuple(status.joint_position_rad)
                            ),
                        )
                        session_control_tick_ns = (
                            time.perf_counter_ns() - session_started_ns
                        )
                        dispatch_failed = _control_output_failed(
                            reason=tick.reason,
                            output_applied=tick.output_applied,
                        )
                        if dispatch_failed:
                            control_state = session.latest_event_record.get(
                                "control_state"
                            )
                            native_return_code = (
                                None
                                if native.process is None
                                else native.process.poll()
                            )
                            native_terminal_reason = (
                                _native_terminal_reason_if_ready(args.metrics)
                            )
                            if (
                                native_return_code is not None
                            ):
                                # The worker's typed terminal reason is
                                # authoritative. Do not collapse a native
                                # output-feasibility fault into IPC failure
                                # merely because the producer no longer has a
                                # live target socket.
                                abort_reason = _classify_worker_exit(
                                    args.metrics,
                                    native_return_code,
                                )
                            elif native_terminal_reason is not None:
                                # Metrics can be durably written just before
                                # the parent observes process reaping. Prefer
                                # that typed native reason over generic IPC.
                                abort_reason = native_terminal_reason
                            elif control_state == "HARD_STOP":
                                abort_reason = f"shared_hard_stop:{tick.reason}"
                            elif tick.accepted_target is None:
                                abort_reason = "control_heartbeat_transport_failure"
                            else:
                                abort_reason = "IPC_failure"
                            stop_reason = abort_reason
                            component_placement_snapshots.append(
                                _component_placement_snapshot(
                                    boundary=abort_reason,
                                    native=native,
                                    receiver=receiver,
                                    rh56_worker=rh56_worker,
                                )
                            )
                            jaka_adapter.stop()
                            if rh56_worker is not None:
                                rh56_worker.arm_terminal_stop(abort_reason)
                        engaged = session.arm_clutch.state.value == "engaged"
                        disengaged = prior_engaged and not engaged
                        clutch_edge_reason: str | None = None
                        pause_failed = False
                        if disengaged and not dispatch_failed:
                            if not jaka_adapter.pause():
                                abort_reason = "recoverable_pause_transport_failure"
                                stop_reason = abort_reason
                                pause_failed = True
                                clutch_edge_reason = stop_reason
                            else:
                                arm_clutch_pause_count += 1
                                clutch_edge_reason = "operator_clutch_paused"
                                clutch_edge_reason = stop_reason
                            clutch_release_monotonic_ns = now_ns
                        prior_engaged = engaged
                        accepted += int(tick.accepted_target is not None and tick.output_applied)
                        arm_commands_while_index_released += int(
                            tick.accepted_target is not None
                            and tick.output_applied
                            and not engaged
                        )
                        latest_event = session.latest_event_record
                        event_log_due = (
                            args.collection_profile == "diagnostic"
                            or event_health_next_ns is None
                            or now_ns >= event_health_next_ns
                            or dispatch_failed
                            or clutch_edge_reason is not None
                            or event_boundary_pending
                        )
                        boundary_event = event_boundary_pending
                        event_boundary_pending = False
                        if event_log_due:
                            event_health_next_ns = now_ns + 1_000_000_000
                        rh56_include_diagnostics = bool(
                            rh56_control is not None
                            and event_log_due
                            and (
                                args.collection_profile == "diagnostic"
                                or dispatch_failed
                                or clutch_edge_reason is not None
                            )
                            and (
                                rh56_full_diagnostics_next_ns is None
                                or now_ns >= rh56_full_diagnostics_next_ns
                            )
                        )
                        if rh56_include_diagnostics:
                            rh56_full_diagnostics_next_ns = now_ns + 1_000_000_000
                        outer_event_diagnostic_started_ns = time.perf_counter_ns()
                        rh56_feedback_duration_ns = 0
                        episode_metadata_duration_ns = 0
                        arm_released = (
                            session.arm_clutch.state.value == "disengaged"
                        )
                        hand_released = (
                            session.hand_clutch.state.value == "disengaged"
                        )
                        release_inputs_valid = bool(
                            latest_event.get("right_wrist_valid")
                            and latest_event.get("hand_skeleton_valid")
                            and not latest_event.get("input_recovery_active")
                            and not dispatch_failed
                        )
                        both_clutches_released = (
                            arm_released and hand_released and release_inputs_valid
                        )
                        if (
                            episode_runtime is not None
                            and episode_runtime.dataset_format == "lerobot_staging_v1"
                            and not episode_capture_failed
                        ):
                            collector = episode_runtime.collector
                            has_recorded_samples = collector.writer.sample_count > 0
                            if both_clutches_released and has_recorded_samples:
                                if episode_idle_started_ns is None:
                                    episode_idle_started_ns = now_ns
                                    episode_capture_active = False
                                elif (
                                    not episode_rotation_in_flight
                                    and now_ns - episode_idle_started_ns
                                    >= episode_boundary_release_ns
                                ):
                                    episode_runtime.collector.rotate_episode(
                                        "both_clutches_released_5s",
                                        release_ns=episode_idle_started_ns,
                                    )
                                    event_boundary_pending = True
                                    episode_rotation_in_flight = True
                                    episode_rotation_count += 1
                                    episode_idle_started_ns = None
                                    episode_capture_active = False
                            elif (
                                both_clutches_released
                                and collector.state is CaptureState.ARMING
                            ):
                                # A staging start candidate failed a safety
                                # gate.  Do not feed release samples into the
                                # collector's trigger state; wait for the
                                # operator's next valid press and retry the
                                # same gate from fresh measured state.
                                episode_capture_active = False
                            elif not both_clutches_released:
                                episode_idle_started_ns = None
                                if not episode_rotation_in_flight:
                                    episode_capture_active = True
                            if episode_rotation_in_flight:
                                # The recorder child finalizes the previous
                                # episode asynchronously.  Once its status
                                # exposes a new temporary id, the next valid
                                # clutch press may start a fresh episode.
                                if (
                                    collector.writer.sample_count == 0
                                    and collector.writer.temporary_id.startswith(
                                        "episode_"
                                    )
                                    and not both_clutches_released
                                ):
                                    episode_rotation_in_flight = False
                                    episode_capture_active = True
                        operator_delta = latest_event.get("operator_delta")
                        if operator_delta is not None:
                            maximum_quest_displacement_m = max(
                                maximum_quest_displacement_m,
                                math.sqrt(sum(
                                    float(value) ** 2
                                    for value in operator_delta["translation_m"]
                                )),
                            )
                        if latest_event.get("continuation_fraction") is not None:
                            minimum_continuation_fraction = min(
                                minimum_continuation_fraction,
                                float(latest_event["continuation_fraction"]),
                            )
                        rh56_telemetry = None
                        if rh56_include_diagnostics:
                            rh56_feedback_started_ns = time.perf_counter_ns()
                            rh56_telemetry = rh56_control.episode_record(
                                now_ns,
                                include_diagnostics=rh56_include_diagnostics,
                            )
                            rh56_feedback_duration_ns += (
                                time.perf_counter_ns() - rh56_feedback_started_ns
                            )
                        event = None if not event_log_due else dict(latest_event)
                        if event is not None:
                            event.update(
                                physical_stage=args.stage,
                                measured_joint_position_rad=None if status is None else list(status.joint_position_rad),
                                accepted_endpoint_minus_measured_joint_rad=None if status is None or tick.accepted_target is None else [
                                    command - measured
                                    for command, measured in zip(
                                        tick.accepted_target.joint_position_rad,
                                        status.joint_position_rad,
                                        strict=True,
                                    )
                                ],
                                accepted_joint_target_rad=(
                                    None
                                    if tick.accepted_target is None
                                    else list(tick.accepted_target.joint_position_rad)
                                ),
                                accepted_target_available_ns=(
                                    None
                                    if tick.accepted_target is None
                                    else time.monotonic_ns()
                                ),
                                command_timestamp_ns=None if status is None else status.command_monotonic_ns,
                                native_output_acceleration_hold=(
                                    False
                                    if status is None
                                    else bool(
                                        StatusFlags(status.flags)
                                        & StatusFlags.OUTPUT_ACCELERATION_HOLD
                                    )
                                ),
                                native_output_acceleration_recovered=(
                                    False
                                    if status is None
                                    else bool(
                                        StatusFlags(status.flags)
                                        & StatusFlags.OUTPUT_ACCELERATION_RECOVERED
                                    )
                                ),
                                stop_or_abort_reason=(
                                    stop_reason
                                    if dispatch_failed
                                    else clutch_edge_reason
                                ),
                                collection_boundary_event=boundary_event,
                                rh56_telemetry=rh56_telemetry,
                            )
                        record_episode_sample = (
                            episode_runtime is not None
                            and status is not None
                            and not episode_capture_failed
                            and episode_runtime.collector.state
                            is not CaptureState.DONE
                            and (
                                episode_capture_active
                                or (
                                    episode_runtime.collector.state
                                    is CaptureState.REC
                                    and not episode_rotation_in_flight
                                )
                            )
                        )
                        if record_episode_sample:
                            feedback_snapshot = (
                                None
                                if rh56_worker is None
                                else rh56_worker.latest_dataset_feedback
                            )
                            feedback = (
                                None
                                if feedback_snapshot is None
                                else feedback_snapshot.feedback
                            )
                            held_target = (
                                tick.accepted_target
                                if tick.accepted_target is not None
                                else session.last_accepted_target
                            )
                            measured_q = tuple(status.joint_position_rad)
                            observation_ns = int(status.observation_monotonic_ns)
                            if (
                                previous_episode_q is None
                                or previous_episode_observation_ns is None
                                or observation_ns <= previous_episode_observation_ns
                            ):
                                measured_dq = (0.0,) * 6
                            else:
                                dt = (observation_ns - previous_episode_observation_ns) / 1e9
                                measured_dq = tuple(
                                    (value - previous) / dt
                                    for value, previous in zip(
                                        measured_q, previous_episode_q, strict=True
                                    )
                                )
                            previous_episode_q = measured_q
                            previous_episode_observation_ns = observation_ns
                            if held_target is None:
                                arm_target = measured_q
                                tcp = target_generator.current_tcp_pose
                                arm_action_source = "measured_hold_reference"
                                accepted_target_sequence = None
                            else:
                                arm_target = held_target.joint_position_rad
                                tcp = held_target.filtered_tcp
                                arm_action_source = "accepted_target"
                                accepted_target_sequence = held_target.sequence_number
                            if feedback is None:
                                hand_observation = (0.0,) * 6
                                hand_target = hand_observation
                                hand_source = "unavailable"
                                hand_grip = False
                            else:
                                hand_observation = feedback.position_normalized
                                hand_target = (
                                    feedback.position_normalized
                                    if rh56_control.last_command_normalized is None
                                    else rh56_control.last_command_normalized
                                )
                                hand_source = "measured"
                                hand_grip = session.hand_clutch.state.value in {
                                    "reacquire",
                                    "engaged",
                                }
                            register_timestamps_ns = (
                                {
                                    "ANGLE_ACT": feedback_snapshot.angle_act_timestamp_ns,
                                    "FORCE_ACT": feedback_snapshot.force_act_timestamp_ns,
                                }
                                if feedback_snapshot is not None
                                else {}
                            )
                            source_timestamps_ns = {
                                "jaka_observation": observation_ns,
                                "jaka_command": status.command_monotonic_ns,
                            }
                            source_timestamp_domains = {
                                "jaka_observation": "host_monotonic_ns",
                                "jaka_command": "host_monotonic_ns",
                            }
                            if feedback is not None:
                                source_timestamps_ns["rh56_angle_act"] = (
                                    register_timestamps_ns.get("ANGLE_ACT")
                                    or feedback.monotonic_ns
                                )
                                source_timestamps_ns["rh56_force_act"] = (
                                    register_timestamps_ns.get("FORCE_ACT")
                                )
                                source_timestamp_domains["rh56_angle_act"] = "host_monotonic_ns"
                                source_timestamp_domains["rh56_force_act"] = "host_monotonic_ns"
                            episode_metadata_started_ns = time.perf_counter_ns()
                            try:
                                capture_state_before = episode_runtime.collector.state
                                dataset_snapshot_ns = time.monotonic_ns()
                                episode_runtime.collector.ingest_control(
                                    ControlSample(
                                        host_monotonic_ns=dataset_snapshot_ns,
                                        accepted_arm_q=arm_target,
                                        arm_q_measured=measured_q,
                                        arm_dq_measured=measured_dq,
                                        arm_dq_source="estimated",
                                        tcp_pose_xyzw=(
                                            *tcp.position_m,
                                            *tcp.orientation_xyzw,
                                        ),
                                        tcp_pose_source="commanded",
                                        hand_observation=hand_observation,
                                        hand_source=hand_source,
                                        hand_target=hand_target,
                                        arm_trigger=engaged,
                                        hand_grip=hand_grip,
                                        force_observation=(
                                            None
                                            if feedback is None
                                            else feedback.load_or_force_raw_count
                                        ),
                                        arm_action_status=(
                                            "held_rejected"
                                            if latest_event.get("control_state") == "HOLD_REJECTED"
                                            else "accepted"
                                        ),
                                        arm_action_source=arm_action_source,
                                        accepted_target_sequence=accepted_target_sequence,
                                        source_timestamps_ns=source_timestamps_ns,
                                        source_timestamp_domains=source_timestamp_domains,
                                        control_heartbeat_valid=not dispatch_failed,
                                        controller_fault=bool(status.error_code),
                                    ),
                                    reference_established=True,
                                    capture_active=(
                                        True
                                        if capture_state_before is CaptureState.REC
                                        else episode_capture_active
                                    ),
                                    raw_records=None,
                                )
                                if episode_runtime.collector.state is not capture_state_before:
                                    event_boundary_pending = True
                                episode_runtime.update_preview(
                                    arm_trigger=engaged,
                                    hand_grip=hand_grip,
                                )
                            except BaseException as exc:
                                mark_episode_capture_failed(
                                    f"recording_runtime_failure:{type(exc).__name__}:{exc}"
                                )
                            episode_metadata_duration_ns += (
                                time.perf_counter_ns() - episode_metadata_started_ns
                            )
                        timing_row = {
                            "receiver_drain_and_router_ingest": (
                                pending_receiver_drain_and_ingest_ns / 1e6
                            ),
                            "controller_router_poll": router_poll_ns / 1e6,
                            "native_status_and_pause_sync": status_sync_ns / 1e6,
                            "shared_session_control_tick": (
                                session_control_tick_ns / 1e6
                            ),
                            "pre_log_outer_tick": (
                                time.perf_counter_ns() - outer_tick_started_ns
                            ) / 1e6,
                        }
                        if event is not None:
                            event["producer_outer_timing_ms"] = timing_row
                        receiver_ingest_duration_ns = (
                            pending_receiver_drain_and_ingest_ns
                        )
                        pending_receiver_drain_and_ingest_ns = 0
                        serialize_ns = 0
                        write_ns = 0
                        if event is not None:
                            log_record = dict(event)
                            # JSON encoding and filesystem writes run in the
                            # bounded event-log worker, outside control.
                            serialize_ns = 0
                            write_started_ns = time.perf_counter_ns()
                            log.write(log_record)
                            write_ns = time.perf_counter_ns() - write_started_ns
                        outer_event_diagnostic_duration_ns = max(
                            0,
                            time.perf_counter_ns()
                            - outer_event_diagnostic_started_ns
                            - rh56_feedback_duration_ns
                            - episode_metadata_duration_ns,
                        )
                        session.add_control_timing(
                            "quest_input_duration_ns",
                            receiver_ingest_duration_ns + router_poll_ns,
                        )
                        session.add_control_timing(
                            "rh56_feedback_duration_ns",
                            rh56_feedback_duration_ns,
                        )
                        session.add_control_timing(
                            "episode_metadata_publish_duration_ns",
                            episode_metadata_duration_ns,
                        )
                        session.add_control_timing(
                            "event_diagnostic_duration_ns",
                            outer_event_diagnostic_duration_ns,
                        )
                        outer_control_total_ns = (
                            time.perf_counter_ns() - outer_tick_started_ns
                        )
                        session.finalize_control_timing(outer_control_total_ns)
                        session.update_control_timing_context(
                            {
                                "rh56_feedback_read": rh56_feedback_duration_ns > 0,
                                "episode_metadata_published": episode_metadata_duration_ns > 0,
                                "event_log_enqueued": bool(event_log_due),
                                "camera_health": (
                                    "disabled"
                                    if episode_runtime is None
                                    else "degraded"
                                    if episode_capture_failed
                                    else "healthy"
                                ),
                                "recorder_health": (
                                    "disabled"
                                    if episode_runtime is None
                                    else "degraded"
                                    if episode_capture_failed
                                    else "healthy"
                                ),
                            }
                        )
                        producer_timing_rows.append({
                            **timing_row,
                            "event_json_serialize": serialize_ns / 1e6,
                            "event_log_write": write_ns / 1e6,
                            "complete_outer_tick": (
                                time.perf_counter_ns() - outer_tick_started_ns
                            )
                            / 1e6,
                        })
                        # The physical path has already persisted this complete
                        # event to JSONL.  Keeping a second, unbounded in-memory
                        # copy makes cyclic-GC scans grow with episode length and
                        # can pause the command producer long enough to trip the
                        # native liveness watchdog.  Simulation/replay retain
                        # their event history for report generation; only this
                        # streaming hardware path releases persisted records.
                        session.event_records.clear()
                        if event is not None:
                            event.clear()
                        if dispatch_failed or pause_failed:
                            break
                        skipped = max(0, int((now - next_tick) * target_hz))
                        next_tick += (skipped + 1) / target_hz
                finally:
                    component_placement_snapshots.append(
                        _component_placement_snapshot(
                            boundary="combined_receiver_shutdown",
                            native=native,
                            receiver=receiver,
                            rh56_worker=rh56_worker,
                        )
                    )
                    receiver.close()
            event_log_diagnostics = {
                "drop_count": log.drop_count,
                "error_count": log.error_count,
            }
        except KeyboardInterrupt:
            stop_reason = "operator_keyboard_stop"
            jaka_adapter.stop()
        except Exception:
            # An exception escaping the producer must never be recorded as a
            # duration-complete episode.  Preserve the traceback for the
            # operator, but let the lifecycle cleanup finalize the active
            # writer as aborted so the directory cannot look trainable.
            if abort_reason is None:
                abort_reason = (
                    "rh56_transport_or_feedback_fault"
                    if rh56_worker is not None and rh56_worker.failed
                    else "teleop_runtime_exception"
                )
                stop_reason = abort_reason
            raise
        finally:
            if rh56_worker is not None:
                if abort_reason is not None:
                    rh56_worker.arm_terminal_stop(abort_reason)
                else:
                    rh56_worker.hold(stop_reason)
            if not jaka_adapter.stopped:
                jaka_adapter.stop()
            if native_started and native.process is not None and native.process.poll() is None:
                try:
                    native.process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    native.stop()
            elif native_started:
                native.stop()
            runtime.close()
            if rh56_worker is not None:
                rh56_worker.cleanup()
            if rh56_recorder is not None:
                rh56_recorder.close()
            if rh56_log is not None:
                rh56_log.close()
            if episode_runtime is not None:
                try:
                    episode_runtime.stop_camera_forwarder()
                    if episode_runtime.collector.state is CaptureState.REC:
                        if (
                            abort_reason is None
                            and stop_reason in {"duration_complete", "operator_keyboard_stop"}
                            and episode_runtime.dataset_format == "lerobot_staging_v1"
                        ):
                            episode_runtime.collector.discard_current(
                                "outer_session_ended_before_episode_boundary"
                            )
                        elif abort_reason is None and stop_reason in {
                            "duration_complete",
                            "operator_keyboard_stop",
                        }:
                            episode_runtime.collector.finish(stop_reason)
                        else:
                            episode_runtime.collector.abort(
                                abort_reason or stop_reason
                            )
                    else:
                        episode_runtime.collector.shutdown(
                            abort_reason or stop_reason
                        )
                    # Hardware/control cleanup is complete before this
                    # bounded recorder drain.  Recorder finalization errors
                    # are recording-only and must not replace a robot fault.
                    episode_runtime.collector.finalize_pending()
                    episode_recorder_diagnostics = (
                        episode_runtime.collector.writer.diagnostics()
                    )
                    episode_camera_diagnostics = {
                        role: camera.profile_metadata()
                        for role, camera in episode_runtime.cameras.items()
                    }
                    episode_quality_diagnostics = (
                        episode_runtime.collector.diagnostics()
                    )
                    episode_quality_diagnostics["camera_forwarder_error"] = (
                        episode_runtime.camera_forwarder_error
                    )
                    episode_preview_diagnostics = (
                        None
                        if episode_runtime.preview is None
                        else episode_runtime.preview.diagnostics()
                    )
                    if episode_runtime.preview_failure_reason is not None:
                        if episode_preview_diagnostics is None:
                            episode_preview_diagnostics = {}
                        episode_preview_diagnostics["failure_reason"] = (
                            episode_runtime.preview_failure_reason
                        )
                    print(
                        f"EPISODE_RESULT={episode_runtime.collector.result}",
                        flush=True,
                    )
                except BaseException as exc:
                    mark_episode_capture_failed(
                        f"recording_cleanup_failure:{type(exc).__name__}:{exc}"
                    )
                finally:
                    try:
                        episode_runtime.close()
                    except BaseException as exc:
                        mark_episode_capture_failed(
                            f"recording_close_failure:{type(exc).__name__}:{exc}"
                        )

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    abort_reason, transport_symptom_reason = (
        _reconcile_terminal_transport_symptom(abort_reason, metrics)
    )
    if transport_symptom_reason is not None:
        stop_reason = abort_reason or stop_reason
    if not manual_stop and args.event_extract is not None and args.native_telemetry is not None:
        _write_event_extract(
            args.native_telemetry,
            args.event_extract,
            metrics,
            clutch_release_monotonic_ns=clutch_release_monotonic_ns,
        )
    measured_tcp = _measured_tcp_motion(target_generator, measured_joint_samples)
    summary = {
        "schema_version": "quest_jaka_physical_gate.v1",
        "stage": args.stage,
        "requested_duration_sec": None if manual_stop else args.duration_sec,
        "manual_stop": manual_stop,
        "shared_config": str(args.config),
        "runtime_config": (
            None if args.runtime_config is None else str(args.runtime_config)
        ),
        "collection_profile": args.collection_profile,
        "native_status_every_cycles": args.native_status_every_cycles,
        "target_displacement_limit_enabled": (
            config.feasibility.target_displacement_limit_enabled
        ),
        "output_generator": (
            args.output_generator
            if args.output_generator is not None
            else configured_output_generator
        ),
        "transport_mode": hardware.get("transport_mode", "jaka_125hz_step1"),
        "transport_hz": float(config.raw["rates"]["jaka_transport_hz"]),
        "servo_period_ms": float(hardware["servo_period_ms"]),
        "servo_step_num": servo_step_num,
        "run_output_joint_velocity_limits_rad_s": list(
            config.output_contract.velocity_boundaries_rad_s
        ),
        "accepted_targets_dispatched": accepted,
        "adapter_dispatch_count": jaka_adapter.applied_count,
        "native_mode": metrics["mode"],
        "output_joint_jerk_limit_rad_s3": jerk_limit,
        "output_joint_jerk_limit_provenance": (
            "config"
            if "command_maximum_joint_jerk_rad_s3"
            in config.raw.get("simulation", {})
            else "project_default"
        ),
        "native_outcome": metrics["outcome"],
        "native_stop_classification": metrics.get(
            "stop_classification", "worker_exit"
        ),
        "recoverable_output_acceleration_hold_count": metrics.get(
            "recoverable_output_acceleration_hold_count", 0
        ),
        "transition_limited_progress_points": metrics.get(
            "transition_limited_progress_points", 0
        ),
        "true_output_hold_count": metrics.get("true_output_hold_count", 0),
        "recovered_from_true_output_hold_count": metrics.get(
            "recovered_from_true_output_hold_count", 0
        ),
        "recovered_from_output_acceleration_hold_count": metrics.get(
            "recovered_from_output_acceleration_hold_count", 0
        ),
        "output_acceleration_hold_total_duration_ns": metrics.get(
            "output_acceleration_hold_total_duration_ns", 0
        ),
        "output_acceleration_hold_longest_duration_ns": metrics.get(
            "output_acceleration_hold_longest_duration_ns", 0
        ),
        "native_output_acceleration_hold_status_count": (
            native_output_acceleration_hold_status_count
        ),
        "native_output_acceleration_recovery_status_count": (
            native_output_acceleration_recovery_status_count
        ),
        "native_ik_calls": metrics["ik_calls"],
        "native_command_max_ns": metrics["statistics"]["command_write_duration"]["max_ns"],
        "tracking_difference_definition": "current_8ms_emitted_command_minus_same_cycle_measured_joint_shortest_valid_revolute_delta",
        "authoritative_tracking_metrics_source": "native_worker_cycle_telemetry",
        "active_controller_payload_operator_report": {
            "mass_kg": 0.8,
            "center_of_mass_mm": [9.289, 12.427, 36.961],
            "written_by_this_process": False,
        },
        "installation_operator_report": {"type": "upright", "x_deg": 0.0, "z_deg": 0.0, "written_by_this_process": False},
        "tcp_status_operator_report": {"tcp1_through_tcp10": "zero", "written_by_this_process": False},
        "controller_alarm_history_programmatically_available": False,
        "joint_specific_servo_alarm_code_programmatically_available": metrics.get("joint_specific_servo_alarm_code_available", False),
        "pre_adapter_target_source": "single_shared_immutable_AcceptedArmTarget",
        "maximum_pre_adapter_joint_difference_rad": 0.0,
        "maximum_pre_adapter_tcp_position_difference_m": 0.0,
        "maximum_pre_adapter_tcp_orientation_difference_rad": 0.0,
        "mujoco_plant_instantiated": False,
        "shared_continuation_enabled": session.continuation_enabled,
        "quest_receive_dropped": 0 if receiver is None else receiver.dropped,
        "quest_receive_diagnostics": (
            None if receiver is None else receiver.diagnostics()
        ),
        "arm_transport_packets_sent": runtime.publisher.sent,
        "arm_transport_packets_dropped": runtime.publisher.dropped,
        "stop_reason": stop_reason,
        "abort_reason": abort_reason,
        "episode_capture_failed": episode_capture_failed,
        "episode_rotation_count": episode_rotation_count,
        "episode_capture_abort_reason": episode_capture_abort_reason,
        "episode_recorder_diagnostics": episode_recorder_diagnostics,
        "episode_camera_diagnostics": episode_camera_diagnostics,
        "episode_quality_diagnostics": episode_quality_diagnostics,
        "episode_preview_diagnostics": episode_preview_diagnostics,
        "event_log_diagnostics": event_log_diagnostics,
        "transport_symptom_reason": transport_symptom_reason,
        "arm_clutch_pause_count": arm_clutch_pause_count,
        "rh56_commands": (
            0
            if rh56_backend is None
            else rh56_backend.register_write_count
        ),
        "arm_commands_while_index_released": arm_commands_while_index_released,
        "rh56_device": hand_identity,
        "rh56_hand_initial_target_source": (
            None if rh56_control is None else "measured_ANGLE_ACT"
        ),
        "rh56_hand_calibration_path": (
            None
            if rh56_control is None or session.hand_retargeter is None
            else str(config.raw["hand_retargeting"]["calibration_path"])
        ),
        "rh56_hand_calibration_id": (
            None
            if rh56_control is None or session.hand_retargeter is None
            else session.hand_retargeter.calibration.calibration_id
        ),
        "rh56_align_on_grip": (
            None if rh56_control is None else session.hand_align_on_grip
        ),
        "rh56_align_index_pinch_to_validated_pose": (
            None
            if rh56_control is None
            else session.hand_align_index_pinch_to_validated_pose
        ),
        "rh56_feedback_records": (
            0 if rh56_recorder is None else rh56_recorder.telemetry_record_count
        ),
        "rh56_final_record": (
            None if rh56_recorder is None else rh56_recorder.last_telemetry_record
        ),
        "rh56_fault_reason": None if rh56_control is None else rh56_control.fault_reason,
        "rh56_worker_failure": (
            None if rh56_worker is None else rh56_worker.failure_record
        ),
        "rh56_diagnostics": (
            None if rh56_worker is None else rh56_worker.diagnostics_snapshot()
        ),
        "rh56_logging": (
            None if rh56_recorder is None else rh56_recorder.summary()
        ),
        "rh56_quest_input_frame_count": len(session.input_timestamps_ns),
        "rh56_quest_input_rate_hz": _timestamp_rate_hz(
            session.input_timestamps_ns
        ),
        "rh56_grip_sample_count": len(session.grip_timestamps_ns),
        "rh56_grip_sample_rate_hz": _timestamp_rate_hz(
            session.grip_timestamps_ns
        ),
        "rh56_hand_retarget_count": len(session.hand_timestamps_ns),
        "rh56_hand_retarget_rate_hz": _timestamp_rate_hz(
            session.hand_timestamps_ns
        ),
        "combined_episode_valid": (
            args.stage != "combined-normal-teleop"
            or (
                abort_reason is None
                and not episode_capture_failed
                and rh56_control is not None
                and rh56_control.fault_reason is None
            )
        ),
        "maximum_quest_displacement_m": maximum_quest_displacement_m,
        "minimum_continuation_fraction": minimum_continuation_fraction,
        "continuation_backtrack_count": session.continuation_backtrack_count,
        "singularity_input_rebase_count": (
            session.singularity_input_rebase_count
        ),
        "quest_input_recovery_timeout_s": config.input_recovery_timeout_s,
        "quest_input_recovery_count": session.input_recovery_count,
        "quest_input_recovery_success_count": (
            session.input_recovery_success_count
        ),
        "quest_input_recovery_timeout_count": (
            session.input_recovery_timeout_count
        ),
        "ik_rejections": dict(sorted(session.rejections.items())),
        **_control_compute_budget_summary(session),
        "control_timing": session.control_timing_report(),
        "producer_timing_ms": _producer_timing_summary(producer_timing_rows),
        "component_placement_snapshots": component_placement_snapshots,
        "native_worker_placement": metrics.get("worker_placement"),
        "native_system_boundary_observer": metrics.get(
            "system_boundary_observer"
        ),
        "cpu_isolation": cpu_isolation,
        "native_control_realtime": realtime_preflight,
        "measured_joint_fk_tcp_motion": measured_tcp,
    }
    outer_timing = summary["producer_timing_ms"].get("complete_outer_tick", {})
    summary["control_loop_duration_ns"] = {
        key: (
            int(round(float(value) * 1e6))
            if key in {"p50", "p95", "p99", "max"}
            else value
        )
        for key, value in outer_timing.items()
        if key in {"count", "p50", "p95", "p99", "max"}
    }
    summary["control_deadline_miss_count"] = int(
        metrics.get("deadline_miss_count", 0)
    )
    summary["control_hard_miss_count"] = int(metrics.get("hard_timing_misses", 0))
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if episode_capture_failed:
        return 2
    return 2 if abort_reason is not None else 0


def _measured_tcp_motion(
    target_generator: SharedJakaTargetGenerator,
    samples: list[tuple[float, ...]],
) -> dict[str, object] | None:
    """Post-cleanup FK evidence only; never runs on the command-critical path."""

    if not samples:
        return None
    positions: list[tuple[float, float, float]] = []
    for joints in samples:
        target_generator.synchronize_authoritative_arm_joints(list(joints))
        positions.append(target_generator.current_tcp_pose.position_m)
    baseline = positions[0]
    deltas = [
        tuple(value - start for value, start in zip(position, baseline, strict=True))
        for position in positions
    ]
    maximum = max(deltas, key=lambda item: math.sqrt(sum(value * value for value in item)))
    return {
        "sample_count": len(samples),
        "maximum_displacement_vector_m": list(maximum),
        "maximum_displacement_norm_m": math.sqrt(sum(value * value for value in maximum)),
        "direction": "robot_base_negative_x" if maximum[0] < 0.0 else "robot_base_positive_x_or_zero",
    }


def _write_event_extract(
    telemetry_path: Path,
    output_path: Path,
    metrics: dict[str, object],
    *,
    clutch_release_monotonic_ns: int | None,
) -> None:
    """Write bounded native-cycle windows without touching the command path."""

    rows = [
        json.loads(line)
        for line in telemetry_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return
    focus: dict[str, int] = {}
    alarm_ns = int(metrics.get("controller_event_monotonic_ns", 0) or 0)
    if int(metrics.get("controller_alarm_events", 0) or 0) and alarm_ns:
        focus["controller_alarm"] = alarm_ns
    for joint_index, name in ((3, "maximum_j4_tracking_lag"), (5, "maximum_j6_tracking_lag")):
        row = max(
            rows,
            key=lambda item: abs(item["emitted_minus_measured_tracking_difference_rad"][joint_index]),
        )
        focus[name] = int(row["host_monotonic_ns"])
    acceleration_row = max(
        rows,
        key=lambda item: max(abs(value) for value in item["emitted_acceleration_rad_s2"][3:]),
    )
    focus["maximum_wrist_acceleration"] = int(acceleration_row["host_monotonic_ns"])
    if clutch_release_monotonic_ns is not None:
        focus["operator_clutch_release"] = clutch_release_monotonic_ns

    selected: dict[int, set[str]] = {}
    for name, timestamp_ns in focus.items():
        for index, row in enumerate(rows):
            delta = int(row["host_monotonic_ns"]) - timestamp_ns
            if -2_000_000_000 <= delta <= 1_000_000_000:
                selected.setdefault(index, set()).add(name)
    with output_path.open("x", encoding="utf-8") as output:
        for index in sorted(selected):
            output.write(json.dumps({
                "focus_events": sorted(selected[index]),
                "telemetry": rows[index],
            }, sort_keys=True) + "\n")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    raise SystemExit(main())
