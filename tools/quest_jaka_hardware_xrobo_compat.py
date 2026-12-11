#!/usr/bin/env python3
"""Compatibility entry that reuses the existing bounded teleoperation program.

The maintained shadow and bounded entry points are imported, not edited. This
wrapper replaces only their input transport and routes stock XRobo pose, Grip,
and Trigger through the existing mapping, IK, JAKA adapter, native worker, and
shutdown path.
"""

from __future__ import annotations

import argparse
from collections import Counter
import inspect
from pathlib import Path
import sys
import tempfile
import os
import socket
import struct
import time

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from motion_input.xrobo_process import XRoboProcessReceiver
import quest_jaka_sim.xrobo_input as xrobo_input_module
from quest_jaka_sim.xrobo_input import XRoboCompatibilityRouter
from tools import quest_jaka_hardware_xrobo_shadow_v3 as base


COMPAT_MODE = "xrobo-native-compat-v1"
_RECOGNIZED_RUNTIME_INPUT_MODES = {
    COMPAT_MODE,
    "hts-ctrl-v1",
    "right-touch-v1",
    "xrobo-native-experimental",
}


class _ReceiverThreadInfo:
    native_id = None
    name = "xrobo-input-process"


class _XRoboReceiver:
    """Match the receiver interface consumed by the maintained base entry."""

    def __init__(
        self,
        *,
        sdk_path: Path,
        raw_log: Path,
        **_unused: object,
    ) -> None:
        self.sdk_path = Path(sdk_path)
        self.raw_log = Path(raw_log)
        self.receiver: XRoboProcessReceiver | None = None
        self.thread = _ReceiverThreadInfo()

    def start(self) -> None:
        self.receiver = XRoboProcessReceiver(self.sdk_path, self.raw_log)
        self.receiver.start()

    def raise_if_failed(self) -> None:
        if self.receiver is None:
            raise RuntimeError("XRobo receiver has not started")
        self.receiver.raise_if_failed()

    def drain(self, *, max_controller_packets: int = 32):
        if self.receiver is None:
            raise RuntimeError("XRobo receiver has not started")
        parameters = inspect.signature(self.receiver.drain).parameters
        if "max_controller_packets" in parameters:
            return self.receiver.drain(
                max_controller_packets=max_controller_packets
            )
        return self.receiver.drain()

    @property
    def dropped(self) -> int:
        return 0 if self.receiver is None else self.receiver.dropped

    def diagnostics(self) -> dict[str, object]:
        if self.receiver is None:
            return {
                "transport": "xrobo-process",
                "started": False,
                "error": None,
                "hardware_authorized": False,
            }
        data = dict(self.receiver.diagnostics())
        data["started"] = True
        return data

    def close(self) -> None:
        if self.receiver is not None:
            self.receiver.close()
            self.receiver = None


class _DhTriggerWorker:
    """Own TIO on one thread and consume only the latest authorized target."""

    def __init__(self, path: Path):
        from third_party.dh_gripper.quest_gripper import TriggerGate

        self.gate = TriggerGate()
        self.path = str(path)
        self.generation = None
        self.diagnostics = Counter()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.sock.close()
        print(f"DH_GRIPPER_DIAGNOSTICS {dict(self.diagnostics)}", flush=True)

    def _send(self, target, expires_ns):
        try:
            self.sock.sendto(struct.pack("<Qq", expires_ns, target), self.path)
        except (FileNotFoundError, ConnectionRefusedError, BlockingIOError):
            self.diagnostics["socket_unavailable"] += 1

    def update(self, source, now_ns, session):
        self.diagnostics["polls"] += 1
        generation = source.session_generation
        if generation != self.generation:
            self.gate.reset()
            self.generation = generation
        rejection = source.preview_rejection(now_ns)
        if rejection is not None or source.frame is None:
            self.diagnostics["invalid_input"] += 1
            self.gate.reset()
            self._send(-1, 0)
            return
        right = source.frame["right_controller"]
        if (
            right.get("secondaryButton") is True
            or session.arm_clutch.state.value != "engaged"
            or right["grip"] <= .2
        ):
            self.diagnostics["arm_not_authorized"] += 1
            self.gate.reset()
            self._send(-1, 0)
            return
        if not self.gate.active:
            if right["grip"] < .8 or right["trigger"] > .2:
                self.diagnostics["waiting_for_trigger_release"] += 1
                self._send(-1, 0)
                return
            # The arm clutch already completed release and reacquisition.
            self.gate.ready = True
            self.diagnostics["captures"] += 1
        target = self.gate.update(right)
        if target is None:
            self._send(-1, 0)
            return
        self.diagnostics[f"target_{target}"] += 1
        self._send(target, source.received_ns + session.arm_clutch.stale_after_ns)


class _XRoboControllerRouter:
    """Match the router interface consumed by the maintained base entry."""

    def __init__(
        self,
        *,
        stale_after_s: float,
        released_at: float,
        input_mode: str | None = None,
        dh_worker: _DhTriggerWorker | None = None,
    ) -> None:
        if input_mode is not None and input_mode != COMPAT_MODE:
            raise ValueError(
                f"compatibility entry requires input mode {COMPAT_MODE}"
            )
        self.router = XRoboCompatibilityRouter(stale_after_s=stale_after_s)
        self.dh_worker = dh_worker
        self.last_reason = None
        self.accepted_tracking_frames = 0
        self.rejected_callbacks = 0

    def ingest(self, datagram, session) -> bool:
        accepted = bool(self.router.ingest(datagram, session))
        if accepted:
            self.accepted_tracking_frames += 1
        else:
            self.rejected_callbacks += 1
        self.last_reason = self.router.input.reason
        return accepted

    def poll(self, now_monotonic_ns: int, session) -> None:
        self.router.poll(now_monotonic_ns, session)
        if self.dh_worker is not None:
            self.dh_worker.update(self.router.input, now_monotonic_ns, session)
        self.last_reason = self.router.input.reason

    def telemetry(self) -> dict[str, object]:
        data = dict(self.router.telemetry())
        data.update(
            {
                "controller_provider": "xrobo_native_compat_v1",
                "accepted_tracking_frames": self.accepted_tracking_frames,
                "rejected_callbacks": self.rejected_callbacks,
                "last_reason": self.last_reason,
                "physical_motion_enabled": True,
            }
        )
        return data


def _install_end_effector_target_model() -> None:
    """Compose the configured tool into the non-shadow shared IK model."""

    if getattr(base.SharedJakaTargetGenerator, "_xrobo_composes_end_effector", False):
        return

    generator = base.SharedJakaTargetGenerator

    def compose_generator(config, *, mjcf_path=None):
        component = config.raw.get("simulation", {}).get(
            "end_effector_component"
        )
        if not component:
            return generator(config, mjcf_path=mjcf_path)

        source_mjcf = (
            Path(config.mjcf_path)
            if mjcf_path is None
            else Path(mjcf_path)
        )
        configured_mjcf = Path(config.mjcf_path)
        if source_mjcf.resolve() != configured_mjcf.resolve():
            return generator(config, mjcf_path=source_mjcf)

        context = tempfile.TemporaryDirectory(
            prefix="xrobo_end_effector_model_"
        )
        composed = base.build_viewer_mjcf(
            source_mjcf,
            Path(context.name) / "model.xml",
            arm_only=True,
            end_effector_component=component,
        )
        instance = generator(config, mjcf_path=composed)
        instance._xrobo_end_effector_context = context
        return instance

    compose_generator._xrobo_composes_end_effector = True
    base.SharedJakaTargetGenerator = compose_generator


def _compat_runtime_config(
    path: Path,
    *,
    replacement_mode: str,
) -> tempfile.TemporaryDirectory:
    """Create a parser-compatible temporary copy of the runtime YAML."""

    document = base.load_yaml(path)
    runtime = document.get("runtime", document)
    if not isinstance(runtime, dict):
        raise SystemExit("runtime config must contain a mapping at root.runtime")

    configured_mode = runtime.get("quest_input_mode")
    if (
        configured_mode is not None
        and configured_mode not in _RECOGNIZED_RUNTIME_INPUT_MODES
    ):
        raise SystemExit(
            "unknown runtime.quest_input_mode in compatibility config: "
            f"{configured_mode!r}"
        )
    runtime["quest_input_mode"] = replacement_mode

    context = tempfile.TemporaryDirectory(prefix="xrobo_compat_runtime_")
    temporary = Path(context.name) / "runtime.yaml"
    temporary.write_text(
        yaml.safe_dump(document, sort_keys=False),
        encoding="utf-8",
    )
    return context


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the existing bounded JAKA teleoperation program with the "
            "explicit XRobo compatibility input."
        )
    )
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--xrobo-sdk", type=Path, required=True)
    parser.add_argument("--xrobo-raw-log", type=Path)
    parser.add_argument("--rh56-command-path-absent", action="store_true")
    parser.add_argument("--manual-stop", action="store_true", help="run until Ctrl+C; retain watchdogs")
    parser.add_argument("--dh-gripper", action="store_true", help="enable the DH right-trigger output")
    parser.add_argument(
        "--shadow",
        action="store_true",
        help="reuse the unchanged joint-shadow program with compatibility input",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.manual_stop and (args.shadow or not args.dh_gripper):
        raise SystemExit("--manual-stop requires live --dh-gripper")
    if args.shadow and args.dh_gripper:
        raise SystemExit("--dh-gripper is available only in live teleop")
    sdk_path = args.xrobo_sdk.expanduser().resolve()
    if not sdk_path.is_file():
        raise SystemExit(f"XRobo SDK library does not exist: {sdk_path}")
    raw_log = (
        args.xrobo_raw_log
        if args.xrobo_raw_log is not None
        else Path(
            "outputs/xrobo-compat-"
            f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        )
    ).expanduser()
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    runtime_config = args.runtime_config.expanduser().resolve()

    if args.shadow:
        xrobo_input_module.XRoboSimulationRouter = XRoboCompatibilityRouter
        temporary_config = _compat_runtime_config(
            runtime_config,
            replacement_mode="xrobo-native-experimental",
        )
        try:
            shadow_args = base._parser().parse_args(
                [
                    "xrobo-joint-shadow",
                    "--runtime-config",
                    str(Path(temporary_config.name) / "runtime.yaml"),
                    "--rh56-command-path-absent",
                    "--xrobo-sdk",
                    str(sdk_path),
                    "--xrobo-raw-log",
                    str(raw_log),
                ]
            )
            base._apply_runtime_config(shadow_args)
            return int(base._run_xrobo_joint_shadow(shadow_args))
        finally:
            temporary_config.cleanup()

    original_apply_runtime_config = base._apply_runtime_config

    def apply_compat_runtime_config(base_args: argparse.Namespace) -> None:
        temporary_config = _compat_runtime_config(
            runtime_config,
            replacement_mode="hts-ctrl-v1",
        )
        try:
            base_args.runtime_config = (
                Path(temporary_config.name) / "runtime.yaml"
            )
            original_apply_runtime_config(base_args)
        finally:
            temporary_config.cleanup()
            base_args.runtime_config = runtime_config

        runtime_document = base.load_yaml(runtime_config)
        runtime_values = runtime_document.get("runtime", runtime_document)
        if not isinstance(runtime_values, dict):
            raise ValueError("runtime config root.runtime must be a mapping")
        control_cpu = runtime_values.get("native_control_cpu")
        if control_cpu is not None:
            base_args.native_control_cpu = int(control_cpu)
        realtime_priority = runtime_values.get(
            "native_control_realtime_priority"
        )
        if realtime_priority is not None:
            base_args.native_control_realtime_priority = int(
                realtime_priority
            )
        base_args.quest_input_mode = COMPAT_MODE

    base._apply_runtime_config = apply_compat_runtime_config
    base.QuestDatagramReceiverWorker = (
        lambda **_kwargs: _XRoboReceiver(
            sdk_path=sdk_path,
            raw_log=raw_log,
        )
    )
    base.LiveQuestControllerRouter = _XRoboControllerRouter
    _install_end_effector_target_model()

    base_argv = [
        str(Path(base.__file__).resolve()),
        "bounded-normal-teleop",
        "--runtime-config",
        str(runtime_config),
    ]
    base_argv.append("--rh56-command-path-absent")
    sys.argv = base_argv
    if not args.dh_gripper:
        return int(base.main())

    with tempfile.TemporaryDirectory(prefix="jaka-dh-") as directory:
        path = Path(directory) / "target.sock"
        with _DhTriggerWorker(path) as worker:
            base.LiveQuestControllerRouter = (
                lambda **kwargs: _XRoboControllerRouter(**kwargs, dh_worker=worker)
            )
            key = "JAKA_DH_TARGET_SOCKET"
            previous_manual = os.environ.pop("JAKA_DH_MANUAL_STOP", None)
            if args.manual_stop:
                os.environ["JAKA_DH_MANUAL_STOP"] = "1"
            previous = os.environ.get(key)
            os.environ[key] = str(path)
            try:
                return int(base.main())
            finally:
                if previous_manual is None:
                    os.environ.pop("JAKA_DH_MANUAL_STOP", None)
                else:
                    os.environ["JAKA_DH_MANUAL_STOP"] = previous_manual
                if previous is None:
                    os.environ.pop(key)
                else:
                    os.environ[key] = previous


if __name__ == "__main__":
    raise SystemExit(main())
