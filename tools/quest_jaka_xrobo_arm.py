#!/usr/bin/env python3
"""XRobo input only; original arm control and native worker remain authoritative."""
import argparse
import inspect
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from motion_input.xrobo_process import XRoboProcessReceiver
from quest_jaka_sim.xrobo_input import XRoboCompatibilityRouter
from tools import quest_jaka_hardware as base
from tools.dh_xrobo_trigger import _DhTriggerWorker
COMPAT_MODE = "xrobo-native-compat-v1"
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


class _XRoboControllerRouter:
    """Match the router interface consumed by the maintained base entry."""

    def __init__(
        self,
        *,
        stale_after_s: float,
        released_at: float,
        input_mode: str | None = None,
        dh_worker=None,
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



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--xrobo-sdk", type=Path, required=True)
    parser.add_argument("--xrobo-raw-log", type=Path, required=True)
    parser.add_argument("--dh-gripper", action="store_true")
    args = parser.parse_args()
    if not args.xrobo_sdk.is_file():
        parser.error("XRobo SDK library does not exist")
    args.xrobo_raw_log.parent.mkdir(parents=True, exist_ok=True)
    base.QuestDatagramReceiverWorker = lambda **kwargs: _XRoboReceiver(
        sdk_path=args.xrobo_sdk.resolve(), raw_log=args.xrobo_raw_log.resolve())
    sys.argv = [str(Path(base.__file__)), "bounded-normal-teleop",
                "--runtime-config", str(args.runtime_config),
                "--rh56-command-path-absent"]
    with ExitStack() as stack:
        worker = None
        if args.dh_gripper:
            directory = stack.enter_context(tempfile.TemporaryDirectory(prefix="jaka-dh8-"))
            path = Path(directory) / "target.sock"
            worker = stack.enter_context(_DhTriggerWorker(path))
            previous = os.environ.get("JAKA_DH_TARGET_SOCKET")
            def restore():
                if previous is None:
                    os.environ.pop("JAKA_DH_TARGET_SOCKET", None)
                else:
                    os.environ["JAKA_DH_TARGET_SOCKET"] = previous
            stack.callback(restore)
            os.environ["JAKA_DH_TARGET_SOCKET"] = str(path)
        base.LiveQuestControllerRouter = lambda **kwargs: _XRoboControllerRouter(
            **kwargs, dh_worker=worker)
        return base.main()

if __name__ == "__main__":
    raise SystemExit(main())
