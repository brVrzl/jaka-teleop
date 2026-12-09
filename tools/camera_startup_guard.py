"""Retry only before camera readiness is released; never restart active recording."""
import json
import multiprocessing as mp
from pathlib import Path
import signal
import threading
import time


class StartupGate:
    def __init__(self, destination, outer_stop, attempt_stop, settle_s):
        self.destination, self.outer_stop = destination, outer_stop
        self.attempt_stop, self.settle_s = attempt_stop, settle_s
        self.lock = threading.Lock()
        self.ready = None
        self.ready_at = None
        self.error = None
        self.released = False
        self.finished = threading.Event()

    def put(self, message, timeout=None):
        with self.lock:
            event = message.get("event")
            if event == "ready" and not self.released:
                self.ready, self.ready_at = message, time.monotonic()
                return
            if event == "error" and not self.released:
                self.error = message.get("error", "camera startup failed")
                self.attempt_stop.set()
                return
            self.destination.put(message, timeout=timeout)

    def monitor(self):
        while not self.finished.wait(.02):
            with self.lock:
                if self.outer_stop.is_set():
                    self.attempt_stop.set()
                elif (not self.released and self.error is None and self.ready is not None
                      and time.monotonic() - self.ready_at >= self.settle_s):
                    self.destination.put(self.ready, timeout=2)
                    self.released = True


def supervised_camera_recorder(config_path, root, task, operator, commands, responses, stop,
                               *, settle_s=6.0, attempts=3, retry_delay_s=1.0,
                               recorder_target=None):
    if recorder_target is None:
        import os
        camera_library = Path.home() / ".cache/embodied-hand-lab/camera-no-zc-20261127/disable_camera_zc.so"
        if not camera_library.is_file():
            raise RuntimeError("camera no-zero-copy library missing")
        os.environ.pop("JAKA_CAMERA_SDK_SELECTION", None)
        os.environ["LD_PRELOAD"] = str(camera_library)
        Path(root, "camera_memory_mode.json").write_text(json.dumps({"sdk_zero_copy": False, "scope": "camera subprocesses only", "library": str(camera_library)}))
        print("CAMERA_ZERO_COPY=OFF SCOPE=camera_subprocesses", flush=True)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        from episode_dataset.dh_collection import camera_recorder
        recorder_target = camera_recorder
    history = []
    for attempt in range(1, attempts + 1):
        if stop.is_set():
            return
        attempt_stop = mp.get_context("spawn").Event()
        gate = StartupGate(responses, stop, attempt_stop, settle_s)
        monitor = threading.Thread(target=gate.monitor, daemon=True)
        monitor.start()
        print(f"CAMERA_STARTUP_ATTEMPT={attempt}/{attempts} STABLE_WAIT_SEC={settle_s:g}", flush=True)
        try:
            recorder_target(config_path, root, task, operator, commands, gate, attempt_stop)
        except Exception as exc:
            gate.put({"event": "error", "error": repr(exc)})
        finally:
            gate.finished.set()
            monitor.join(timeout=3)
        history.append({"attempt": attempt, "readiness_released": gate.released,
                        "error": gate.error})
        Path(root, "camera_startup_attempts.json").write_text(json.dumps(history, indent=2))
        if gate.released or stop.is_set():
            return
        print("CAMERA_STARTUP_RETRY_AFTER_CLEANUP " + str(gate.error), flush=True)
        if attempt < attempts:
            stop.wait(retry_delay_s)
    responses.put({"event": "error", "error": "camera startup failed after bounded retries: " + str(gate.error)}, timeout=2)
