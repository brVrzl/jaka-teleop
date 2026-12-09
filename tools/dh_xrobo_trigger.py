"""DH trigger gate reused by the original-arm XRobo entry; no robot login."""
from collections import Counter
from pathlib import Path
import socket
import struct

class _DhTriggerWorker:
    """Forward only the latest authorized target to the native single-session owner."""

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


