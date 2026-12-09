"""Single-key input and explicit per-episode success acknowledgement."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys


class SingleKeyInput:
    def __init__(self, stream):
        self.stream = stream

    def fileno(self):
        return self.stream.fileno()

    def readline(self, *args):
        value = os.read(self.fileno(), 1)
        if not value or value == b"\x04":
            return ""
        if value in (b"\n", b"\r"):
            return "\n"
        text = value.decode("ascii", errors="ignore")
        return text + "\n" if text else "\n"


@contextmanager
def single_key_terminal():
    original = sys.stdin
    if not original.isatty() or os.name != "posix":
        yield
        return
    import termios
    import tty
    state = termios.tcgetattr(original.fileno())
    try:
        tty.setcbreak(original.fileno())
        sys.stdin = SingleKeyInput(original)
        yield
    finally:
        sys.stdin = original
        termios.tcsetattr(original.fileno(), termios.TCSAFLUSH, state)


def acknowledge_saved_episode(metadata, response, pending, session):
    """Accept review only after the camera writer acknowledged operator's s."""
    if response.get("event") != "saved" or pending is None:
        return False
    command, requested_ns = pending
    path = Path(response["path"]).resolve()
    if not path.is_relative_to((session / "episodes").resolve()):
        raise ValueError("saved episode path is outside this session")
    episode = json.loads((path / "episode.json").read_text(encoding="utf-8"))
    expected = {"s": "success", "f": "failure", "d": "discarded"}[command]
    if episode.get("status") != expected:
        raise ValueError("saved episode status does not match operator command")
    metadata["easy_finish_command"] = command
    if command == "s":
        metadata["operator_review"] = {
            "reviewed_success": True,
            "episode": path.name,
            "requested_monotonic_ns": requested_ns,
            "basis": "operator_pressed_s_to_confirm_success_and_save",
        }
    return True
