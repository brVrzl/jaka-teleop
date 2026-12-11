from __future__ import annotations

import json
import threading
from types import SimpleNamespace

from tools.dh_feedback_sidecar import run_feedback_loop


class FakeOwner:
    def __init__(self):
        self.reads = 0

    def read_feedback(self):
        self.reads += 1
        return SimpleNamespace(
            initialization=1,
            grip=1,
            position_permille=250 + self.reads,
        )


def test_sidecar_writes_cache_rows_without_a_write_operation(tmp_path):
    owner = FakeOwner()
    clock_values = iter((100, 101, 102, 103, 104, 105))
    output = tmp_path / "dh_feedback.jsonl"
    count = run_feedback_loop(
        owner,
        output,
        hz=20,
        stop=threading.Event(),
        max_samples=2,
        clock=lambda: next(clock_values),
        sleep=lambda _seconds: None,
    )

    assert count == owner.reads == 2
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["position_permille"] for row in rows] == [251, 252]
    assert all(row["source"] == "controller_cache" for row in rows)
    assert all(row["freshness_verified"] is False for row in rows)
    assert all(row["device_sample_ns"] is None for row in rows)
    assert not hasattr(owner, "write")
