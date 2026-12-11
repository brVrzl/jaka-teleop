from __future__ import annotations

import pytest

from teleoperation.contracts import ControllerState
from teleoperation.wire import StatusFlags, WorkerStatusPacket
from tools.quest_jaka_hardware_xrobo_shadow_v3 import (
    _validate_joint_shadow_status,
)


def _status(
    *,
    observation_monotonic_ns: int,
    worker_monotonic_ns: int,
) -> WorkerStatusPacket:
    return WorkerStatusPacket(
        state=tuple(ControllerState).index(ControllerState.HOLDING),
        flags=int(StatusFlags.CONNECTED),
        last_sequence=12,
        loop_sequence=34,
        worker_monotonic_ns=worker_monotonic_ns,
        command_monotonic_ns=0,
        observation_monotonic_ns=observation_monotonic_ns,
        joint_position_rad=(0.0,) * 6,
        error_code=0,
    )


def test_joint_shadow_accepts_fresh_measured_state() -> None:
    joints = _validate_joint_shadow_status(
        _status(
            observation_monotonic_ns=950_000_000,
            worker_monotonic_ns=990_000_000,
        ),
        now_ns=1_000_000_000,
        maximum_age_ns=300_000_000,
    )

    assert joints == (0.0,) * 6


def test_joint_shadow_stale_error_reports_future_timestamp_delta() -> None:
    with pytest.raises(
        RuntimeError,
        match=r"observation_age_ms=-10\.000, worker_age_ms=-20\.000",
    ):
        _validate_joint_shadow_status(
            _status(
                observation_monotonic_ns=1_010_000_000,
                worker_monotonic_ns=1_020_000_000,
            ),
            now_ns=1_000_000_000,
            maximum_age_ns=300_000_000,
        )
