from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from motion_input import Pose6D
from quest_jaka_sim import (
    AnalogClutchSample,
    RecordingArmTargetAdapter,
    ReplayConfig,
    SharedJakaTargetGenerator,
)
from quest_jaka_sim.simulation import (
    CandidateMetrics,
    FeasibilityReason,
    FeasibilityResult,
    build_viewer_mjcf,
)
from quest_jaka_sim.smooth_session_xrobo_shadow_v1 import (
    SmoothQuestJakaSession as XRoboSmoothQuestJakaSession,
)
from quest_test_support import hand_datagram, head_datagram


CONFIG = Path("configs/sim/quest_hts_jaka_mini2_live_demo.yaml")


def _clutch(
    session: XRoboSmoothQuestJakaSession,
    value: float,
    sequence: int,
    timestamp_ns: int,
) -> None:
    session.set_clutch_samples(
        index=AnalogClutchSample(value, timestamp_ns, sequence),
        grip=AnalogClutchSample(0.0, timestamp_ns, sequence),
        left_controller_valid=True,
        provider="xrobo_production_rebase_test",
    )


def test_xrobo_production_session_preserves_demand_after_singularity_slowdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(ReplayConfig.load(CONFIG), engagement_schedule_s=())
    model = build_viewer_mjcf(config.mjcf_path, tmp_path / "hardware.xml")
    generator = SharedJakaTargetGenerator(config, mjcf_path=model)
    session = XRoboSmoothQuestJakaSession(
        config,
        generator,
        arm_output=RecordingArmTargetAdapter(),
    )
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))

    session.ingest(head_datagram(1, 20_000_000))
    session.ingest(hand_datagram(1, 20_000_000, identity))
    _clutch(session, 0.0, 1, 20_000_000)
    session.control_tick(20_000_000)

    session.ingest(hand_datagram(2, 40_000_000, identity))
    _clutch(session, 1.0, 2, 40_000_000)
    first = session.control_tick(40_000_000)
    assert first.accepted_target is not None
    captured_reference = session.arm_mapper.robot_reference
    assert captured_reference is not None
    captured_hand_reference = session.arm_mapper.hand_reference
    assert captured_hand_reference is not None

    session.ingest(
        hand_datagram(
            3,
            60_000_000,
            Pose6D(
                (0.08, -0.04, 0.03),
                (0.0, 0.0, 0.0499791693, 0.9987502604),
            ),
        )
    )
    _clutch(session, 1.0, 3, 60_000_000)
    rejected = FeasibilityResult(
        accepted=False,
        reason=FeasibilityReason.SINGULARITY_SLOWDOWN,
        joint_target_rad=None,
        metrics=CandidateMetrics(
            jacobian_condition=49.0,
            minimum_jacobian_singular_value=0.013,
            singularity_direction="TOWARD",
            singularity_state="SLOWDOWN",
        ),
    )
    monkeypatch.setattr(
        generator,
        "evaluate",
        lambda *args, **kwargs: rejected,
    )

    result = session.control_tick(60_000_000)

    assert result.reason == FeasibilityReason.SINGULARITY_SLOWDOWN.value
    assert session.singularity_input_rebase_count == 0
    assert session.arm_mapper.robot_reference is captured_reference
    assert session.arm_mapper.hand_reference is captured_hand_reference
    assert session.arm_mapper.last_telemetry is not None
    assert "singularity_input_rebased" not in session.event_records[-1]
