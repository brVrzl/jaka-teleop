from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from quest_test_support import hand_datagram as _hand, head_datagram as _head, simulation_session
from motion_input import Pose6D, ReceivedHtsDatagram
from quest_jaka_sim import (
    AnalogClutchSample,
    CompositeArmTargetAdapter,
    JakaMujocoSimulation,
    LatchedHeadYawArmMapper,
    MujocoArmTargetAdapter,
    RecordingArmTargetAdapter,
    ReplayConfig,
    Se3FilterProfile,
    SharedJakaTargetGenerator,
    SmoothQuestJakaSession,
)
from quest_jaka_sim.output import AcceptedArmTarget, AcceptedTcpPose
from teleoperation.accepted_target import (
    AcceptedTargetDiagnostics,
    ArmControlHeartbeat,
    ArmControlState,
)
from quest_jaka_sim.se3 import quaternion_angle_rad, rotvec_to_quaternion_xyzw
from quest_jaka_sim.simulation import build_viewer_mjcf
from quest_jaka_sim.simulation import CandidateMetrics, FeasibilityReason, FeasibilityResult
from teleoperation.jaka.quest_adapter import JakaAcceptedJointTargetAdapter
from teleoperation.wire import TargetFlags, TargetKind
from tools.quest_jaka_hardware import _control_output_failed, _write_event_extract


CONFIG = Path("configs/sim/quest_hts_jaka_mini2_live_demo.yaml")


def test_hardware_control_output_failure_classification_is_dependency_free() -> None:
    assert not _control_output_failed(reason="DISENGAGED", output_applied=False)
    assert not _control_output_failed(reason="ACCEPTED", output_applied=True)
    assert not _control_output_failed(reason="IK_POSITION_FAILED", output_applied=True)
    assert not _control_output_failed(
        reason="OUTPUT_VELOCITY_INFEASIBLE", output_applied=True
    )
    assert _control_output_failed(
        reason="OUTPUT_VELOCITY_INFEASIBLE", output_applied=False
    )
    assert _control_output_failed(reason="IK_POSITION_FAILED", output_applied=False)
    assert _control_output_failed(reason="NEAR_SINGULARITY", output_applied=False)


def test_physical_event_extract_uses_native_monotonic_windows(tmp_path: Path) -> None:
    telemetry = tmp_path / "native.jsonl"
    output = tmp_path / "events.jsonl"
    rows = [
        {
            "host_monotonic_ns": 1_000_000_000 * index,
            "emitted_minus_measured_tracking_difference_rad": [0, 0, 0, index * 0.01, 0, index * 0.02],
            "emitted_acceleration_rad_s2": [0, 0, 0, index, 0, 2 * index],
        }
        for index in range(5)
    ]
    telemetry.write_text("".join(json.dumps(row) + "\n" for row in rows))
    _write_event_extract(
        telemetry,
        output,
        {"controller_alarm_events": 1, "controller_event_monotonic_ns": 3_000_000_000},
        clutch_release_monotonic_ns=4_000_000_000,
    )
    extracted = [json.loads(line) for line in output.read_text().splitlines()]
    labels = {label for row in extracted for label in row["focus_events"]}
    assert labels == {
        "controller_alarm",
        "maximum_j4_tracking_lag",
        "maximum_j6_tracking_lag",
        "maximum_wrist_acceleration",
        "operator_clutch_release",
    }


def _clutch(session: SmoothQuestJakaSession, value: float, sequence: int, timestamp_ns: int) -> None:
    session.set_clutch_samples(
        index=AnalogClutchSample(value, timestamp_ns, sequence),
        grip=AnalogClutchSample(0.0, timestamp_ns, sequence),
        left_controller_valid=True,
        provider="shared_pipeline_test",
    )


def _sessions(tmp_path: Path):
    config = replace(ReplayConfig.load(CONFIG), engagement_schedule_s=())
    sim_model = build_viewer_mjcf(config.mjcf_path, tmp_path / "sim.xml")
    hw_model = build_viewer_mjcf(config.mjcf_path, tmp_path / "hardware.xml")
    sim = JakaMujocoSimulation(config, mjcf_path=sim_model)
    hardware_shadow = SharedJakaTargetGenerator(config, mjcf_path=hw_model)
    sim_record = RecordingArmTargetAdapter()
    hw_record = RecordingArmTargetAdapter()
    sim_session = SmoothQuestJakaSession(
        config,
        sim,
        arm_output=CompositeArmTargetAdapter((MujocoArmTargetAdapter(sim), sim_record)),
    )
    hardware_session = SmoothQuestJakaSession(
        config, hardware_shadow, arm_output=hw_record
    )
    return config, sim_session, hardware_session, sim_record, hw_record


def test_one_shared_config_defines_target_and_jaka_transport_contract() -> None:
    config = ReplayConfig.load(CONFIG)
    rates = config.raw["rates"]
    hardware = config.raw["hardware_adapter"]
    assert rates["target_generation_hz"] == rates["ik_hz"] == 60
    assert rates["jaka_transport_hz"] == 125
    assert hardware["servo_period_ms"] == pytest.approx(8.0)
    assert hardware["transport_mode"] == "jaka_125hz_step1"
    assert hardware["servo_step_num"] == 1
    assert hardware["transport_modes"]["jaka_62_5hz_step2"] == {
        "jaka_transport_hz": 62.5,
        "servo_step_num": 2,
    }
    assert hardware["joint_order"] == [f"jaka_joint_{index}" for index in range(1, 7)]
    assert hardware["joint_angle_unit"] == "rad"
    assert hardware["command_mode"] == "edg_servo_j_absolute"
    assert hardware["expected_tool_id"] == hardware["expected_user_frame_id"] == 0
    assert config.raw["shared_target_generation"]["continuation_enabled"] is True


def test_configured_step_two_selects_625_hz_transport(tmp_path: Path) -> None:
    selected = tmp_path / "quest-625hz.yaml"
    selected.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "transport_mode: jaka_125hz_step1",
            "transport_mode: jaka_62_5hz_step2",
        ),
        encoding="utf-8",
    )
    config = ReplayConfig.load(selected)
    assert config.raw["rates"]["jaka_transport_hz"] == pytest.approx(62.5)
    assert config.raw["hardware_adapter"]["servo_step_num"] == 2
    assert config.raw["hardware_adapter"]["servo_period_ms"] == pytest.approx(16.0)
    assert config.output_contract.servo_period_ns == 16_000_000


def test_controller_validated_16ms_step_one_transport_is_explicit(
    tmp_path: Path,
) -> None:
    source = CONFIG.read_text(encoding="utf-8")
    anchor = """    jaka_62_5hz_step2:
      jaka_transport_hz: 62.5
      servo_step_num: 2"""
    validated = """
    jaka_62_5hz_step1_controller_validated:
      jaka_transport_hz: 62.5
      servo_step_num: 1"""
    assert source.count(anchor) == 1
    text = source.replace(anchor, anchor + validated, 1).replace(
        "transport_mode: jaka_125hz_step1",
        "transport_mode: jaka_62_5hz_step1_controller_validated",
        1,
    )
    selected = tmp_path / "quest-625hz-step1-validated.yaml"
    selected.write_text(text, encoding="utf-8")

    config = ReplayConfig.load(selected)

    assert config.raw["rates"]["jaka_transport_hz"] == pytest.approx(62.5)
    assert config.raw["hardware_adapter"]["servo_step_num"] == 1
    assert config.raw["hardware_adapter"]["servo_period_ms"] == pytest.approx(16.0)
    assert config.output_contract.servo_period_ns == 16_000_000


def test_controller_validated_24ms_step_one_transport_is_explicit(
    tmp_path: Path,
) -> None:
    source = CONFIG.read_text(encoding="utf-8")
    anchor = """    jaka_62_5hz_step2:
      jaka_transport_hz: 62.5
      servo_step_num: 2"""
    validated = """
    jaka_41_667hz_step1_controller_validated:
      jaka_transport_hz: 41.666666666666664
      servo_step_num: 1"""
    assert source.count(anchor) == 1
    text = source.replace(anchor, anchor + validated, 1).replace(
        "transport_mode: jaka_125hz_step1",
        "transport_mode: jaka_41_667hz_step1_controller_validated",
        1,
    )
    selected = tmp_path / "quest-41667hz-step1-validated.yaml"
    selected.write_text(text, encoding="utf-8")

    config = ReplayConfig.load(selected)

    assert config.raw["rates"]["jaka_transport_hz"] == pytest.approx(125.0 / 3.0)
    assert config.raw["hardware_adapter"]["servo_step_num"] == 1
    assert config.raw["hardware_adapter"]["servo_period_ms"] == pytest.approx(24.0)
    assert config.output_contract.servo_period_ns == 24_000_000


def test_generic_16ms_step_one_transport_remains_rejected(
    tmp_path: Path,
) -> None:
    source = CONFIG.read_text(encoding="utf-8")
    anchor = """    jaka_62_5hz_step2:
      jaka_transport_hz: 62.5
      servo_step_num: 2"""
    unvalidated = """
    jaka_62_5hz_step1:
      jaka_transport_hz: 62.5
      servo_step_num: 1"""
    assert source.count(anchor) == 1
    text = source.replace(anchor, anchor + unvalidated, 1).replace(
        "transport_mode: jaka_125hz_step1",
        "transport_mode: jaka_62_5hz_step1",
        1,
    )
    selected = tmp_path / "quest-625hz-step1-unvalidated.yaml"
    selected.write_text(text, encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="controller-validated explicit transport mode",
    ):
        ReplayConfig.load(selected)


def test_expired_control_compute_budget_never_commits_a_candidate() -> None:
    config = ReplayConfig.load(CONFIG)
    generator = SharedJakaTargetGenerator(config)
    held_q = generator.last_safe_joint_target.copy()
    held_tcp = generator.last_safe_target

    result = generator.evaluate(
        held_tcp,
        dt_s=1.0 / 60.0,
        generated_monotonic_ns=1_000_000_000,
        compute_deadline_ns=time.perf_counter_ns() - 1,
    )

    assert not result.accepted
    assert result.reason is FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED
    assert result.joint_target_rad is None
    assert generator.last_safe_joint_target == pytest.approx(held_q)
    _assert_pose_equal(generator.last_safe_target, held_tcp)


def _assert_pose_equal(left: Pose6D | None, right: Pose6D | None) -> None:
    assert (left is None) == (right is None)
    if left is None or right is None:
        return
    assert left.position_m == pytest.approx(right.position_m, abs=1e-12)
    assert quaternion_angle_rad(left.orientation_xyzw, right.orientation_xyzw) <= 1e-12


def test_shared_pipeline_simulation_and_hardware_pre_adapter_parity(tmp_path: Path) -> None:
    _, sim, hardware, sim_targets, hardware_targets = _sessions(tmp_path)
    poses = [
        Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        Pose6D((0.004, 0.0, 0.0), rotvec_to_quaternion_xyzw((0.08, 0.0, 0.0))),
        Pose6D((0.004, 0.003, 0.0), rotvec_to_quaternion_xyzw((0.02, -0.07, 0.0))),
        Pose6D((0.004, 0.003, -0.004), rotvec_to_quaternion_xyzw((0.04, -0.05, 0.06))),
    ]
    for index, pose in enumerate(poses, start=1):
        now_ns = index * 20_000_000
        for session in (sim, hardware):
            session.ingest(_hand(index, now_ns, pose))
            if index == 1:
                session.ingest(_head(1, now_ns))
            _clutch(session, 0.0 if index == 1 else 1.0, index, now_ns)
        left = sim.control_tick(now_ns)
        right = hardware.control_tick(now_ns)
        assert left.reason == right.reason
        assert left.accepted_target == right.accepted_target
    assert sim_targets.targets
    assert sim_targets.targets == hardware_targets.targets


def test_every_accepted_tick_publishes_the_exact_six_arm_action_prefix(
    tmp_path: Path,
) -> None:
    from quest_jaka_sim.smooth_session_xrobo_shadow_v1 import (
        SmoothQuestJakaSession as XRoboShadowSession,
    )

    config, simulation, hardware_shadow, _, _ = _sessions(tmp_path / "shared")
    x_model = build_viewer_mjcf(config.mjcf_path, tmp_path / "xrobo.xml")
    xrobo = XRoboShadowSession(
        config,
        SharedJakaTargetGenerator(config, mjcf_path=x_model),
        arm_output=RecordingArmTargetAdapter(),
    )
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    moved = Pose6D((0.004, 0.0, 0.0), identity.orientation_xyzw)

    for index, session in enumerate(
        (simulation, hardware_shadow, xrobo),
        start=1,
    ):
        session.ingest(_hand(1, 10_000_000, identity))
        session.ingest(_head(1, 10_000_000))
        _clutch(session, 0.0, 1, 10_000_000)
        session.control_tick(20_000_000)

        session.ingest(_hand(2, 30_000_000, moved))
        _clutch(session, 1.0, 2, 30_000_000)
        tick = session.control_tick(40_000_000)

        assert tick.accepted_target is not None
        assert session._control_tick_count % session._diagnostic_sample_period != 0
        event = session.latest_event_record
        assert event["accepted"] is True
        assert event["output_applied"] is True
        assert event["accepted_joint_target_rad"] == pytest.approx(
            tick.accepted_target.joint_position_rad,
            abs=1e-12,
        )


def test_repeated_and_bursty_samples_preserve_exact_pre_adapter_sequence(tmp_path: Path) -> None:
    _, simulation, hardware, simulation_targets, hardware_targets = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    for session in (simulation, hardware):
        session.ingest(_hand(1, 10_000_000, identity))
        session.ingest(_head(1, 10_000_000))
        _clutch(session, 0.0, 1, 10_000_000)
        session.control_tick(10_000_000)
        session.ingest(_hand(2, 20_000_000, identity))
        _clutch(session, 1.0, 2, 20_000_000)
        session.control_tick(20_000_000)

    burst = [
        Pose6D((0.002, 0.0, 0.0), identity.orientation_xyzw),
        Pose6D((0.004, -0.001, 0.0), identity.orientation_xyzw),
        Pose6D((0.004, -0.001, 0.0), identity.orientation_xyzw),
    ]
    for sequence, pose in enumerate(burst, start=3):
        receive_ns = 20_000_000 + sequence * 1_000_000
        for session in (simulation, hardware):
            session.ingest(_hand(sequence, receive_ns, pose))
            _clutch(session, 1.0, sequence, receive_ns)
    for tick_ns in (40_000_000, 56_666_667, 73_333_334):
        left = simulation.control_tick(tick_ns)
        right = hardware.control_tick(tick_ns)
        assert left.reason == right.reason
        assert left.input_sequence == right.input_sequence
        if left.accepted_target is not None and right.accepted_target is not None:
            assert left.accepted_target == right.accepted_target

    assert simulation_targets.targets == hardware_targets.targets


def test_shared_continuation_bounds_full_pose_for_both_outputs(
    tmp_path: Path,
) -> None:
    loaded = ReplayConfig.load(CONFIG)
    config = replace(
        loaded,
        engagement_schedule_s=(),
        output_contract=replace(
            loaded.output_contract, maximum_acceleration_rad_s2=math.inf
        ),
    )
    sim_model = build_viewer_mjcf(config.mjcf_path, tmp_path / "recovery.xml")
    simulation = JakaMujocoSimulation(config, mjcf_path=sim_model)
    session = SmoothQuestJakaSession(config, simulation)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))

    session.ingest(_hand(1, 20_000_000, identity))
    session.ingest(_head(1, 20_000_000))
    _clutch(session, 0.0, 1, 20_000_000)
    session.control_tick(20_000_000)
    session.ingest(_hand(2, 40_000_000, identity))
    _clutch(session, 1.0, 2, 40_000_000)
    captured = session.control_tick(40_000_000)
    assert captured.accepted_target is not None

    abrupt = Pose6D(
        (0.03, 0.01, 0.0),
        rotvec_to_quaternion_xyzw((0.20, -0.10, 0.30)),
    )
    session.ingest(_hand(3, 60_000_000, abrupt))
    _clutch(session, 1.0, 3, 60_000_000)
    session.control_tick(60_000_000)
    session.ingest(_hand(4, 80_000_000, abrupt))
    _clutch(session, 1.0, 4, 80_000_000)
    advanced = session.control_tick(80_000_000)
    event = session.event_records[-1]

    assert advanced.accepted_target is not None
    assert event["continuation_enabled"] is True
    assert 0.0 < event["continuation_fraction"] <= 1.0
    assert event["continuation_backtracks"] <= 1
    assert event["requested_backlog_deg"] >= 0.0
    assert quaternion_angle_rad(
        captured.accepted_target.filtered_tcp.orientation_xyzw,
        advanced.accepted_target.filtered_tcp.orientation_xyzw,
    ) <= config.feasibility.maximum_tcp_angular_velocity_rad_s * 0.02 + 1e-9
    _, shared_sim, shared_hardware, _, _ = _sessions(tmp_path / "shared")
    assert shared_sim.continuation_enabled is True
    assert shared_hardware.continuation_enabled is True


def test_shared_rejection_holds_both_outputs_engaged_for_operator_retreat(
    tmp_path: Path,
) -> None:
    config = replace(ReplayConfig.load(CONFIG), engagement_schedule_s=())
    sessions = []
    for name, generator_type in (("simulation", JakaMujocoSimulation), ("hardware", SharedJakaTargetGenerator)):
        model = build_viewer_mjcf(config.mjcf_path, tmp_path / name / "model.xml")
        session = SmoothQuestJakaSession(
            config,
            generator_type(config, mjcf_path=model),
            arm_output=RecordingArmTargetAdapter() if generator_type is SharedJakaTargetGenerator else None,
        )
        identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        session.ingest(_hand(1, 20_000_000, identity))
        session.ingest(_head(1, 20_000_000))
        _clutch(session, 0.0, 1, 20_000_000)
        session.control_tick(20_000_000)
        session.ingest(_hand(2, 40_000_000, identity))
        _clutch(session, 1.0, 2, 40_000_000)
        session.control_tick(40_000_000)
        sessions.append(session)

    simulation, hardware = sessions
    for index in range(config.raw["simulation"]["isolated_rejection_hold_count"] + 1):
        simulation._handle_rejection(60_000_000 + index, FeasibilityReason.NEAR_SINGULARITY.value)
        hardware._handle_rejection(60_000_000 + index, FeasibilityReason.NEAR_SINGULARITY.value)

    assert simulation.arm_clutch.state.value == hardware.arm_clutch.state.value == "engaged"
    assert simulation.arm_mapper.robot_reference is not None
    assert hardware.arm_mapper.robot_reference is not None


def test_singularity_rejection_rebases_operator_input_to_last_safe_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, session, _, _ = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    session.ingest(_head(1, 20_000_000))
    session.ingest(_hand(1, 20_000_000, identity))
    _clutch(session, 0.0, 1, 20_000_000)
    session.control_tick(20_000_000)

    session.ingest(_hand(2, 40_000_000, identity))
    _clutch(session, 1.0, 2, 40_000_000)
    first = session.control_tick(40_000_000)
    assert first.accepted_target is not None
    last_safe_target = session.target_generator.last_safe_target

    moved = Pose6D((0.08, -0.04, 0.03), rotvec_to_quaternion_xyzw((0.0, 0.0, 0.2)))
    session.ingest(_hand(3, 60_000_000, moved))
    _clutch(session, 1.0, 3, 60_000_000)

    rejected = FeasibilityResult(
        accepted=False,
        reason=FeasibilityReason.NEAR_SINGULARITY,
        joint_target_rad=None,
        metrics=CandidateMetrics(
            jacobian_condition=49.0,
            minimum_jacobian_singular_value=0.0122,
            singularity_direction="TOWARD",
            singularity_state="HARD",
        ),
    )
    monkeypatch.setattr(
        session.target_generator,
        "evaluate",
        lambda *args, **kwargs: rejected,
    )

    result = session.control_tick(60_000_000)

    assert result.reason == FeasibilityReason.NEAR_SINGULARITY.value
    assert session.singularity_input_rebase_count == 1
    assert session.arm_mapper.robot_reference == last_safe_target
    assert session.arm_mapper.last_telemetry is not None
    assert session.arm_mapper.last_telemetry.robot_delta.position_m == (0.0, 0.0, 0.0)

    session.ingest(_hand(4, 80_000_000, moved))
    _clutch(session, 1.0, 4, 80_000_000)
    repeated = session.control_tick(80_000_000)

    assert repeated.reason == FeasibilityReason.NEAR_SINGULARITY.value
    assert session.singularity_input_rebase_count == 1


def test_singularity_rebase_zone_latches_one_incident_until_stable_normal(
    tmp_path: Path,
) -> None:
    _, _, session, _, _ = _sessions(tmp_path)

    def result(reason, state, *, accepted=False, hard_stop=False):
        return FeasibilityResult(
            accepted=accepted,
            reason=reason,
            joint_target_rad=(0.0,) * 6 if accepted else None,
            metrics=CandidateMetrics(
                singularity_state=state,
                hard_stop_required=hard_stop,
            ),
        )

    near = result(FeasibilityReason.NEAR_SINGULARITY, "HARD")
    slowdown = result(FeasibilityReason.SINGULARITY_SLOWDOWN, "SLOWDOWN")
    accepted_slowdown = result(
        FeasibilityReason.ACCEPTED,
        "SLOWDOWN",
        accepted=True,
    )
    normal = result(FeasibilityReason.ACCEPTED, "NORMAL", accepted=True)

    assert session._update_singularity_rebase_zone(near) is True
    assert session._update_singularity_rebase_zone(slowdown) is False
    assert session._update_singularity_rebase_zone(near) is False
    assert session._update_singularity_rebase_zone(accepted_slowdown) is False
    assert session._singularity_rebase_zone_active is True
    assert session._singularity_rebase_safe_cycles == 0

    assert session._update_singularity_rebase_zone(normal) is False
    assert session._update_singularity_rebase_zone(normal) is False
    assert session._singularity_rebase_zone_active is True
    assert session._singularity_rebase_safe_cycles == 2

    assert session._update_singularity_rebase_zone(normal) is False
    assert session._singularity_rebase_zone_active is False
    assert session._singularity_rebase_safe_cycles == 0
    assert session._update_singularity_rebase_zone(near) is True


def test_singularity_slowdown_preserves_accumulated_operator_demand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, session, _, _ = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    session.ingest(_head(1, 20_000_000))
    session.ingest(_hand(1, 20_000_000, identity))
    _clutch(session, 0.0, 1, 20_000_000)
    session.control_tick(20_000_000)

    session.ingest(_hand(2, 40_000_000, identity))
    _clutch(session, 1.0, 2, 40_000_000)
    first = session.control_tick(40_000_000)
    assert first.accepted_target is not None
    captured_reference = session.arm_mapper.robot_reference
    assert captured_reference is not None
    captured_hand_reference = session.arm_mapper.hand_reference
    assert captured_hand_reference is not None

    moved = Pose6D(
        (0.08, -0.04, 0.03),
        rotvec_to_quaternion_xyzw((0.0, 0.0, 0.2)),
    )
    session.ingest(_hand(3, 60_000_000, moved))
    _clutch(session, 1.0, 3, 60_000_000)
    rejected = FeasibilityResult(
        accepted=False,
        reason=FeasibilityReason.SINGULARITY_SLOWDOWN,
        joint_target_rad=None,
        metrics=CandidateMetrics(
            jacobian_condition=49.0,
            minimum_jacobian_singular_value=0.015,
            singularity_direction="TOWARD",
            singularity_state="SLOWDOWN",
        ),
    )
    monkeypatch.setattr(
        session.target_generator,
        "evaluate",
        lambda *args, **kwargs: rejected,
    )

    result = session.control_tick(60_000_000)

    assert result.reason == FeasibilityReason.SINGULARITY_SLOWDOWN.value
    assert session.singularity_input_rebase_count == 0
    assert session.arm_mapper.robot_reference is captured_reference
    assert session.arm_mapper.hand_reference is captured_hand_reference
    assert session.arm_mapper.last_telemetry is not None


def test_target_envelope_rejection_is_identical_and_holds_last(tmp_path: Path) -> None:
    config, simulation, hardware, simulation_targets, hardware_targets = _sessions(tmp_path)
    initial_left = simulation.target_generator.last_safe_target
    initial_right = hardware.target_generator.last_safe_target
    _assert_pose_equal(initial_left, initial_right)
    outside = Pose6D(
        (
            initial_left.position_m[0] + config.mapping.maximum_target_displacement_m + 0.01,
            initial_left.position_m[1],
            initial_left.position_m[2],
        ),
        initial_left.orientation_xyzw,
    )
    left = simulation.target_generator.evaluate(outside, dt_s=1.0 / 60.0)
    right = hardware.target_generator.evaluate(outside, dt_s=1.0 / 60.0)
    assert left.reason == right.reason == FeasibilityReason.OUTSIDE_ROBOT_WORKSPACE
    assert not left.accepted and not right.accepted
    _assert_pose_equal(simulation.target_generator.last_safe_target, initial_left)
    _assert_pose_equal(hardware.target_generator.last_safe_target, initial_right)
    assert simulation_targets.targets == hardware_targets.targets == []


def test_reference_clutch_release_reengage_and_latched_head_compensation(tmp_path: Path) -> None:
    _, _, session, _, recorder = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))

    session.ingest(_hand(1, 20_000_000, identity))
    session.ingest(_head(1, 20_000_000))
    _clutch(session, 0.0, 1, 20_000_000)
    before_reference = session.control_tick(20_000_000)
    assert before_reference.accepted_target is None
    assert recorder.targets == []

    session.ingest(_hand(2, 40_000_000, identity))
    _clutch(session, 1.0, 2, 40_000_000)
    fresh_capture_joints = session.target_generator.last_safe_joint_target.copy()
    fresh_capture_joints[3] = 0.45
    fresh_capture_joints[5] = -0.55
    captured = session.control_tick(
        40_000_000,
        fresh_measured_joint_position_rad=tuple(fresh_capture_joints),
    )
    assert captured.accepted_target is not None
    assert captured.accepted_target.joint_position_rad[3] == pytest.approx(0.45)
    assert captured.accepted_target.joint_position_rad[5] == pytest.approx(-0.55)
    assert captured.relative_hand_transform is not None
    assert captured.relative_hand_transform.position_m == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    captured_tcp = captured.accepted_target.filtered_tcp

    # Head yaw is sampled only at reference capture. Later head movement with
    # an unchanged wrist must not become hand-relative robot motion.
    session.ingest(_hand(3, 60_000_000, identity))
    session.ingest(_head(2, 60_000_000, rotvec_to_quaternion_xyzw((0.0, 0.8, 0.0))))
    _clutch(session, 1.0, 3, 60_000_000)
    head_moved = session.control_tick(60_000_000)
    assert head_moved.accepted_target is not None
    _assert_pose_equal(head_moved.accepted_target.filtered_tcp, captured_tcp)

    session.ingest(_hand(4, 80_000_000, identity))
    _clutch(session, 0.0, 4, 80_000_000)
    released = session.control_tick(80_000_000)
    target_count = len(recorder.targets)
    assert released.accepted_target is None

    new_wrist = Pose6D((0.05, 0.0, 0.0), identity.orientation_xyzw)
    session.ingest(_hand(5, 100_000_000, new_wrist))
    _clutch(session, 1.0, 5, 100_000_000)
    fresh_recapture_joints = fresh_capture_joints.copy()
    fresh_recapture_joints[3] = -0.65
    fresh_recapture_joints[5] = 0.75
    recaptured = session.control_tick(
        100_000_000,
        fresh_measured_joint_position_rad=tuple(fresh_recapture_joints),
    )
    assert recaptured.accepted_target is not None
    assert recaptured.accepted_target.joint_position_rad[3] == pytest.approx(-0.65)
    assert recaptured.accepted_target.joint_position_rad[5] == pytest.approx(0.75)
    assert len(recorder.targets) == target_count + 1
    assert recaptured.relative_hand_transform is not None
    assert recaptured.relative_hand_transform.position_m == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    assert captured.accepted_target.reference_generation == 1
    assert recaptured.accepted_target.reference_generation == 2


@pytest.mark.parametrize("trusted", [False, True])
@pytest.mark.parametrize("output", ["simulation", "hardware_adapter"])
def test_tracking_loss_reanchors_only_with_trusted_continuity_and_safe_state(
    tmp_path: Path, trusted: bool, output: str,
) -> None:
    _, sim, hardware, sim_recorder, hw_recorder = _sessions(tmp_path)
    session, recorder = (sim, sim_recorder) if output == "simulation" else (hardware, hw_recorder)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))

    def input_frame(sequence, now_ns, value, pose):
        session.ingest(_hand(sequence, now_ns, pose))
        session.ingest(_head(sequence, now_ns))
        session.set_clutch_samples(
            index=AnalogClutchSample(value, now_ns, sequence,
                continuity_generation=1 if trusted else None),
            grip=AnalogClutchSample(0, now_ns, sequence),
            left_controller_valid=True, provider="synthetic_continuity_test",
        )
        return session.control_tick(now_ns,
            fresh_measured_joint_position_rad=session.target_generator.last_safe_joint_target,
            automatic_reanchor_safe=True)

    input_frame(1, 20_000_000, 0, identity)
    initial = input_frame(2, 40_000_000, 1, identity)
    baseline = len(recorder.targets)
    assert session.control_tick(200_000_000).accepted_target is None
    assert session.arm_clutch.state.value == "tracking_fault"
    assert len(recorder.targets) == baseline
    # Movement while input was lost must never be chased on recovery.
    moved = Pose6D((0.15, 0.0, 0.0), rotvec_to_quaternion_xyzw((0, 0, .4)))
    recovered = input_frame(3, 220_000_000, 1, moved)
    if not trusted:
        assert recovered.accepted_target is None
        assert len(recorder.targets) == baseline
        input_frame(4, 240_000_000, 0, moved)
        recovered = input_frame(5, 260_000_000, 1, moved)
    assert recovered.accepted_target is not None
    assert recovered.accepted_target.reference_generation == 2
    assert recovered.relative_hand_transform is not None
    assert recovered.relative_hand_transform.position_m == pytest.approx((0, 0, 0), abs=1e-12)
    assert quaternion_angle_rad(recovered.relative_hand_transform.orientation_xyzw,
                                (0, 0, 0, 1)) < 1e-7
    assert recovered.accepted_target.joint_position_rad == pytest.approx(
        initial.accepted_target.joint_position_rad, abs=1e-9)
    continued = input_frame(6, 280_000_000, 1,
                            Pose6D((.151, 0, 0), moved.orientation_xyzw))
    assert continued.accepted_target is not None
    assert continued.accepted_target.reference_generation == 2


def test_mujoco_render_or_plant_stall_cannot_block_hardware_target_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, simulation, hardware, _, hardware_targets = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    for session in (simulation, hardware):
        session.ingest(_hand(1, 20_000_000, identity))
        session.ingest(_head(1, 20_000_000))
        _clutch(session, 0.0, 1, 20_000_000)
        session.control_tick(20_000_000)
        session.ingest(_hand(2, 40_000_000, identity))
        _clutch(session, 1.0, 2, 40_000_000)
        session.control_tick(40_000_000)

    stall_entered = threading.Event()
    release_stall = threading.Event()

    def stalled_step(_dt_s: float) -> None:
        stall_entered.set()
        release_stall.wait(timeout=2.0)

    monkeypatch.setattr(simulation.simulation, "step", stalled_step)
    stalled_thread = threading.Thread(target=simulation.simulation.step, args=(0.1,))
    stalled_thread.start()
    assert stall_entered.wait(timeout=1.0)
    try:
        moved = Pose6D((0.002, 0.0, 0.0), identity.orientation_xyzw)
        hardware.ingest(_hand(3, 60_000_000, moved))
        _clutch(hardware, 1.0, 3, 60_000_000)
        started = time.perf_counter()
        result = hardware.control_tick(60_000_000)
        elapsed = time.perf_counter() - started
        assert result.accepted_target is not None
        assert hardware_targets.targets[-1] == result.accepted_target
        assert elapsed < 0.1
    finally:
        release_stall.set()
        stalled_thread.join(timeout=1.0)
    assert not stalled_thread.is_alive()


def _mapper_from_shared_config() -> LatchedHeadYawArmMapper:
    config = ReplayConfig.load(CONFIG)
    selected = config.raw["filter"]["selected_profile"]
    profile = Se3FilterProfile.from_mapping(
        selected, config.raw["filter"]["profiles"][selected]
    )
    return LatchedHeadYawArmMapper(config.mapping, profile)


def _settled_mapper_target(mapper: LatchedHeadYawArmMapper, wrist: Pose6D) -> Pose6D:
    target = wrist
    for index in range(1, 301):
        target = mapper.target(wrist, timestamp_ns=1 + index * 16_666_667)
    return target


@pytest.mark.parametrize(
    ("quest_delta", "robot_delta"),
    [
        ((0.01, 0.0, 0.0), (0.0, -0.01, 0.0)),
        ((0.0, 0.01, 0.0), (0.0, 0.0, 0.01)),
        ((0.0, 0.0, 0.01), (-0.01, 0.0, 0.0)),
    ],
)
def test_shared_translation_axes_are_one_to_one_with_committed_signs(quest_delta, robot_delta) -> None:
    mapper = _mapper_from_shared_config()
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    mapper.capture(wrist=identity, robot_tcp=identity, head=identity, timestamp_ns=1)
    target = _settled_mapper_target(mapper, Pose6D(quest_delta, identity.orientation_xyzw))
    assert target.position_m == pytest.approx(robot_delta, abs=1e-5)


@pytest.mark.parametrize(
    "rotvec",
    [
        (0.20, 0.0, 0.0),
        (0.0, -0.20, 0.0),  # downward wrist pitch regression
        (0.0, 0.0, 0.20),
        (0.12, -0.16, 0.08),
    ],
)
def test_shared_full_6d_orientation_including_downward_wrist_rotation(rotvec) -> None:
    mapper = _mapper_from_shared_config()
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    mapper.capture(wrist=identity, robot_tcp=identity, head=identity, timestamp_ns=1)
    target = _settled_mapper_target(
        mapper,
        Pose6D((0.0, 0.0, 0.0), rotvec_to_quaternion_xyzw(rotvec)),
    )
    basis = np.diag((-1.0, -1.0, 1.0))
    expected = rotvec_to_quaternion_xyzw(basis @ np.asarray(rotvec))
    assert quaternion_angle_rad(target.orientation_xyzw, expected) < 1e-4


class _MockRuntime:
    def __init__(self, sent: bool = True) -> None:
        self.sent = sent
        self.packets = []
        self.stop_sequences = []

    def dispatch_packet(self, packet) -> bool:
        self.packets.append(packet)
        return self.sent

    def dispatch_stop(self, *, sequence: int) -> bool:
        self.stop_sequences.append(sequence)
        return True


def _accepted(sequence: int = 1) -> AcceptedArmTarget:
    pose = Pose6D((0.1, -0.2, 0.3), (0.0, 0.0, 0.0, 1.0))
    return AcceptedArmTarget(
        sequence_number=sequence,
        input_sequence_number=42,
        source_sequence_number=41,
        source_timestamp_ns=900_000,
        input_receive_monotonic_ns=1_000_000,
        generated_monotonic_ns=2_000_000,
        reference_generation=1,
        clutch_generation=1,
        desired_tcp=AcceptedTcpPose(pose.position_m, pose.orientation_xyzw),
        filtered_tcp=AcceptedTcpPose(pose.position_m, pose.orientation_xyzw),
        joint_position_rad=(0.1, -0.2, 0.3, -0.4, 0.5, -0.6),
        diagnostics=AcceptedTargetDiagnostics(
            final_reason="ACCEPTED",
            attempted_reasons=("ACCEPTED",),
            continuation_fraction=1.0,
            continuation_backtracks=0,
            ik_position_error_m=0.0,
            ik_orientation_error_rad=0.0,
            jacobian_condition=1.0,
            minimum_jacobian_singular_value=1.0,
            nearest_safe_joint_limit_margin_rad=1.0,
        ),
    )


def test_hardware_adapter_contract_has_no_conversion_filter_or_interpolation() -> None:
    runtime = _MockRuntime()
    adapter = JakaAcceptedJointTargetAdapter(runtime, allow_motion=True)
    target = _accepted()
    assert adapter.apply(target)
    assert adapter.applied_count == 1
    assert len(runtime.packets) == 1
    packet = runtime.packets[0]
    assert packet.kind is TargetKind.JOINT_POSITION
    assert packet.flags is TargetFlags.ALLOW_MOTION
    assert packet.frame_id.value == 0
    assert packet.payload[:6] == target.joint_position_rad
    assert packet.payload[6:] == (0.0, 0.0)
    heartbeat = ArmControlHeartbeat(
        input_sequence_number=43,
        input_receive_monotonic_ns=2_100_000,
        generated_monotonic_ns=2_200_000,
        reference_generation=1,
        clutch_generation=1,
        state=ArmControlState.HOLD_REJECTED,
        reason="SINGULARITY_SLOWDOWN",
        last_accepted_target_sequence=target.sequence_number,
    )
    assert adapter.heartbeat(heartbeat)
    assert runtime.packets[-1].kind is TargetKind.HEARTBEAT
    assert runtime.packets[-1].sequence == 2
    assert adapter.stop()
    assert not adapter.apply(_accepted(2))
    assert len(runtime.packets) == 2


def test_hardware_adapter_pause_is_recoverable_and_stop_is_terminal() -> None:
    runtime = _MockRuntime()
    adapter = JakaAcceptedJointTargetAdapter(runtime, allow_motion=True)
    assert adapter.apply(_accepted())
    assert adapter.pause()
    assert runtime.packets[-1].kind is TargetKind.HOLD_CURRENT
    assert not adapter.stopped
    assert adapter.apply(_accepted(sequence=2))
    assert adapter.stop()
    assert adapter.stopped
    assert not adapter.apply(_accepted(sequence=3))
    assert len(runtime.packets) == 3
    assert len(runtime.stop_sequences) == 1


def test_fresh_disengaged_arm_keeps_native_liveness_without_motion_target(
    tmp_path: Path,
) -> None:
    _, _, session, _, recorder = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    session.ingest(_head(1, 20_000_000))
    session.ingest(_hand(1, 20_000_000, identity))
    _clutch(session, 0.0, 1, 20_000_000)
    session.control_tick(20_000_000)
    session.ingest(_hand(2, 40_000_000, identity))
    _clutch(session, 1.0, 2, 40_000_000)
    assert session.control_tick(40_000_000).accepted_target is not None
    session.ingest(_hand(3, 60_000_000, identity))
    _clutch(session, 0.0, 3, 60_000_000)
    result = session.control_tick(60_000_000)
    assert result.accepted_target is None
    assert result.output_applied
    assert len(recorder.targets) == 1
    assert len(recorder.heartbeats) == 1
    assert recorder.heartbeats[0].state is ArmControlState.DISENGAGED


def test_composite_adapters_receive_the_identical_accepted_target_object() -> None:
    identities: list[int] = []

    class _IdentityAdapter:
        def apply(self, target: AcceptedArmTarget) -> bool:
            identities.append(id(target))
            return True

    target = _accepted()
    adapter = CompositeArmTargetAdapter((_IdentityAdapter(), _IdentityAdapter()))
    assert adapter.apply(target)
    assert identities == [id(target), id(target)]


def test_composite_adapter_fans_out_before_aggregating_false_results() -> None:
    calls: list[tuple[str, str, int]] = []

    class _ResultAdapter:
        def __init__(self, name: str, result: bool) -> None:
            self.name = name
            self.result = result

        def apply(self, target: AcceptedArmTarget) -> bool:
            calls.append((self.name, "target", id(target)))
            return self.result

        def heartbeat(self, heartbeat: ArmControlHeartbeat) -> bool:
            calls.append((self.name, "heartbeat", id(heartbeat)))
            return self.result

    target = _accepted()
    heartbeat = ArmControlHeartbeat(
        input_sequence_number=43,
        input_receive_monotonic_ns=2_100_000,
        generated_monotonic_ns=2_200_000,
        reference_generation=1,
        clutch_generation=1,
        state=ArmControlState.HOLD_REJECTED,
        reason="IK_POSITION_FAILED",
        last_accepted_target_sequence=target.sequence_number,
    )
    adapter = CompositeArmTargetAdapter(
        (_ResultAdapter("first", False), _ResultAdapter("second", True))
    )

    assert not adapter.apply(target)
    assert not adapter.heartbeat(heartbeat)
    assert calls == [
        ("first", "target", id(target)),
        ("second", "target", id(target)),
        ("first", "heartbeat", id(heartbeat)),
        ("second", "heartbeat", id(heartbeat)),
    ]


def test_jaka_adapter_imports_and_operates_when_mujoco_import_is_blocked() -> None:
    code = r'''
import builtins
import sys
sys.path.insert(0, "src")
original_import = builtins.__import__
def blocked_import(name, *args, **kwargs):
    if name == "mujoco" or name.startswith("mujoco."):
        raise AssertionError("JAKA adapter imported MuJoCo")
    return original_import(name, *args, **kwargs)
builtins.__import__ = blocked_import
from teleoperation.jaka.quest_adapter import JakaAcceptedJointTargetAdapter
assert JakaAcceptedJointTargetAdapter.__module__ == "teleoperation.jaka.quest_adapter"
'''
    result = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr


def test_invalid_or_communication_failed_target_does_not_count_as_applied() -> None:
    failed_runtime = _MockRuntime(sent=False)
    adapter = JakaAcceptedJointTargetAdapter(failed_runtime, allow_motion=False)
    assert not adapter.apply(_accepted())
    assert adapter.applied_count == 0
    with pytest.raises(ValueError, match="finite"):
        replace(_accepted(), joint_position_rad=(math.nan, 0.0, 0.0, 0.0, 0.0, 0.0))


def test_nan_tracking_dropout_stale_input_and_ik_rejection_emit_no_new_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, session, _, recorder = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    for sequence, value in ((1, 0.0), (2, 1.0)):
        now_ns = sequence * 20_000_000
        session.ingest(_hand(sequence, now_ns, identity))
        if sequence == 1:
            session.ingest(_head(1, now_ns))
        _clutch(session, value, sequence, now_ns)
        session.control_tick(now_ns)
    baseline = len(recorder.targets)
    assert baseline == 1

    nan_payload = (
        "Right wrist | f = 3:, nan,0,0,0,0,0,1\n"
        + "Right landmarks | f = 3:, "
        + ",".join("0" for _ in range(63))
    ).encode()
    assert not session.ingest(
        ReceivedHtsDatagram(nan_payload, "10.0.0.2", 9000, 60_000_000, 60_000_000)
    )
    session.control_tick(60_000_000)
    assert len(recorder.targets) == baseline

    # A fresh released sample is required after the malformed-data fault.
    session.control_tick(400_000_000)
    assert len(recorder.targets) == baseline

    # Recreate an engaged session and force an IK rejection; hold-last means no
    # adapter call and no new authoritative joint target.
    _, _, rejected_session, _, rejected_recorder = _sessions(tmp_path / "ik")
    for sequence, value in ((1, 0.0), (2, 1.0)):
        now_ns = sequence * 20_000_000
        rejected_session.ingest(_hand(sequence, now_ns, identity))
        if sequence == 1:
            rejected_session.ingest(_head(1, now_ns))
        _clutch(rejected_session, value, sequence, now_ns)
        rejected_session.control_tick(now_ns)
    rejected_baseline = len(rejected_recorder.targets)
    original_evaluate = rejected_session.simulation.evaluate
    monkeypatch.setattr(
        rejected_session.simulation,
        "evaluate",
        lambda *_args, **_kwargs: FeasibilityResult(
            False,
            FeasibilityReason.IK_POSITION_FAILED,
            None,
            CandidateMetrics(ik_error_m=1.0),
        ),
    )
    now_ns = 60_000_000
    rejected_session.ingest(
        _hand(3, now_ns, Pose6D((0.002, 0.0, 0.0), identity.orientation_xyzw))
    )
    _clutch(rejected_session, 1.0, 3, now_ns)
    result = rejected_session.control_tick(now_ns)
    assert result.reason == FeasibilityReason.IK_POSITION_FAILED.value
    assert result.accepted_target is None
    assert len(rejected_recorder.targets) == rejected_baseline
    assert len(rejected_recorder.heartbeats) == 1
    assert rejected_recorder.heartbeats[0].state is ArmControlState.HOLD_REJECTED
    assert rejected_recorder.heartbeats[0].last_accepted_target_sequence == rejected_baseline

    # A retreat to the captured neutral pose recovers continuously without a
    # reference recapture or process restart; the held target stayed authoritative.
    monkeypatch.setattr(rejected_session.simulation, "evaluate", original_evaluate)
    now_ns = 80_000_000
    rejected_session.ingest(_hand(4, now_ns, identity))
    _clutch(rejected_session, 1.0, 4, now_ns)
    recovered = rejected_session.control_tick(now_ns)
    assert recovered.accepted_target is not None
    assert recovered.output_applied
    assert len(rejected_recorder.targets) == rejected_baseline + 1
    assert rejected_session.event_records[-1]["recovery_event"]
    assert max(
        abs(current - held)
        for current, held in zip(
            recovered.accepted_target.joint_position_rad,
            rejected_recorder.targets[-2].joint_position_rad,
            strict=True,
        )
    ) < 0.002


def test_output_velocity_rejection_heartbeats_hold_and_recovers_without_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, session, _, recorder = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    for sequence, value in ((1, 0.0), (2, 1.0)):
        now_ns = sequence * 20_000_000
        session.ingest(_hand(sequence, now_ns, identity))
        if sequence == 1:
            session.ingest(_head(1, now_ns))
        _clutch(session, value, sequence, now_ns)
        session.control_tick(now_ns)
    assert len(recorder.targets) == 1
    held = recorder.targets[-1]
    original_evaluate = session.target_generator.evaluate
    monkeypatch.setattr(
        session.target_generator,
        "evaluate",
        lambda *_args, **_kwargs: FeasibilityResult(
            False,
            FeasibilityReason.OUTPUT_VELOCITY_INFEASIBLE,
            None,
            CandidateMetrics(
                output_feasibility_interval_s=1.0 / 60.0,
                output_feasibility_delta_rad=(0.0, 0.0, 0.0, 0.0, 0.0, -0.08),
                predicted_output_joint_velocity_rad_s=(
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    -4.8,
                ),
                predicted_output_maximum_joint_velocity_rad_s=4.8,
                output_velocity_violating_joint_indices=(5,),
            ),
        ),
    )
    now_ns = 60_000_000
    session.ingest(
        _hand(3, now_ns, Pose6D((0.002, 0.0, 0.0), identity.orientation_xyzw))
    )
    _clutch(session, 1.0, 3, now_ns)
    rejected = session.control_tick(now_ns)
    assert rejected.accepted_target is None
    assert rejected.reason == FeasibilityReason.OUTPUT_VELOCITY_INFEASIBLE.value
    assert rejected.output_applied
    assert len(recorder.targets) == 1
    assert len(recorder.heartbeats) == 1
    assert recorder.heartbeats[-1].state is ArmControlState.HOLD_REJECTED
    assert recorder.heartbeats[-1].last_accepted_target_sequence == held.sequence_number
    assert session.event_records[-1]["control_state"] == ArmControlState.HOLD_REJECTED.value
    attempts = session.event_records[-1]["output_feasibility_attempts"]
    assert attempts[0]["continuation_fraction"] == 1.0
    assert attempts[0]["violating_joint_indices_zero_based"] == [5]
    assert attempts[0]["maximum_predicted_joint_velocity_rad_s"] == 4.8

    monkeypatch.setattr(session.target_generator, "evaluate", original_evaluate)
    now_ns = 80_000_000
    session.ingest(_hand(4, now_ns, identity))
    _clutch(session, 1.0, 4, now_ns)
    recovered = session.control_tick(now_ns)
    assert recovered.accepted_target is not None
    assert recovered.output_applied
    assert session.event_records[-1]["recovery_event"]
    assert recovered.accepted_target.reference_generation == held.reference_generation
    assert recovered.accepted_target.clutch_generation == held.clutch_generation
    recovery_delta = max(
        abs(current - previous)
        for current, previous in zip(
            recovered.accepted_target.joint_position_rad,
            held.joint_position_rad,
            strict=True,
        )
    )
    assert recovery_delta < 0.002


def test_control_compute_budget_exhaustion_heartbeats_without_new_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, session, _, recorder = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    for sequence, value in ((1, 0.0), (2, 1.0)):
        now_ns = sequence * 20_000_000
        session.ingest(_hand(sequence, now_ns, identity))
        if sequence == 1:
            session.ingest(_head(1, now_ns))
        _clutch(session, value, sequence, now_ns)
        session.control_tick(now_ns)
    held = recorder.targets[-1]

    monkeypatch.setattr(
        session.target_generator,
        "evaluate",
        lambda *_args, **_kwargs: FeasibilityResult(
            False,
            FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED,
            None,
            CandidateMetrics(),
        ),
    )
    now_ns = 60_000_000
    session.ingest(_hand(3, now_ns, Pose6D((0.004, 0.0, 0.0), identity.orientation_xyzw)))
    _clutch(session, 1.0, 3, now_ns)
    result = session.control_tick(now_ns)

    assert result.accepted_target is None
    assert result.reason == FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED.value
    assert result.output_applied
    assert recorder.targets == [held]
    assert recorder.heartbeats[-1].state is ArmControlState.HOLD_REJECTED
    assert (
        recorder.heartbeats[-1].reason
        == FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED.value
    )
    event = session.event_records[-1]
    assert event["control_compute_budget_exhausted"] is True
    assert event["continuation_backtracks"] == 0
    assert session.control_compute_budget_exhausted_count == 1


def test_control_compute_deadline_interrupts_ik_and_restores_safe_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ReplayConfig.load(CONFIG)
    generator = SharedJakaTargetGenerator(config)
    held_q = generator.last_safe_joint_target.copy()
    original_solve = generator.ik._solve_position_ik

    def slow_solve() -> None:
        time.sleep(0.003)
        original_solve()

    monkeypatch.setattr(generator.ik, "_solve_position_ik", slow_solve)
    result = generator.evaluate(
        generator.last_safe_target,
        dt_s=1.0 / 60.0,
        generated_monotonic_ns=1_000_000_000,
        compute_deadline_ns=time.perf_counter_ns() + 1_000_000,
    )

    assert result.reason is FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED
    assert result.timing.ik_iterations_completed < config.ik_iterations
    assert generator.last_safe_joint_target == pytest.approx(held_q)
    assert generator.arm_joints_rad == pytest.approx(held_q)


def test_output_acceleration_rejection_heartbeats_hold_and_recovers_without_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, session, _, recorder = _sessions(tmp_path)
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    for sequence, value in ((1, 0.0), (2, 1.0)):
        now_ns = sequence * 20_000_000
        session.ingest(_hand(sequence, now_ns, identity))
        if sequence == 1:
            session.ingest(_head(1, now_ns))
        _clutch(session, value, sequence, now_ns)
        session.control_tick(now_ns)
    held = recorder.targets[-1]
    original_evaluate = session.target_generator.evaluate
    monkeypatch.setattr(
        session.target_generator,
        "evaluate",
        lambda *_args, **_kwargs: FeasibilityResult(
            False,
            FeasibilityReason.OUTPUT_ACCELERATION_INFEASIBLE,
            None,
            CandidateMetrics(
                previous_emitted_output_joint_velocity_rad_s=(0.0,) * 6,
                predicted_output_joint_acceleration_rad_s2=(0.0, 0.0, 0.0, 14.2, 0.0, 0.0),
                predicted_output_maximum_joint_acceleration_rad_s2=14.2,
                output_acceleration_violating_joint_indices=(3,),
            ),
        ),
    )
    now_ns = 60_000_000
    session.ingest(_hand(3, now_ns, Pose6D((0.002, 0.0, 0.0), identity.orientation_xyzw)))
    _clutch(session, 1.0, 3, now_ns)
    rejected = session.control_tick(now_ns)
    assert rejected.accepted_target is None
    assert rejected.reason == FeasibilityReason.OUTPUT_ACCELERATION_INFEASIBLE.value
    assert rejected.output_applied
    assert recorder.targets == [held]
    assert recorder.heartbeats[-1].state is ArmControlState.HOLD_REJECTED
    attempt = session.event_records[-1]["output_feasibility_attempts"][0]
    assert attempt["acceleration_violating_joint_indices_zero_based"] == [3]
    assert attempt["maximum_predicted_joint_acceleration_rad_s2"] == 14.2

    monkeypatch.setattr(session.target_generator, "evaluate", original_evaluate)
    now_ns = 80_000_000
    session.ingest(_hand(4, now_ns, identity))
    _clutch(session, 1.0, 4, now_ns)
    recovered = session.control_tick(now_ns)
    assert recovered.accepted_target is not None
    assert recovered.output_applied
    assert session.event_records[-1]["recovery_event"]
    assert recovered.feasibility is not None
    assert (
        recovered.feasibility.metrics.predicted_output_maximum_joint_velocity_rad_s
        <= math.pi + 1e-12
    )
    assert not recovered.feasibility.metrics.branch_switch


def test_native_reanchor_requires_fresh_stopped_error_free_measurement():
    from tools.quest_jaka_hardware import _automatic_reanchor_safe
    from teleoperation.wire import StatusFlags, WorkerStatusPacket
    ready = StatusFlags.CONNECTED | StatusFlags.EDG_ACTIVE | StatusFlags.STOPPED_READY
    status = WorkerStatusPacket(state=5, flags=int(ready), last_sequence=1,
        loop_sequence=1, worker_monotonic_ns=200_000_000,
        command_monotonic_ns=200_000_000, observation_monotonic_ns=200_000_000,
        joint_position_rad=(0.,) * 6, error_code=0)
    assert _automatic_reanchor_safe(status, 210_000_000, 150_000_000)
    for invalid in (
        None, replace(status, error_code=1), replace(status, state=8),
        replace(status, observation_monotonic_ns=1),
        replace(status, worker_monotonic_ns=1),
        replace(status, observation_monotonic_ns=220_000_000),
        replace(status, flags=int(StatusFlags.CONNECTED)),
        replace(status, flags=int(ready | StatusFlags.CONTROLLED_BRAKING)),
        replace(status, flags=int(ready | StatusFlags.OUTPUT_ACCELERATION_HOLD)),
    ):
        assert not _automatic_reanchor_safe(invalid, 210_000_000, 150_000_000)


def test_smooth_session_is_deterministic_for_same_fixed_ticks(tmp_path: Path) -> None:
    summaries = []
    for name in ("a", "b"):
        session = simulation_session(tmp_path / name)
        for sequence in range(1, 8):
            timestamp = (sequence - 1) * 33_333_333
            session.ingest(_hand(sequence, timestamp, Pose6D((max(0, sequence - 2) * 0.0002, 0, 0), (0, 0, 0, 1))))
            if sequence == 1:
                session.ingest(_head(1, timestamp))
            _clutch(session, 0.0 if sequence == 1 else 1.0, sequence, timestamp)
            session.control_tick(timestamp)
            session.simulation.step(0.033333333)
        summaries.append(
            (
                session.arm_clutch.state.value,
                session.accepted_targets,
                dict(session.rejections),
                session.simulation.last_safe_joint_target.tolist(),
            )
        )
    assert summaries[0] == summaries[1]


@pytest.mark.parametrize("reason,expected", [
    (FeasibilityReason.NEAR_SINGULARITY, 3),
    (FeasibilityReason.SINGULARITY_SLOWDOWN, 3),
    (FeasibilityReason.IK_POSITION_FAILED, 2),
    (FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED, 1),
])
def test_precision_retry_only_extends_singularity_trials(tmp_path, monkeypatch, reason, expected):
    from quest_jaka_sim.smooth_session_xrobo_shadow_v1 import SmoothQuestJakaSession as XRoboSession
    monkeypatch.setattr(sys.modules[__name__], "SmoothQuestJakaSession", XRoboSession)
    _, _, session, _, _ = _sessions(tmp_path)
    session.maximum_singularity_backtracks = 2
    session.minimum_continuation_fraction = 0.000001
    session.control_compute_budget_ns = 20_000_000
    identity = Pose6D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    for seq, value in ((1, 0.0), (2, 1.0)):
        now = seq * 20_000_000
        session.ingest(_hand(seq, now, identity))
        if seq == 1:
            session.ingest(_head(seq, now))
        _clutch(session, value, seq, now)
        session.control_tick(now)
    calls = []
    def reject(*args, **kwargs):
        calls.append(kwargs)
        return FeasibilityResult(False, reason, None, CandidateMetrics())
    monkeypatch.setattr(session.target_generator, "evaluate", reject)
    now = 60_000_000
    session.ingest(_hand(3, now, Pose6D((0.004, 0.0, 0.0), identity.orientation_xyzw)))
    _clutch(session, 1.0, 3, now)
    session.control_tick(now)
    assert len(calls) == expected
    assert len({c["compute_deadline_ns"] for c in calls}) == 1


def test_floor_height_override_preserves_canonical_asset(tmp_path):
    from xml.etree import ElementTree as ET
    config = ReplayConfig.load(CONFIG)
    source = Path(config.mjcf_path)
    original = source.read_bytes()
    standard = build_viewer_mjcf(source, tmp_path / "standard.xml")
    adjusted = build_viewer_mjcf(source, tmp_path / "adjusted.xml", floor_height_m=-0.04)
    floor = lambda p: ET.parse(p).getroot().find("worldbody/geom[@name='floor']")
    assert float(floor(standard).get("pos", "0 0 0").split()[2]) == 0.0
    assert float(floor(adjusted).get("pos").split()[2]) == -0.04
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="finite"):
        build_viewer_mjcf(source, tmp_path / "bad.xml", floor_height_m=float("nan"))
