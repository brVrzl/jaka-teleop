from __future__ import annotations

from dataclasses import replace

import numpy as np

from jaka_driver_adapter.palm_target_ik import safe_joint_limits_rad
from motion_input import Pose6D
from quest_jaka_sim import ReplayConfig, SharedJakaTargetGenerator
from quest_jaka_sim.se3 import compose_pose, rotvec_to_quaternion_xyzw


CONFIG = "configs/sim/quest_hts_jaka_mini2_live_demo.yaml"
MEASURED_NEAR_J4_LOWER = (
    1.5624361730255556,
    -0.12716468713111112,
    -0.9298765030155555,
    -6.208851628425556,
    -1.05620343212,
    6.192044108015556,
)
RECORDED_J5_SEED = (
    2.47566113838025,
    -0.20753624688847533,
    -0.6951139368502977,
    -0.9836154392320912,
    -1.9698184346537113,
    0.4344619928281026,
)
RECORDED_J5_CANDIDATE = (
    2.480113360507052,
    -0.2135574393275786,
    -0.6794355857968667,
    -0.9921540145963367,
    -1.9795138008542155,
    0.4250178001012008,
)
RECORDED_J5_PREVIOUS_TARGET = Pose6D(
    (-0.08198662, 0.23622532, 0.41495415),
    (
        -0.24536108,
        -0.34508873,
        0.90543439,
        0.03000467,
    ),
)
RECORDED_J5_REJECTED_TARGET = Pose6D(
    (-0.08252438, 0.23092334, 0.42431827),
    (
        -0.24536108,
        -0.34508873,
        0.90543439,
        0.03000467,
    ),
)


def _outward_j4_pose(generator: SharedJakaTargetGenerator) -> Pose6D:
    target = list(MEASURED_NEAR_J4_LOWER)
    target[3] -= 0.001
    generator.ik.set_authoritative_arm_joints_rad(target)
    pose = generator.current_tcp_pose
    generator.ik.set_authoritative_arm_joints_rad(list(MEASURED_NEAR_J4_LOWER))
    return pose


def test_multibranch_regularized_dls_finds_local_retreat_that_baseline_rejects() -> None:
    config = ReplayConfig.load(CONFIG)
    baseline = SharedJakaTargetGenerator(
        replace(config, ik_solver_mode="directional_limit_dls")
    )
    target = _outward_j4_pose(baseline)
    baseline.synchronize_authoritative_arm_joints(list(MEASURED_NEAR_J4_LOWER))
    baseline_result = baseline.evaluate(
        target,
        dt_s=1.0 / 60.0,
        generated_monotonic_ns=1_000_000_000,
        fresh_measured_joint_position_rad=MEASURED_NEAR_J4_LOWER,
    )

    multibranch = SharedJakaTargetGenerator(
        replace(config, ik_solver_mode="joint_limit_multibranch")
    )
    multibranch.synchronize_authoritative_arm_joints(list(MEASURED_NEAR_J4_LOWER))
    multibranch_result = multibranch.evaluate(
        _outward_j4_pose(multibranch),
        dt_s=1.0 / 60.0,
        generated_monotonic_ns=1_000_000_000,
        fresh_measured_joint_position_rad=MEASURED_NEAR_J4_LOWER,
    )

    assert not baseline_result.accepted
    assert multibranch_result.accepted
    assert multibranch_result.joint_target_rad[3] > MEASURED_NEAR_J4_LOWER[3]
    assert multibranch_result.metrics.branch_switch is False
    assert multibranch_result.metrics.recovery_disposition == ""


def test_joint_limit_recovery_is_bounded_and_reports_percentiles() -> None:
    config = ReplayConfig.load(CONFIG)
    generator = SharedJakaTargetGenerator(config)
    seed = np.asarray(config.initial_arm_joints_rad, dtype=float)
    seed[5] = np.deg2rad(353.8)
    generator.synchronize_authoritative_arm_joints(seed.tolist())
    reference = generator.capture_reference()
    target = compose_pose(
        reference,
        Pose6D((0.0, 0.0, 0.0), rotvec_to_quaternion_xyzw((0.0, 0.0, -0.0174533))),
    )

    result = generator.evaluate(target, dt_s=1.0 / 60.0)
    report = generator.metrics_report()

    assert result.metrics.recovery_triggered
    assert 1 <= result.metrics.recovery_attempted_seeds <= 2
    assert result.metrics.recovery_solved_candidates >= 1
    assert result.metrics.recovery_disposition in {
        "ACCEPTED_PRIMARY",
        "ALTERNATE_SELECTED",
        "PHYSICALLY/LOCALLY_NO_SAFE_SOLUTION",
        "ALTERNATE_BRANCH_FOUND_BUT_NOT_CONTINUOUSLY_SWITCHABLE",
    }
    assert set(report["normal_ik_duration_ms"]) == {"p50", "p95", "p99", "max"}
    assert set(report["recovery_duration_ms"]) == {"p50", "p95", "p99", "max"}
    assert report["recovery_attempted_seeds"] <= 2 * report["joint_limit_recovery_count"]


def test_healthy_path_a_b_solver_modes_remain_branch_continuous() -> None:
    config = ReplayConfig.load(CONFIG)
    target_q = np.asarray(config.initial_arm_joints_rad, dtype=float)
    target_q[5] += 0.01
    results = []
    for mode in ("directional_limit_dls", "joint_limit_multibranch"):
        generator = SharedJakaTargetGenerator(replace(config, ik_solver_mode=mode))
        generator.synchronize_authoritative_arm_joints(list(config.initial_arm_joints_rad))
        generator.ik.set_authoritative_arm_joints_rad(target_q.tolist())
        target = generator.current_tcp_pose
        generator.ik.set_authoritative_arm_joints_rad(list(config.initial_arm_joints_rad))
        result = generator.evaluate(target, dt_s=1.0 / 60.0)
        assert result.accepted
        assert not result.metrics.branch_switch
        results.append(np.asarray(result.joint_target_rad))
    assert np.max(np.abs(results[0] - results[1])) < 0.05

def test_recorded_j5_limit_event_projects_to_boundary_without_losing_tangent_motion() -> None:
    generator = SharedJakaTargetGenerator(ReplayConfig.load(CONFIG))
    generator.synchronize_authoritative_arm_joints(list(RECORDED_J5_SEED))
    generator.last_safe_target = RECORDED_J5_PREVIOUS_TARGET

    result = generator.evaluate(
        RECORDED_J5_REJECTED_TARGET,
        dt_s=1.0 / 60.0,
        generated_monotonic_ns=1_000_000_000,
        fresh_measured_joint_position_rad=RECORDED_J5_SEED,
    )

    assert result.accepted
    assert result.metrics.ik_error_m <= 0.012
    if result.metrics.boundary_projection_active:
        assert 0.0 < result.metrics.boundary_projection_error_m < 0.012
        assert result.projected_target is not None
    _, safe_upper = safe_joint_limits_rad(
        generator.config.feasibility.joint_limit_margin_rad
    )[4]
    assert result.joint_target_rad is not None
    assert result.joint_target_rad[4] <= safe_upper


def test_recorded_j5_boundary_residual_becomes_an_accepted_projection() -> None:
    generator = SharedJakaTargetGenerator(ReplayConfig.load(CONFIG))
    generator.synchronize_authoritative_arm_joints(list(RECORDED_J5_SEED))
    generator.last_safe_target = RECORDED_J5_PREVIOUS_TARGET

    def fake_ik(**_: object) -> bool:
        generator.ik.target_palm_position_m = np.asarray(
            RECORDED_J5_REJECTED_TARGET.position_m,
            dtype=np.float64,
        )
        generator.ik.target_palm_quaternion_wxyz = np.asarray(
            [
                RECORDED_J5_REJECTED_TARGET.orientation_xyzw[3],
                *RECORDED_J5_REJECTED_TARGET.orientation_xyzw[:3],
            ],
            dtype=np.float64,
        )
        generator.ik.set_arm_joints_rad(list(RECORDED_J5_CANDIDATE))
        return True

    generator.ik.apply_position_target = fake_ik  # type: ignore[method-assign]
    result = generator.evaluate(
        RECORDED_J5_REJECTED_TARGET,
        dt_s=1.0 / 60.0,
        generated_monotonic_ns=1_000_000_000,
        fresh_measured_joint_position_rad=RECORDED_J5_SEED,
    )

    assert result.accepted
    assert result.metrics.boundary_projection_active
    assert result.metrics.boundary_projection_error_m > 0.0
    assert result.projected_target is not None


def test_alternate_recovery_cannot_enter_hard_region_from_safe_state(monkeypatch):
    from quest_jaka_sim.simulation import CandidateMetrics, FeasibilityReason, FeasibilityResult
    g = SharedJakaTargetGenerator(ReplayConfig.load(CONFIG))
    primary = FeasibilityResult(False, FeasibilityReason.NEAR_SINGULARITY, None,
        CandidateMetrics(current_hard_singularity=False))
    alternate = FeasibilityResult(True, FeasibilityReason.ACCEPTED,
        tuple(g.last_safe_joint_target), CandidateMetrics(
            jacobian_condition=70.0, minimum_jacobian_singular_value=0.01))
    monkeypatch.setattr(g, "evaluate", lambda *a, **k: alternate)
    before = g.last_safe_joint_target.copy()
    result = g._try_joint_limit_recovery(primary, target=g.last_safe_target,
        dt=1/60, candidate_generated_ns=1, compute_deadline_ns=None,
        fresh_measured_joint_position_rad=None)
    assert not result.accepted
    np.testing.assert_array_equal(g.last_safe_joint_target, before)


def test_projected_boundary_target_cannot_bypass_singularity_slowdown(monkeypatch) -> None:
    generator = SharedJakaTargetGenerator(ReplayConfig.load(CONFIG))
    generator.synchronize_authoritative_arm_joints(list(RECORDED_J5_SEED))
    generator.last_safe_target = RECORDED_J5_PREVIOUS_TARGET

    def fake_ik(**_: object) -> bool:
        generator.ik.target_palm_position_m = np.asarray(
            RECORDED_J5_REJECTED_TARGET.position_m,
            dtype=np.float64,
        )
        generator.ik.target_palm_quaternion_wxyz = np.asarray(
            [
                RECORDED_J5_REJECTED_TARGET.orientation_xyzw[3],
                *RECORDED_J5_REJECTED_TARGET.orientation_xyzw[:3],
            ],
            dtype=np.float64,
        )
        generator.ik.set_arm_joints_rad(list(RECORDED_J5_CANDIDATE))
        return True

    generator.ik.apply_position_target = fake_ik  # type: ignore[method-assign]
    original_quality = generator._jacobian_quality
    calls = 0
    def quality():
        nonlocal calls
        _, _, jacr = original_quality()
        calls += 1
        return (20.0, 0.02, jacr) if calls == 1 else (45.0, 0.014, jacr)
    monkeypatch.setattr(generator, "_jacobian_quality", quality)
    before = generator.last_safe_joint_target.copy()
    result = generator.evaluate(
        RECORDED_J5_REJECTED_TARGET,
        dt_s=1.0 / 60.0,
        generated_monotonic_ns=1_000_000_000,
        _allow_recovery=False,
        fresh_measured_joint_position_rad=RECORDED_J5_SEED,
    )

    from quest_jaka_sim.simulation import FeasibilityReason
    assert not result.accepted
    assert result.reason is FeasibilityReason.SINGULARITY_SLOWDOWN
    assert not result.metrics.boundary_projection_active
    np.testing.assert_array_equal(generator.last_safe_joint_target, before)


def test_alternate_seed_cannot_label_worsening_committed_pose_as_escape(monkeypatch):
    from quest_jaka_sim.simulation import CandidateMetrics, FeasibilityReason, FeasibilityResult
    g = SharedJakaTargetGenerator(ReplayConfig.load(CONFIG))
    primary = FeasibilityResult(False, FeasibilityReason.SINGULARITY_SLOWDOWN, None,
        CandidateMetrics(current_hard_singularity=False, current_singularity_risk=0.7))
    alternate = FeasibilityResult(True, FeasibilityReason.ACCEPTED,
        tuple(g.last_safe_joint_target), CandidateMetrics(
            jacobian_condition=45.0, minimum_jacobian_singular_value=0.014,
            singularity_direction="AWAY"))
    monkeypatch.setattr(g, "evaluate", lambda *args, **kwargs: alternate)
    before = g.last_safe_joint_target.copy()
    result = g._try_joint_limit_recovery(primary, target=g.last_safe_target,
        dt=1/60, candidate_generated_ns=1, compute_deadline_ns=None,
        fresh_measured_joint_position_rad=None)
    assert not result.accepted
    np.testing.assert_array_equal(g.last_safe_joint_target, before)
