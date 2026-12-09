"""Shared Quest-to-JAKA kinematic target generation plus optional MuJoCo plant."""

from __future__ import annotations

from collections import Counter, deque
import copy
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from embodiment_core.config import load_yaml
from embodiment_core.robot_limits import (
    PERIODIC_JOINT_INDICES,
    select_nearest_equivalent_joint_branch,
    shortest_equivalent_delta_rad,
)
from jaka_driver_adapter.palm_target_ik import (
    DEFAULT_JOINT_LIMIT_AVOIDANCE_ZONE_RAD,
    IK_SOLVER_MODES,
    JOINT_LIMIT_FALLBACK_RISK,
    MJCF_ARM_JOINT_NAMES,
    PalmTargetIkState,
    safe_joint_limits_rad,
)
from motion_input import (
    HtsCanonicalAssembler,
    OperatorInputState,
    Pose6D,
    RightHandOperatorConfig,
    RightHandOperatorPipeline,
    SerializationError,
    parse_hts_datagram,
)
from motion_input.hts_transport import ReceivedHtsDatagram
from teleoperation.output_feasibility import (
    JointOutputContractConfig,
    JointOutputPrefilter,
    JointOutputFeasibilityTracker,
    PROJECT_DEFAULT_OUTPUT_JERK_LIMIT_RAD_S3,
)

from .mapping import MappingRejection, ProvisionalMappingConfig, ProvisionalOperatorToRobotMapper
from .se3 import (
    quaternion_angle_rad,
    quaternion_to_matrix,
    quaternion_to_rotvec,
    relative_pose,
    swing_twist_about_local_z,
)


DESIRED_MARKER_BODY = "quest_jaka_desired_tcp_marker"
ACTUAL_MARKER_BODY = "quest_jaka_actual_tcp_marker"
PROJECT_DEFAULT_STARTUP_TIMING_GRACE_CYCLES = 25
CONTROLLER_VALIDATED_TRANSPORT_MODES = {
    # The Mini2 controller was bench-validated with one-cycle ServoJ commands
    # at these explicit command-update periods. Keep each as a named mode so a
    # generic frequency/step mismatch remains rejected.
    "jaka_62_5hz_step1_controller_validated": (62.5, 1),
    "jaka_41_667hz_step1_controller_validated": (125.0 / 3.0, 1),
}


class FeasibilityReason(str, Enum):
    ACCEPTED = "ACCEPTED"
    INPUT_INVALID = "INPUT_INVALID"
    DISENGAGED = "DISENGAGED"
    OUTSIDE_OPERATOR_ENVELOPE = "OUTSIDE_OPERATOR_ENVELOPE"
    TARGET_JUMP = "TARGET_JUMP"
    OUTSIDE_ROBOT_WORKSPACE = "OUTSIDE_ROBOT_WORKSPACE"
    IK_POSITION_FAILED = "IK_POSITION_FAILED"
    IK_ORIENTATION_FAILED = "IK_ORIENTATION_FAILED"
    OUTPUT_VELOCITY_INFEASIBLE = "OUTPUT_VELOCITY_INFEASIBLE"
    OUTPUT_ACCELERATION_INFEASIBLE = "OUTPUT_ACCELERATION_INFEASIBLE"
    CONTROL_COMPUTE_BUDGET_EXHAUSTED = "CONTROL_COMPUTE_BUDGET_EXHAUSTED"
    JOINT_LIMIT = "JOINT_LIMIT"
    NEAR_SINGULARITY = "NEAR_SINGULARITY"
    SINGULARITY_SLOWDOWN = "SINGULARITY_SLOWDOWN"
    LINEAR_VELOCITY_LIMIT = "LINEAR_VELOCITY_LIMIT"
    ANGULAR_VELOCITY_LIMIT = "ANGULAR_VELOCITY_LIMIT"
    SELF_COLLISION = "SELF_COLLISION"
    ENVIRONMENT_COLLISION = "ENVIRONMENT_COLLISION"
    JOINT_BRANCH_DISCONTINUITY = "JOINT_BRANCH_DISCONTINUITY"
    EPISODE_WINDING_EXCEEDED = "EPISODE_WINDING_EXCEEDED"


@dataclass(frozen=True, slots=True)
class FeasibilityLimits:
    ik_position_tolerance_m: float
    maximum_jacobian_condition: float
    minimum_jacobian_singular_value: float
    maximum_target_jump_m: float
    maximum_tcp_velocity_m_s: float
    maximum_tcp_angular_velocity_rad_s: float
    joint_limit_margin_rad: float
    maximum_target_displacement_m: float
    joint_limit_avoidance_zone_rad: float = DEFAULT_JOINT_LIMIT_AVOIDANCE_ZONE_RAD
    ik_orientation_tolerance_rad: float = math.pi
    maximum_target_rotation_jump_rad: float = math.pi
    maximum_joint_target_jump_rad: float = math.pi
    wrist_proximity_warning_rad: float = 0.0
    jacobian_slowdown_condition: float = math.inf
    minimum_singular_value_slowdown: float = 0.0
    jacobian_recovery_condition: float = math.inf
    minimum_singular_value_recovery: float = 0.0
    singularity_direction_hysteresis_ratio: float = 0.01
    target_displacement_limit_enabled: bool = True

    def __post_init__(self) -> None:
        if type(self.target_displacement_limit_enabled) is not bool:
            raise ValueError("target_displacement_limit_enabled must be a boolean")
        if not (
            math.isfinite(self.maximum_jacobian_condition)
            and self.maximum_jacobian_condition > 0.0
            and math.isfinite(self.minimum_jacobian_singular_value)
            and self.minimum_jacobian_singular_value >= 0.0
            and math.isfinite(self.wrist_proximity_warning_rad)
            and self.wrist_proximity_warning_rad >= 0.0
            and math.isfinite(self.singularity_direction_hysteresis_ratio)
            and self.singularity_direction_hysteresis_ratio >= 0.0
        ):
            raise ValueError("singularity feasibility thresholds must be finite and non-negative")
        if not (
            math.isfinite(self.joint_limit_avoidance_zone_rad)
            and self.joint_limit_avoidance_zone_rad >= 0.0
        ):
            raise ValueError("joint limit avoidance zone must be finite and non-negative")
        if math.isfinite(self.jacobian_slowdown_condition) and not (
            0.0 < self.jacobian_recovery_condition
            < self.jacobian_slowdown_condition
            < self.maximum_jacobian_condition
        ):
            raise ValueError(
                "Jacobian condition thresholds require recovery < slowdown < hard"
            )
        if self.minimum_singular_value_slowdown > 0.0 and not (
            self.minimum_jacobian_singular_value
            < self.minimum_singular_value_slowdown
            < self.minimum_singular_value_recovery
        ):
            raise ValueError(
                "minimum-singular-value thresholds require hard < slowdown < recovery"
            )

    @classmethod
    def from_mapping(
        cls, values: Mapping[str, Any], *, maximum_target_displacement_m: float
    ) -> "FeasibilityLimits":
        return cls(
            ik_position_tolerance_m=float(values["ik_position_tolerance_m"]),
            maximum_jacobian_condition=float(values["maximum_jacobian_condition"]),
            minimum_jacobian_singular_value=float(values["minimum_jacobian_singular_value"]),
            maximum_target_jump_m=float(values["maximum_target_jump_m"]),
            maximum_tcp_velocity_m_s=float(values["maximum_tcp_velocity_m_s"]),
            maximum_tcp_angular_velocity_rad_s=float(
                values["maximum_tcp_angular_velocity_rad_s"]
            ),
            joint_limit_margin_rad=math.radians(float(values["joint_limit_margin_deg"])),
            maximum_target_displacement_m=maximum_target_displacement_m,
            joint_limit_avoidance_zone_rad=math.radians(
                float(values.get("joint_limit_avoidance_zone_deg", 20.0))
            ),
            ik_orientation_tolerance_rad=math.radians(
                float(values.get("ik_orientation_tolerance_deg", 180.0))
            ),
            maximum_target_rotation_jump_rad=math.radians(
                float(values.get("maximum_target_rotation_jump_deg", 180.0))
            ),
            maximum_joint_target_jump_rad=float(
                values.get("maximum_joint_target_jump_rad", math.pi)
            ),
            wrist_proximity_warning_rad=math.radians(
                float(
                    values.get(
                        "wrist_proximity_warning_deg",
                        # Compatibility migration: the old hard-gate setting is
                        # deliberately warning-only under the new policy.
                        values.get("minimum_wrist_bend_deg", 0.0),
                    )
                )
            ),
            jacobian_slowdown_condition=float(
                values.get(
                    "jacobian_slowdown_condition",
                    0.8 * float(values["maximum_jacobian_condition"]),
                )
            ),
            minimum_singular_value_slowdown=float(
                values.get(
                    "minimum_singular_value_slowdown",
                    1.25 * float(values["minimum_jacobian_singular_value"]),
                )
            ),
            jacobian_recovery_condition=float(
                values.get(
                    "jacobian_recovery_condition",
                    0.75 * float(values["maximum_jacobian_condition"]),
                )
            ),
            minimum_singular_value_recovery=float(
                values.get(
                    "minimum_singular_value_recovery",
                    1.35 * float(values["minimum_jacobian_singular_value"]),
                )
            ),
            singularity_direction_hysteresis_ratio=float(
                values.get("singularity_direction_hysteresis_ratio", 0.01)
            ),
        )


@dataclass(frozen=True, slots=True)
class CommandTrajectoryLimits:
    """Limits applied to the joint-position references sent to MuJoCo.

    The velocity and acceleration values come from the shared output contract.
    This class only adds MuJoCo's optional jerk/tracking shaping parameters; it
    does not define a second joint-dynamic policy.
    """

    maximum_velocity_rad_s: float
    maximum_acceleration_rad_s2: float
    maximum_jerk_rad_s3: float
    position_tracking_frequency_rad_s: float
    maximum_velocity_rad_s_per_joint: tuple[float, ...] | None = None

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
        *,
        maximum_velocity_rad_s: float,
        maximum_acceleration_rad_s2: float,
        maximum_velocity_rad_s_per_joint: tuple[float, ...] | None,
    ) -> "CommandTrajectoryLimits":
        result = cls(
            maximum_velocity_rad_s=float(maximum_velocity_rad_s),
            maximum_acceleration_rad_s2=float(maximum_acceleration_rad_s2),
            maximum_jerk_rad_s3=float(
                values.get(
                    "command_maximum_joint_jerk_rad_s3",
                    PROJECT_DEFAULT_OUTPUT_JERK_LIMIT_RAD_S3,
                )
            ),
            position_tracking_frequency_rad_s=float(
                values.get("command_position_tracking_frequency_rad_s", 10.0)
            ),
            maximum_velocity_rad_s_per_joint=maximum_velocity_rad_s_per_joint,
        )
        scalar_values = (
            result.maximum_velocity_rad_s,
            result.maximum_acceleration_rad_s2,
            result.maximum_jerk_rad_s3,
            result.position_tracking_frequency_rad_s,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in scalar_values):
            raise ValueError("command trajectory limits must be finite and positive")
        if result.maximum_velocity_rad_s_per_joint is not None and (
            len(result.maximum_velocity_rad_s_per_joint) != 6
            or not all(
                math.isfinite(value)
                and 0.0 < value <= result.maximum_velocity_rad_s
                for value in result.maximum_velocity_rad_s_per_joint
            )
        ):
            raise ValueError("per-joint command velocity limits must contain six values")
        return result

    @property
    def velocity_boundaries_rad_s(self) -> tuple[float, ...]:
        return self.maximum_velocity_rad_s_per_joint or (self.maximum_velocity_rad_s,) * 6


@dataclass(frozen=True, slots=True)
class CandidateMetrics:
    target_displacement_m: float = 0.0
    target_jump_m: float = 0.0
    target_rotation_jump_rad: float = 0.0
    tcp_velocity_m_s: float = 0.0
    tcp_angular_velocity_rad_s: float = 0.0
    ik_error_m: float = 0.0
    ik_orientation_error_rad: float = 0.0
    maximum_joint_target_jump_rad: float = 0.0
    maximum_nonperiodic_joint_target_jump_rad: float = 0.0
    maximum_nonperiodic_joint_velocity_rad_s: float = 0.0
    maximum_nonperiodic_joint_acceleration_rad_s2: float = 0.0
    joint_limit_blockers: tuple[str, ...] = ()
    joint_limit_risk: float = 0.0
    joint_limit_outward_indices: tuple[int, ...] = ()
    jacobian_condition: float = 1.0
    minimum_jacobian_singular_value: float = 1.0
    wrist_bend_from_singularity_rad: float = math.pi
    maximum_joint_velocity_rad_s: float = 0.0
    maximum_joint_acceleration_rad_s2: float = 0.0
    output_feasibility_interval_s: float = 0.0
    output_feasibility_delta_rad: tuple[float, ...] = ()
    predicted_output_joint_velocity_rad_s: tuple[float, ...] = ()
    predicted_output_maximum_joint_velocity_rad_s: float = 0.0
    output_velocity_violating_joint_indices: tuple[int, ...] = ()
    output_velocity_boundary_rad_s_per_joint: tuple[float, ...] = ()
    previous_emitted_output_joint_velocity_rad_s: tuple[float, ...] = ()
    predicted_output_joint_acceleration_rad_s2: tuple[float, ...] = ()
    predicted_output_maximum_joint_acceleration_rad_s2: float = 0.0
    output_acceleration_violating_joint_indices: tuple[int, ...] = ()
    self_collision: bool = False
    environment_collision: bool = False
    minimum_new_contact_distance_m: float | None = None
    target_tool_rotation_vector_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_tool_swing_rad: float = 0.0
    target_tool_axial_roll_rad: float = 0.0
    ik_seed_rad: tuple[float, ...] = ()
    ik_candidate_rad: tuple[float, ...] = ()
    joint_delta_rad: tuple[float, ...] = ()
    wrist_joint_delta_rad: tuple[float, ...] = ()
    j6_expected_delta_rad: float = 0.0
    j6_axial_contribution_rad: float = 0.0
    j6_axial_contribution_ratio: float | None = None
    nearest_safe_joint_limit_margin_rad: float = math.pi
    branch_switch: bool = False
    current_jacobian_condition: float = 1.0
    current_minimum_jacobian_singular_value: float = 1.0
    singularity_risk: float = 0.0
    current_singularity_risk: float = 0.0
    singularity_direction: str = "TANGENT"
    singularity_state: str = "NORMAL"
    wrist_proximity_warning: bool = False
    effective_ik_damping: float = 0.0
    current_hard_singularity: bool = False
    hard_stop_required: bool = False
    branch_reference_rad: tuple[float, ...] = ()
    branch_delta_rad: tuple[float, ...] = ()
    branch_equivalent_offset: tuple[int, ...] = ()
    episode_winding_rad: tuple[float, ...] = ()
    recovery_triggered: bool = False
    recovery_attempted_seeds: int = 0
    recovery_solved_candidates: int = 0
    alternative_branch_available: bool = False
    far_alternate_branch_found: bool = False
    recovery_disposition: str = ""
    boundary_projection_active: bool = False
    boundary_projection_error_m: float = 0.0


@dataclass(frozen=True, slots=True)
class CandidateComputationTiming:
    seed_fk_ms: float = 0.0
    pre_ik_jacobian_ms: float = 0.0
    ik_iterations_ms: float = 0.0
    ik_final_fk_ms: float = 0.0
    post_ik_jacobian_ms: float = 0.0
    workspace_check_ms: float = 0.0
    collision_check_ms: float = 0.0
    output_feasibility_ms: float = 0.0
    remaining_checks_ms: float = 0.0
    total_ms: float = 0.0
    ik_iterations_completed: int = 0
    recovery_ms: float = 0.0


def classify_candidate(
    metrics: CandidateMetrics,
    limits: FeasibilityLimits,
    *,
    check_singularity: bool = True,
) -> FeasibilityReason:
    # Direct offline callers may construct only the aggregate legacy metrics;
    # runtime candidates always carry the six-joint delta vector and the
    # periodic-aware aggregates below.
    has_joint_delta = bool(metrics.joint_delta_rad)
    joint_target_jump = (
        metrics.maximum_nonperiodic_joint_target_jump_rad
        if has_joint_delta
        else metrics.maximum_joint_target_jump_rad
    )
    if (
        limits.target_displacement_limit_enabled
        and metrics.target_displacement_m > limits.maximum_target_displacement_m
    ):
        return FeasibilityReason.OUTSIDE_ROBOT_WORKSPACE
    near_singularity = (
        metrics.jacobian_condition > limits.maximum_jacobian_condition
        or metrics.minimum_jacobian_singular_value
        < limits.minimum_jacobian_singular_value
    )
    # Geometry is unsafe independently of how slowly it was reached.  The old
    # velocity-qualified gate allowed a gradual trajectory to pass condition
    # 60, drive J3 through zero, and reach a measured condition number above
    # one million.  Candidate velocity remains a separate continuity check.
    if check_singularity and near_singularity:
        return FeasibilityReason.NEAR_SINGULARITY
    if (
        metrics.target_jump_m > limits.maximum_target_jump_m
        or metrics.target_rotation_jump_rad > limits.maximum_target_rotation_jump_rad
        or (
            joint_target_jump > limits.maximum_joint_target_jump_rad
        )
    ):
        return FeasibilityReason.TARGET_JUMP
    if metrics.tcp_velocity_m_s > limits.maximum_tcp_velocity_m_s:
        return FeasibilityReason.LINEAR_VELOCITY_LIMIT
    if metrics.tcp_angular_velocity_rad_s > limits.maximum_tcp_angular_velocity_rad_s:
        return FeasibilityReason.ANGULAR_VELOCITY_LIMIT
    # The Python output predictor is advisory.  It records a coarse warning
    # for the event/summary path, but the native worker owns the actual 8 ms
    # velocity/acceleration/jerk shaping and final hard checks.  Treating the
    # producer estimate as a second hard gate causes a normal destination
    # replacement to enter a self-reinforcing HOLD when measured state lags
    # the last emitted target.
    if metrics.ik_error_m > limits.ik_position_tolerance_m:
        return FeasibilityReason.IK_POSITION_FAILED
    if metrics.ik_orientation_error_rad > limits.ik_orientation_tolerance_rad:
        return FeasibilityReason.IK_ORIENTATION_FAILED
    if metrics.joint_limit_blockers:
        return FeasibilityReason.JOINT_LIMIT
    if metrics.self_collision:
        return FeasibilityReason.SELF_COLLISION
    if metrics.environment_collision:
        return FeasibilityReason.ENVIRONMENT_COLLISION
    return FeasibilityReason.ACCEPTED


def _joint_margin_blockers_allowing_retreat(
    candidate_q: np.ndarray,
    reference_q: np.ndarray,
    margin_rad: float,
) -> list[str]:
    """Keep soft-margin rejection directional when measured state is nearby.

    A measured joint may already be inside the conservative margin.  Holding
    that exact state and moving back toward the safe interior are allowed; a
    new candidate that moves farther toward the hard limit remains blocked.
    """

    blockers: list[str] = []
    for index, (value, reference, (lower, upper)) in enumerate(
        zip(
            candidate_q,
            reference_q,
            safe_joint_limits_rad(margin_rad),
            strict=True,
        )
    ):
        if value < lower and not (reference < lower and value >= reference - 1e-9):
            blockers.append(f"joint_{index + 1}_below_safe_limit")
        elif value > upper and not (reference > upper and value <= reference + 1e-9):
            blockers.append(f"joint_{index + 1}_above_safe_limit")
    return blockers


def _joint_limit_risk_and_outward_indices(
    candidate_q: np.ndarray,
    delta_q: np.ndarray,
    *,
    margin_rad: float,
    avoidance_zone_rad: float,
) -> tuple[float, tuple[int, ...]]:
    """Return proximity risk and joints whose candidate step is outward."""

    zone = max(0.0, float(avoidance_zone_rad))
    if zone == 0.0:
        return 0.0, ()
    maximum_risk = 0.0
    outward: list[int] = []
    for index, (joint, delta, (lower, upper)) in enumerate(
        zip(candidate_q, delta_q, safe_joint_limits_rad(margin_rad), strict=True)
    ):
        joint = float(joint)
        delta = float(delta)
        if joint < lower:
            remaining = 0.0
            toward_limit = delta < 0.0
        elif joint > upper:
            remaining = 0.0
            toward_limit = delta > 0.0
        elif delta > 0.0:
            remaining = upper - joint
            toward_limit = True
        elif delta < 0.0:
            remaining = joint - lower
            toward_limit = True
        else:
            remaining = min(joint - lower, upper - joint)
            toward_limit = False
        if remaining < zone:
            x = float(np.clip(remaining / zone, 0.0, 1.0))
            maximum_risk = max(maximum_risk, 1.0 - x * x * (3.0 - 2.0 * x))
        if toward_limit and remaining < zone:
            outward.append(index)
    return float(maximum_risk), tuple(outward)


def _singularity_risk(
    condition: float, sigma_min: float, limits: FeasibilityLimits
) -> float:
    """Dimensionless Jacobian risk; one is the committed hard boundary."""

    return max(
        float(condition) / limits.maximum_jacobian_condition,
        limits.minimum_jacobian_singular_value / max(float(sigma_min), 1e-12),
    )


def _hard_singularity(
    condition: float, sigma_min: float, limits: FeasibilityLimits
) -> bool:
    return (
        condition > limits.maximum_jacobian_condition
        or sigma_min < limits.minimum_jacobian_singular_value
    )


def _slowdown_singularity(
    condition: float, sigma_min: float, limits: FeasibilityLimits
) -> bool:
    return (
        condition >= limits.jacobian_slowdown_condition
        or sigma_min <= limits.minimum_singular_value_slowdown
    )


@dataclass(frozen=True, slots=True)
class FeasibilityResult:
    accepted: bool
    reason: FeasibilityReason
    joint_target_rad: tuple[float, ...] | None
    metrics: CandidateMetrics
    timing: CandidateComputationTiming = field(
        default_factory=CandidateComputationTiming
    )
    projected_target: Pose6D | None = None


def jerk_limited_position_step(
    position: np.ndarray,
    target: np.ndarray,
    velocity: np.ndarray,
    acceleration: np.ndarray,
    *,
    dt_s: float,
    limits: CommandTrajectoryLimits,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance a critically damped command trajectory by one fixed-rate step.

    This shapes the actuator *set-point*; MuJoCo's position servo then follows
    that set-point.  Position, velocity and acceleration stay continuous and the
    finite-difference jerk is bounded even when an IK target changes abruptly.
    """

    dt = float(dt_s)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("command trajectory dt_s must be finite and positive")
    q = np.asarray(position, dtype=float)
    q_target = np.asarray(target, dtype=float)
    qd = np.asarray(velocity, dtype=float)
    qdd = np.asarray(acceleration, dtype=float)
    if not (q.shape == q_target.shape == qd.shape == qdd.shape):
        raise ValueError("command trajectory arrays must have identical shapes")
    if not all(np.all(np.isfinite(value)) for value in (q, q_target, qd, qdd)):
        raise ValueError("command trajectory arrays must be finite")

    # Critically damped third-order reference model:
    #   (D + omega)^3 q = omega^3 q_target
    # Its state is (position, velocity, acceleration), so limiting the commanded
    # third derivative bounds jerk without discontinuously resetting velocity or
    # acceleration at the target.
    omega = limits.position_tracking_frequency_rad_s
    desired_jerk = (
        omega**3 * (q_target - q)
        - 3.0 * omega**2 * qd
        - 3.0 * omega * qdd
    )
    bounded_jerk = np.clip(
        desired_jerk,
        -limits.maximum_jerk_rad_s3,
        limits.maximum_jerk_rad_s3,
    )
    next_acceleration = np.clip(
        qdd + bounded_jerk * dt,
        -limits.maximum_acceleration_rad_s2,
        limits.maximum_acceleration_rad_s2,
    )
    next_velocity = np.clip(
        qd + next_acceleration * dt,
        -np.asarray(limits.velocity_boundaries_rad_s, dtype=float),
        np.asarray(limits.velocity_boundaries_rad_s, dtype=float),
    )
    next_position = q + next_velocity * dt
    return next_position, next_velocity, next_acceleration


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    raw: Mapping[str, Any]
    mapping: ProvisionalMappingConfig
    feasibility: FeasibilityLimits
    command_limits: CommandTrajectoryLimits
    output_contract: JointOutputContractConfig
    stale_after_s: float
    engagement_schedule_s: tuple[float, ...]
    mjcf_path: Path
    initial_arm_joints_rad: tuple[float, ...]
    ik_gain: float
    ik_damping: float
    ik_max_step_rad: float
    ik_iterations: int
    ik_solver_mode: str
    zero_gravity: bool
    axis_analysis: Mapping[str, Any]
    startup_timing_grace_cycles: int
    input_recovery_timeout_s: float

    @classmethod
    def load(cls, path: str | Path) -> "ReplayConfig":
        raw = load_yaml(path)
        if "base_config" in raw:
            base = load_yaml(raw.pop("base_config"))
            for key, value in raw.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    base[key] = {**base[key], **value}
                else:
                    base[key] = value
            raw = base
        hardware_adapter = raw.get("hardware_adapter", {})
        if not isinstance(hardware_adapter, dict):
            raise ValueError("hardware_adapter must be a mapping")
        transport_mode = hardware_adapter.get("transport_mode")
        transport_modes = hardware_adapter.get("transport_modes", {})
        if transport_mode is not None:
            if not isinstance(transport_mode, str) or not isinstance(
                transport_modes, dict
            ):
                raise ValueError(
                    "hardware_adapter transport_mode and transport_modes are invalid"
                )
            try:
                selected_transport = transport_modes[transport_mode]
            except KeyError as exc:
                raise ValueError(
                    f"unknown JAKA transport mode {transport_mode!r}"
                ) from exc
            if not isinstance(selected_transport, dict):
                raise ValueError(
                    f"JAKA transport mode {transport_mode!r} must be a mapping"
                )
            try:
                transport_hz = float(selected_transport["jaka_transport_hz"])
                servo_step_num = int(selected_transport["servo_step_num"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"JAKA transport mode {transport_mode!r} is incomplete"
                ) from exc
            if not math.isfinite(transport_hz) or transport_hz <= 0.0:
                raise ValueError("JAKA transport frequency must be finite and positive")
            native_step_alignment = (
                servo_step_num >= 1
                and math.isclose(
                    transport_hz,
                    125.0 / servo_step_num,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
            )
            validated_mode = CONTROLLER_VALIDATED_TRANSPORT_MODES.get(
                transport_mode
            )
            controller_validated_alignment = (
                validated_mode is not None
                and math.isclose(
                    transport_hz,
                    validated_mode[0],
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                and servo_step_num == validated_mode[1]
            )
            if not native_step_alignment and not controller_validated_alignment:
                raise ValueError(
                    "JAKA transport mode frequency must equal 125/servo_step_num "
                    "or use a controller-validated explicit transport mode"
                )
            raw = copy.deepcopy(raw)
            raw.setdefault("rates", {})["jaka_transport_hz"] = transport_hz
            raw["hardware_adapter"]["servo_step_num"] = servo_step_num
            raw["hardware_adapter"]["servo_period_ms"] = 1000.0 / transport_hz
        provisional = ProvisionalMappingConfig.from_mapping(raw["provisional_calibration"])
        simulation = raw["simulation"]
        ik_solver_mode = str(simulation.get("ik_solver_mode", "directional_limit_dls"))
        if ik_solver_mode not in IK_SOLVER_MODES:
            raise ValueError(f"unknown IK solver mode {ik_solver_mode!r}")
        shared_target = raw.get("shared_target_generation", {})
        rates = raw.get("rates", {})
        try:
            maximum_output_velocity = float(
                shared_target["maximum_output_joint_velocity_rad_s"]
            )
            maximum_output_acceleration = float(
                shared_target["maximum_output_joint_acceleration_rad_s2"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "shared_target_generation must define the shared output velocity "
                "and acceleration boundaries"
            ) from exc
        maximum_output_velocity_per_joint_raw = shared_target.get(
            "maximum_output_joint_velocity_rad_s_per_joint"
        )
        maximum_output_velocity_per_joint = (
            None
            if maximum_output_velocity_per_joint_raw is None
            else tuple(
                float(value) for value in maximum_output_velocity_per_joint_raw
            )
        )
        servo_period_ns = int(
            round(1e9 / float(rates.get("jaka_transport_hz", 125.0)))
        )
        configured_step_num = int(
            raw.get("hardware_adapter", {}).get("servo_step_num", 1)
        )
        controller_validated_alignment = (
            transport_mode
            in CONTROLLER_VALIDATED_TRANSPORT_MODES
            and CONTROLLER_VALIDATED_TRANSPORT_MODES[transport_mode]
            == (float(rates.get("jaka_transport_hz", 125.0)), configured_step_num)
        )
        if configured_step_num < 1 or (
            servo_period_ns != 8_000_000 * configured_step_num
            and not controller_validated_alignment
        ):
            raise ValueError(
                "JAKA servo period must equal 8 ms times servo_step_num "
                "or use a controller-validated explicit transport mode"
            )
        command_limits = CommandTrajectoryLimits.from_mapping(
            simulation,
            maximum_velocity_rad_s=maximum_output_velocity,
            maximum_acceleration_rad_s2=maximum_output_acceleration,
            maximum_velocity_rad_s_per_joint=maximum_output_velocity_per_joint,
        )
        startup_timing_grace_cycles = int(
            raw.get("hardware_adapter", {}).get(
                "startup_timing_grace_cycles",
                PROJECT_DEFAULT_STARTUP_TIMING_GRACE_CYCLES,
            )
        )
        if not 1 <= startup_timing_grace_cycles <= 1_000:
            raise ValueError("startup_timing_grace_cycles must be between 1 and 1000")
        input_recovery_timeout_ms = float(
            raw.get("clutches", {}).get("input_recovery_timeout_ms", 0.0)
        )
        if (
            not math.isfinite(input_recovery_timeout_ms)
            or input_recovery_timeout_ms < 0.0
            or input_recovery_timeout_ms > 10_000.0
        ):
            raise ValueError(
                "input_recovery_timeout_ms must be finite and between 0 and 10000"
            )
        return cls(
            raw=raw,
            mapping=provisional,
            feasibility=FeasibilityLimits.from_mapping(
                simulation,
                maximum_target_displacement_m=provisional.maximum_target_displacement_m,
            ),
            command_limits=command_limits,
            output_contract=JointOutputContractConfig(
                maximum_velocity_rad_s=maximum_output_velocity,
                servo_period_ns=servo_period_ns,
                maximum_acceleration_rad_s2=maximum_output_acceleration,
                maximum_jerk_rad_s3=command_limits.maximum_jerk_rad_s3,
                maximum_velocity_rad_s_per_joint=(
                    maximum_output_velocity_per_joint
                ),
                feasibility_acceleration_period_ns=(
                    None
                    if shared_target.get("feasibility_acceleration_period_ns") is None
                    else int(shared_target["feasibility_acceleration_period_ns"])
                ),
            ),
            stale_after_s=float(raw["input"]["stale_after_ms"]) / 1000.0,
            engagement_schedule_s=tuple(
                float(value) for value in raw["input"]["engagement_schedule_s"]
            ),
            mjcf_path=Path(simulation["mjcf_path"]),
            initial_arm_joints_rad=tuple(
                float(value) for value in simulation["initial_arm_joints_rad"]
            ),
            ik_gain=float(simulation["ik_gain"]),
            ik_damping=float(simulation["ik_damping"]),
            ik_max_step_rad=float(simulation["ik_max_step_rad"]),
            ik_iterations=int(simulation["ik_iterations"]),
            ik_solver_mode=ik_solver_mode,
            zero_gravity=bool(simulation.get("zero_gravity", True)),
            axis_analysis=raw.get("axis_analysis", {}),
            startup_timing_grace_cycles=startup_timing_grace_cycles,
            input_recovery_timeout_s=input_recovery_timeout_ms / 1000.0,
        )


def build_viewer_mjcf(
    base_path: str | Path,
    output_path: str | Path,
    *,
    arm_only: bool = False,
    end_effector_component: str | Path | None = None,
    floor_height_m: float | None = None,
) -> Path:
    base = Path(base_path).resolve()
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(base)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("meshdir", str(base.parent))
    if arm_only:
        actuator = root.find("actuator")
        if actuator is not None:
            for child in list(actuator):
                if child.get("name", "").startswith("rh56_"):
                    actuator.remove(child)
    if end_effector_component is not None:
        # Keep the canonical JAKA body tree and safety geometry; replace only RH56.
        for parent in list(root.iter()):
            for child in list(parent):
                if any(value.startswith("rh56_") for value in child.attrib.values()):
                    parent.remove(child)
        component = ET.parse(end_effector_component).getroot()
        flange = root.find(".//body[@name='jaka_Link_6']")
        if flange is None:
            raise ValueError("canonical JAKA flange not found")
        for body in component.find("worldbody"):
            flange.append(copy.deepcopy(body))
        for section in ("actuator", "equality", "contact", "asset"):
            additions = component.find(section)
            if additions is not None:
                destination = root.find(section)
                if destination is None:
                    destination = ET.SubElement(root, section)
                destination.extend(copy.deepcopy(list(additions)))
    world = root.find("worldbody")
    if world is None:
        raise RuntimeError("MuJoCo model has no worldbody")
    if floor_height_m is not None:
        height = float(floor_height_m)
        if not math.isfinite(height):
            raise ValueError("floor height must be finite")
        floor = world.find("geom[@name='floor']")
        if floor is None or floor.get("type") != "plane":
            raise ValueError("configured floor height requires the canonical floor plane")
        position = [float(v) for v in floor.get("pos", "0 0 0").split()]
        position[2] = height
        floor.set("pos", " ".join(str(v) for v in position))

    # The committed mesh pair Link_0/Link_1 starts with four duplicate ~3 mm
    # penetrations at their shared physical joint.  It is already treated as a
    # baseline-allowed contact by feasibility checks, but leaving contact
    # response active creates artificial joint-1 stiction in the zero-gravity
    # viewer plant.  Exclude only this adjacent pair in the generated model;
    # the source asset and every non-baseline collision pair remain unchanged.
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    if not any(
        child.tag == "exclude"
        and {child.get("body1"), child.get("body2")} == {"jaka_Link_0", "jaka_Link_1"}
        for child in contact
    ):
        ET.SubElement(
            contact,
            "exclude",
            {"body1": "jaka_Link_0", "body2": "jaka_Link_1"},
        )
    for name, size, rgba in (
        (DESIRED_MARKER_BODY, "0.018", "0.05 0.35 1.0 0.90"),
        (ACTUAL_MARKER_BODY, "0.013", "0.05 0.95 0.25 0.90"),
    ):
        body = ET.SubElement(world, "body", {"name": name, "mocap": "true"})
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{name}_sphere",
                "type": "sphere",
                "size": size,
                "rgba": rgba,
                "contype": "0",
                "conaffinity": "0",
                "group": "5",
            },
        )
        # RGB cylinders expose the complete desired/actual TCP orientation.
        for axis, position, axis_rgba in (
            ("x", "0.04 0 0", "1 0.1 0.1 0.95"),
            ("y", "0 0.04 0", "0.1 1 0.1 0.95"),
            ("z", "0 0 0.04", "0.1 0.3 1 0.95"),
        ):
            attributes = {
                "name": f"{name}_{axis}_axis",
                "type": "capsule",
                "size": "0.003 0.04",
                "pos": position,
                "rgba": axis_rgba,
                "contype": "0",
                "conaffinity": "0",
                "group": "5",
            }
            if axis == "x":
                attributes["quat"] = "0.70710678 0 0.70710678 0"
            elif axis == "y":
                attributes["quat"] = "0.70710678 -0.70710678 0 0"
            ET.SubElement(body, "geom", attributes)
    tree.write(output, encoding="utf-8")
    return output


class SharedJakaTargetGenerator:
    """Authoritative kinematic IK/acceptance state, independent of either plant.

    The model is used only for deterministic FK, Jacobians, collision queries,
    and continuation IK.  It owns no simulator control state and never steps
    physics.  MuJoCo and JAKA plants consume its accepted joint targets through
    separate adapters.
    """

    def __init__(self, config: ReplayConfig, *, mjcf_path: str | Path | None = None) -> None:
        path = config.mjcf_path if mjcf_path is None else Path(mjcf_path)
        self.config = config
        self.ik = PalmTargetIkState(
            list(config.initial_arm_joints_rad),
            mjcf_path=path,
            tcp_body_name=config.raw.get("simulation", {}).get("tcp_body_name", "rh56_R_hand_base_link"),
            ik_gain=config.ik_gain,
            ik_damping=config.ik_damping,
            ik_max_step_rad=config.ik_max_step_rad,
            ik_iterations=config.ik_iterations,
            target_workspace_radius_m=0.0,
            joint_limit_margin_rad=config.feasibility.joint_limit_margin_rad,
            joint_limit_avoidance_zone_rad=(
                config.feasibility.joint_limit_avoidance_zone_rad
            ),
            ik_solver_mode=config.ik_solver_mode,
            orientation_ik_weight=0.0 if not config.mapping.orientation_enabled else 0.35,
            adaptive_damping_sigma_start=float(
                config.raw.get("simulation", {}).get(
                    "adaptive_damping_sigma_start", 0.0
                )
            ),
            adaptive_damping_sigma_full=float(
                config.raw.get("simulation", {}).get(
                    "adaptive_damping_sigma_full", 0.0
                )
            ),
            adaptive_damping_max=float(
                config.raw.get("simulation", {}).get(
                    "adaptive_damping_max", config.ik_damping
                )
            ),
        )
        self.model = self.ik.model
        simulation_values = config.raw.get("simulation", {})
        self.jacobian_rotation_characteristic_length_m = float(
            simulation_values.get("jacobian_rotation_characteristic_length_m", 0.25)
        )
        if not (
            math.isfinite(self.jacobian_rotation_characteristic_length_m)
            and self.jacobian_rotation_characteristic_length_m > 0.0
        ):
            raise ValueError(
                "jacobian_rotation_characteristic_length_m must be finite and positive"
            )
        self.arm_joint_ids = self.ik.arm_joint_ids.copy()
        self.arm_qpos_ids = self.ik.arm_qpos_ids.copy()
        self.arm_dof_ids = self.ik.arm_dof_ids.copy()
        self.palm_body_id = self.ik.palm_body_id
        self.initial_tcp = self._kinematic_tcp_pose
        self.last_safe_joint_target = np.asarray(config.initial_arm_joints_rad, dtype=np.float64)
        self.last_safe_target = self.initial_tcp
        self.last_safe_joint_velocity = np.zeros(6)
        self.output_feasibility = JointOutputFeasibilityTracker.from_config(
            config.output_contract
        )
        self.output_feasibility.reset(self.last_safe_joint_target)
        self._synthetic_generated_monotonic_ns = 1_000_000_000
        self._require_contact_free_authoritative_state("configured initial state")
        self.accepted_metrics: list[CandidateMetrics] = []
        self._normal_ik_durations_ms: deque[float] = deque(maxlen=4096)
        self._recovery_durations_ms: deque[float] = deque(maxlen=1024)
        self.joint_limit_recovery_count = 0
        self.recovery_attempted_seed_count = 0
        self.recovery_solved_candidate_count = 0
        self.recovery_selected_alternate_count = 0
        self.far_alternate_branch_count = 0
        self.recovery_compute_budget_exhausted_count = 0
        self.compute_budget_exhausted_count = 0
        self.hold_count = 0
        self._singularity_slowdown_latched = False
        shared_target = config.raw.get("shared_target_generation", {})
        self.maximum_periodic_joint_winding_rad = float(
            shared_target.get("maximum_periodic_joint_winding_rad", 5.0)
        )
        if not (
            math.isfinite(self.maximum_periodic_joint_winding_rad)
            and self.maximum_periodic_joint_winding_rad > 0.0
            and self.maximum_periodic_joint_winding_rad < 2.0 * math.pi
        ):
            raise ValueError(
                "maximum_periodic_joint_winding_rad must be finite, positive, and below 2*pi"
            )
        self._episode_winding_reference_rad = self.last_safe_joint_target.copy()
        self._episode_winding_last_rad = self.last_safe_joint_target.copy()
        self._episode_winding_rad = np.zeros(6, dtype=np.float64)
        self._episode_winding_fault = False

    def _required_id(self, kind: mujoco.mjtObj, name: str) -> int:
        value = mujoco.mj_name2id(self.model, kind, name)
        if value < 0:
            raise KeyError(name)
        return int(value)

    @property
    def _kinematic_tcp_pose(self) -> Pose6D:
        quat_wxyz = self.ik.current_palm_quaternion_wxyz
        return Pose6D(
            tuple(float(value) for value in self.ik.current_palm_position_m),
            (float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]), float(quat_wxyz[0])),
        )

    @property
    def current_tcp_pose(self) -> Pose6D:
        return self._kinematic_tcp_pose

    @property
    def arm_joints_rad(self) -> np.ndarray:
        return self.ik.arm_joints_rad.copy()

    def synchronize_authoritative_arm_joints(self, joints_rad: list[float]) -> None:
        """Synchronize from an authoritative plant only while disengaged."""

        joints = np.asarray(joints_rad, dtype=np.float64)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise ValueError("authoritative arm state must contain six finite radians")
        previous_joints = self.ik.arm_joints_rad.copy()
        self.ik.set_authoritative_arm_joints_rad(joints.tolist())
        try:
            self._require_contact_free_authoritative_state(
                "authoritative synchronization state"
            )
        except ValueError:
            self.ik.set_authoritative_arm_joints_rad(previous_joints.tolist())
            raise
        current = self._kinematic_tcp_pose
        self.initial_tcp = current
        self.last_safe_target = current
        self.last_safe_joint_target = joints.copy()
        self.last_safe_joint_velocity[:] = 0.0
        self.output_feasibility.reset(joints)
        self._singularity_slowdown_latched = False
        self.reset_episode_winding(joints.tolist())

    def capture_reference(self) -> Pose6D:
        """Capture the current authoritative FK pose and reset derivative history."""

        current = self._kinematic_tcp_pose
        self.initial_tcp = current
        self.last_safe_target = current
        self.last_safe_joint_target = self.arm_joints_rad
        self.last_safe_joint_velocity[:] = 0.0
        self.output_feasibility.reset(self.last_safe_joint_target)
        self._singularity_slowdown_latched = False
        self.reset_episode_winding(self.last_safe_joint_target.tolist())
        return current

    @property
    def episode_winding_rad(self) -> tuple[float, ...]:
        return tuple(float(value) for value in self._episode_winding_rad)

    def reset_episode_winding(self, joints_rad: list[float]) -> None:
        joints = np.asarray(joints_rad, dtype=np.float64)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise ValueError("episode winding reference must contain six finite radians")
        self._episode_winding_reference_rad = joints.copy()
        self._episode_winding_last_rad = joints.copy()
        self._episode_winding_rad[:] = 0.0
        self._episode_winding_fault = False

    def observe_episode_winding(self, joints_rad: list[float] | tuple[float, ...]) -> bool:
        """Accumulate total shortest-angle travel for diagnostics only."""

        joints = np.asarray(joints_rad, dtype=np.float64)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise ValueError("episode winding sample must contain six finite radians")
        for index in PERIODIC_JOINT_INDICES:
            delta = shortest_equivalent_delta_rad(
                joints[index], self._episode_winding_last_rad[index]
            )
            self._episode_winding_rad[index] += abs(delta)
        self._episode_winding_last_rad = joints.copy()
        if any(
            self._episode_winding_rad[index]
            > self.maximum_periodic_joint_winding_rad
            for index in PERIODIC_JOINT_INDICES
        ):
            self._episode_winding_fault = True
        return self._episode_winding_fault

    def evaluate(
        self,
        target: Pose6D,
        *,
        dt_s: float,
        generated_monotonic_ns: int | None = None,
        compute_deadline_ns: int | None = None,
        fresh_measured_joint_position_rad: Sequence[float] | None = None,
        _allow_recovery: bool = True,
    ) -> FeasibilityResult:
        evaluate_started_ns = time.perf_counter_ns()
        if (
            compute_deadline_ns is not None
            and evaluate_started_ns >= compute_deadline_ns
        ):
            self.compute_budget_exhausted_count += 1
            return FeasibilityResult(
                False,
                FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED,
                None,
                CandidateMetrics(),
                CandidateComputationTiming(),
            )
        limits = self.config.feasibility
        dt = max(float(dt_s), 1e-6)
        branch_reference = self.last_safe_joint_target.copy()
        if fresh_measured_joint_position_rad is not None:
            fresh_measured = np.asarray(
                fresh_measured_joint_position_rad, dtype=np.float64
            )
            if fresh_measured.shape != (6,) or not np.all(np.isfinite(fresh_measured)):
                raise ValueError(
                    "fresh measured arm state must contain six finite radians"
                )
            branch_reference = fresh_measured.copy()
        if generated_monotonic_ns is None:
            # Deterministic compatibility for direct IK/offline callers: model
            # an already aligned stationary target before their first trial.
            # Runtime sessions pass the real local CLOCK_MONOTONIC tick and use
            # the explicit post-EDG/reference startup contract instead.
            if not self.output_feasibility.has_accepted_target:
                self.output_feasibility.reset(self.last_safe_joint_target)
                self.output_feasibility.commit(
                    self.output_feasibility.preview(
                        self.last_safe_joint_target,
                        generated_monotonic_ns=self._synthetic_generated_monotonic_ns,
                    )
                )
            self._synthetic_generated_monotonic_ns += max(1, int(round(dt * 1e9)))
            candidate_generated_ns = self._synthetic_generated_monotonic_ns
        else:
            candidate_generated_ns = int(generated_monotonic_ns)
        # Continuation IK: every solve starts on the previous accepted branch,
        # never on a lagging actuator state or a global/random seed.
        ik_seed = self.last_safe_joint_target.copy()
        previous_target = self.last_safe_target
        phase_started_ns = time.perf_counter_ns()
        self.ik.set_authoritative_arm_joints_rad(ik_seed.tolist())
        seed_fk_ns = time.perf_counter_ns() - phase_started_ns
        seed_position_error_m = float(
            np.linalg.norm(
                np.asarray(target.position_m, dtype=np.float64)
                - self.ik.current_palm_position_m
            )
        )
        phase_started_ns = time.perf_counter_ns()
        current_condition, current_sigma, _ = self._jacobian_quality()
        pre_ik_jacobian_ns = time.perf_counter_ns() - phase_started_ns
        ik_completed = self.ik.apply_position_target(
            palm_target_position_m=list(target.position_m),
            palm_target_quaternion_wxyz=(
                [target.orientation_xyzw[3], *target.orientation_xyzw[:3]]
                if self.config.mapping.orientation_enabled
                else None
            ),
            wrist_roll_velocity_rad_s=0.0,
            dt=dt,
            compute_deadline_ns=compute_deadline_ns,
        )
        if (
            ik_completed
            and compute_deadline_ns is not None
            and time.perf_counter_ns() >= compute_deadline_ns
        ):
            ik_completed = False
        if not ik_completed:
            self.compute_budget_exhausted_count += 1
            # A partially computed candidate is never observable as the shared
            # authoritative state. Restore the last accepted seed before
            # returning the ordinary HOLD_REJECTED path to the output adapter.
            self.ik.set_authoritative_arm_joints_rad(ik_seed.tolist())
            timing = CandidateComputationTiming(
                seed_fk_ms=seed_fk_ns / 1e6,
                pre_ik_jacobian_ms=pre_ik_jacobian_ns / 1e6,
                ik_iterations_ms=(
                    self.ik.last_position_target_ik_iterations_ns / 1e6
                ),
                ik_final_fk_ms=(
                    self.ik.last_position_target_final_fk_ns / 1e6
                ),
                total_ms=(time.perf_counter_ns() - evaluate_started_ns) / 1e6,
                ik_iterations_completed=(
                    self.ik.last_position_target_iterations_completed
                ),
            )
            return FeasibilityResult(
                False,
                FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED,
                None,
                CandidateMetrics(
                    ik_seed_rad=tuple(float(value) for value in ik_seed)
                ),
                timing,
            )
        raw_candidate_q = self.ik.arm_joints_rad.copy()
        raw_joint_limit_limited = self.ik.joint_limit_limited
        raw_limited_joint_indices = tuple(self.ik.limited_joint_indices_1_based)
        if raw_candidate_q.shape != (6,) or not np.all(np.isfinite(raw_candidate_q)):
            self.ik.set_authoritative_arm_joints_rad(ik_seed.tolist())
            return FeasibilityResult(
                False,
                FeasibilityReason.INPUT_INVALID,
                None,
                CandidateMetrics(
                    ik_seed_rad=tuple(float(value) for value in ik_seed),
                    ik_candidate_rad=tuple(float(value) for value in raw_candidate_q),
                ),
                CandidateComputationTiming(
                    seed_fk_ms=seed_fk_ns / 1e6,
                    pre_ik_jacobian_ms=pre_ik_jacobian_ns / 1e6,
                    ik_iterations_ms=self.ik.last_position_target_ik_iterations_ns / 1e6,
                    ik_final_fk_ms=self.ik.last_position_target_final_fk_ns / 1e6,
                    total_ms=(time.perf_counter_ns() - evaluate_started_ns) / 1e6,
                    ik_iterations_completed=self.ik.last_position_target_iterations_completed,
                ),
            )
        try:
            selected_candidate, branch_offsets = select_nearest_equivalent_joint_branch(
                raw_candidate_q.tolist(),
                branch_reference.tolist(),
            )
        except ValueError:
            # No legal equivalent representation exists.  The command branch
            # cannot be determined safely, so keep the terminal branch path;
            # ordinary periodic motion never reaches this path.
            self.ik.set_authoritative_arm_joints_rad(ik_seed.tolist())
            timing = CandidateComputationTiming(
                seed_fk_ms=seed_fk_ns / 1e6,
                pre_ik_jacobian_ms=pre_ik_jacobian_ns / 1e6,
                ik_iterations_ms=self.ik.last_position_target_ik_iterations_ns / 1e6,
                ik_final_fk_ms=self.ik.last_position_target_final_fk_ns / 1e6,
                total_ms=(time.perf_counter_ns() - evaluate_started_ns) / 1e6,
                ik_iterations_completed=self.ik.last_position_target_iterations_completed,
            )
            return FeasibilityResult(
                False,
                FeasibilityReason.JOINT_BRANCH_DISCONTINUITY,
                None,
                CandidateMetrics(
                    ik_seed_rad=tuple(float(value) for value in ik_seed),
                    ik_candidate_rad=tuple(float(value) for value in raw_candidate_q),
                    branch_reference_rad=tuple(float(value) for value in branch_reference),
                    episode_winding_rad=self.episode_winding_rad,
                ),
                timing,
            )
        candidate_q = np.asarray(selected_candidate, dtype=np.float64)
        self.ik.set_arm_joints_rad(candidate_q.tolist())
        branch_delta = candidate_q - branch_reference
        joint_target_jump = candidate_q - ik_seed
        joint_limit_risk, joint_limit_outward_indices = (
            _joint_limit_risk_and_outward_indices(
                candidate_q,
                joint_target_jump,
                margin_rad=limits.joint_limit_margin_rad,
                avoidance_zone_rad=limits.joint_limit_avoidance_zone_rad,
            )
        )
        joint_velocity = joint_target_jump / dt
        joint_acceleration = (joint_velocity - self.last_safe_joint_velocity) / dt
        target_delta = np.asarray(target.position_m) - np.asarray(previous_target.position_m)
        target_jump_m = float(np.linalg.norm(target_delta))
        target_rotation_jump_rad = _quaternion_angle(
            target.orientation_xyzw, previous_target.orientation_xyzw
        )
        target_tool_delta = relative_pose(previous_target, target)
        target_tool_rotvec = quaternion_to_rotvec(target_tool_delta.orientation_xyzw)
        target_tool_swing, target_tool_axial_roll = swing_twist_about_local_z(
            target_tool_delta.orientation_xyzw
        )
        target_tool_swing_rad = quaternion_angle_rad(
            target_tool_swing, (0.0, 0.0, 0.0, 1.0)
        )
        phase_started_ns = time.perf_counter_ns()
        displacement = float(
            np.linalg.norm(np.asarray(target.position_m) - np.asarray(self.initial_tcp.position_m))
        )
        workspace_check_ns = time.perf_counter_ns() - phase_started_ns
        phase_started_ns = time.perf_counter_ns()
        condition, sigma_min, jacr = self._jacobian_quality()
        post_ik_jacobian_ns = time.perf_counter_ns() - phase_started_ns
        current_risk = _singularity_risk(current_condition, current_sigma, limits)
        candidate_risk = _singularity_risk(condition, sigma_min, limits)
        risk_delta = candidate_risk - current_risk
        if risk_delta > limits.singularity_direction_hysteresis_ratio:
            singularity_direction = "TOWARD"
        elif risk_delta < -limits.singularity_direction_hysteresis_ratio:
            singularity_direction = "AWAY"
        else:
            singularity_direction = "TANGENT"
        hard_singularity = _hard_singularity(condition, sigma_min, limits)
        current_hard_singularity = _hard_singularity(
            current_condition, current_sigma, limits
        )
        slowdown_region = _slowdown_singularity(condition, sigma_min, limits)
        recovered = (
            condition <= limits.jacobian_recovery_condition
            and sigma_min >= limits.minimum_singular_value_recovery
        )
        if recovered:
            self._singularity_slowdown_latched = False
        elif slowdown_region:
            self._singularity_slowdown_latched = True
        if (
            self._singularity_slowdown_latched
            and singularity_direction == "TANGENT"
            and candidate_risk > current_risk
        ):
            # Small positive risk changes can stay inside the directional
            # hysteresis and be accepted as "tangent" on every cycle while
            # collectively drifting through the slowdown band. Once slowdown
            # is latched, only a candidate that does not increase Jacobian risk
            # may use the tangent path.
            singularity_direction = "TOWARD"
        if hard_singularity:
            singularity_state = "HARD"
        elif self._singularity_slowdown_latched:
            singularity_state = "SLOWDOWN"
        elif abs(float(candidate_q[4])) <= limits.wrist_proximity_warning_rad:
            singularity_state = "PROXIMITY"
        else:
            singularity_state = "NORMAL"
        previous_rotation = quaternion_to_matrix(previous_target.orientation_xyzw)
        j6_axis_in_previous_tool = previous_rotation.T @ jacr[:, self.arm_dof_ids[5]]
        j6_axial_sign = float(j6_axis_in_previous_tool[2])
        j6_expected_delta = (
            target_tool_axial_roll / j6_axial_sign
            if abs(j6_axial_sign) > 1e-9
            else 0.0
        )
        j6_axial_contribution = float(joint_target_jump[5]) * j6_axial_sign
        j6_contribution_ratio = (
            abs(j6_axial_contribution / target_tool_axial_roll)
            # Ratios are not meaningful when the requested twist is only
            # floating-point/filter noise; retain the signed angles themselves.
            if abs(target_tool_axial_roll) >= 1e-4
            else None
        )
        nearest_safe_limit_margin = min(
            min(float(candidate_q[index]) - low, high - float(candidate_q[index]))
            for index, (low, high) in enumerate(
                safe_joint_limits_rad(limits.joint_limit_margin_rad)
            )
        )
        phase_started_ns = time.perf_counter_ns()
        new_contacts = self._contact_pairs(self.ik.data)
        self_collision = any(self._pair_kind(pair) == "self" for pair in new_contacts)
        environment_collision = any(
            self._pair_kind(pair) == "environment" for pair in new_contacts
        )
        contact_distances = [
            float(self.ik.data.contact[index].dist)
            for index in range(self.ik.data.ncon)
            if self._contact_pair(self.ik.data, index) in new_contacts
        ]
        collision_check_ns = time.perf_counter_ns() - phase_started_ns
        limit_blockers = _joint_margin_blockers_allowing_retreat(
            candidate_q,
            branch_reference,
            limits.joint_limit_margin_rad,
        )
        if raw_joint_limit_limited:
            limit_blockers.extend(
                f"joint_{index}_clipped_to_safe_limit"
                for index in raw_limited_joint_indices
            )
        phase_started_ns = time.perf_counter_ns()
        output_prediction: JointOutputPrefilter = self.output_feasibility.prefilter(
            candidate_q,
            generated_monotonic_ns=candidate_generated_ns,
        )
        output_feasibility_ns = time.perf_counter_ns() - phase_started_ns
        remaining_checks_started_ns = time.perf_counter_ns()
        metrics = CandidateMetrics(
            target_displacement_m=displacement,
            target_jump_m=target_jump_m,
            target_rotation_jump_rad=target_rotation_jump_rad,
            tcp_velocity_m_s=target_jump_m / dt,
            tcp_angular_velocity_rad_s=target_rotation_jump_rad / dt,
            ik_error_m=self.ik.target_error_m,
            ik_orientation_error_rad=float(self.ik.target_rotation_error_rad or 0.0),
            maximum_joint_target_jump_rad=float(np.max(np.abs(joint_target_jump))),
            maximum_nonperiodic_joint_target_jump_rad=float(
                max(
                    abs(float(joint_target_jump[index]))
                    for index in range(6)
                    if index not in PERIODIC_JOINT_INDICES
                )
            ),
            maximum_nonperiodic_joint_velocity_rad_s=float(
                max(
                    abs(float(joint_velocity[index]))
                    for index in range(6)
                    if index not in PERIODIC_JOINT_INDICES
                )
            ),
            maximum_nonperiodic_joint_acceleration_rad_s2=float(
                max(
                    abs(float(joint_acceleration[index]))
                    for index in range(6)
                    if index not in PERIODIC_JOINT_INDICES
                )
            ),
            joint_limit_blockers=tuple(limit_blockers),
            jacobian_condition=condition,
            minimum_jacobian_singular_value=sigma_min,
            wrist_bend_from_singularity_rad=abs(float(candidate_q[4])),
            maximum_joint_velocity_rad_s=float(np.max(np.abs(joint_velocity))),
            maximum_joint_acceleration_rad_s2=float(np.max(np.abs(joint_acceleration))),
            output_feasibility_interval_s=output_prediction.interval_ns / 1e9,
            predicted_output_maximum_joint_velocity_rad_s=(
                output_prediction.maximum_velocity_rad_s
            ),
            output_velocity_violating_joint_indices=(
                output_prediction.violating_joint_indices
            ),
            predicted_output_maximum_joint_acceleration_rad_s2=(
                output_prediction.maximum_acceleration_rad_s2
            ),
            output_acceleration_violating_joint_indices=(
                output_prediction.acceleration_violating_joint_indices
            ),
            joint_limit_risk=joint_limit_risk,
            joint_limit_outward_indices=joint_limit_outward_indices,
            self_collision=self_collision,
            environment_collision=environment_collision,
            minimum_new_contact_distance_m=min(contact_distances) if contact_distances else None,
            target_tool_rotation_vector_rad=tuple(float(v) for v in target_tool_rotvec),
            target_tool_swing_rad=target_tool_swing_rad,
            target_tool_axial_roll_rad=target_tool_axial_roll,
            ik_seed_rad=tuple(float(v) for v in ik_seed),
            ik_candidate_rad=tuple(float(v) for v in candidate_q),
            joint_delta_rad=tuple(float(v) for v in joint_target_jump),
            wrist_joint_delta_rad=tuple(float(v) for v in joint_target_jump[3:]),
            j6_expected_delta_rad=j6_expected_delta,
            j6_axial_contribution_rad=j6_axial_contribution,
            j6_axial_contribution_ratio=j6_contribution_ratio,
            nearest_safe_joint_limit_margin_rad=nearest_safe_limit_margin,
            branch_switch=bool(np.max(np.abs(joint_target_jump)) >= math.pi / 2.0),
            current_jacobian_condition=current_condition,
            current_minimum_jacobian_singular_value=current_sigma,
            singularity_risk=candidate_risk,
            current_singularity_risk=current_risk,
            singularity_direction=singularity_direction,
            singularity_state=singularity_state,
            wrist_proximity_warning=bool(
                limits.wrist_proximity_warning_rad > 0.0
                and abs(float(candidate_q[4])) <= limits.wrist_proximity_warning_rad
            ),
            effective_ik_damping=self.ik.last_effective_damping,
            current_hard_singularity=current_hard_singularity,
            hard_stop_required=bool(
                current_hard_singularity and singularity_direction != "AWAY"
            ),
            branch_reference_rad=tuple(float(value) for value in branch_reference),
            branch_delta_rad=tuple(float(value) for value in branch_delta),
            branch_equivalent_offset=branch_offsets,
            episode_winding_rad=self.episode_winding_rad,
        )
        hard_escape = current_hard_singularity and singularity_direction == "AWAY"
        if hard_singularity and not hard_escape:
            reason = FeasibilityReason.NEAR_SINGULARITY
        else:
            reason = classify_candidate(metrics, limits, check_singularity=False)
            if (
                reason is FeasibilityReason.ACCEPTED
                and self._singularity_slowdown_latched
                and singularity_direction == "TOWARD"
            ):
                reason = FeasibilityReason.SINGULARITY_SLOWDOWN
        minimum_projection_progress_m = max(
            1e-6,
            limits.ik_position_tolerance_m * 0.01,
        )
        boundary_projection_active = bool(
            reason is FeasibilityReason.IK_POSITION_FAILED
            and metrics.joint_limit_outward_indices
            and not metrics.joint_limit_blockers
            and not metrics.self_collision
            and not metrics.environment_collision
            and metrics.ik_orientation_error_rad
            <= limits.ik_orientation_tolerance_rad
            and seed_position_error_m - metrics.ik_error_m
            > minimum_projection_progress_m
        )
        if (boundary_projection_active and self._singularity_slowdown_latched
                and singularity_direction == "TOWARD"):
            # Projection relaxes position residual only, never the directional
            # singularity gate that an exact IK solution must also satisfy.
            boundary_projection_active = False
            reason = FeasibilityReason.SINGULARITY_SLOWDOWN
        if boundary_projection_active:
            reason = FeasibilityReason.ACCEPTED
            metrics = replace(
                metrics,
                boundary_projection_active=True,
                boundary_projection_error_m=metrics.ik_error_m,
            )
        if (
            compute_deadline_ns is not None
            and time.perf_counter_ns() >= compute_deadline_ns
        ):
            # All candidate checks completed, but too late for this producer
            # cycle. It remains non-authoritative and the session publishes a
            # HOLD_REJECTED heartbeat instead of a late accepted destination.
            # A current-state hard singularity is different: it is already a
            # terminal safety condition, and must not be relabelled as a
            # timing rejection merely because the diagnostic work crossed the
            # producer deadline.
            if not metrics.hard_stop_required:
                reason = FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED
                self.compute_budget_exhausted_count += 1
            self.ik.set_authoritative_arm_joints_rad(ik_seed.tolist())
        remaining_checks_ns = time.perf_counter_ns() - remaining_checks_started_ns
        timing = CandidateComputationTiming(
            seed_fk_ms=seed_fk_ns / 1e6,
            pre_ik_jacobian_ms=pre_ik_jacobian_ns / 1e6,
            ik_iterations_ms=self.ik.last_position_target_ik_iterations_ns / 1e6,
            ik_final_fk_ms=self.ik.last_position_target_final_fk_ns / 1e6,
            post_ik_jacobian_ms=post_ik_jacobian_ns / 1e6,
            workspace_check_ms=workspace_check_ns / 1e6,
            collision_check_ms=collision_check_ns / 1e6,
            output_feasibility_ms=output_feasibility_ns / 1e6,
            remaining_checks_ms=remaining_checks_ns / 1e6,
            total_ms=(time.perf_counter_ns() - evaluate_started_ns) / 1e6,
            ik_iterations_completed=self.ik.last_position_target_iterations_completed,
        )
        result = FeasibilityResult(
            accepted=reason is FeasibilityReason.ACCEPTED,
            reason=reason,
            joint_target_rad=tuple(float(v) for v in candidate_q)
            if reason is FeasibilityReason.ACCEPTED
            else None,
            metrics=metrics,
            timing=timing,
            projected_target=(
                self._kinematic_tcp_pose
                if (
                    boundary_projection_active
                    and reason is FeasibilityReason.ACCEPTED
                )
                else None
            ),
        )
        if _allow_recovery:
            self._normal_ik_durations_ms.append(timing.ik_iterations_ms)
            if self._should_attempt_joint_limit_recovery(result):
                recovered = self._try_joint_limit_recovery(
                    result,
                    target=target,
                    dt=dt,
                    candidate_generated_ns=candidate_generated_ns,
                    compute_deadline_ns=compute_deadline_ns,
                    fresh_measured_joint_position_rad=fresh_measured_joint_position_rad,
                )
                if recovered is not None:
                    return recovered
        if result.accepted:
            self._commit_accepted_result(
                result,
                target=target,
                dt=dt,
                generated_monotonic_ns=candidate_generated_ns,
            )
        else:
            # 被拒绝的 IK 候选只用于诊断，恢复到求解前的权威状态。
            self.ik.set_authoritative_arm_joints_rad(ik_seed.tolist())
            self.hold_count += 1
        return result

    def _should_attempt_joint_limit_recovery(self, result: FeasibilityResult) -> bool:
        if self.config.ik_solver_mode != "joint_limit_multibranch":
            return False
        metrics = result.metrics
        if metrics.joint_limit_outward_indices:
            return True
        seed_risk, _ = _joint_limit_risk_and_outward_indices(
            np.asarray(metrics.ik_seed_rad, dtype=np.float64),
            np.zeros(6, dtype=np.float64),
            margin_rad=self.config.feasibility.joint_limit_margin_rad,
            avoidance_zone_rad=self.config.feasibility.joint_limit_avoidance_zone_rad,
        )
        recovery_risk = max(metrics.joint_limit_risk, seed_risk)
        if result.reason in {
            FeasibilityReason.JOINT_LIMIT,
            FeasibilityReason.IK_POSITION_FAILED,
            FeasibilityReason.IK_ORIENTATION_FAILED,
        }:
            return recovery_risk > 0.0
        if (
            result.reason is not FeasibilityReason.ACCEPTED
            or recovery_risk < JOINT_LIMIT_FALLBACK_RISK
        ):
            return False
        if (
            result.joint_target_rad is not None
            and np.allclose(
                np.asarray(result.joint_target_rad, dtype=np.float64),
                np.asarray(metrics.ik_seed_rad, dtype=np.float64),
                rtol=0.0,
                atol=1e-12,
            )
        ):
            # Startup and explicit hold may legitimately begin inside the
            # soft avoidance zone. There is no tangential motion to rescue
            # when the accepted target is exactly the authoritative seed.
            return False
        safe_limits = safe_joint_limits_rad(
            self.config.feasibility.joint_limit_margin_rad
        )
        seed_nearest_margin = min(
            min(
                float(joint) - lower,
                upper - float(joint),
            )
            for joint, (lower, upper) in zip(
                metrics.ik_seed_rad,
                safe_limits,
                strict=True,
            )
        )
        # A primary candidate that already made real inward progress is a
        # valid retreat. Otherwise (for example a tangent-only move that
        # leaves J6 at the boundary), run the bounded recovery seeds.
        return (
            metrics.nearest_safe_joint_limit_margin_rad
            <= seed_nearest_margin + 1e-6
        )

    def _toward_safe_seed(self, seed: np.ndarray) -> np.ndarray:
        """Move only risky joints a bounded amount toward their local interior."""

        result = seed.copy()
        zone = self.config.feasibility.joint_limit_avoidance_zone_rad
        safe_limits = safe_joint_limits_rad(self.config.feasibility.joint_limit_margin_rad)
        step = min(self.config.ik_max_step_rad * 2.0, zone * 0.5)
        if step <= 0.0:
            return result
        for index, (joint, (lower, upper)) in enumerate(zip(seed, safe_limits, strict=True)):
            if joint > upper - zone:
                result[index] = joint - step
            elif joint < lower + zone:
                result[index] = joint + step
        return result

    def _capture_recovery_state(self) -> dict[str, Any]:
        return {
            "last_safe_joint_target": self.last_safe_joint_target.copy(),
            "last_safe_target": self.last_safe_target,
            "last_safe_joint_velocity": self.last_safe_joint_velocity.copy(),
            "output_feasibility": copy.deepcopy(self.output_feasibility),
            "accepted_metrics": list(self.accepted_metrics),
            "singularity_latched": self._singularity_slowdown_latched,
            "synthetic_generated_ns": self._synthetic_generated_monotonic_ns,
            "ik_joints": self.ik.arm_joints_rad.copy(),
            "ik_target_position": self.ik.target_palm_position_m.copy(),
            "ik_target_quaternion": (
                None
                if self.ik.target_palm_quaternion_wxyz is None
                else self.ik.target_palm_quaternion_wxyz.copy()
            ),
            "ik_workspace_limited": self.ik.target_workspace_limited,
            "ik_joint_limit_limited": self.ik.joint_limit_limited,
            "ik_limited_indices": list(self.ik.limited_joint_indices_1_based),
            "ik_joint_limit_risk": self.ik.last_joint_limit_risk,
        }

    def _restore_recovery_state(self, snapshot: dict[str, Any]) -> None:
        self.last_safe_joint_target = snapshot["last_safe_joint_target"].copy()
        self.last_safe_target = snapshot["last_safe_target"]
        self.last_safe_joint_velocity = snapshot["last_safe_joint_velocity"].copy()
        self.output_feasibility = copy.deepcopy(snapshot["output_feasibility"])
        self.accepted_metrics = list(snapshot["accepted_metrics"])
        self._singularity_slowdown_latched = snapshot["singularity_latched"]
        self._synthetic_generated_monotonic_ns = snapshot["synthetic_generated_ns"]
        self.ik.set_authoritative_arm_joints_rad(snapshot["ik_joints"].tolist())
        self.ik.target_palm_position_m = snapshot["ik_target_position"].copy()
        self.ik.target_palm_quaternion_wxyz = (
            None
            if snapshot["ik_target_quaternion"] is None
            else snapshot["ik_target_quaternion"].copy()
        )
        self.ik.target_workspace_limited = snapshot["ik_workspace_limited"]
        self.ik.joint_limit_limited = snapshot["ik_joint_limit_limited"]
        self.ik.limited_joint_indices_1_based = list(snapshot["ik_limited_indices"])
        self.ik.last_joint_limit_risk = snapshot["ik_joint_limit_risk"]
        self.ik._forward()

    def _candidate_score(self, result: FeasibilityResult) -> float:
        metrics = result.metrics
        continuity = max(map(abs, metrics.joint_delta_rad), default=0.0)
        continuity /= max(self.config.feasibility.maximum_joint_target_jump_rad, 1e-6)
        branch_penalty = 1.0 if metrics.branch_switch else 0.0
        if any(metrics.branch_equivalent_offset):
            branch_penalty += 0.25
        return (
            continuity
            + metrics.joint_limit_risk
            + metrics.singularity_risk
            + branch_penalty
        )

    def _commit_accepted_result(
        self,
        result: FeasibilityResult,
        *,
        target: Pose6D,
        dt: float,
        generated_monotonic_ns: int,
    ) -> None:
        assert result.joint_target_rad is not None
        candidate_q = np.asarray(result.joint_target_rad, dtype=np.float64)
        previous_q = self.last_safe_joint_target.copy()
        committed_target = (
            target
            if result.projected_target is None
            else result.projected_target
        )
        prefilter = self.output_feasibility.prefilter(
            candidate_q,
            generated_monotonic_ns=generated_monotonic_ns,
        )
        self.output_feasibility.commit_prefilter(
            candidate_q,
            generated_monotonic_ns=generated_monotonic_ns,
            prefilter=prefilter,
        )
        self.ik.set_authoritative_arm_joints_rad(candidate_q.tolist())
        self.ik.target_palm_position_m = np.asarray(
            committed_target.position_m, dtype=np.float64
        )
        self.ik.target_palm_quaternion_wxyz = (
            None
            if not self.config.mapping.orientation_enabled
            else np.asarray(
                [
                    committed_target.orientation_xyzw[3],
                    *committed_target.orientation_xyzw[:3],
                ],
                dtype=np.float64,
            )
        )
        self.ik._forward()
        self.last_safe_joint_target = candidate_q
        self.last_safe_joint_velocity = (candidate_q - previous_q) / max(dt, 1e-6)
        self.last_safe_target = committed_target
        self.accepted_metrics.append(result.metrics)

    def _try_joint_limit_recovery(
        self,
        primary: FeasibilityResult,
        *,
        target: Pose6D,
        dt: float,
        candidate_generated_ns: int,
        compute_deadline_ns: int | None,
        fresh_measured_joint_position_rad: Sequence[float] | None,
    ) -> FeasibilityResult | None:
        recovery_started_ns = time.perf_counter_ns()
        self.joint_limit_recovery_count += 1
        snapshot = self._capture_recovery_state()
        base_seed = snapshot["last_safe_joint_target"].copy()
        seeds = (base_seed, self._toward_safe_seed(base_seed))
        candidates = [primary]
        attempted_seeds = 1
        solved_candidates = int(primary.accepted)
        far_alternate_found = False
        recovery_budget_exhausted = False

        for seed in seeds[1:]:
            if compute_deadline_ns is not None and time.perf_counter_ns() >= compute_deadline_ns:
                self.recovery_compute_budget_exhausted_count += 1
                recovery_budget_exhausted = True
                break
            self.last_safe_joint_target = seed.copy()
            self.ik.set_authoritative_arm_joints_rad(seed.tolist())
            trial = self.evaluate(
                target,
                dt_s=dt,
                generated_monotonic_ns=candidate_generated_ns,
                compute_deadline_ns=compute_deadline_ns,
                fresh_measured_joint_position_rad=fresh_measured_joint_position_rad,
                _allow_recovery=False,
            )
            attempted_seeds += 1
            candidates.append(trial)
            solved_candidates += int(trial.accepted)
            if trial.reason in {
                FeasibilityReason.TARGET_JUMP,
                FeasibilityReason.JOINT_BRANCH_DISCONTINUITY,
            }:
                far_alternate_found = True
            if trial.reason is FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED:
                self.recovery_compute_budget_exhausted_count += 1
                recovery_budget_exhausted = True
                break
            self._restore_recovery_state(snapshot)

        self._restore_recovery_state(snapshot)
        duration_ms = (time.perf_counter_ns() - recovery_started_ns) / 1e6
        self._recovery_durations_ms.append(duration_ms)
        self.recovery_attempted_seed_count += attempted_seeds
        self.recovery_solved_candidate_count += solved_candidates
        # An alternate solver seed is not the committed arm state.
        accepted = [
            candidate for candidate in candidates
            if candidate.accepted and (
                candidate is primary
                or primary.metrics.current_hard_singularity
                or not _hard_singularity(
                    candidate.metrics.jacobian_condition,
                    candidate.metrics.minimum_jacobian_singular_value,
                    self.config.feasibility,
                )
            ) and (
                candidate is primary
                or (
                    not _slowdown_singularity(
                        candidate.metrics.jacobian_condition,
                        candidate.metrics.minimum_jacobian_singular_value,
                        self.config.feasibility,
                    )
                    and not primary.metrics.current_hard_singularity
                )
                or _singularity_risk(
                    candidate.metrics.jacobian_condition,
                    candidate.metrics.minimum_jacobian_singular_value,
                    self.config.feasibility,
                ) <= primary.metrics.current_singularity_risk
            )
        ]
        alternative_available = (
            len(accepted) > int(primary.accepted) or far_alternate_found
        )
        if accepted:
            best = min(accepted, key=self._candidate_score)
        else:
            best = None
        clearly_better = bool(
            best is not None
            and primary.accepted
            and best is not primary
            and self._candidate_score(best) + 0.05 < self._candidate_score(primary)
            and (
                best.metrics.joint_limit_risk + 0.05 < primary.metrics.joint_limit_risk
                or best.metrics.singularity_risk + 0.05 < primary.metrics.singularity_risk
            )
        )
        selected = best if best is not None and (not primary.accepted or clearly_better) else primary
        if selected is primary:
            disposition = (
                "ALTERNATE_BRANCH_FOUND_BUT_NOT_CONTINUOUSLY_SWITCHABLE"
                if far_alternate_found
                else ("ACCEPTED_PRIMARY" if primary.accepted else "PHYSICALLY/LOCALLY_NO_SAFE_SOLUTION")
            )
        else:
            disposition = "ALTERNATE_SELECTED"
            self.recovery_selected_alternate_count += 1
        if far_alternate_found:
            self.far_alternate_branch_count += 1
        metrics = replace(
            selected.metrics,
            recovery_triggered=True,
            recovery_attempted_seeds=attempted_seeds,
            recovery_solved_candidates=solved_candidates,
            alternative_branch_available=alternative_available,
            far_alternate_branch_found=far_alternate_found,
            recovery_disposition=disposition,
        )
        if recovery_budget_exhausted and not selected.accepted:
            selected = replace(
                selected,
                reason=FeasibilityReason.CONTROL_COMPUTE_BUDGET_EXHAUSTED,
            )
        selected = replace(
            selected,
            metrics=metrics,
            timing=replace(
                selected.timing,
                recovery_ms=duration_ms,
                total_ms=selected.timing.total_ms + duration_ms,
            ),
        )
        if selected.accepted:
            self._commit_accepted_result(
                selected,
                target=target,
                dt=dt,
                generated_monotonic_ns=candidate_generated_ns,
            )
        else:
            self.ik.set_authoritative_arm_joints_rad(base_seed.tolist())
            self.hold_count += 1
        return selected

    def _jacobian_quality(self) -> tuple[float, float, np.ndarray]:
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.ik.data, jacp, jacr, self.palm_body_id)
        position_jacobian = jacp[:, self.arm_dof_ids]
        spatial_jacobian = (
            np.vstack(
                (
                    position_jacobian,
                    self.jacobian_rotation_characteristic_length_m
                    * jacr[:, self.arm_dof_ids],
                )
            )
            if self.config.mapping.orientation_enabled
            else position_jacobian
        )
        singular_values = np.linalg.svd(spatial_jacobian, compute_uv=False)
        sigma_min = float(singular_values[-1])
        return (
            float(singular_values[0] / max(sigma_min, 1e-12)),
            sigma_min,
            jacr,
        )

    @staticmethod
    def _timing_percentiles(values: deque[float]) -> dict[str, float]:
        if not values:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        samples = np.asarray(tuple(values), dtype=np.float64)
        p50, p95, p99 = np.percentile(samples, (50.0, 95.0, 99.0))
        return {
            "p50": float(p50),
            "p95": float(p95),
            "p99": float(p99),
            "max": float(np.max(samples)),
        }

    def metrics_report(self) -> dict[str, Any]:
        metrics = self.accepted_metrics
        report = {
            "ik_success_rate": None,
            "maximum_jacobian_condition": max((m.jacobian_condition for m in metrics), default=None),
            "minimum_jacobian_singular_value": min(
                (m.minimum_jacobian_singular_value for m in metrics), default=None
            ),
            "maximum_tcp_displacement_m": max(
                (m.target_displacement_m for m in metrics), default=0.0
            ),
            "maximum_tcp_velocity_m_s": max((m.tcp_velocity_m_s for m in metrics), default=0.0),
            "maximum_joint_velocity_rad_s": max(
                (m.maximum_joint_velocity_rad_s for m in metrics), default=0.0
            ),
            "maximum_joint_acceleration_rad_s2": max(
                (m.maximum_joint_acceleration_rad_s2 for m in metrics), default=0.0
            ),
            "minimum_collision_distance_m": min(
                (
                    m.minimum_new_contact_distance_m
                    for m in metrics
                    if m.minimum_new_contact_distance_m is not None
                ),
                default=None,
            ),
            "maximum_periodic_joint_winding_rad": self.maximum_periodic_joint_winding_rad,
            "episode_winding_rad": self.episode_winding_rad,
            # Kept under the existing key for report compatibility.  This is
            # diagnostic threshold state, never a physical position guard.
            "episode_winding_guard_tripped": self._episode_winding_fault,
            "ik_solver_mode": self.config.ik_solver_mode,
            "normal_ik_duration_ms": self._timing_percentiles(
                self._normal_ik_durations_ms
            ),
            "recovery_duration_ms": self._timing_percentiles(
                self._recovery_durations_ms
            ),
            "joint_limit_recovery_count": self.joint_limit_recovery_count,
            "recovery_attempted_seeds": self.recovery_attempted_seed_count,
            "recovery_solved_candidates": self.recovery_solved_candidate_count,
            "recovery_selected_alternates": self.recovery_selected_alternate_count,
            "far_alternate_branches_found": self.far_alternate_branch_count,
            "recovery_compute_budget_exhausted": (
                self.recovery_compute_budget_exhausted_count
            ),
            "compute_budget_exhausted": self.compute_budget_exhausted_count,
            "hold_count": self.hold_count,
        }
        if hasattr(self, "tracking_errors_m"):
            report["maximum_desired_to_simulated_tcp_error_m"] = max(
                self.tracking_errors_m, default=0.0
            )
            report["peak_actual_joint_velocity_rad_s"] = self.peak_actual_joint_velocity_rad_s.tolist()
            report["simulated_velocity_limit_hits_per_joint"] = self.command_velocity_limit_hits.tolist()
            report["simulated_acceleration_limit_hits_per_joint"] = self.command_acceleration_limit_hits.tolist()
            report["simulated_jerk_limit_hits_per_joint"] = self.command_jerk_limit_hits.tolist()
        return report

    def _contact_pairs(self, data: mujoco.MjData) -> set[tuple[int, int]]:
        return {self._contact_pair(data, index) for index in range(data.ncon)}

    def _require_contact_free_authoritative_state(self, context: str) -> None:
        contacts = self._contact_pairs(self.ik.data)
        if not contacts:
            return
        descriptions = []
        for geom1, geom2 in sorted(contacts):
            names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                or f"geom_{geom_id}"
                for geom_id in (geom1, geom2)
            ]
            descriptions.append("/".join(names))
        raise ValueError(
            f"{context} contains collision contacts: {', '.join(descriptions)}"
        )

    @staticmethod
    def _contact_pair(data: mujoco.MjData, index: int) -> tuple[int, int]:
        contact = data.contact[index]
        return tuple(sorted((int(contact.geom1), int(contact.geom2))))

    def _pair_kind(self, pair: tuple[int, int]) -> str:
        robot = [self._is_robot_geom(geom_id) for geom_id in pair]
        return "self" if all(robot) else "environment"

    def _is_robot_geom(self, geom_id: int) -> bool:
        body_id = int(self.model.geom_bodyid[geom_id])
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        return name.startswith("jaka_") or name.startswith("rh56_")


class JakaMujocoSimulation(SharedJakaTargetGenerator):
    """MuJoCo plant adapter layered after shared kinematic target generation."""

    def __init__(self, config: ReplayConfig, *, mjcf_path: str | Path | None = None) -> None:
        super().__init__(config, mjcf_path=mjcf_path)
        simulation_values = config.raw.get("simulation", {})
        if config.zero_gravity:
            self.model.opt.gravity[:] = 0.0
        integrator = str(simulation_values.get("integrator", "implicitfast")).lower()
        if integrator != "implicitfast":
            raise ValueError("Quest/JAKA simulation requires the implicitfast integrator")
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.data = mujoco.MjData(self.model)
        self.arm_actuator_ids = np.asarray(
            [
                self._required_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_act")
                for name in MJCF_ARM_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.hand_actuator_names = (
            "rh56_R_thumb_MCP_joint1_act",
            "rh56_R_thumb_MCP_joint2_act",
            "rh56_R_index_MCP_joint_act",
            "rh56_R_middle_MCP_joint_act",
            "rh56_R_ring_MCP_joint_act",
            "rh56_R_pinky_MCP_joint_act",
        )
        self.hand_actuator_ids = np.asarray(
            [
                actuator_id
                for name in self.hand_actuator_names
                if (actuator_id := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)) >= 0
            ],
            dtype=np.int32,
        )
        self.hand_available = len(self.hand_actuator_ids) == 6
        self.hand_ctrl_ranges = (
            self.model.actuator_ctrlrange[self.hand_actuator_ids].copy()
            if self.hand_available
            else np.empty((0, 2), dtype=np.float64)
        )
        self._set_position_actuator_gains(
            self.arm_actuator_ids,
            kp=float(simulation_values.get("arm_position_kp", 40.0)),
            kv=float(simulation_values.get("arm_position_kv", 0.0)),
        )
        if self.hand_available:
            self._set_position_actuator_gains(
                self.hand_actuator_ids,
                kp=float(simulation_values.get("hand_position_kp", 8.0)),
                kv=float(simulation_values.get("hand_position_kv", 0.0)),
            )
        self.data.qpos[self.arm_qpos_ids] = config.initial_arm_joints_rad
        self.data.ctrl[self.arm_actuator_ids] = config.initial_arm_joints_rad
        mujoco.mj_forward(self.model, self.data)
        self.commanded_joint_target = self.last_safe_joint_target.copy()
        self.commanded_joint_velocity = np.zeros(6, dtype=np.float64)
        self.commanded_joint_acceleration = np.zeros(6, dtype=np.float64)
        self.commanded_hand_target = np.zeros(6, dtype=np.float64)
        self.commanded_hand_velocity = np.zeros(6, dtype=np.float64)
        self.tracking_errors_m: list[float] = []
        self.peak_actual_joint_velocity_rad_s = np.zeros(6, dtype=np.float64)
        self.command_velocity_limit_hits = np.zeros(6, dtype=np.int64)
        self.command_acceleration_limit_hits = np.zeros(6, dtype=np.int64)
        self.command_jerk_limit_hits = np.zeros(6, dtype=np.int64)
        self.arm_output_mode = "shaped-500hz"
        self.desired_marker_mocap_id = self._mocap_id(DESIRED_MARKER_BODY)
        self.actual_marker_mocap_id = self._mocap_id(ACTUAL_MARKER_BODY)

    def _set_position_actuator_gains(
        self, actuator_ids: np.ndarray, *, kp: float, kv: float
    ) -> None:
        if not math.isfinite(kp) or kp <= 0.0:
            raise ValueError("simulation position-actuator kp must be finite and positive")
        if not math.isfinite(kv) or kv < 0.0:
            raise ValueError("simulation position-actuator kv must be finite and non-negative")
        self.model.actuator_gainprm[actuator_ids, 0] = kp
        self.model.actuator_biasprm[actuator_ids, 1] = -kp
        self.model.actuator_biasprm[actuator_ids, 2] = -kv

    def _mocap_id(self, body_name: str) -> int:
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        return -1 if body < 0 else int(self.model.body_mocapid[body])

    @property
    def current_tcp_pose(self) -> Pose6D:
        quat_wxyz = np.zeros(4)
        mujoco.mju_mat2Quat(quat_wxyz, self.data.xmat[self.palm_body_id])
        return Pose6D(
            tuple(float(value) for value in self.data.xpos[self.palm_body_id]),
            (float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]), float(quat_wxyz[0])),
        )

    @property
    def arm_joints_rad(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_ids].copy()

    def synchronize_authoritative_arm_joints(self, joints_rad: list[float]) -> None:
        joints = np.asarray(joints_rad, dtype=np.float64)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise ValueError("authoritative arm state must contain six finite radians")
        self.data.qpos[self.arm_qpos_ids] = joints
        self.data.ctrl[self.arm_actuator_ids] = joints
        mujoco.mj_forward(self.model, self.data)
        super().synchronize_authoritative_arm_joints(joints.tolist())
        self.commanded_joint_target = joints.copy()
        self.commanded_joint_velocity[:] = 0.0
        self.commanded_joint_acceleration[:] = 0.0

    def capture_reference(self) -> Pose6D:
        SharedJakaTargetGenerator.synchronize_authoritative_arm_joints(
            self, self.arm_joints_rad.tolist()
        )
        current = SharedJakaTargetGenerator.capture_reference(self)
        self.commanded_joint_target = self.arm_joints_rad
        self.commanded_joint_velocity[:] = 0.0
        self.commanded_joint_acceleration[:] = 0.0
        self.data.ctrl[self.arm_actuator_ids] = self.commanded_joint_target
        self.tracking_errors_m.clear()
        self.peak_actual_joint_velocity_rad_s[:] = 0.0
        self.command_velocity_limit_hits[:] = 0
        self.command_acceleration_limit_hits[:] = 0
        self.command_jerk_limit_hits[:] = 0
        return current

    def set_accepted_arm_joint_target(self, joints_rad: tuple[float, ...]) -> None:
        """MuJoCo output boundary; no mapping, filtering, IK, or shaping occurs here."""

        joints = np.asarray(joints_rad, dtype=np.float64)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise ValueError("accepted arm target must contain six finite joint radians")
        self.commanded_joint_target = joints.copy()

    def set_accepted_arm_tcp_pose(self, pose: Any) -> None:
        self.last_safe_target = Pose6D(
            tuple(float(value) for value in pose.position_m),
            tuple(float(value) for value in pose.orientation_xyzw),
        )

    def enable_direct_125hz_arm_output(self) -> None:
        if float(self.data.time) != 0.0:
            raise RuntimeError("arm output mode must be selected before simulation starts")
        self.arm_output_mode = "jaka-equivalent-125hz"
        self.commanded_joint_velocity[:] = 0.0
        self.commanded_joint_acceleration[:] = 0.0

    def set_emitted_arm_joint_target(self, joints_rad: tuple[float, ...]) -> None:
        if self.arm_output_mode != "jaka-equivalent-125hz":
            raise RuntimeError("direct arm commands require jaka-equivalent-125hz mode")
        joints = np.asarray(joints_rad, dtype=np.float64)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise ValueError("emitted arm target must contain six finite joint radians")
        self.commanded_joint_target = joints.copy()
        self.data.ctrl[self.arm_actuator_ids] = joints

    def set_hand_actuator_target(self, targets_rad: Mapping[str, float]) -> None:
        """Set only the six simulated RH56 actuator goals in explicit model order."""

        if not self.hand_available:
            raise RuntimeError("this arm-only simulation has no RH56 actuator path")

        order = ("thumb_lateral", "thumb_close", "index", "middle", "ring", "pinky")
        values = np.asarray([float(targets_rad[name]) for name in order], dtype=np.float64)
        if values.shape != (6,) or not np.all(np.isfinite(values)):
            raise ValueError("RH56 simulated actuator target must contain six finite values")
        lower = self.hand_ctrl_ranges[:, 0]
        upper = self.hand_ctrl_ranges[:, 1]
        if np.any(values < lower - 1e-9) or np.any(values > upper + 1e-9):
            raise ValueError("RH56 simulated actuator target violates project model limits")
        self.commanded_hand_target = values

    def step(self, dt_s: float) -> None:
        steps = max(0, int(round(max(0.0, dt_s) / self.model.opt.timestep)))
        for _ in range(steps):
            timestep = float(self.model.opt.timestep)
            if self.arm_output_mode == "shaped-500hz":
                limits = self.config.command_limits
                omega = limits.position_tracking_frequency_rad_s
                desired_jerk = (
                    omega**3 * (self.commanded_joint_target - self.data.ctrl[self.arm_actuator_ids])
                    - 3.0 * omega**2 * self.commanded_joint_velocity
                    - 3.0 * omega * self.commanded_joint_acceleration
                )
                bounded_jerk = np.clip(
                    desired_jerk, -limits.maximum_jerk_rad_s3, limits.maximum_jerk_rad_s3
                )
                acceleration_unbounded = self.commanded_joint_acceleration + bounded_jerk * timestep
                acceleration_bounded = np.clip(
                    acceleration_unbounded,
                    -limits.maximum_acceleration_rad_s2,
                    limits.maximum_acceleration_rad_s2,
                )
                velocity_unbounded = self.commanded_joint_velocity + acceleration_bounded * timestep
                velocity_bounds = np.asarray(limits.velocity_boundaries_rad_s, dtype=float)
                self.command_jerk_limit_hits += np.abs(desired_jerk) > limits.maximum_jerk_rad_s3
                self.command_acceleration_limit_hits += (
                    np.abs(acceleration_unbounded) > limits.maximum_acceleration_rad_s2
                )
                self.command_velocity_limit_hits += np.abs(velocity_unbounded) > velocity_bounds
                position, velocity, acceleration = jerk_limited_position_step(
                    self.data.ctrl[self.arm_actuator_ids],
                    self.commanded_joint_target,
                    self.commanded_joint_velocity,
                    self.commanded_joint_acceleration,
                    dt_s=timestep,
                    limits=self.config.command_limits,
                )
                self.data.ctrl[self.arm_actuator_ids] = position
                self.commanded_joint_velocity = velocity
                self.commanded_joint_acceleration = acceleration
            if self.hand_available:
                hand_error = self.commanded_hand_target - self.data.ctrl[self.hand_actuator_ids]
                desired_hand_velocity = np.clip(hand_error / timestep, -4.0, 4.0)
                self.commanded_hand_velocity += np.clip(
                    desired_hand_velocity - self.commanded_hand_velocity,
                    -40.0 * timestep,
                    40.0 * timestep,
                )
                hand_increment = self.commanded_hand_velocity * timestep
                hand_increment = np.where(
                    np.abs(hand_increment) > np.abs(hand_error), hand_error, hand_increment
                )
                self.data.ctrl[self.hand_actuator_ids] += hand_increment
            mujoco.mj_step(self.model, self.data)
            self.peak_actual_joint_velocity_rad_s = np.maximum(
                self.peak_actual_joint_velocity_rad_s,
                np.abs(self.data.qvel[self.arm_dof_ids]),
            )
        self.tracking_errors_m.append(
            float(
                np.linalg.norm(
                    np.asarray(self.last_safe_target.position_m)
                    - np.asarray(self.current_tcp_pose.position_m)
                )
            )
        )
        self.update_markers(self.last_safe_target)

    def update_markers(self, desired: Pose6D | None) -> None:
        actual = self.current_tcp_pose
        if self.actual_marker_mocap_id >= 0:
            self.data.mocap_pos[self.actual_marker_mocap_id] = actual.position_m
            self.data.mocap_quat[self.actual_marker_mocap_id] = (
                actual.orientation_xyzw[3],
                actual.orientation_xyzw[0],
                actual.orientation_xyzw[1],
                actual.orientation_xyzw[2],
            )
        if self.desired_marker_mocap_id >= 0:
            marker = actual if desired is None else desired
            self.data.mocap_pos[self.desired_marker_mocap_id] = marker.position_m
            self.data.mocap_quat[self.desired_marker_mocap_id] = (
                marker.orientation_xyzw[3],
                marker.orientation_xyzw[0],
                marker.orientation_xyzw[1],
                marker.orientation_xyzw[2],
            )
        mujoco.mj_forward(self.model, self.data)


class QuestJakaReplaySession:
    def __init__(self, config: ReplayConfig, simulation: JakaMujocoSimulation) -> None:
        self.config = config
        self.simulation = simulation
        self.assembler = HtsCanonicalAssembler(stale_after_s=config.stale_after_s)
        self.operator = RightHandOperatorPipeline(
            RightHandOperatorConfig(
                stale_after_s=config.stale_after_s,
                translation_scale=(1.0, 1.0, 1.0),
                orientation_mapping="relative",
                orientation_scale=1.0,
                filter_time_constant_s=0.02,
                jump_reject_translation_m=config.mapping.maximum_operator_displacement_m,
                jump_reject_rotation_rad=math.radians(60.0),
                workspace_min_m=(-config.mapping.maximum_operator_displacement_m,) * 3,
                workspace_max_m=(config.mapping.maximum_operator_displacement_m,) * 3,
            )
        )
        self.mapper = ProvisionalOperatorToRobotMapper(config.mapping)
        self.rejections: Counter[str] = Counter()
        self.frame_count = 0
        self.valid_input_frames = 0
        self.invalid_input_events = 0
        self.accepted_targets = 0
        self.ik_attempts = 0
        self.ik_successes = 0
        self._next_engagement = 0
        self._armed_at_sequence: int | None = None
        self._last_right_sequence: int | None = None
        self._last_event_ns: int | None = None
        self._last_right_event_ns: int | None = None
        self._first_event_ns: int | None = None
        self.axis_rows: list[tuple[float, tuple[float, ...], tuple[float, ...]]] = []
        self.right_hand_valid = False
        self.last_reason = FeasibilityReason.DISENGAGED.value
        self._scheduled_capture_pending = False
        self.event_records: list[dict[str, Any]] = []

    def process(self, datagram: ReceivedHtsDatagram) -> None:
        if self._first_event_ns is None:
            self._first_event_ns = datagram.receive_monotonic_ns
        elapsed = (datagram.receive_monotonic_ns - self._first_event_ns) / 1e9
        self._last_event_ns = datagram.receive_monotonic_ns
        try:
            state = self.assembler.ingest(
                parse_hts_datagram(datagram.payload),
                receive_monotonic_ns=datagram.receive_monotonic_ns,
                source_endpoint=datagram.source_endpoint,
                datagram_size=len(datagram.payload),
            )
        except SerializationError:
            self.operator.force_fault(
                timestamp_monotonic_ns=datagram.receive_monotonic_ns,
                reason="malformed_recorded_datagram",
            )
            self.mapper.clear_reference()
            self.invalid_input_events += 1
            self.rejections[FeasibilityReason.INPUT_INVALID.value] += 1
            return

        right = state.right
        self.right_hand_valid = right.tracking_valid
        new_right = (
            right.host_sequence_number is not None
            and right.host_sequence_number != self._last_right_sequence
        )
        if new_right:
            dt = (
                self.simulation.model.opt.timestep
                if self._last_right_event_ns is None
                else max(
                    self.simulation.model.opt.timestep,
                    (datagram.receive_monotonic_ns - self._last_right_event_ns) / 1e9,
                )
            )
            self._last_right_event_ns = datagram.receive_monotonic_ns
            self._last_right_sequence = right.host_sequence_number
            self.frame_count += 1
            if right.tracking_valid and len(right.joints) == 21:
                self.valid_input_frames += 1

        engage = False
        capture = False
        if (
            self._next_engagement < len(self.config.engagement_schedule_s)
            and elapsed >= self.config.engagement_schedule_s[self._next_engagement]
            and self.operator.state is OperatorInputState.DISENGAGED
            and right.tracking_valid
        ):
            engage = True
            self._armed_at_sequence = right.host_sequence_number
            self._scheduled_capture_pending = True
            self._next_engagement += 1
        elif (
            self._scheduled_capture_pending
            and
            self.operator.state is OperatorInputState.ARMED_REFERENCE_CAPTURE
            and new_right
            and right.tracking_valid
            and right.host_sequence_number != self._armed_at_sequence
        ):
            capture = True

        transitions_before = len(self.operator.transitions)
        operator_output = self.operator.step(
            state,
            engage_request=engage,
            capture_reference_request=capture,
        )
        new_transitions = self.operator.transitions[transitions_before:]
        for transition in new_transitions:
            if transition.current is OperatorInputState.DISENGAGED:
                self.mapper.clear_reference()
                self.invalid_input_events += 1
                self.rejections[FeasibilityReason.INPUT_INVALID.value] += 1
                self.last_reason = transition.reason

        if operator_output.reason == "reference_captured":
            self._scheduled_capture_pending = False
            self.mapper.capture_robot_reference(self.simulation.capture_reference())
        if not new_right and operator_output.reason != "reference_captured":
            return
        if not operator_output.valid_for_mapping:
            if new_right:
                self.rejections[FeasibilityReason.DISENGAGED.value] += 1
                self.last_reason = operator_output.reason
                self.event_records.append(
                    {
                        "elapsed_s": elapsed,
                        "input_sequence": right.host_sequence_number,
                        "state": self.operator.state.value,
                        "accepted": False,
                        "reason": FeasibilityReason.DISENGAGED.value,
                    }
                )
            return
        try:
            desired = self.mapper.map(operator_output)
        except MappingRejection as exc:
            self.event_records.append(
                {
                    "elapsed_s": elapsed,
                    "input_sequence": right.host_sequence_number,
                    "state": self.operator.state.value,
                    "accepted": False,
                    "reason": exc.reason,
                }
            )
            self._reject(datagram.receive_monotonic_ns, exc.reason)
            return
        self.ik_attempts += 1
        result = self.simulation.evaluate(desired, dt_s=dt)
        if result.metrics.ik_error_m <= self.config.feasibility.ik_position_tolerance_m:
            self.ik_successes += 1
        if not result.accepted:
            self.event_records.append(
                {
                    "elapsed_s": elapsed,
                    "input_sequence": right.host_sequence_number,
                    "state": self.operator.state.value,
                    "accepted": False,
                    "reason": result.reason.value,
                    "desired_tcp": {
                        "position_m": desired.position_m,
                        "orientation_xyzw": desired.orientation_xyzw,
                    },
                    "simulated_tcp_position_m": self.simulation.current_tcp_pose.position_m,
                    "metrics": asdict(result.metrics),
                }
            )
            self._reject(datagram.receive_monotonic_ns, result.reason.value)
            return
        self.accepted_targets += 1
        self.last_reason = FeasibilityReason.ACCEPTED.value
        self.axis_rows.append((elapsed, operator_output.translation_m, desired.position_m))
        self.event_records.append(
            {
                "elapsed_s": elapsed,
                "input_sequence": right.host_sequence_number,
                "state": self.operator.state.value,
                "accepted": True,
                "reason": FeasibilityReason.ACCEPTED.value,
                "operator_delta_m": operator_output.translation_m,
                "desired_tcp": {
                    "position_m": desired.position_m,
                    "orientation_xyzw": desired.orientation_xyzw,
                },
                "joint_target_rad": result.joint_target_rad,
                "simulated_tcp_position_m": self.simulation.current_tcp_pose.position_m,
                "tracking_error_m": float(
                    np.linalg.norm(
                        np.asarray(desired.position_m)
                        - np.asarray(self.simulation.current_tcp_pose.position_m)
                    )
                ),
                "metrics": asdict(result.metrics),
            }
        )

    def _reject(self, timestamp_ns: int, reason: str) -> None:
        self.rejections[reason] += 1
        self.last_reason = reason
        self.operator.force_fault(timestamp_monotonic_ns=timestamp_ns, reason=reason)
        self.mapper.clear_reference()

    def report(self, *, replay_source: str) -> dict[str, Any]:
        metrics = self.simulation.metrics_report()
        metrics["ik_success_rate"] = (
            None if self.ik_attempts == 0 else self.ik_successes / self.ik_attempts
        )
        return {
            "schema_version": "quest_jaka_offline_sim_report.v1",
            "replay_source": str(Path(replay_source).resolve()),
            "frame_count": self.frame_count,
            "valid_input_frames": self.valid_input_frames,
            "invalid_input_events": self.invalid_input_events,
            "engagement_transitions": [
                {
                    "timestamp_monotonic_ns": row.timestamp_monotonic_ns,
                    "previous": row.previous.value,
                    "current": row.current.value,
                    "reason": row.reason,
                }
                for row in self.operator.transitions
            ],
            "final_state": self.operator.state.value,
            "accepted_target_count": self.accepted_targets,
            "rejection_counts_by_reason": dict(sorted(self.rejections.items())),
            "ik_attempts": self.ik_attempts,
            "ik_successes": self.ik_successes,
            **metrics,
            "axis_response_summary": self._axis_summary(),
            "provisional_calibration": {
                "calibration_id": self.config.mapping.calibration_id,
                "calibrated": False,
                "operator_to_robot_basis": self.config.mapping.operator_to_robot_basis,
                "translation_scale_per_axis": self.config.mapping.translation_scale_per_axis,
                "orientation_enabled": self.config.mapping.orientation_enabled,
            },
            "rejected_sample_action": "DISENGAGE_AND_HOLD_LAST_SAFE_SIMULATED_TARGET",
            "hardware_connections": False,
            "hardware_commands": False,
        }

    def _axis_summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for label, operator_axis in (
            ("right_hand_left_right_s", 0),
            ("right_hand_forward_backward_s", 2),
            ("right_hand_up_down_s", 1),
        ):
            window = self.config.axis_analysis.get(label)
            if window is None:
                result[label] = {"status": "NOT_PRESENT_OR_NOT_INDEPENDENTLY_RECORDED"}
                continue
            rows = [row for row in self.axis_rows if float(window[0]) <= row[0] < float(window[1])]
            if len(rows) < 2:
                result[label] = {"status": "INSUFFICIENT_ACCEPTED_TARGETS"}
                continue
            robot = np.asarray([row[2] for row in rows])
            operator = np.asarray([row[1] for row in rows])
            ranges = np.ptp(robot, axis=0)
            dominant = int(np.argmax(ranges))
            correlation = float(np.corrcoef(operator[:, operator_axis], robot[:, dominant])[0, 1])
            result[label] = {
                "status": "OBSERVED",
                "dominant_robot_base_axis": ("X", "Y", "Z")[dominant],
                "robot_axis_ranges_m": [float(value) for value in ranges],
                "operator_to_robot_sign": "positive" if correlation >= 0 else "negative",
                "correlation": correlation,
                "accepted_samples": len(rows),
            }
            if label == "right_hand_left_right_s":
                result[label]["direction_note"] = (
                    "hand right (+canonical X) produces +robot-base X"
                )
            elif label == "right_hand_forward_backward_s":
                result[label]["direction_note"] = (
                    "hand forward (-canonical Z) produces -robot-base Y"
                )
        return result


def _quaternion_angle(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    dot = min(1.0, abs(float(np.dot(left, right))))
    return 2.0 * math.acos(dot)
