"""Strict XRobo source contract parser for future physical arm input.

This module only validates incoming XRobo data. It does not authorize motion.
Stock XRobo frames intentionally fail closed until the Quest sender provides
real tracking and source-continuity metadata.
"""
from __future__ import annotations

import json
import math
from typing import Any

from motion_input.xrobo import parse_tracking

CONTRACT_VERSION = 1


def _strict_int(value: object, *, minimum: int = 0) -> bool:
    # bool is a subclass of int; reject it explicitly.
    return type(value) is int and value >= minimum


def _parse_pose(
    value: object, *, name: str
) -> tuple[list[float], list[float]]:
    if not isinstance(value, str):
        raise ValueError(f"{name}_pose_missing")

    try:
        values = [float(part) for part in value.split(",")]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}_pose_invalid") from exc

    if len(values) != 7 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name}_pose_invalid")

    quaternion = values[3:]
    norm = math.sqrt(sum(v * v for v in quaternion))

    if abs(norm - 1.0) > 1e-3:
        raise ValueError(f"{name}_quaternion_not_unit")

    return values[:3], [v / norm for v in quaternion]


def parse_hardware_tracking(raw: str) -> dict[str, Any] | None:
    """Parse the explicit Quest-side physical-input contract.

    Required fields inside the JSON object encoded by envelope["value"]:
      teleop.contractVersion
      teleop.sourceSession
      teleop.sourceSequence
      teleop.sourceMonotonicNs
      teleop.trackingOriginGeneration
      teleop.sameReferenceSpace
      teleop.recentered
      Controller.right.tracking.connected
      Controller.right.tracking.positionTracked
      Controller.right.tracking.orientationTracked
      Head.tracking.positionTracked
      Head.tracking.orientationTracked

    Tracking flags must originate from real XR runtime state. They must not
    be inferred from nonzero poses, Head.status, or host callback counts.
    """
    envelope = json.loads(raw)

    if not isinstance(envelope, dict):
        raise ValueError("native_envelope_invalid")

    if envelope.get("functionName") != "Tracking":
        return None

    value_raw = envelope.get("value")
    if not isinstance(value_raw, str):
        raise ValueError("native_tracking_value_missing")

    value = json.loads(value_raw)
    if not isinstance(value, dict):
        raise ValueError("native_tracking_value_invalid")

    # Reuse the repository's existing numeric and range validation.
    parsed = parse_tracking(raw)
    if parsed is None:
        return None

    teleop = value.get("teleop")
    if not isinstance(teleop, dict):
        raise ValueError("physical_contract_metadata_missing")

    version = teleop.get("contractVersion")
    if type(version) is not int or version != CONTRACT_VERSION:
        raise ValueError("physical_contract_version_unsupported")

    source_session = teleop.get("sourceSession")
    if not isinstance(source_session, str) or not source_session.strip():
        raise ValueError("source_session_missing")

    source_sequence = teleop.get("sourceSequence")
    if not _strict_int(source_sequence):
        raise ValueError("source_sequence_missing_or_invalid")

    source_monotonic_ns = teleop.get("sourceMonotonicNs")
    if not _strict_int(source_monotonic_ns, minimum=1):
        raise ValueError("source_monotonic_timestamp_missing_or_invalid")

    origin_generation = teleop.get("trackingOriginGeneration")
    if not _strict_int(origin_generation):
        raise ValueError("tracking_origin_generation_missing_or_invalid")

    same_reference_space = teleop.get("sameReferenceSpace")
    if type(same_reference_space) is not bool or not same_reference_space:
        raise ValueError("head_controller_reference_space_unverified")

    recentered = teleop.get("recentered")
    if type(recentered) is not bool:
        raise ValueError("recenter_event_missing")

    controllers = value.get("Controller")
    right = controllers.get("right") if isinstance(controllers, dict) else None

    if not isinstance(right, dict):
        raise ValueError("right_controller_missing")

    tracking = right.get("tracking")
    if not isinstance(tracking, dict):
        raise ValueError("right_controller_tracking_metadata_missing")

    for key in ("connected", "positionTracked", "orientationTracked"):
        state = tracking.get(key)

        if type(state) is not bool:
            raise ValueError(f"right_controller_{key}_missing")

        if not state:
            raise ValueError(f"right_controller_{key}_false")

    if type(right.get("secondaryButton")) is not bool:
        raise ValueError("right_secondary_button_missing")

    head = value.get("Head")
    if not isinstance(head, dict):
        raise ValueError("head_missing")

    head_tracking = head.get("tracking")
    if not isinstance(head_tracking, dict):
        raise ValueError("head_tracking_metadata_missing")

    for key in ("positionTracked", "orientationTracked"):
        state = head_tracking.get(key)

        if type(state) is not bool:
            raise ValueError(f"head_{key}_missing")

        if not state:
            raise ValueError(f"head_{key}_false")

    app_state = value.get("appState")
    if not isinstance(app_state, dict) or app_state.get("focus") is not True:
        raise ValueError("app_not_focused")

    right_position, right_orientation = _parse_pose(
        right.get("pose"), name="right_controller"
    )
    head_position, head_orientation = _parse_pose(
        head.get("pose"), name="head"
    )

    return {
        **parsed,
        "position_m": right_position,
        "orientation_xyzw": right_orientation,
        "head_position_m": head_position,
        "head_orientation_xyzw": head_orientation,
        "source_session": source_session,
        "source_sequence": source_sequence,
        "source_monotonic_ns": source_monotonic_ns,
        "tracking_origin_generation": origin_generation,
        "same_reference_space": same_reference_space,
        "recentered": recentered,
        "controller_connected": True,
        "controller_tracked": True,
        "position_tracked": True,
        "orientation_tracked": True,
        "tracking_contract_valid": True,
        "reference_space_verified": True,
        # Parsing input does not authorize robot motion.
        "hardware_authorized": False,
    }
