"""Strict XRobo input adapter for staged hardware integration.

Important:
- Consumes the existing XRobo native receiver packets.
- Reuses the shared Quest/JAKA session and arm clutch.
- Requires the explicit physical tracking contract.
- Remains simulation/recording-only.
- Never authorizes physical robot motion.
"""

from __future__ import annotations

import math
from typing import Any, Protocol

from motion_input import AnalogClutchSample, Pose6D
from motion_input.hts_canonical import (
    CanonicalQuestState,
    QuestHandObservation,
    QuestHeadObservation,
)
from motion_input.hts_transport import ReceivedHtsDatagram
from motion_input.model import Side, TrackingState
from motion_input.xrobo_hardware_contract import parse_hardware_tracking


# Deliberately retain the existing experimental mode.
# SmoothQuestJakaSession uses this mode to enforce its output restrictions.
MODE = "xrobo-native-experimental"


class _Session(Protocol):
    arm_clutch: Any
    buffer: Any
    parallel_trigger: AnalogClutchSample

    def ingest_shared_state(
        self,
        state: CanonicalQuestState,
        *,
        pose_only: bool = False,
    ) -> bool: ...

    def set_clutch_samples(
        self,
        *,
        index: AnalogClutchSample,
        grip: AnalogClutchSample,
        left_controller_valid: bool,
        provider: str,
    ) -> None: ...


class XRoboHardwareRouter:
    """Strict XRobo source adapter; not a physical-motion authorization."""

    def __init__(self, *, stale_after_s: float = 0.15) -> None:
        if not math.isfinite(stale_after_s) or stale_after_s <= 0:
            raise ValueError("stale_after_s must be finite and positive")

        self.stale_after_ns = int(stale_after_s * 1e9)

        self.frame: dict[str, Any] | None = None

        self._last_callback_receive_ns: int | None = None
        self._last_tracking_receive_ns: int | None = None

        self._source_session: str | None = None
        self._source_sequence: int | None = None
        self._source_monotonic_ns: int | None = None
        self._origin_generation: int | None = None

        self._host_sequence = 0
        self._fault_latched = False

        self.accepted = 0
        self.rejected = 0
        self.last_reason = "waiting"

    def _reject(
        self,
        session: _Session,
        now_ns: int,
        reason: str,
    ) -> None:
        """Invalidate the current input and require a fresh release."""

        self.frame = None
        self.last_reason = reason
        self.rejected += 1

        if not self._fault_latched:
            session.arm_clutch.fault(now_ns, reason)
            self._fault_latched = True

        session.buffer.clear()

    def _make_canonical_state(
        self,
        frame: dict[str, Any],
        receive_ns: int,
        host_sequence: int,
    ) -> CanonicalQuestState:
        """Convert a verified controller observation into shared state.

        The right-hand pose is a controller pose, NOT a measured wrist pose.
        No hand skeleton is synthesized.
        """

        source_ns = frame["source_monotonic_ns"]
        source_sequence = frame["source_sequence"]

        controller_pose = Pose6D(
            tuple(frame["position_m"]),
            tuple(frame["orientation_xyzw"]),
        )

        head_pose = Pose6D(
            tuple(frame["head_position_m"]),
            tuple(frame["head_orientation_xyzw"]),
        )

        head = QuestHeadObservation(
            True,
            receive_ns,
            source_ns,
            source_sequence,
            0.0,
            head_pose,
            1.0,
        )

        left = QuestHandObservation(
            Side.LEFT,
            TrackingState.DISCONNECTED,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            "left_wrist",
        )

        right = QuestHandObservation(
            Side.RIGHT,
            TrackingState.LIMITED,
            True,
            receive_ns,
            source_ns,
            source_sequence,
            host_sequence,
            0.0,
            controller_pose,
            "xrobo_right_controller",
        )

        return CanonicalQuestState(
            host_monotonic_ns=receive_ns,
            source_timestamp_ns=source_ns,
            sequence_number=host_sequence,
            coordinate_frame="xrobo_controller_world",
            head=head,
            left=left,
            right=right,
            raw_source_metadata={
                "input_mode": MODE,
                "simulation_only": True,
                "hardware_authorized": False,
                "controller_connected": True,
                "controller_tracked": True,
                "reference_space_verified": True,
                "continuity_verified": True,
                "source_session": frame["source_session"],
                "source_sequence": source_sequence,
                "tracking_origin_generation": (
                    frame["tracking_origin_generation"]
                ),
                "same_reference_space": True,
                "recentered": False,
                "pose_semantics": "right_controller_pose_not_hand_wrist",
            },
        )

    def ingest(
        self,
        datagram: ReceivedHtsDatagram,
        session: _Session,
    ) -> bool:
        """Validate one native callback and update the shared session.

        Packet arrival never executes IK.
        """

        now_ns = int(datagram.receive_monotonic_ns)

        if now_ns < 0:
            self._reject(session, 0, "host_timestamp_invalid")
            self.poll(0, session)
            return False

        if (
            self._last_callback_receive_ns is not None
            and now_ns <= self._last_callback_receive_ns
        ):
            self._reject(session, now_ns, "host_callback_time_not_forward")
            self.poll(now_ns, session)
            return False

        self._last_callback_receive_ns = now_ns

        try:
            raw = datagram.payload.decode("utf-8")
            frame = parse_hardware_tracking(raw)
        except (UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
            self._reject(session, now_ns, str(exc))
            self.poll(now_ns, session)
            return False

        if frame is None:
            self._reject(session, now_ns, "non_tracking_sdk_event")
            self.poll(now_ns, session)
            return False

        source_session = frame["source_session"]
        source_sequence = frame["source_sequence"]
        source_ns = frame["source_monotonic_ns"]
        origin = frame["tracking_origin_generation"]

        reason = None

        # Session changes invalidate the old reference.
        if (
            self._source_session is not None
            and source_session != self._source_session
        ):
            reason = "source_session_changed"

        elif (
            self._origin_generation is not None
            and origin != self._origin_generation
        ):
            reason = "tracking_origin_changed"

        elif frame["recentered"]:
            reason = "source_recentered"

        # Require strictly consecutive source sequence numbers.
        elif (
            self._source_sequence is not None
            and source_sequence != self._source_sequence + 1
        ):
            reason = "source_sequence_gap_or_reorder"

        # Source monotonic time must move forward without a long gap.
        elif self._source_monotonic_ns is not None:
            delta = source_ns - self._source_monotonic_ns

            if delta <= 0:
                reason = "source_monotonic_not_forward"
            elif delta > self.stale_after_ns:
                reason = "source_tracking_gap"

        # Host receive time is an independent freshness clock.
        if (
            reason is None
            and self._last_tracking_receive_ns is not None
            and now_ns - self._last_tracking_receive_ns
            > self.stale_after_ns
        ):
            reason = "host_tracking_gap"

        # B button is an explicit stop input.
        if (
            reason is None
            and frame["right_controller"]["secondaryButton"]
        ):
            reason = "xrobo_secondary_button_stop"

        # Update the baseline even when a valid contract frame reveals a
        # continuity break. Recovery still requires a fresh Grip release.
        self._source_session = source_session
        self._source_sequence = source_sequence
        self._source_monotonic_ns = source_ns
        self._origin_generation = origin

        if reason is not None:
            self._reject(session, now_ns, reason)
            self.poll(now_ns, session)
            return False

        host_sequence = self._host_sequence + 1

        state = self._make_canonical_state(
            frame,
            now_ns,
            host_sequence,
        )

        # The shared session retains its existing simulation/recording guard.
        if not session.ingest_shared_state(state, pose_only=True):
            self._reject(session, now_ns, "shared_state_rejected")
            self.poll(now_ns, session)
            return False

        self.frame = frame
        self._host_sequence = host_sequence
        self._last_tracking_receive_ns = now_ns

        self.accepted += 1
        self.last_reason = "accepted"
        self._fault_latched = False

        self.poll(now_ns, session)
        return True

    def poll(
        self,
        now_ns: int,
        session: _Session,
    ) -> None:
        """Publish fresh Grip/Trigger samples into the existing session."""

        usable = False

        if (
            self.frame is not None
            and self._last_tracking_receive_ns is not None
        ):
            age_ns = now_ns - self._last_tracking_receive_ns

            if age_ns < 0:
                self._reject(
                    session,
                    now_ns,
                    "host_clock_domain_mismatch",
                )
            elif age_ns > self.stale_after_ns:
                self._reject(
                    session,
                    now_ns,
                    "callback_stale",
                )
            else:
                usable = True

        right = (
            self.frame["right_controller"]
            if usable and self.frame is not None
            else {}
        )

        receive_ns = self._last_tracking_receive_ns or 0
        source_ns = self._source_monotonic_ns

        # Quest Grip controls the existing arm clutch.
        # No continuity_generation is supplied: automatic reanchoring
        # remains disabled for this experimental source.
        arm_sample = AnalogClutchSample(
            value=float(right.get("grip", 0.0)),
            host_receive_monotonic_ns=receive_ns,
            sequence_number=self._host_sequence,
            valid=usable,
            source_timestamp_ns=source_ns,
        )

        # Quest Trigger is exposed through the existing gripper input channel.
        trigger_sample = AnalogClutchSample(
            value=float(right.get("trigger", 0.0)),
            host_receive_monotonic_ns=receive_ns,
            sequence_number=self._host_sequence,
            valid=usable,
            source_timestamp_ns=source_ns,
        )

        # XRobo does not provide a 21-joint hand skeleton.
        disabled_hand_sample = AnalogClutchSample(
            value=0.0,
            host_receive_monotonic_ns=receive_ns,
            sequence_number=self._host_sequence,
            valid=False,
        )

        session.parallel_trigger = trigger_sample

        session.set_clutch_samples(
            index=arm_sample,
            grip=disabled_hand_sample,
            left_controller_valid=usable,
            provider=MODE,
        )

    def telemetry(self) -> dict[str, Any]:
        """Return explicit input validity and authorization diagnostics."""

        return {
            "input_mode": MODE,
            "controller_valid": self.frame is not None,
            "controller_connected": (
                True if self.frame is not None else None
            ),
            "controller_tracked": (
                True if self.frame is not None else None
            ),
            "source_session": self._source_session,
            "source_sequence": self._source_sequence,
            "tracking_origin_generation": self._origin_generation,
            "reference_space_verified": self.frame is not None,
            "automatic_reanchor_enabled": False,
            "simulation_only": True,
            "hardware_authorized": False,
            "accepted_tracking_frames": self.accepted,
            "rejected_callbacks": self.rejected,
            "last_input_reason": self.last_reason,
        }
