from __future__ import annotations

import json

import pytest

from motion_input.hts_transport import ReceivedHtsDatagram
from quest_jaka_sim.xrobo_hardware import (
    MODE,
    XRoboHardwareRouter,
)


def make_payload(
    *,
    seq=1,
    source_ns=1_000_000_000,
    session="quest-session-1",
    origin=0,
    grip=0.0,
    trigger=0.0,
    recentered=False,
    secondary=False,
    include_contract=True,
):
    value = {
        "Controller": {
            "right": {
                "pose": "0.2,0.1,-0.3,0,0,0,1",
                "grip": grip,
                "trigger": trigger,
                "secondaryButton": secondary,
                "tracking": {
                    "connected": True,
                    "positionTracked": True,
                    "orientationTracked": True,
                },
            }
        },
        "Head": {
            "pose": "0,1.6,0,0,0,0,1",
            "tracking": {
                "positionTracked": True,
                "orientationTracked": True,
            },
        },
        "appState": {"focus": True},
    }

    if include_contract:
        value["teleop"] = {
            "contractVersion": 1,
            "sourceSession": session,
            "sourceSequence": seq,
            "sourceMonotonicNs": source_ns,
            "trackingOriginGeneration": origin,
            "sameReferenceSpace": True,
            "recentered": recentered,
        }

    return json.dumps({
        "functionName": "Tracking",
        "value": json.dumps(value),
    })


def datagram(raw, receive_ns):
    return ReceivedHtsDatagram(
        raw.encode("utf-8"),
        "native-sdk-callback",
        0,
        receive_ns,
        receive_ns,
    )


class FakeArmClutch:
    def __init__(self):
        self.faults = []

    def fault(self, now_ns, reason):
        self.faults.append((now_ns, reason))


class FakeBuffer:
    def __init__(self):
        self.clear_count = 0

    def clear(self):
        self.clear_count += 1


class FakeSession:
    def __init__(self):
        self.arm_clutch = FakeArmClutch()
        self.buffer = FakeBuffer()
        self.states = []
        self.samples = {}
        self.parallel_trigger = None

    def ingest_shared_state(self, state, *, pose_only=False):
        self.states.append(state)
        assert pose_only is True
        return True

    def set_clutch_samples(
        self,
        *,
        index,
        grip,
        left_controller_valid,
        provider,
    ):
        self.samples = {
            "index": index,
            "grip": grip,
            "valid": left_controller_valid,
            "provider": provider,
        }


def test_valid_frame_enters_shared_session_without_hardware_authorization():
    router = XRoboHardwareRouter()
    session = FakeSession()

    accepted = router.ingest(
        datagram(make_payload(grip=0.8, trigger=0.4), 1_000_000_000),
        session,
    )

    assert accepted
    assert len(session.states) == 1

    state = session.states[0]
    assert state.raw_source_metadata["input_mode"] == MODE
    assert state.raw_source_metadata["hardware_authorized"] is False
    assert state.raw_source_metadata["simulation_only"] is True
    assert state.right.wrist_frame_id == "xrobo_right_controller"
    assert state.right.joints == ()

    assert session.samples["index"].valid
    assert session.samples["index"].value == pytest.approx(0.8)
    assert session.samples["index"].continuity_generation is None

    assert session.parallel_trigger.value == pytest.approx(0.4)
    assert not session.samples["grip"].valid

    assert router.telemetry()["hardware_authorized"] is False


def test_stock_payload_without_physical_contract_fails_closed():
    router = XRoboHardwareRouter()
    session = FakeSession()

    accepted = router.ingest(
        datagram(
            make_payload(include_contract=False),
            1_000_000_000,
        ),
        session,
    )

    assert not accepted
    assert not session.states
    assert router.last_reason == "physical_contract_metadata_missing"
    assert session.arm_clutch.faults
    assert not session.samples["index"].valid


def test_source_sequence_gap_requires_released_rearm():
    router = XRoboHardwareRouter()
    session = FakeSession()

    assert router.ingest(
        datagram(make_payload(seq=1), 1_000_000_000),
        session,
    )

    assert not router.ingest(
        datagram(
            make_payload(seq=3, source_ns=1_020_000_000),
            1_020_000_000,
        ),
        session,
    )

    assert router.last_reason == "source_sequence_gap_or_reorder"
    assert session.arm_clutch.faults

    # Baseline has advanced, so the next consecutive frame can be observed.
    # The clutch itself remains faulted until release and a new press.
    assert router.ingest(
        datagram(
            make_payload(seq=4, source_ns=1_040_000_000),
            1_040_000_000,
        ),
        session,
    )


def test_source_session_change_invalidates_previous_reference():
    router = XRoboHardwareRouter()
    session = FakeSession()

    assert router.ingest(
        datagram(make_payload(seq=1), 1_000_000_000),
        session,
    )

    assert not router.ingest(
        datagram(
            make_payload(
                seq=1,
                source_ns=1_020_000_000,
                session="quest-session-2",
            ),
            1_020_000_000,
        ),
        session,
    )

    assert router.last_reason == "source_session_changed"

    assert router.ingest(
        datagram(
            make_payload(
                seq=2,
                source_ns=1_040_000_000,
                session="quest-session-2",
            ),
            1_040_000_000,
        ),
        session,
    )


def test_tracking_origin_change_invalidates_previous_reference():
    router = XRoboHardwareRouter()
    session = FakeSession()

    assert router.ingest(
        datagram(make_payload(seq=1), 1_000_000_000),
        session,
    )

    assert not router.ingest(
        datagram(
            make_payload(
                seq=2,
                source_ns=1_020_000_000,
                origin=1,
            ),
            1_020_000_000,
        ),
        session,
    )

    assert router.last_reason == "tracking_origin_changed"


def test_recenter_event_is_rejected():
    router = XRoboHardwareRouter()
    session = FakeSession()

    assert not router.ingest(
        datagram(
            make_payload(recentered=True),
            1_000_000_000,
        ),
        session,
    )

    assert router.last_reason == "source_recentered"
    assert not session.samples["index"].valid


def test_secondary_button_is_a_stop_input():
    router = XRoboHardwareRouter()
    session = FakeSession()

    assert not router.ingest(
        datagram(
            make_payload(secondary=True),
            1_000_000_000,
        ),
        session,
    )

    assert router.last_reason == "xrobo_secondary_button_stop"
    assert not session.samples["index"].valid


def test_stale_callback_invalidates_clutch_sample():
    router = XRoboHardwareRouter(stale_after_s=0.15)
    session = FakeSession()

    assert router.ingest(
        datagram(make_payload(), 1_000_000_000),
        session,
    )

    router.poll(1_200_000_001, session)

    assert router.last_reason == "callback_stale"
    assert not session.samples["index"].valid
    assert not session.samples["valid"]


def test_non_tracking_sdk_event_fails_closed():
    router = XRoboHardwareRouter()
    session = FakeSession()

    assert not router.ingest(
        datagram('{"functionName":"Other"}', 1_000_000_000),
        session,
    )

    assert router.last_reason == "non_tracking_sdk_event"
    assert not session.samples["index"].valid
