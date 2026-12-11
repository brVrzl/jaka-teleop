from __future__ import annotations

import json

import pytest

from motion_input.xrobo_hardware_contract import parse_hardware_tracking


def make_payload(
    *,
    seq=1,
    source_ns=1_000_000_000,
    session="quest-session-1",
    origin=0,
    grip=0.0,
    recentered=False,
    tracked=True,
    include_contract=True,
):
    value = {
        "Controller": {
            "right": {
                "pose": "0.2,0.1,-0.3,0,0,0,1",
                "grip": grip,
                "trigger": 0.0,
                "secondaryButton": False,
                "tracking": {
                    "connected": True,
                    "positionTracked": tracked,
                    "orientationTracked": tracked,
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


def test_valid_contract_does_not_authorize_motion():
    frame = parse_hardware_tracking(make_payload())

    assert frame is not None
    assert frame["position_m"] == [0.2, 0.1, -0.3]
    assert frame["source_session"] == "quest-session-1"
    assert frame["source_sequence"] == 1
    assert frame["controller_tracked"] is True
    assert frame["hardware_authorized"] is False


def test_stock_payload_without_contract_is_rejected():
    with pytest.raises(
        ValueError, match="physical_contract_metadata_missing"
    ):
        parse_hardware_tracking(make_payload(include_contract=False))


def test_false_controller_tracking_is_rejected():
    with pytest.raises(
        ValueError, match="right_controller_positionTracked_false"
    ):
        parse_hardware_tracking(make_payload(tracked=False))


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("sourceSequence", True, "source_sequence_missing_or_invalid"),
        (
            "sourceMonotonicNs",
            0,
            "source_monotonic_timestamp_missing_or_invalid",
        ),
        (
            "sameReferenceSpace",
            False,
            "head_controller_reference_space_unverified",
        ),
    ],
)
def test_invalid_metadata_is_rejected(field, value, error):
    envelope = json.loads(make_payload())
    inner = json.loads(envelope["value"])
    inner["teleop"][field] = value
    envelope["value"] = json.dumps(inner)

    with pytest.raises(ValueError, match=error):
        parse_hardware_tracking(json.dumps(envelope))


def test_recenter_event_is_reported():
    frame = parse_hardware_tracking(
        make_payload(recentered=True, origin=1)
    )

    assert frame is not None
    assert frame["recentered"] is True


def test_non_tracking_event_is_ignored():
    assert parse_hardware_tracking('{"functionName":"Other"}') is None
