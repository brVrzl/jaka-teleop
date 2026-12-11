import json
import pytest

from tools.quest_jaka_collect_dh_state7_async import feedback_response_observed


def cache(position, start, end, *, valid=True):
    return {"source": "controller_cache", "freshness_verified": False,
            "device_sample_ns": None, "sdk_result": 0, "valid": valid,
            "initialization": 1, "grip": 1, "position_permille": position,
            "query_start_ns": start, "query_end_ns": end}


def write_rows(root, values):
    (root / "run.native_cycles.jsonl").write_text("".join(
        json.dumps({"host_monotonic_ns": stamp, "dh_cached_feedback": value}) + "\n"
        for stamp, value in values))


def test_changing_position_confirms_response_but_constant_fresh_zero_does_not(tmp_path):
    write_rows(tmp_path, [(1000, cache(0, 950, 990)), (2000, cache(0, 1900, 1990))])
    assert not feedback_response_observed(tmp_path, 900, reference_ns=2000)
    write_rows(tmp_path, [(1000, cache(0, 950, 990)), (2000, cache(1000, 1900, 1990))])
    assert feedback_response_observed(tmp_path, 900, reference_ns=2000)


@pytest.mark.parametrize("invalid", [cache(1000, 500, 600), cache(1000, 1900, 1990, valid=False), cache(1000, 2100, 2200)])
def test_previous_session_failed_or_future_cache_cannot_unlock_recording(tmp_path, invalid):
    write_rows(tmp_path, [(1000, cache(0, 950, 990)), (2000, invalid)])
    assert not feedback_response_observed(tmp_path, 900, reference_ns=2000)


def test_partial_json_row_does_not_unlock_recording(tmp_path):
    write_rows(tmp_path, [(1000, cache(0, 950, 990))])
    with (tmp_path / "run.native_cycles.jsonl").open("a") as stream:
        stream.write('{"dh_cached_feedback":')
    assert not feedback_response_observed(tmp_path, 900)
