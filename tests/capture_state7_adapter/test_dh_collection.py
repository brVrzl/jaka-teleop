"""Offline checks of DH episode boundaries, provenance and causal alignment."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from episode_dataset.dh_collection import (
    CausalCursor, RGBEpisode, native_time, rows, save_json, synchronize_episode,
)


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(v) + "\n" for v in values))


def make_episode(tmp_path):
    episode = tmp_path / "episode_000001"
    episode.mkdir()
    save_json(episode / "episode.json", {"start_ns": 1_000_000_000,
        "end_ns": 1_100_000_000, "status": "success"})
    for role in ("workspace", "wrist"):
        write_rows(episode / role / "frames.jsonl", [
            {"host_monotonic_ns": 1_000_000_001, "video_frame_index": 0},
            {"host_monotonic_ns": 1_030_000_000, "video_frame_index": 1}])
    return episode


def test_alignment_uses_only_available_records_and_keeps_dh_command_provenance(tmp_path):
    episode = make_episode(tmp_path)
    native = tmp_path / "native.jsonl"
    write_rows(native, [
        {"host_monotonic_ns": 900_000_000, "cycle_end_ns": 910_000_000,
         "dh_position": 1000, "dh_result": 0, "dh_end_ns": 905_000_000,
         "measured_joint_rad": [0]*6, "emitted_command_rad": [0]*6},
        # Started before slot 1 but completed after it: must not leak backward.
        {"host_monotonic_ns": 1_020_000_000, "cycle_end_ns": 1_040_000_000,
         "dh_position": 0, "dh_result": 0, "dh_end_ns": 1_038_000_000,
         "measured_joint_rad": [1]*6, "emitted_command_rad": [2]*6},
    ])
    synchronize_episode(episode, native)
    result = [json.loads(s) for s in (episode / "samples.jsonl").read_text().splitlines()]
    assert len(result) == 3
    assert result[0]["cameras"]["wrist"] is None
    assert result[1]["arm_emitted_rad"] == [0]*6
    assert result[1]["dh_command"]["position_permille"] == 1000
    assert result[2]["arm_emitted_rad"] == [2]*6
    assert result[2]["dh_command"]["position_permille"] == 0
    assert all(row["dh_measured_position"] is None for row in result)
    assert "missing_or_stale_robot" in result[1]["issues"]


def test_missing_dh_is_not_fabricated_and_failed_write_does_not_replace_command(tmp_path):
    episode = make_episode(tmp_path)
    native = tmp_path / "native.jsonl"
    write_rows(native, [{"host_monotonic_ns": 1_000_000_000,
                        "dh_position": 0, "dh_result": -3,
                        "measured_joint_rad": [0]*6, "emitted_command_rad": [0]*6}])
    quality = synchronize_episode(episode, native)
    assert quality["valid_samples"] == 0
    assert quality["training_ready"] is False
    first = json.loads((episode / "samples.jsonl").read_text().splitlines()[0])
    assert first["dh_command"] is None
    assert "unknown_dh_command" in first["issues"]


def test_causal_cursor_rejects_regression():
    cursor = CausalCursor([{"t": 2}, {"t": 1}], lambda r: r["t"])
    with pytest.raises(ValueError, match="regression"):
        cursor.at(3)


def test_dh_audit_trims_only_unavailable_prefix(tmp_path, monkeypatch, capsys):
    from episode_dataset import dh_validation

    episode = tmp_path / "session" / "episodes" / "episode_000001"
    episode.mkdir(parents=True)
    write_rows(episode / "samples.jsonl", [
        {"issues": ["missing_or_stale_workspace"]},
        {"issues": ["missing_or_stale_wrist"]},
        {"issues": []},
        {"issues": ["missing_or_stale_workspace"]},
    ])
    session = tmp_path / "session"
    save_json(session / "session.json", {"status": "closed"})
    captured = {}

    def fake_audit(current_episode, current_session, *, trim_start_samples=0):
        captured["trim"] = trim_start_samples
        return {"episode": current_episode.name, "raw_alignment_pass": True,
                "training_ready": False}

    monkeypatch.setattr(dh_validation, "audit_episode", fake_audit)
    assert dh_validation.main([str(session)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert captured["trim"] == 2
    assert report["episodes"][0]["trimmed_prefix_samples"] == 2


def test_rgb_episode_closes_video_and_preserves_interrupted_status(tmp_path):
    pytest.importorskip("cv2")
    profiles = {r: {"color": {"width": 64, "height": 48, "nominal_fps": 30}}
                for r in ("workspace", "wrist")}
    writer = RGBEpisode(tmp_path / "episode_000001.partial", 100, "pick block", "tester", profiles)
    for role in profiles:
        writer.append(role, SimpleNamespace(host_monotonic_ns=99))  # excluded pre-start frame
        writer.append(role, SimpleNamespace(host_monotonic_ns=101,
            rgb_frame_number=1, rgb=np.zeros((48,64,3), np.uint8),
            device_rgb_timestamp_ms=1.2, rgb_timestamp_domain="hardware_clock"))
    result = writer.close("interrupted", 200)
    assert result.name == "episode_000001"
    assert not (tmp_path / "episode_000001.partial").exists()
    meta = json.loads((result / "episode.json").read_text())
    assert meta["status"] == "interrupted"
    assert meta["frames"] == {"workspace": 1, "wrist": 1}
    assert (result / "workspace/rgb.mp4").stat().st_size > 0
    with pytest.raises(FileExistsError):
        RGBEpisode(result, 300, "pick", "tester", profiles)


def test_native_available_time_accounts_for_dh_completion():
    assert native_time({"host_monotonic_ns": 10, "cycle_end_ns": 15, "dh_end_ns": 17}) == 17


@pytest.mark.parametrize("fault", [None, "sdk", "range", "future"])
def test_cache_feedback_is_causal_and_never_becomes_verified_measurement(tmp_path, fault):
    episode = make_episode(tmp_path)
    native = tmp_path / "native.jsonl"
    feedback = {"source": "controller_cache", "freshness_verified": False,
                "device_sample_ns": None, "query_start_ns": 990_000_000,
                "query_end_ns": 1_010_000_000, "sdk_result": 0, "valid": True,
                "initialization": 1, "grip": 1, "position_permille": 750}
    if fault == "sdk":
        feedback["sdk_result"] = -61
    if fault == "range":
        feedback["position_permille"] = 1001
    if fault == "future":
        feedback["query_end_ns"] = 1_200_000_000
    write_rows(native, [{"host_monotonic_ns": 990_000_000, "cycle_end_ns": 1_010_000_000,
                        "dh_position": 1000, "dh_result": 0, "dh_end_ns": 980_000_000,
                        "measured_joint_rad": [0] * 6, "emitted_command_rad": [0] * 6,
                        "dh_cached_feedback": feedback}])
    quality = synchronize_episode(episode, native)
    samples = list(rows(episode / "samples.jsonl"))
    assert samples[0]["dh_cached_feedback"] is None
    assert samples[1]["dh_cache_query_valid"] is (fault is None)
    assert all(sample["dh_measured_position"] is None for sample in samples)
    assert quality["dh_feedback_available"] is False
    assert quality["training_ready"] is False
    if fault is None:
        assert samples[1]["dh_cached_feedback"]["position_permille"] == 750
        assert samples[1]["dh_cache_query_age_ns"] == 23_333_333


def test_native_cache_feedback_is_required_state_source_when_requested(tmp_path):
    episode = make_episode(tmp_path)
    native = tmp_path / "native.jsonl"
    feedback = {
        "source": "controller_cache",
        "freshness_verified": False,
        "device_sample_ns": None,
        "query_start_ns": 970_000_000,
        "query_end_ns": 980_000_000,
        "sdk_result": 0,
        "valid": True,
        "initialization": 1,
        "grip": 1,
        "position_permille": 750,
    }
    write_rows(
        native,
        [
            {
                "host_monotonic_ns": 985_000_000,
                "cycle_end_ns": 995_000_000,
                "dh_position": 1000,
                "dh_result": 0,
                "dh_end_ns": 980_000_000,
                "measured_joint_rad": [0] * 6,
                "emitted_command_rad": [0] * 6,
                "dh_cached_feedback": feedback,
            }
        ],
    )

    quality = synchronize_episode(
        episode,
        native,
        require_dh_feedback=True,
    )
    samples = list(rows(episode / "samples.jsonl"))

    assert quality["dh_feedback_transport"] == "native_cycle_cache"
    assert quality["dh_feedback_required"] is True
    assert quality["dh_feedback_available"] is True
    assert samples[1]["dh_measured_position"] == 0.75
    assert samples[1]["dh_feedback_source"] == "controller_cache"
    assert "missing_or_stale_dh_feedback" not in samples[1]["issues"]


@pytest.mark.parametrize("fault", [None, "stale", "future"])
def test_sidecar_feedback_is_merged_causally_and_required_when_supplied(tmp_path, fault):
    episode = make_episode(tmp_path)
    native = tmp_path / "native.jsonl"
    write_rows(
        native,
        [
            {
                "host_monotonic_ns": 990_000_000,
                "cycle_end_ns": 995_000_000,
                "measured_at_ns": 994_000_000,
                "dh_position": 1000,
                "dh_result": 0,
                "dh_end_ns": 980_000_000,
                "measured_joint_rad": [0.0] * 6,
                "emitted_command_rad": [0.0] * 6,
            }
        ],
    )
    query_end = (
        1_200_000_000
        if fault == "future"
        else 800_000_000
        if fault == "stale"
        else 990_000_000
    )
    feedback = tmp_path / "dh_feedback.jsonl"
    write_rows(
        feedback,
        [
            {
                "query_start_ns": query_end - 5_000_000,
                "query_end_ns": query_end,
                "sdk_result": 0,
                "valid": True,
                "initialization": 1,
                "grip": 1,
                "position_permille": 625,
                "source": "controller_cache",
                "freshness_verified": False,
                "device_sample_ns": None,
            }
        ],
    )

    quality = synchronize_episode(episode, native, dh_feedback_file=feedback)
    samples = list(rows(episode / "samples.jsonl"))

    assert quality["dh_feedback_required"] is True
    assert quality["dh_feedback_available"] is (fault is None)
    if fault is None:
        assert all("missing_or_stale_dh_feedback" not in row["issues"] for row in samples)
        assert all(row["dh_cached_feedback"]["position_permille"] == 625 for row in samples)
        assert all(row["dh_measured_position"] == 0.625 for row in samples)
    else:
        assert all("missing_or_stale_dh_feedback" in row["issues"] for row in samples)
        assert all(row["dh_measured_position"] is None for row in samples)


@pytest.mark.parametrize("camera_fault", [False, True])
def test_recorder_segment_and_camera_fault_lifecycle(tmp_path, monkeypatch, camera_fault):
    import queue
    import time
    from episode_dataset import dh_collection as module
    from episode_dataset import process_runtime

    class Stop:
        ticks = 0
        def is_set(self): return self.ticks >= 3
        def wait(self, _seconds): self.ticks += 1

    stopped = []
    class Camera:
        def __init__(self, role, *_args, **_kwargs): self.role = role
        def start(self, _timeout): pass
        def profile_metadata(self):
            return {"color": {"width": 64, "height": 48, "nominal_fps": 30}}
        @property
        def error(self): return "disconnected" if camera_fault and self.role == "wrist" else None
        def latest_after(self, _last):
            stamp = time.monotonic_ns()
            frame = SimpleNamespace(host_monotonic_ns=stamp, rgb_frame_number=1,
                rgb=np.zeros((48,64,3), np.uint8), device_rgb_timestamp_ms=0,
                rgb_timestamp_domain="test_only")
            return SimpleNamespace(host_monotonic_ns=stamp, snapshot=lambda: frame), 0
        def stop(self): stopped.append(self.role)

    class Commands:
        remaining = ["r", "s"]
        def get_nowait(self):
            if not self.remaining: raise queue.Empty
            return {"action": self.remaining.pop(0), "timestamp_ns": time.monotonic_ns()}

    monkeypatch.setattr(process_runtime, "ProcessCamera", Camera)
    monkeypatch.setattr(process_runtime, "configure_non_realtime_affinity", lambda _cpu: None)
    monkeypatch.setattr(module.signal, "signal", lambda *_: None)
    monkeypatch.setattr(module, "load_yaml", lambda _: {})
    monkeypatch.setattr(module, "resolve_realsense_config",
                        lambda _, camera_name: {"serial": camera_name, "capture_depth": False})
    (tmp_path / "episodes").mkdir()
    responses = queue.Queue(32)
    module.camera_recorder("unused", str(tmp_path), "pick", "test", Commands(), responses, Stop())
    result = json.loads((tmp_path / "episodes/episode_000001/episode.json").read_text())
    assert result["status"] == ("invalid" if camera_fault else "success")
    assert sorted(stopped) == ["workspace", "wrist"]
    messages = []
    while not responses.empty(): messages.append(responses.get()["event"])
    assert messages == (["ready", "recording", "error"] if camera_fault
                        else ["ready", "recording", "saved"])


def test_capture_requires_successful_session_gripper_command(tmp_path):
    from tools.quest_jaka_collect_dh import has_successful_dh_command
    assert not has_successful_dh_command(tmp_path)
    p = tmp_path / "run.native_cycles.jsonl"
    write_rows(p, [{"dh_position": -1, "dh_result": 0, "dh_end_ns": 0},
                   {"dh_position": 1000, "dh_result": -3, "dh_end_ns": 2}])
    assert not has_successful_dh_command(tmp_path)
    with p.open("a") as stream:
        stream.write(json.dumps({"dh_position": 1000, "dh_result": 0, "dh_end_ns": 3}) + "\n")
        stream.write(json.dumps({"dh_position": -1, "dh_result": 0, "dh_end_ns": 0}) + "\n")
        stream.write('{"dh_position":')
    assert has_successful_dh_command(tmp_path)


@pytest.mark.parametrize("reviewed", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "interior_gap",
        "missing_target",
        "session_failure",
        "episode_failure",
        "native_destination",
    ],
)
def test_dh_materialization_reuses_raw_writer_and_act_export(tmp_path, reviewed, fault):
    import h5py
    import pyarrow.parquet as parquet
    from episode_dataset.dh_collection import materialize_dh_episode
    from episode_dataset.exporters import export_act_hdf5
    from episode_dataset.validation import validate_episode

    session = tmp_path / "session"
    (session / "episodes").mkdir(parents=True)
    save_json(session / "session.json", {"status": "closed", "cameras_only": False,
                                         "robot_returncode": 0})
    profiles = {role: {"color": {"width": 64, "height": 48, "nominal_fps": 30}}
                for role in ("workspace", "wrist")}
    writer = RGBEpisode(session / "episodes" / "episode_000001", 1_000_000_000,
                        "Pick up a block", "tester", profiles)
    for index in range(3):
        for role in profiles:
            writer.append(role, SimpleNamespace(host_monotonic_ns=1_000_000_001 + index * 33_333_333,
                rgb_frame_number=index + 1, rgb=np.full((48, 64, 3), index * 70, np.uint8),
                device_rgb_timestamp_ms=1000 + index * 33.3333, rgb_timestamp_domain="global_time"))
    writer.resources.close()
    writer.meta.update(status="success", end_ns=1_100_000_000, frames=writer.counts,
                       source_frame_gaps={role: 0 for role in profiles})
    save_json(writer.path / "episode.json", writer.meta)
    native = session / "control" / "run.native_cycles.jsonl"
    write_rows(native, [{"host_monotonic_ns": 990_000_000, "cycle_end_ns": 990_000_000,
        "measured_at_ns": 990_000_000, "dh_position": 750, "dh_result": 0,
        "dh_end_ns": 980_000_000, "measured_joint_rad": [0.1] * 6,
        "emitted_command_rad": [0.3] * 6, "active_segment_destination_rad": [0.4] * 6}])
    write_rows(session / "control" / "run.events.jsonl", [
        {"accepted": True, "output_applied": True, "accepted_joint_target_rad": [0.2] * 6,
         "command_timestamp_ns": 980_000_000, "accepted_target_sequence": 1},
        {"accepted": True, "output_applied": False, "accepted_joint_target_rad": [0.9] * 6,
         "command_timestamp_ns": 1_010_000_000, "accepted_target_sequence": 2},
        {"accepted": True, "output_applied": True, "accepted_joint_target_rad": [0.8] * 6,
         "command_timestamp_ns": 1_090_000_000, "accepted_target_sequence": 2}])
    quality = synchronize_episode(writer.path, native)
    quality["session_fault"] = False
    save_json(writer.path / "quality.json", quality)
    if fault == "native_destination":
        native_rows = list(rows(native))
        native_rows[0]["resampler_to_sequence"] = 12
        native_rows.append({
            **native_rows[0],
            "host_monotonic_ns": 1_090_000_000,
            "cycle_end_ns": 1_090_000_000,
            "active_segment_destination_rad": [0.9] * 6,
        })
        write_rows(native, native_rows)
        events = list(rows(session / "control" / "run.events.jsonl"))
        for event in events:
            event["accepted_joint_target_rad"] = None
        write_rows(session / "control" / "run.events.jsonl", events)
    if fault == "interior_gap":
        samples = list(rows(writer.path / "samples.jsonl"))
        samples[-1]["issues"] = ["missing_or_stale_robot"]
        write_rows(writer.path / "samples.jsonl", samples)
    elif fault == "missing_target":
        events = list(rows(session / "control" / "run.events.jsonl"))
        events[1]["output_applied"] = True
        events[1].pop("accepted_joint_target_rad")
        write_rows(session / "control" / "run.events.jsonl", events)
    elif fault == "session_failure":
        save_json(session / "session.json", {"status": "closed", "cameras_only": False,
                                             "robot_returncode": 2})
    elif fault == "episode_failure":
        writer.meta["status"] = "failure"
        save_json(writer.path / "episode.json", writer.meta)
    if fault == "interior_gap":
        if not reviewed:
            with pytest.raises(ValueError, match="invalid sample|audit failed"):
                materialize_dh_episode(
                    writer.path, tmp_path / "derived", state_dim=6
                )
            return
        with pytest.raises(ValueError, match="invalid sample within selected frame range"):
            materialize_dh_episode(
                writer.path,
                tmp_path / "invalid-inside",
                reviewed_success=True,
                start_frame=2,
                end_frame=2,
                state_dim=6,
            )
        result = materialize_dh_episode(
            writer.path,
            tmp_path / "cropped",
            reviewed_success=True,
            start_frame=1,
            end_frame=1,
            state_dim=6,
        )
        metadata = json.loads((result / "episode.json").read_text(encoding="utf-8"))
        assert metadata["frame_range"] == [1, 1]
        assert metadata["excluded_prefix_samples"] == 1
        assert metadata["excluded_suffix_samples"] == 1
        alignment = [
            json.loads(line)
            for line in (result / "audit" / "source_alignment.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        excluded = [
            json.loads(line)
            for line in (result / "audit" / "excluded_rows.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        assert [row["source_sample_index"] for row in alignment] == [1]
        assert [row["source_sample_index"] for row in excluded] == [0, 2]
        assert [row["side"] for row in excluded] == ["prefix", "suffix"]
        report = validate_episode(result, deep=True)
        assert report["valid"] is True
        assert report["training_eligible"] is True
        return
    if fault == "missing_target":
        with pytest.raises(ValueError, match="missing a valid six-joint target"):
            materialize_dh_episode(
                writer.path,
                tmp_path / "derived",
                reviewed_success=reviewed,
                state_dim=6,
            )
        return
    if fault is not None and fault != "native_destination":
        with pytest.raises(ValueError, match="audit failed"):
            materialize_dh_episode(
                writer.path,
                tmp_path / "derived",
                reviewed_success=reviewed,
                state_dim=6,
            )
        return
    crop = reviewed
    result = materialize_dh_episode(
        writer.path,
        tmp_path / "derived",
        reviewed_success=reviewed,
        arm_action_source=(
            "native_destination"
            if fault == "native_destination"
            else "accepted_event"
        ),
        start_frame=2 if crop else None,
        end_frame=2 if crop else None,
        state_dim=6,
    )
    metadata = json.loads((result / "episode.json").read_text(encoding="utf-8"))
    assert metadata["trimmed_prefix_samples"] == (2 if crop else 1)
    assert metadata["requested_frame_range"] == ([2, 2] if crop else [None, None])
    assert metadata["frame_range"] == ([2, 2] if crop else [1, 2])
    assert metadata["frame_range_semantics"] == "zero_based_absolute_inclusive_samples_jsonl_indices"
    assert metadata["frame_aligned_sample_count"] == (1 if crop else 2)
    assert metadata["source_sample_count"] == 3
    assert metadata["excluded_prefix_samples"] == (2 if crop else 1)
    assert metadata["excluded_suffix_samples"] == 0
    assert metadata["dh_measured_state_in_observation"] is False
    # Both selected samples occur before the second native cycle completes at
    # 1.09 s, so legacy recovery must hold the first active destination.
    expected_arm_action = (
        0.4 if fault == "native_destination" else 0.2
    )
    assert metadata["arm_action_source"] == (
        "native_destination"
        if fault == "native_destination"
        else "accepted_event"
    )
    assert metadata["action_semantics"] == (
        "absolute_native_active_destination_and_normalized_tool_target"
        if fault == "native_destination"
        else "absolute_accepted_joint_target_and_normalized_tool_target"
    )
    table = parquet.read_table(result / "frames.parquet")
    assert table["observation.state"].type.list_size == 6
    assert table["action"].type.list_size == 7
    expected_rows = 1 if crop else 2
    assert table.num_rows == expected_rows
    np.testing.assert_allclose(
        table["action"].to_pylist(),
        [[expected_arm_action] * 6 + [0.75]] * expected_rows,
    )
    report = validate_episode(result, deep=True)
    assert report["valid"] is True
    assert report["training_eligible"] is reviewed
    source_alignment = [
        json.loads(line)
        for line in (result / "audit" / "source_alignment.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert [row["source_sample_index"] for row in source_alignment] == (
        [2] if crop else [1, 2]
    )
    assert [row["frame_index"] for row in source_alignment] == list(
        range(expected_rows)
    )
    assert all(
        row["arm_action_source"]
        == (
            "native_destination"
            if fault == "native_destination"
            else "accepted_event"
        )
        and row["arm_action"] == [expected_arm_action] * 6
        and row["tool_action"] == pytest.approx(0.75)
        and row["action"] == [expected_arm_action] * 6 + [0.75]
        and type(row["accepted_target_available_ns"]) is int
        for row in source_alignment
    )
    output = tmp_path / "train.hdf5"
    if reviewed:
        export_act_hdf5(result, output)
        with h5py.File(output) as dataset:
            assert dataset["observations/qpos"].shape == (expected_rows, 6)
            assert dataset["action"].shape == (expected_rows, 7)
            if crop:
                assert dataset["observations/images/workspace"][0].mean() > 50
            else:
                assert dataset["observations/images/workspace"][0].mean() > 50
                assert dataset["observations/images/workspace"][1].mean() > 50
    else:
        with pytest.raises(ValueError, match="reviewed successful"):
            export_act_hdf5(result, output)
    assert (writer.path / "samples.jsonl").is_file()


@pytest.mark.parametrize("fault", [None, "future", "nan", "video"])
def test_dh_training_audit_decodes_video_and_rejects_bad_data(tmp_path, fault):
    pytest.importorskip("cv2")
    from episode_dataset.dh_validation import audit_episode

    profiles = {role: {"color": {"width": 64, "height": 48, "nominal_fps": 30}}
                for role in ("workspace", "wrist")}
    writer = RGBEpisode(tmp_path / "audit_episode", 1_000_000_000,
                        "pick", "tester", profiles)
    for role in profiles:
        writer.append(role, SimpleNamespace(host_monotonic_ns=1_000_000_000,
            rgb_frame_number=1, rgb=np.zeros((48, 64, 3), np.uint8),
            device_rgb_timestamp_ms=1000, rgb_timestamp_domain="global_time"))
    writer.resources.close()
    episode = writer.path
    writer.meta.update(status="success", end_ns=1_033_333_333, frames=writer.counts)
    save_json(episode / "episode.json", writer.meta)
    save_json(episode / "quality.json", {"session_fault": False})
    cameras = {role: next(rows(episode / role / "frames.jsonl")) for role in profiles}
    sample = {"timestamp_ns": 1_000_000_000, "issues": [], "cameras": cameras,
              "native_record_ns": 1_000_000_000, "arm_measured_at_ns": 1_000_000_000,
              "arm_measured_rad": [0.0] * 6, "arm_emitted_rad": [0.0] * 6,
              "arm_destination_rad": [0.0] * 6,
              "dh_command": {"position_permille": 1000, "submitted_ns": 900_000_000}}
    if fault == "future":
        sample["arm_measured_at_ns"] += 1
    if fault == "nan":
        sample["arm_measured_rad"][0] = float("nan")
    if fault == "video":
        (episode / "workspace/rgb.mp4").write_bytes(b"broken")
    write_rows(episode / "samples.jsonl", [sample])
    report = audit_episode(episode, {"cameras_only": False, "status": "closed",
                                     "robot_returncode": 0})
    assert report["raw_alignment_pass"] is (fault is None)
    assert report["training_ready"] is False
    assert report["dh_measured_samples"] == 0


@pytest.mark.parametrize(
    ("fault_offset_ns", "expected"),
    [(1, True), (0, False), (-1, False)],
)
def test_dh_training_audit_accepts_only_proven_post_episode_timing_fault(
    tmp_path,
    fault_offset_ns,
    expected,
):
    pytest.importorskip("cv2")
    from episode_dataset.dh_validation import audit_episode

    session = tmp_path / "session"
    episode = session / "episodes" / "episode_000001"
    episode.parent.mkdir(parents=True)
    profiles = {role: {"color": {"width": 64, "height": 48, "nominal_fps": 30}}
                for role in ("workspace", "wrist")}
    writer = RGBEpisode(episode, 1_000_000_000, "pick", "tester", profiles)
    for role in profiles:
        writer.append(role, SimpleNamespace(
            host_monotonic_ns=1_000_000_000,
            rgb_frame_number=1,
            rgb=np.zeros((48, 64, 3), np.uint8),
            device_rgb_timestamp_ms=1000,
            rgb_timestamp_domain="global_time",
        ))
    writer.resources.close()
    writer.meta.update(
        status="success",
        end_ns=1_033_333_333,
        frames=writer.counts,
    )
    save_json(episode / "episode.json", writer.meta)
    save_json(episode / "quality.json", {"session_fault": True})
    cameras = {
        role: next(rows(episode / role / "frames.jsonl"))
        for role in profiles
    }
    write_rows(episode / "samples.jsonl", [{
        "timestamp_ns": 1_000_000_000,
        "issues": [],
        "cameras": cameras,
        "native_record_ns": 1_000_000_000,
        "arm_measured_at_ns": 1_000_000_000,
        "arm_measured_rad": [0.0] * 6,
        "arm_emitted_rad": [0.0] * 6,
        "arm_destination_rad": [0.0] * 6,
        "dh_command": {
            "position_permille": 1000,
            "submitted_ns": 900_000_000,
        },
    }])
    (session / "control").mkdir()
    save_json(session / "control" / "run.native_metrics.json", {
        "outcome": "hard_completion_timing_miss",
        "error_code": 1,
        "cleanup_error_code": 0,
        "stop_classification": "hard_timing_fault",
        "hard_timing_misses": 1,
        "controller_error_code": 0,
        "controller_collision": False,
        "controller_emergency_stop": False,
        "terminal_timing_fault": {
            "phase": "cycle_completion",
            "monotonic_ns": 1_033_333_333 + fault_offset_ns,
        },
    })
    report = audit_episode(episode, {
        "cameras_only": False,
        "status": "closed",
        "ended_ns": 1_200_000_000,
        "robot_returncode": 2,
        "stop_reason": "hard_timing_fault",
        "control_abort_reason": "hard_timing_fault",
    })
    assert report["raw_alignment_pass"] is expected
    assert bool(report["post_episode_control_fault"]) is expected
    if expected:
        assert report["errors"] == {}
        assert report["post_episode_control_fault"][
            "classification"
        ] == "terminal_timing_fault_after_saved_episode"
    else:
        assert report["errors"]["session_not_cleanly_closed"] == 1


@pytest.mark.parametrize(
    "mutation",
    [
        "valid",
        "fault_after_session_end",
        "wrong_outcome",
        "cleanup_error",
        "controller_collision",
        "wrong_abort",
        "capture_error",
        "two_metrics",
    ],
)
def test_post_episode_fault_requires_complete_strict_evidence(
    tmp_path,
    mutation,
):
    from episode_dataset.dh_validation import (
        classify_post_episode_control_fault,
    )

    session_root = tmp_path / "session"
    episode = session_root / "episodes" / "episode_000001"
    episode.mkdir(parents=True)
    (session_root / "control").mkdir()
    save_json(episode / "episode.json", {
        "status": "success",
        "end_ns": 1_033_333_333,
    })
    metrics = {
        "outcome": "hard_completion_timing_miss",
        "error_code": 1,
        "cleanup_error_code": 0,
        "stop_classification": "hard_timing_fault",
        "hard_timing_misses": 1,
        "controller_error_code": 0,
        "controller_collision": False,
        "controller_emergency_stop": False,
        "terminal_timing_fault": {
            "phase": "cycle_completion",
            "monotonic_ns": 1_100_000_000,
        },
    }
    session = {
        "cameras_only": False,
        "status": "closed",
        "ended_ns": 1_200_000_000,
        "robot_returncode": 2,
        "stop_reason": "hard_timing_fault",
        "control_abort_reason": "hard_timing_fault",
    }
    if mutation == "fault_after_session_end":
        metrics["terminal_timing_fault"]["monotonic_ns"] = (
            session["ended_ns"] + 1
        )
    elif mutation == "wrong_outcome":
        metrics["outcome"] = "command_stream_timeout"
    elif mutation == "cleanup_error":
        metrics["cleanup_error_code"] = 1
    elif mutation == "controller_collision":
        metrics["controller_collision"] = True
    elif mutation == "wrong_abort":
        session["control_abort_reason"] = "tracking_hard_fault"
    elif mutation == "capture_error":
        session["capture_error"] = "camera failure"
    metrics_path = session_root / "control" / "run.native_metrics.json"
    save_json(metrics_path, metrics)
    if mutation == "two_metrics":
        save_json(
            session_root / "control" / "other.native_metrics.json",
            metrics,
        )
    proof = classify_post_episode_control_fault(episode, session)
    assert (proof is not None) is (mutation == "valid")
