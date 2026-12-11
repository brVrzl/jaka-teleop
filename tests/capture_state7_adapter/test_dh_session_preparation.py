"""End-to-end DH session preparation uses the real raw writer and ACT exporter."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from episode_dataset.dh_collection import RGBEpisode, save_json, synchronize_episode
from tools.prepare_dh_session import check_hdf5, latest_session, main, prepare_session


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(v) + "\n" for v in values), encoding="utf-8")


def make_session(tmp_path):
    session = tmp_path / "raw" / "session_20261127_090000_1"
    (session / "episodes").mkdir(parents=True)
    save_json(session / "session.json", {
        "status": "closed", "cameras_only": False, "robot_returncode": 0})
    profiles = {role: {"color": {"width": 64, "height": 48, "nominal_fps": 30}}
                for role in ("workspace", "wrist")}
    writer = RGBEpisode(session / "episodes/episode_000001", 1_000_000_000,
                        "Pick up a block", "tester", profiles)
    for index in range(3):
        for role in profiles:
            writer.append(role, SimpleNamespace(
                host_monotonic_ns=1_000_000_001 + index * 33_333_333,
                rgb_frame_number=index + 1,
                rgb=np.full((48, 64, 3), index * 70, np.uint8),
                device_rgb_timestamp_ms=1000 + index * 33.3333,
                rgb_timestamp_domain="global_time"))
    writer.resources.close()
    writer.meta.update(status="success", end_ns=1_100_000_000, frames=writer.counts,
                       source_frame_gaps={role: 0 for role in profiles})
    save_json(writer.path / "episode.json", writer.meta)
    native = session / "control/run.native_cycles.jsonl"
    write_rows(native, [{
        "host_monotonic_ns": 990_000_000, "cycle_end_ns": 990_000_000,
        "measured_at_ns": 990_000_000, "dh_position": 1000, "dh_result": 0,
        "dh_end_ns": 980_000_000, "measured_joint_rad": [0.1] * 6,
        "emitted_command_rad": [0.3] * 6,
        "active_segment_destination_rad": [0.4] * 6,
        "dh_cached_feedback": {
            "source": "controller_cache", "freshness_verified": False,
            "device_sample_ns": None, "query_start_ns": 970_000_000,
            "query_end_ns": 980_000_000, "sdk_result": 0, "valid": True,
            "initialization": 1, "grip": 1, "position_permille": 250}}])
    write_rows(session / "control/run.events.jsonl", [{
        "accepted": True, "output_applied": True,
        "accepted_joint_target_rad": [0.2] * 6,
        "accepted_target_available_ns": 980_000_000,
        "command_timestamp_ns": 980_000_000, "accepted_target_sequence": 1}])
    quality = synchronize_episode(writer.path, native, require_dh_feedback=True)
    quality["session_fault"] = False
    save_json(writer.path / "quality.json", quality)
    return session


def source_hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("reviewed", [False, True])
def test_real_session_preparation_respects_review_and_never_changes_source(tmp_path, reviewed):
    import h5py
    import pyarrow.parquet as pq

    session = make_session(tmp_path)
    interrupted = session / "episodes/episode_000002"
    interrupted.mkdir()
    save_json(interrupted / "episode.json", {"status": "interrupted"})
    (session / "episodes/episode_000003.partial").mkdir()
    before = source_hashes(session)
    run, report = prepare_session(session, tmp_path / "derived", reviewed_success=reviewed)
    assert report["successful_episodes"] == 1
    assert report["failed_episodes"] == 0
    assert report["training_ready"] is reviewed
    assert [item["status"] for item in report["episodes"]] == [
        "training_ready" if reviewed else "candidate_ready", "skipped", "skipped"]
    item = report["episodes"][0]
    derived = Path(item["derived_episode"])
    meta = json.loads((derived / "episode.json").read_text(encoding="utf-8"))
    assert meta["arm_action_source"] == "accepted_event"
    assert meta["success_label"] == ("success" if reviewed else "unlabeled")
    states = np.array(pq.read_table(derived / "frames.parquet")["observation.state"].to_pylist())
    assert states.shape == (2, 7)
    np.testing.assert_allclose(states[:, 6], .25)
    hdf5 = list(run.glob("*.hdf5"))
    assert len(hdf5) == int(reviewed)
    if reviewed:
        with h5py.File(hdf5[0]) as handle:
            np.testing.assert_allclose(handle["action"][:, 6], 1.)
        assert item["hdf5_check"]["numeric_check_pass"] is True
    assert json.loads((run / "materialization.json").read_text(encoding="utf-8")) == report
    assert source_hashes(session) == before


def test_failed_source_never_becomes_success_and_latest_cli_reports_failure(tmp_path, capsys):
    session = make_session(tmp_path)
    events = session / "control/run.events.jsonl"
    rows = [json.loads(s) for s in events.read_text(encoding="utf-8").splitlines()]
    rows[0]["accepted_joint_target_rad"] = None
    write_rows(events, rows)
    assert latest_session(session.parent) == session
    result = main(["--latest", "--raw-root", str(session.parent),
                   "--output-root", str(tmp_path / "derived"), "--reviewed-success"])
    assert result == 2
    assert "SESSION_MATERIALIZATION=FAIL" in capsys.readouterr().out
    report = json.loads(next((tmp_path / "derived").glob("*/materialization.json")).read_text(encoding="utf-8"))
    assert report["failed_episodes"] == 1
    assert report["training_ready"] is False
    assert not list((tmp_path / "derived").rglob("*.hdf5"))


def test_hdf5_checker_rejects_nonfinite_seventh_channel(tmp_path):
    import h5py

    path = tmp_path / "bad.hdf5"
    with h5py.File(path, "w") as handle:
        handle["observations/qpos"] = np.array([[0.] * 6 + [np.nan]])
        handle["action"] = np.zeros((1, 7))
        handle["timestamp_ns"] = np.array([100], dtype=np.int64)
    with pytest.raises(ValueError, match="non-finite state"):
        check_hdf5(path, expected_rows=1)
