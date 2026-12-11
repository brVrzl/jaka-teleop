"""Read-only validation of DH sessions before training materialization."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .dh_collection import rows


def finite_vector(value, length):
    return (isinstance(value, list) and len(value) == length
            and all(type(item) in (int, float) and math.isfinite(item) for item in value))


def leading_unavailable_sample_count(episode: Path) -> int:
    count = 0
    for sample in rows(episode / "samples.jsonl"):
        if not sample.get("issues"):
            break
        count += 1
    return count


def classify_post_episode_control_fault(
    episode: Path,
    session: dict,
) -> dict | None:
    """Prove that a terminal timing fault happened after an episode was saved.

    This classification only exempts a non-clean session outcome from the
    already-saved episode.  It never changes a controller fault into a healthy
    control cycle and it never exempts a fault that occurred during recording.
    """
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    end_ns = metadata.get("end_ns")
    session_end_ns = session.get("ended_ns")
    if (
        metadata.get("status") != "success"
        or type(end_ns) is not int
        or end_ns <= 0
        or session.get("cameras_only") is not False
        or session.get("status") != "closed"
        or type(session_end_ns) is not int
        or session_end_ns <= 0
        or type(session.get("robot_returncode")) is not int
        or session.get("robot_returncode") == 0
        or session.get("stop_reason") != "hard_timing_fault"
        or session.get("control_abort_reason") != "hard_timing_fault"
    ):
        return None
    for field in (
        "capture_error",
        "control_error",
        "dh_feedback_error",
        "error",
    ):
        if session.get(field):
            return None

    metrics_files = list((episode.parent.parent / "control").glob(
        "*.native_metrics.json"
    ))
    if len(metrics_files) != 1:
        return None
    try:
        metrics = json.loads(metrics_files[0].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    terminal = metrics.get("terminal_timing_fault")
    fault_ns = None if not isinstance(terminal, dict) else terminal.get(
        "monotonic_ns"
    )
    if (
        type(fault_ns) is not int
        or fault_ns <= end_ns
        or fault_ns > session_end_ns
        or metrics.get("outcome") != "hard_completion_timing_miss"
        or metrics.get("error_code") != 1
        or metrics.get("cleanup_error_code") != 0
        or metrics.get("stop_classification") != "hard_timing_fault"
        or type(metrics.get("hard_timing_misses")) is not int
        or metrics.get("hard_timing_misses", 0) < 1
        or metrics.get("controller_error_code") != 0
        or metrics.get("controller_collision") is not False
        or metrics.get("controller_emergency_stop") is not False
    ):
        return None
    return {
        "classification": "terminal_timing_fault_after_saved_episode",
        "episode_end_ns": end_ns,
        "session_ended_ns": session_end_ns,
        "fault_monotonic_ns": fault_ns,
        "fault_minus_episode_end_ns": fault_ns - end_ns,
        "terminal_timing_fault_phase": terminal.get("phase"),
        "native_metrics": metrics_files[0].name,
        "robot_returncode": session["robot_returncode"],
    }


def audit_episode(
    episode: Path,
    session: dict,
    *,
    trim_start_samples=0,
    end_sample_exclusive=None,
) -> dict:
    import cv2

    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    errors = Counter()
    videos = {}
    frame_maps = {}
    post_episode_fault = classify_post_episode_control_fault(episode, session)
    if episode.suffix == ".partial" or metadata.get("status") != "success":
        errors["episode_not_success"] += 1
    if session.get("cameras_only") is not False:
        errors["not_live_session"] += 1
    if (
        session.get("status") != "closed"
        or (
            session.get("robot_returncode") != 0
            and post_episode_fault is None
        )
    ):
        errors["session_not_cleanly_closed"] += 1
    for field in ("capture_error", "control_error", "control_abort_reason", "error"):
        if session.get(field) and not (
            field == "control_abort_reason"
            and post_episode_fault is not None
        ):
            errors[field] += 1
    quality_path = episode / "quality.json"
    if not quality_path.is_file():
        errors["missing_quality"] += 1
    elif (
        json.loads(quality_path.read_text()).get("session_fault") is not False
        and post_episode_fault is None
    ):
        errors["session_fault_or_unknown"] += 1
    for role in ("workspace", "wrist"):
        frames = list(rows(episode / role / "frames.jsonl"))
        frame_maps[role] = {frame["video_frame_index"]: frame for frame in frames}
        previous = None
        for index, frame in enumerate(frames):
            if frame["video_frame_index"] != index:
                errors[role + "_frame_index"] += 1
            if previous is not None:
                if frame["host_monotonic_ns"] <= previous["host_monotonic_ns"]:
                    errors[role + "_timestamp_regression"] += 1
                if frame["source_frame_number"] != previous["source_frame_number"] + 1:
                    errors[role + "_source_frame_gap"] += 1
            previous = frame
        capture = cv2.VideoCapture(str(episode / role / "rgb.mp4"))
        decoded = 0
        dimensions_ok = True
        color = metadata.get("camera_profiles", {}).get(role, {}).get("color", {})
        video_fps = capture.get(cv2.CAP_PROP_FPS)
        try:
            while capture.isOpened():
                available, image = capture.read()
                if not available:
                    break
                decoded += 1
                dimensions_ok &= image.shape[:2] == (color.get("height"), color.get("width"))
        finally:
            capture.release()
        if decoded == 0 or decoded != len(frames) or decoded != metadata.get("frames", {}).get(role):
            errors[role + "_video_frame_count"] += 1
        if not dimensions_ok:
            errors[role + "_video_dimensions"] += 1
        videos[role] = {"decoded_frames": decoded, "frame_records": len(frames), "fps": video_fps}
    sample_count = 0
    previous_stamp = None
    measured_dh = 0
    for source_index, sample in enumerate(rows(episode / "samples.jsonl")):
        if source_index < trim_start_samples:
            continue
        if end_sample_exclusive is not None and source_index >= end_sample_exclusive:
            break
        sample_count += 1
        stamp = sample["timestamp_ns"]
        if previous_stamp is not None and abs(stamp - previous_stamp - 1e9 / 30) > 2:
            errors["sample_timing_gap"] += 1
        previous_stamp = stamp
        errors.update(sample.get("issues", []))
        for field in ("arm_measured_rad", "arm_emitted_rad", "arm_destination_rad"):
            if not finite_vector(sample.get(field), 6):
                errors["invalid_" + field] += 1
        for field in ("native_record_ns", "arm_measured_at_ns"):
            timestamp = sample.get(field)
            if type(timestamp) is not int or not 0 <= stamp - timestamp <= 100_000_000:
                errors["missing_stale_or_future_" + field] += 1
        command = sample.get("dh_command") or {}
        position = command.get("position_permille")
        submitted = command.get("submitted_ns")
        if type(position) is not int or not 0 <= position <= 1000:
            errors["invalid_dh_command"] += 1
        if type(submitted) is not int or not 0 < submitted <= stamp:
            errors["missing_or_future_dh_command_time"] += 1
        if sample.get("dh_measured_position") is not None:
            measured_dh += 1
        for role in frame_maps:
            frame = (sample.get("cameras") or {}).get(role)
            if frame is None:
                errors["missing_" + role] += 1
            elif (frame_maps[role].get(frame.get("video_frame_index")) != frame
                  or not 0 <= stamp - frame["host_monotonic_ns"] <= 100_000_000):
                errors["invalid_" + role + "_reference"] += 1
    if not sample_count:
        errors["empty_samples"] += 1
    remaining = []
    if measured_dh != sample_count:
        remaining.append(
            "fresh controller-cache DH feedback for every retained sample"
        )
    remaining.extend(
        [
            "reviewed task demonstration",
            "DH training materialization and loader smoke test",
        ]
    )
    return {"episode": episode.name, "task": metadata.get("task"),
            "videos": videos, "samples": sample_count,
            "dh_measured_samples": measured_dh, "errors": dict(errors),
            "raw_alignment_pass": not errors,
            "training_ready": False,
            "post_episode_control_fault": post_episode_fault,
            "dh_state_timestamp_semantics":
                "controller_query_completion_not_device_sample",
            "dh_device_freshness_verified": False,
            "remaining_requirements": remaining}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args(argv)
    session = json.loads((args.session / "session.json").read_text(encoding="utf-8"))
    reports = []
    for episode in sorted((args.session / "episodes").glob("episode_*")):
        try:
            trim_start_samples = leading_unavailable_sample_count(episode)
            report = audit_episode(
                episode,
                session,
                trim_start_samples=trim_start_samples,
            )
            report["trimmed_prefix_samples"] = trim_start_samples
            reports.append(report)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reports.append({"episode": episode.name, "raw_alignment_pass": False,
                            "training_ready": False, "error": str(exc)})
    print(json.dumps({"session": str(args.session), "episodes": reports,
                      "training_ready": False}, ensure_ascii=False, indent=2))
    return 0 if reports and all(report["raw_alignment_pass"] for report in reports) else 2


if __name__ == "__main__":
    raise SystemExit(main())
