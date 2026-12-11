"""DH raw episode recording: reuse isolated cameras; never open a robot SDK session.

Videos retain original acquired frames. A derived causal index maps 30 Hz slots
to those frames and native command/state records; it is not a LeRobot dataset.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import time

from embodiment_core.config import load_yaml
from vision_interface.realsense_adapter import resolve_realsense_config


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def native_time(row: dict) -> int:
    # The record cannot be available before its DH write and cycle complete.
    cycle = max(int(row.get(k) or 0) for k in
                ("host_monotonic_ns", "cycle_end_ns", "dh_end_ns"))
    cache = row.get("dh_cached_feedback") or {}
    return max(cycle, int(cache.get("query_end_ns") or 0))


class CausalCursor:
    def __init__(self, values, timestamp):
        self.values, self.timestamp = iter(values), timestamp
        self.pending = next(self.values, None)
        self.latest = None
        self.previous_ns = -1

    def at(self, stamp: int):
        while self.pending is not None and self.timestamp(self.pending) <= stamp:
            current_ns = self.timestamp(self.pending)
            if current_ns < self.previous_ns:
                raise ValueError("source timestamp regression")
            self.previous_ns = current_ns
            self.latest = self.pending
            self.pending = next(self.values, None)
        return self.latest


def synchronize_episode(
    episode: Path,
    native_file: Path,
    *,
    dh_feedback_file: Path | None = None,
    require_dh_feedback: bool = False,
    fps=30,
    camera_age_ns=100_000_000,
    robot_age_ns=100_000_000,
) -> dict:
    """Build a causal 30 Hz index from camera, arm, and DH cache data.

    ``dh_feedback_file`` selects the optional independent sidecar. When it is
    absent, ``require_dh_feedback=True`` uses the cache embedded in each native
    cycle row. The latter keeps one controller session and is the production
    collection path.
    """
    from .dh_state import validate_controller_cache

    meta = json.loads((episode / "episode.json").read_text())
    start, end = meta["start_ns"], meta["end_ns"]
    def native_rows():
        last_dh = None
        for row in rows(native_file):
            if row.get("dh_position", -1) >= 0 and row.get("dh_result") == 0:
                last_dh = {"position_permille": row["dh_position"],
                           "submitted_ns": row.get("dh_end_ns"), "source": "commanded"}
            yield {**row, "last_dh_command": last_dh}
    robot = CausalCursor(native_rows(), native_time)
    feedback = None
    if dh_feedback_file is not None:
        if not dh_feedback_file.is_file():
            raise ValueError("DH feedback sidecar output is missing")
        feedback = CausalCursor(
            (
                row
                for row in rows(dh_feedback_file)
                if type(row.get("query_end_ns")) is int
                and row["query_end_ns"] > 0
            ),
            lambda row: row["query_end_ns"],
        )
    cameras = {role: CausalCursor(rows(episode / role / "frames.jsonl"),
                                  lambda r: r["host_monotonic_ns"])
               for role in ("workspace", "wrist")}
    valid = total = cache_samples = 0
    with (episode / "samples.jsonl").open("w", encoding="utf-8") as out:
        index = 0
        while (stamp := start + index * 1_000_000_000 // fps) < end:
            n = robot.at(stamp)
            frames = {role: cur.at(stamp) for role, cur in cameras.items()}
            issues = []
            if n is None or stamp - native_time(n) > robot_age_ns:
                issues.append("missing_or_stale_robot")
            for role, frame in frames.items():
                if frame is None or stamp - frame["host_monotonic_ns"] > camera_age_ns:
                    issues.append("missing_or_stale_" + role)
            if n is None or n.get("last_dh_command") is None:
                issues.append("unknown_dh_command")
            if feedback is not None:
                cache = feedback.at(stamp)
            else:
                cache = None if n is None else n.get("dh_cached_feedback")
            try:
                position_permille = validate_controller_cache(cache, stamp)
                cache_valid = True
            except (TypeError, ValueError):
                position_permille = None
                cache_valid = False
                if feedback is not None or require_dh_feedback:
                    issues.append("missing_or_stale_dh_feedback")
            cache_samples += cache_valid
            state_feedback_usable = (
                cache_valid and (feedback is not None or require_dh_feedback)
            )
            record = {
                "index": index, "timestamp_ns": stamp, "cameras": frames,
                "native_record_ns": None if n is None else native_time(n),
                "arm_measured_rad": None if n is None else n.get("measured_joint_rad"),
                "arm_measured_at_ns": None if n is None else n.get("measured_at_ns"),
                "arm_emitted_rad": None if n is None else n.get("emitted_command_rad"),
                "arm_destination_rad": None if n is None else n.get("active_segment_destination_rad"),
                "dh_command": None if n is None else n.get("last_dh_command"),
                "dh_measured_position": (
                    position_permille / 1000.0 if state_feedback_usable else None
                ),
                "dh_feedback_source": (
                    "controller_cache"
                    if state_feedback_usable
                    else "controller_cache_diagnostic"
                    if cache_valid
                    else "unavailable"
                ),
                "dh_cached_feedback": cache,
                "dh_cache_query_valid": cache_valid,
                "dh_cache_query_age_ns": stamp - cache["query_end_ns"] if cache_valid else None,
                "issues": issues,
            }
            if record["arm_measured_rad"] is None or record["arm_emitted_rad"] is None:
                issues.append("missing_arm_values")
            out.write(json.dumps(record) + "\n")
            valid += not issues
            total += 1
            index += 1
    quality = {"samples": total, "valid_samples": valid,
               "valid_ratio": valid / total if total else 0,
               "fps": fps, "time_domain": "host_monotonic_ns",
               "future_samples_used": False,
               "dh_feedback_required": feedback is not None or require_dh_feedback,
               "dh_feedback_transport": (
                   "sidecar"
                   if feedback is not None
                   else "native_cycle_cache"
                   if require_dh_feedback
                   else "diagnostic_native_cycle_cache"
               ),
               "dh_feedback_available": bool(
                   (feedback is not None or require_dh_feedback)
                   and total
                   and cache_samples == total
               ),
               "dh_cache_available_samples": cache_samples,
               "dh_cache_device_freshness_verified": False,
               "dh_state_timestamp_semantics": (
                   "controller_query_completion_not_device_sample"
               ),
               "camera_source_frame_gaps": meta.get("source_frame_gaps", {}),
               "training_ready": False, "review_required": True}
    save_json(episode / "quality.json", quality)
    return quality


def materialize_dh_episode(
    episode: Path,
    output_root: Path,
    *,
    reviewed_success=False,
    start_frame=None,
    end_frame=None,
    arm_action_source="accepted_event",
    state_dim=7,
) -> Path:
    """Convert an immutable DH archive through the shared raw writer."""
    import cv2
    from .dh_validation import audit_episode, finite_vector
    from .raw_episode import RawEpisodeWriter
    from .validation import validate_episode

    episode, output_root = episode.resolve(), output_root.resolve()
    session_root = episode.parent.parent
    if output_root.is_relative_to(session_root):
        raise ValueError("derived output must be outside the raw session")
    metadata = json.loads((episode / "episode.json").read_text())
    session = json.loads((session_root / "session.json").read_text())
    event_files = list((session_root / "control").glob("*.events.jsonl"))
    if len(event_files) != 1:
        raise ValueError("exactly one accepted-target event stream is required")

    def accepted_time(row):
        available_ns = row.get("accepted_target_available_ns")
        if type(available_ns) is int and available_ns > 0:
            return available_ns
        return max(
            int(row.get(key) or 0)
            for key in ("command_timestamp_ns", "control_monotonic_ns")
        )

    if arm_action_source not in {"accepted_event", "native_destination"}:
        raise ValueError("unsupported arm_action_source")
    if arm_action_source == "native_destination":
        native_files = list(
            (session_root / "control").glob("*.native_cycles.jsonl")
        )
        if len(native_files) != 1:
            raise ValueError("exactly one native cycle stream is required")

        def native_targets():
            for row in rows(native_files[0]):
                sequence = row.get("resampler_to_sequence")
                if type(sequence) is not int or sequence <= 0:
                    # The startup hold is not an operator action.
                    continue
                vector = row.get("active_segment_destination_rad")
                if not finite_vector(vector, 6):
                    raise ValueError(
                        "native destination is missing six finite joints"
                    )
                yield {
                    "accepted_joint_target_rad": vector,
                    "command_timestamp_ns": native_time(row),
                    "native_target_packet_sequence": sequence,
                    "native_output_event": row.get("output_event"),
                    "native_record_ns": native_time(row),
                }

        targets = CausalCursor(native_targets(), accepted_time)
    else:
        targets = CausalCursor(
            (
                row
                for row in rows(event_files[0])
                if row.get("accepted") is True
                and row.get("output_applied") is True
                and accepted_time(row) > 0
            ),
            accepted_time,
        )
    samples = list(rows(episode / "samples.jsonl"))
    if not samples:
        raise ValueError("episode has no samples")
    if start_frame is not None and (
        type(start_frame) is not int or start_frame < 0
    ):
        raise ValueError("start_frame must be a non-negative integer or None")
    if end_frame is not None and (type(end_frame) is not int or end_frame < 0):
        raise ValueError("end_frame must be a non-negative integer or None")

    if start_frame is None:
        resolved_start = None
        for source_index, sample in enumerate(samples):
            target = targets.at(sample["timestamp_ns"])
            if not sample.get("issues") and target is not None:
                resolved_start = source_index
                break
        if resolved_start is None:
            raise ValueError(
                "no aligned samples with known accepted arm targets and DH commands"
            )
    else:
        resolved_start = start_frame

    resolved_end = len(samples) - 1 if end_frame is None else end_frame
    if resolved_start >= len(samples):
        raise ValueError(
            f"start_frame must be less than the {len(samples)} source samples"
        )
    if resolved_end < resolved_start:
        raise ValueError("end_frame must be greater than or equal to start_frame")
    if resolved_end >= len(samples):
        raise ValueError(
            f"end_frame must be less than the {len(samples)} source samples"
        )

    aligned = []
    for source_index in range(resolved_start, resolved_end + 1):
        sample = samples[source_index]
        target = targets.at(sample["timestamp_ns"])
        if sample.get("issues") or target is None:
            raise ValueError(
                "invalid sample within selected frame range at source index "
                f"{source_index}; review segment boundaries"
            )
        if not finite_vector(target.get("accepted_joint_target_rad"), 6):
            raise ValueError(
                "accepted arm event is missing a valid six-joint target vector "
                f"for source index {source_index}"
            )
        aligned.append((source_index, sample, target))
    if not aligned:
        raise ValueError("no aligned samples with known accepted arm targets and DH commands")
    report = audit_episode(
        episode,
        session,
        trim_start_samples=resolved_start,
        end_sample_exclusive=resolved_end + 1,
    )
    if not report["raw_alignment_pass"]:
        raise ValueError("raw archive audit failed: " + json.dumps(report["errors"]))
    for previous, current in zip(aligned, aligned[1:]):
        if abs(current[1]["timestamp_ns"] - previous[1]["timestamp_ns"] - 1e9 / 30) > 2:
            raise ValueError("import requires an unbroken 30 Hz causal timeline")
    from .dh_state import measured_state7
    if state_dim not in (6, 7):
        raise ValueError("state_dim must be 6 or 7")
    state7 = state_dim == 7
    if state7:
        for source_index, sample, _ in aligned:
            try:
                measured_state7(sample)
            except ValueError as exc:
                raise ValueError(f"source sample {source_index}: {exc}") from exc
    writer = RawEpisodeWriter(output_root, task_name=metadata["task"],
        operator=metadata.get("operator", "unknown"), dataset_profile="jaka_dh_7d_v1" if state7 else "jaka_dh_armstate6_action7_v1",
        metadata={"dh_state_source": "controller_cache" if state7 else "unavailable",
                  "dh_device_freshness_verified": False,
                  "source_episode": str(episode), "source_git_head": session.get("git_head"),
                  "trimmed_prefix_samples": resolved_start,
                  "requested_frame_range": [start_frame, end_frame],
                  "frame_range": [resolved_start, resolved_end],
                  "frame_range_semantics": "zero_based_absolute_inclusive_samples_jsonl_indices",
                  "frame_aligned_sample_count": len(aligned),
                  "source_sample_count": len(samples),
                  "source_post_episode_control_fault": report.get(
                      "post_episode_control_fault"
                  ),
                  "excluded_prefix_samples": resolved_start,
                  "excluded_suffix_samples": len(samples) - resolved_end - 1,
                  "selected_start_timestamp_ns": aligned[0][1]["timestamp_ns"],
                  "selected_end_timestamp_ns": aligned[-1][1]["timestamp_ns"],
                  "camera_profiles": metadata.get("camera_profiles", {}),
                  "arm_action_source": arm_action_source,
                  "action_semantics": (
                      "absolute_native_active_destination_and_normalized_tool_target"
                      if arm_action_source == "native_destination"
                      else "absolute_accepted_joint_target_and_normalized_tool_target"
                  )})

    def records():
        captures = {role: cv2.VideoCapture(str(episode / role / "rgb.mp4"))
                    for role in ("workspace", "wrist")}
        indices = {role: -1 for role in captures}
        images = {}
        try:
            for index, (source_index, sample, target) in enumerate(aligned):
                for role, capture in captures.items():
                    frame_index = sample["cameras"][role]["video_frame_index"]
                    if frame_index < indices[role]:
                        raise ValueError("camera reference regressed")
                    while indices[role] < frame_index:
                        available, image = capture.read()
                        if not available:
                            raise ValueError(f"{role} video ended before selected frame")
                        images[role] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        indices[role] += 1
                arm_action = target["accepted_joint_target_rad"]
                tool_target = sample["dh_command"]["position_permille"] / 1000
                action = [*arm_action, tool_target]
                yield ({"frame_index": index, "timestamp_ns": sample["timestamp_ns"],
                        "observation.state": (measured_state7(sample) if state7 else sample["arm_measured_rad"]),
                        "action": action},
                       images["workspace"], images["wrist"],
                       {"frame_index": index, "source_sample_index": source_index,
                        "source_cameras": sample["cameras"],
                        "arm_measured_at_ns": sample["arm_measured_at_ns"],
                        "accepted_target_sequence": target.get("accepted_target_sequence"),
                        "arm_action_source": arm_action_source,
                        "arm_action": arm_action,
                        "tool_action": tool_target,
                        "action": action,
                        "native_target_packet_sequence": target.get(
                            "native_target_packet_sequence"
                        ),
                        "native_output_event": target.get("native_output_event"),
                        "native_target_record_ns": target.get("native_record_ns"),
                        "accepted_target_available_ns": accepted_time(target),
                        "dh_command": sample["dh_command"],
                        "dh_cached_feedback": sample.get("dh_cached_feedback")})
        finally:
            for capture in captures.values():
                capture.release()
    result = writer.import_aligned_rows(records(), reviewed_success=reviewed_success)
    excluded_path = result / "audit" / "excluded_rows.jsonl"
    with excluded_path.open("w", encoding="utf-8") as stream:
        for source_index, sample in enumerate(samples):
            if resolved_start <= source_index <= resolved_end:
                continue
            record = {
                "source_sample_index": source_index,
                "timestamp_ns": sample.get("timestamp_ns"),
                "side": "prefix" if source_index < resolved_start else "suffix",
                "issues": sample.get("issues", []),
                "reason": "outside_reviewed_frame_range",
            }
            stream.write(json.dumps(record) + "\n")
    validation = validate_episode(result, deep=True)
    if not validation["valid"]:
        raise ValueError("derived archive validation failed: " + json.dumps(validation["errors"]))
    return result


class RGBEpisode:
    def __init__(self, path: Path, start_ns: int, task: str, operator: str, profiles: dict):
        import cv2
        self.cv2 = cv2
        self.path = path
        path.mkdir()
        self.meta = {"schema": "jaka_dh_raw_episode.v1", "start_ns": start_ns,
                     "end_ns": None, "task": task, "operator": operator,
                     "status": "recording", "camera_profiles": profiles,
                     "control_streams": "../../control", "time_domain": "host_monotonic_ns",
                     "dh_feedback_source": "unavailable", "training_ready": False}
        self.resources = ExitStack()
        self.writers, self.streams, self.counts = {}, {}, {}
        self.last_frame = {}
        self.gaps = {role: 0 for role in profiles}
        try:
            for role, profile in profiles.items():
                directory = path / role
                directory.mkdir()
                color = profile["color"]
                writer = cv2.VideoWriter(str(directory / "rgb.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"), color["nominal_fps"],
                    (color["width"], color["height"]))
                self.resources.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError("cannot open video writer: " + role)
                self.writers[role] = writer
                self.streams[role] = self.resources.enter_context(
                    (directory / "frames.jsonl").open("w", encoding="utf-8"))
                self.counts[role] = 0
            save_json(path / "episode.json", self.meta)
        except BaseException:
            self.resources.close()
            raise

    def append(self, role, frame):
        if frame.host_monotonic_ns < self.meta["start_ns"]:
            return
        previous = self.last_frame.get(role)
        if previous is not None:
            if frame.rgb_frame_number <= previous:
                raise ValueError("camera frame regression: " + role)
            self.gaps[role] += max(0, frame.rgb_frame_number - previous - 1)
        self.last_frame[role] = frame.rgb_frame_number
        self.writers[role].write(self.cv2.cvtColor(frame.rgb, self.cv2.COLOR_RGB2BGR))
        self.streams[role].write(json.dumps({
            "video_frame_index": self.counts[role],
            "host_monotonic_ns": frame.host_monotonic_ns,
            "device_timestamp_ms": frame.device_rgb_timestamp_ms,
            "timestamp_domain": frame.rgb_timestamp_domain,
            "source_frame_number": frame.rgb_frame_number}) + "\n")
        self.counts[role] += 1

    def close(self, status, end_ns):
        self.resources.close()
        self.writers.clear()
        self.streams.clear()
        self.meta.update(status=status, end_ns=end_ns, frames=self.counts,
                         source_frame_gaps=self.gaps)
        save_json(self.path / "episode.json", self.meta)
        destination = self.path.with_suffix("")
        delays = (0.0, 0.01, 0.02, 0.04, 0.08) if os.name == "nt" else (0.0,)
        for delay in delays:
            if delay:
                time.sleep(delay)
            try:
                self.path.rename(destination)
                break
            except PermissionError:
                if delay == delays[-1]:
                    raise
        return destination


def camera_recorder(config_path: str, root: str, task: str, operator: str,
                    commands, responses, stop):
    """Own cameras and encoding outside the robot process; bounded command queues."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from .process_runtime import ProcessCamera, configure_non_realtime_affinity
    config = load_yaml(config_path)
    cpu = config.get("runtime", {}).get("native_control_cpu")
    configure_non_realtime_affinity(cpu)
    root = Path(root)
    cameras, active = {}, None
    last = {role: -1 for role in ("workspace", "wrist")}
    sequence = 0
    def notify(value):
        responses.put(value, timeout=2)
    try:
        serials = set()
        for role in last:
            camera_config = resolve_realsense_config(config, camera_name=role)
            serial = camera_config.get("serial")
            if not serial or serial in serials:
                raise ValueError("two explicit, distinct camera serials required")
            serials.add(serial)
            if camera_config.get("capture_depth", True):
                raise ValueError("DH first collection version requires capture_depth: false")
            camera = ProcessCamera(role, camera_config, capacity=16,
                                   forbidden_cpu=cpu, context=mp.get_context("spawn"))
            cameras[role] = camera
            camera.start(10)
        profiles = {role: camera.profile_metadata() for role, camera in cameras.items()}
        notify({"event": "ready", "profiles": profiles})
        from shadow_tap import Tap
        tap = Tap(os.environ['ACT7_SHADOW_DIR'])
        while not stop.is_set():
            try:
                command = commands.get_nowait()
            except queue.Empty:
                command = None
            if command:
                action = command["action"]
                stamp = command["timestamp_ns"]
                if action == "r" and active is None:
                    sequence += 1
                    active = RGBEpisode(root / "episodes" / f"episode_{sequence:06d}.partial",
                                        stamp, task, operator, profiles)
                    notify({"event": "recording", "path": str(active.path)})
                elif action in ("s", "f", "d") and active is not None:
                    path = active.close({"s": "success", "f": "failure", "d": "discarded"}[action], stamp)
                    active = None
                    notify({"event": "saved", "path": str(path)})
            for role, camera in cameras.items():
                if camera.error:
                    raise RuntimeError(role + ": " + camera.error)
                ref, _skipped = camera.latest_after(last[role])
                if ref is not None:
                    last[role] = ref.host_monotonic_ns
                    if active is not None:
                        active.append(role, ref.snapshot())
                if active is not None and time.monotonic_ns() - last[role] > 1_000_000_000:
                    raise RuntimeError("camera stale: " + role)
            tap.offer(cameras, root / 'control')
            stop.wait(0.001)
    except BaseException as exc:
        notify({"event": "error", "error": str(exc)})
        if active is not None:
            active.close("invalid", time.monotonic_ns())
            active = None
    finally:
        if active is not None:
            active.close("interrupted", time.monotonic_ns())
        for camera in cameras.values():
            camera.stop()
