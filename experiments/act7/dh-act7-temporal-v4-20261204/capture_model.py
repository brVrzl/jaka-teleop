#!/usr/bin/env python3
"""Validated bounded DH teleop plus isolated, manually segmented RGB episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import select
import signal
import subprocess
import sys
import time

ROOT = Path(os.environ.get("JAKA_PROJECT_ROOT", Path(__file__).resolve().parents[3])).resolve()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "overlay"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from episode_dataset.dh_collection import (
    camera_recorder, native_time, save_json, synchronize_episode,
)
from episode_dataset.dh_validation import classify_post_episode_control_fault


def source_provenance(root):
    """Return source identity without requiring a Git checkout."""
    root = Path(root).resolve()
    provenance = {
        "kind": "git",
        "git_head": None,
        "git_diff": b"",
        "error": None,
    }
    manifest = root / "SOURCE_MANIFEST.json"
    if manifest.is_file():
        provenance.update({
            "kind": "source-manifest",
            "manifest": str(manifest),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        })
        return provenance
    if not (root / ".git").exists():
        provenance.update(kind="filesystem", error="no repository metadata at source root")
        return provenance
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        if head.returncode == 0 and head.stdout.strip():
            provenance["git_head"] = head.stdout.strip()
            patch = subprocess.run(
                ["git", "-C", str(root), "diff", "HEAD", "--binary"],
                check=False,
                capture_output=True,
            )
            if patch.returncode == 0:
                provenance["git_diff"] = patch.stdout
            else:
                provenance["error"] = (
                    patch.stderr.decode("utf-8", errors="replace").strip()
                    or "git diff failed"
                )
            return provenance
        provenance["error"] = (
            head.stderr.strip() or "not a Git checkout"
        )
    except OSError as exc:
        provenance["error"] = str(exc)

    provenance["kind"] = "filesystem"
    return provenance


def latest_native(directory):
    files = list(directory.glob("*.native_cycles.jsonl"))
    if len(files) != 1:
        return None
    with files[0].open("rb") as f:
        f.seek(0, 2)
        length = f.tell()
        f.seek(max(0, length - 131072))
        lines = f.read().splitlines()
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(row.get("measured_joint_rad"), list):
            return row
    return None


def has_successful_dh_command(directory):
    """Require a known commanded label in this session, not measured feedback."""
    files = list(directory.glob("*.native_cycles.jsonl"))
    if len(files) != 1:
        return False
    with files[0].open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # The native stream may still be writing its last row.
            if (0 <= row.get("dh_position", -1) <= 1000
                    and row.get("dh_result") == 0
                    and row.get("dh_end_ns", 0) > 0):
                return True
    return False


def latest_feedback(directory):
    path = directory / "dh_feedback.jsonl"
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(0, 2)
        length = stream.tell()
        stream.seek(max(0, length - 131072))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        if type(row.get("query_end_ns")) is int:
            return row
    return None


def fresh_feedback(directory, *, maximum_age_ns=100_000_000):
    from episode_dataset.dh_state import validate_controller_cache

    row = latest_feedback(directory)
    try:
        validate_controller_cache(
            row,
            time.monotonic_ns(),
            maximum_query_age_ns=maximum_age_ns,
        )
    except (TypeError, ValueError):
        return None
    return row


def fresh_native_feedback(directory, *, maximum_age_ns=100_000_000):
    """Return a fresh native cycle carrying the same-session DH cache."""
    from episode_dataset.dh_state import validate_controller_cache

    row = latest_native(directory)
    cache = None if row is None else row.get("dh_cached_feedback")
    try:
        validate_controller_cache(
            cache,
            time.monotonic_ns(),
            maximum_query_age_ns=maximum_age_ns,
        )
    except (TypeError, ValueError):
        return None
    return row


def feedback_response_observed(directory, session_started_ns, *, reference_ns=None):
    """Require a same-session changing valid feedback position before recording."""
    from episode_dataset.dh_state import validate_controller_cache
    reference_ns = time.monotonic_ns() if reference_ns is None else reference_ns
    minimum = maximum = None
    files = list(directory.glob("*.native_cycles.jsonl"))
    if len(files) != 1:
        return False
    with files[0].open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
                cache = row.get("dh_cached_feedback")
                position = validate_controller_cache(cache, native_time(row))
                if (cache["query_start_ns"] < session_started_ns
                        or cache["query_end_ns"] > reference_ns):
                    continue
            except (TypeError, ValueError, KeyError):
                continue
            minimum = position if minimum is None else min(minimum, position)
            maximum = position if maximum is None else max(maximum, position)
            if maximum - minimum >= 50:
                return True
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--xrobo-sdk", type=Path)
    parser.add_argument(
        "--native-worker",
        type=Path,
        help="native worker built with same-session DH cache telemetry",
    )
    parser.add_argument(
        "--jaka-feedback-sdk",
        type=Path,
        help="optional libjakaAPI.so for the explicit legacy sidecar mode",
    )
    parser.add_argument(
        "--dh-feedback-source",
        choices=("native-cache", "sidecar"),
        default="native-cache",
        help=(
            "native-cache keeps one JAKA session; sidecar is retained only "
            "for explicit diagnostics"
        ),
    )
    parser.add_argument("--root", type=Path, default=Path("data/dh_episodes"))
    parser.add_argument("--task", required=True)
    parser.add_argument("--operator", default="user01")
    parser.add_argument("--duration-sec", type=float,
                        help="explicit bounded run duration, >0 and <=80 seconds; default keeps YAML")
    parser.add_argument("--cameras-only", action="store_true",
                        help="test recording/segmentation without connecting to JAKA or Quest")
    parser.add_argument("--session-result-file", type=Path)
    args = parser.parse_args(argv)
    if not args.cameras_only and (args.xrobo_sdk is None or not args.xrobo_sdk.is_file()):
        parser.error("live collection requires an existing --xrobo-sdk library")
    if (
        not args.cameras_only
        and args.dh_feedback_source == "sidecar"
        and (
            args.jaka_feedback_sdk is None
            or not args.jaka_feedback_sdk.is_file()
        )
    ):
        parser.error(
            "live collection requires --jaka-feedback-sdk pointing to libjakaAPI.so"
        )
    import yaml
    config = yaml.safe_load(args.runtime_config.read_text())
    if args.duration_sec is not None:
        if not math.isfinite(args.duration_sec) or not 0 < args.duration_sec <= 80:
            parser.error("--duration-sec must be finite, >0 and <=80 seconds")
        config["runtime"]["bounded_duration_sec"] = args.duration_sec
    limit = float(config["runtime"]["bounded_duration_sec"])
    if not math.isfinite(limit) or not 0 < limit <= 80:
        parser.error("runtime.bounded_duration_sec must be finite, >0 and <=80 seconds")
    print(f"CAPTURE_RUN_LIMIT_SEC={limit:g}; press s to confirm success and save before the run ends", flush=True)
    if args.native_worker is not None:
        config["runtime"]["worker"] = str(args.native_worker.resolve())
    if not args.cameras_only and args.dh_feedback_source == "native-cache":
        worker = Path(str(config["runtime"].get("worker", "")))
        if not worker.is_absolute():
            worker = ROOT / worker
        if not worker.is_file():
            parser.error(f"native-cache worker does not exist: {worker}")
        if b"JAKA_DH_FEEDBACK_CACHE" not in worker.read_bytes():
            parser.error(
                "native-cache worker predates same-session feedback telemetry; "
                "build native/jaka_servo_worker into a separate output directory"
            )
    session = args.root.resolve() / (time.strftime("session_%Y%m%d_%H%M%S_") + str(os.getpid()))
    session.mkdir(parents=True, exist_ok=False)
    (session / "episodes").mkdir()
    control_dir = session / "control"
    control_dir.mkdir()
    config["collection_profile"] = "diagnostic"
    config["runtime"]["log_dir"] = str(control_dir)
    # Keep live target-generation, transport, speed and camera settings intact.
    runtime_file = session / "runtime.yaml"
    runtime_file.write_text(yaml.safe_dump(config, sort_keys=False))
    metadata = {"schema": "jaka_dh_raw_session.v1", "task": args.task,
                "operator": args.operator, "cameras_only": args.cameras_only,
                "started_ns": time.monotonic_ns(), "status": "starting",
                "training_ready": False, "robot_returncode": None,
                "dh_feedback_source": args.dh_feedback_source}
    save_json(session / "session.json", metadata)
    provenance = source_provenance(ROOT)
    metadata["git_head"] = provenance["git_head"] or "unavailable"
    metadata["source_provenance"] = {
        key: value
        for key, value in provenance.items()
        if key != "git_diff"
    }
    metadata["bounded_duration_sec"] = limit
    metadata["capture_adapter_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    baseline_manifest = ROOT / "tools/capture_state7_baseline.json"
    if baseline_manifest.is_file():
        metadata["capture_baseline_manifest_sha256"] = hashlib.sha256(baseline_manifest.read_bytes()).hexdigest()
    if provenance["kind"] == "source-manifest":
        (session / "SOURCE_MANIFEST.json").write_bytes((ROOT / "SOURCE_MANIFEST.json").read_bytes())
    if not args.cameras_only:
        worker_path = Path(str(config["runtime"]["worker"]))
        if not worker_path.is_absolute():
            worker_path = ROOT / worker_path
        metadata["native_worker_path"] = str(worker_path.resolve())
        metadata["native_worker_sha256"] = hashlib.sha256(worker_path.read_bytes()).hexdigest()
    save_json(session / "session.json", metadata)
    (session / "source.patch").write_bytes(provenance["git_diff"])
    context = mp.get_context("spawn")
    commands, responses, stop = context.Queue(16), context.Queue(32), context.Event()
    recorder = context.Process(target=supervised_camera_recorder, args=(str(runtime_file), str(session),
        args.task, args.operator, commands, responses, stop), name="dh-episode-recorder")
    robot, stdout = None, None
    feedback_process, feedback_stdout = None, None
    feedback_failure_reported = False
    pending_finish = None
    finish_after_ack = False
    recording, busy, healthy = False, False, True
    exit_code = 0
    try:
        recorder.start()
        ready = responses.get(timeout=150)
        if ready["event"] != "ready":
            raise RuntimeError(str(ready))
        print("CAMERAS_READY SESSION=" + str(session), flush=True)
        commands.put({"action":"r", "timestamp_ns":time.monotonic_ns()})
        if not args.cameras_only:
            stdout = (control_dir / "teleop.stdout.txt").open("w", buffering=1)
            robot_environment = {
                **os.environ,
                "PYTHONPATH": str(ROOT / "src"),
                "PYTHONUNBUFFERED": "1",
            }
            if args.dh_feedback_source == "native-cache":
                # Presence enables the native worker's same-session cache poll.
                # Request/response records land in native cycle telemetry.
                robot_environment["JAKA_DH_FEEDBACK_CACHE"] = str(
                    control_dir / "dh_feedback.cache"
                )
            else:
                robot_environment.pop("JAKA_DH_FEEDBACK_CACHE", None)
            robot = subprocess.Popen([
                sys.executable, str(Path(__file__).resolve().parent / "act_dh_physical_rollout.py"),
                "--runtime-config", str(runtime_file), "--xrobo-sdk", str(args.xrobo_sdk.resolve()),
                "--xrobo-raw-log", str(control_dir / "quest.raw.jsonl"),
                "--dh-gripper"],
                cwd=ROOT, env=robot_environment,
                stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=subprocess.STDOUT, start_new_session=True)
        metadata["status"] = "running"
        save_json(session / "session.json", metadata)
        print("MODEL TEST: video starts automatically; q stops the trial; model controls arm and DH", flush=True)
        print("No Quest control is used in this bounded model trial.", flush=True)
        next_status = time.monotonic()
        while True:
            while True:
                try:
                    response = responses.get_nowait()
                except queue.Empty:
                    break
                print("CAPTURE " + json.dumps(response), flush=True)
                if response["event"] == "recording":
                    recording, busy = True, False
                elif response["event"] == "saved":
                    recording, busy = False, False
                    finish_after_ack = acknowledge_saved_episode(metadata, response, pending_finish, session)
                elif response["event"] == "error":
                    healthy = False
                    metadata["capture_error"] = response["error"]
                    save_json(session / "session.json", metadata)
                    raise RuntimeError("camera capture failed: " + str(response["error"]))
            if finish_after_ack:
                break
            if robot is not None and robot.poll() is not None:
                metadata["robot_returncode"] = robot.returncode
                if robot.returncode != 0:
                    exit_code = 1
                print("ROBOT_EXIT=" + str(robot.returncode) + " LOG=" + str(control_dir / "teleop.stdout.txt"), flush=True)
                break
            if (
                not args.cameras_only
                and args.dh_feedback_source == "sidecar"
                and feedback_process is None
            ):
                native = latest_native(control_dir)
                if (
                    native is not None
                    and 0 <= time.monotonic_ns() - native_time(native)
                    < 1_000_000_000
                ):
                    feedback_stdout = (
                        control_dir / "dh_feedback.stdout.txt"
                    ).open("w", buffering=1)
                    feedback_process = subprocess.Popen(
                        [
                            sys.executable,
                            str(ROOT / "tools/dh_feedback_sidecar.py"),
                            "--runtime-config",
                            str(runtime_file),
                            "--output",
                            str(control_dir / "dh_feedback.jsonl"),
                            "--jaka-sdk",
                            str(args.jaka_feedback_sdk.resolve()),
                        ],
                        cwd=ROOT,
                        env={
                            **os.environ,
                            "PYTHONPATH": str(ROOT / "src"),
                            "PYTHONUNBUFFERED": "1",
                        },
                        stdin=subprocess.DEVNULL,
                        stdout=feedback_stdout,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    metadata["dh_feedback_path"] = str(
                        control_dir / "dh_feedback.jsonl"
                    )
                    metadata["dh_feedback_pid"] = feedback_process.pid
                    metadata["jaka_feedback_sdk"] = str(
                        args.jaka_feedback_sdk.resolve()
                    )
                    save_json(session / "session.json", metadata)
                    print(
                        "DH_FEEDBACK_START pid="
                        + str(feedback_process.pid),
                        flush=True,
                    )
            if (
                feedback_process is not None
                and feedback_process.poll() is not None
                and not feedback_failure_reported
            ):
                feedback_failure_reported = True
                metadata["dh_feedback_error"] = (
                    "sidecar_exited_before_session_end"
                )
                healthy = False
                exit_code = 1
                print(
                    "DH_FEEDBACK_EXIT="
                    + str(feedback_process.returncode)
                    + " LOG="
                    + str(control_dir / "dh_feedback.stdout.txt"),
                    flush=True,
                )
            if not recorder.is_alive() and healthy:
                raise RuntimeError("camera recorder exited unexpectedly")
            now = time.monotonic()
            if now >= next_status:
                n = None if args.cameras_only else latest_native(control_dir)
                camera_ok = (
                    recorder.is_alive()
                    and metadata.get("capture_error") is None
                )
                print("STATUS recording=" + str(recording) + " camera_ok=" + str(camera_ok)
                      + " robot_stream_fresh=" + str(n is not None and
                          0 <= time.monotonic_ns() - native_time(n) < 1_000_000_000)
                      + " dh_feedback_ready="
                      + str((
                            fresh_native_feedback(control_dir) is not None
                            if args.dh_feedback_source == "native-cache"
                            else fresh_feedback(control_dir) is not None
                        ) if not args.cameras_only else False),
                      flush=True)
                next_status = now + 2
            if not select.select([sys.stdin], [], [], 0.1)[0]:
                continue
            line = sys.stdin.readline()
            if not line or line.strip().lower() == "q":
                metadata["easy_finish_command"] = "q"
                break
            command = line.strip().lower()
            if command not in ("r", "s", "f", "d"):
                if command:
                    print("INVALID_COMMAND " + repr(command) + "; use r/s/f/d/q then Enter", flush=True)
                continue
            print("COMMAND_RECEIVED " + command, flush=True)
            if busy or not healthy:
                print("WAIT_FOR_CAPTURE_ACK_OR_RESOLVE_ERROR", flush=True)
                continue
            if command == "r" and not recording:
                if not args.cameras_only:
                    n = latest_native(control_dir)
                    if n is None or not 0 <= time.monotonic_ns() - native_time(n) < 1_000_000_000:
                        print("NOT_READY: wait for fresh native telemetry; inspect teleop.stdout.txt", flush=True)
                        continue
                    if args.dh_feedback_source == "sidecar":
                        if feedback_process is None or feedback_process.poll() is not None:
                            print("NOT_READY: DH feedback sidecar is not running; inspect dh_feedback.stdout.txt", flush=True)
                            continue
                        if fresh_feedback(control_dir) is None:
                            print("NOT_READY: wait for fresh valid DH controller-cache feedback", flush=True)
                            continue
                    elif fresh_native_feedback(control_dir) is None:
                        print("NOT_READY: wait for fresh native same-session DH cache feedback", flush=True)
                        continue
            elif command == "r" or not recording:
                print("INVALID_CAPTURE_STATE", flush=True)
                continue
            command_ns = time.monotonic_ns()
            commands.put_nowait({"action": command, "timestamp_ns": command_ns})
            if command in ("s", "f", "d"):
                pending_finish = (command, command_ns)
            busy = True
    except KeyboardInterrupt:
        print("OPERATOR_STOP", flush=True)
    except BaseException as exc:
        metadata["error"] = str(exc)
        exit_code = 1
        print("COLLECTION_ERROR=" + str(exc), flush=True)
    finally:
        previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            stop.set()
            if feedback_process is not None:
                if feedback_process.poll() is None:
                    feedback_process.send_signal(signal.SIGINT)
                    try:
                        feedback_process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        feedback_process.terminate()
                        feedback_process.wait(timeout=5)
                metadata["dh_feedback_returncode"] = feedback_process.returncode
                if feedback_process.returncode != 0:
                    metadata["dh_feedback_error"] = "nonzero_sidecar_exit"
                    exit_code = 1
            if robot is not None:
                if robot.poll() is None:
                    robot.send_signal(signal.SIGINT)
                    try:
                        robot.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        robot.terminate()
                        robot.wait(timeout=10)
                metadata["robot_returncode"] = robot.returncode
                if robot.returncode != 0:
                    exit_code = 1
            if recorder.pid is not None:
                recorder.join(timeout=40)
                if recorder.is_alive():
                    recorder.terminate()
                    recorder.join(timeout=5)
                    metadata["capture_error"] = "recorder_shutdown_timeout"
            if stdout is not None:
                stdout.close()
            if feedback_stdout is not None:
                feedback_stdout.close()
            # Drain errors that arrived during shutdown too.
            while True:
                try:
                    message = responses.get_nowait()
                except queue.Empty:
                    break
                if message["event"] == "error":
                    metadata["capture_error"] = message["error"]
            metadata["ended_ns"] = time.monotonic_ns()
            metadata["status"] = "closed"
            if metadata.get("capture_error"):
                exit_code = 1
            if not args.cameras_only:
                summaries = list(control_dir.glob("*.summary.json"))
                if len(summaries) != 1:
                    metadata["control_error"] = "missing_teleop_summary"
                else:
                    summary = json.loads(summaries[0].read_text())
                    metadata["stop_reason"] = summary.get("stop_reason")
                    metadata["control_abort_reason"] = summary.get("abort_reason")
                    metadata["native_outcome"] = summary.get("native_outcome")
                files = list(control_dir.glob("*.native_cycles.jsonl"))
                for episode in sorted((session / "episodes").glob("episode_*")):
                    if episode.suffix == ".partial":
                        continue
                    try:
                        if len(files) == 1:
                            quality = synchronize_episode(
                                episode,
                                files[0],
                                dh_feedback_file=(
                                    None
                                    if args.cameras_only
                                    or args.dh_feedback_source == "native-cache"
                                    else control_dir / "dh_feedback.jsonl"
                                ),
                                require_dh_feedback=not args.cameras_only,
                            )
                            post_episode_fault = (
                                classify_post_episode_control_fault(
                                    episode, metadata
                                )
                            )
                            quality["post_episode_control_fault"] = (
                                post_episode_fault
                            )
                            quality["session_fault"] = bool(
                                metadata.get("control_error")
                                or metadata.get("capture_error")
                                or (
                                    metadata.get("control_abort_reason")
                                    and post_episode_fault is None
                                )
                                or (
                                    metadata.get("robot_returncode") != 0
                                    and post_episode_fault is None
                                )
                            )
                            quality["episode_status"] = json.loads(
                                (episode / "episode.json").read_text())["status"]
                            quality["robot_returncode"] = metadata["robot_returncode"]
                            save_json(episode / "quality.json", quality)
                    except Exception as exc:
                        save_json(episode / "quality.json", {"error": str(exc), "training_ready": False})
                        exit_code = 1
                if metadata.get("control_error") or metadata.get("control_abort_reason"):
                    exit_code = 1
            save_json(session / "session.json", metadata)
            print("SESSION_SAVED=" + str(session), flush=True)
            if args.session_result_file is not None:
                save_json(args.session_result_file, {"session": str(session), "finish_command": metadata.get("easy_finish_command"), "exit_code": exit_code})
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
    return exit_code


from easy_capture_ui import acknowledge_saved_episode, single_key_terminal
from camera_startup_guard import supervised_camera_recorder

if __name__ == "__main__":
    with single_key_terminal():
        raise SystemExit(main())
