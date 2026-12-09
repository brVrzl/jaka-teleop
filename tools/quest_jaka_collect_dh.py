#!/usr/bin/env python3
"""Unlimited live-baseline DH teleop plus isolated, manually segmented RGB episodes."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import select
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from episode_dataset.dh_collection import (
    camera_recorder, native_time, save_json, synchronize_episode,
)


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--xrobo-sdk", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/dh_episodes"))
    parser.add_argument("--task", required=True)
    parser.add_argument("--operator", default="user01")
    parser.add_argument("--cameras-only", action="store_true",
                        help="test recording/segmentation without connecting to JAKA or Quest")
    args = parser.parse_args(argv)
    if not args.cameras_only and (args.xrobo_sdk is None or not args.xrobo_sdk.is_file()):
        parser.error("live collection requires an existing --xrobo-sdk library")
    import yaml
    config = yaml.safe_load(args.runtime_config.read_text())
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
                "training_ready": False, "robot_returncode": None}
    save_json(session / "session.json", metadata)
    metadata["git_head"] = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    (session / "source.patch").write_bytes(subprocess.check_output(
        ["git", "-C", str(ROOT), "diff", "HEAD", "--binary"]))
    context = mp.get_context("spawn")
    commands, responses, stop = context.Queue(16), context.Queue(32), context.Event()
    recorder = context.Process(target=camera_recorder, args=(str(runtime_file), str(session),
        args.task, args.operator, commands, responses, stop), name="dh-episode-recorder")
    robot, stdout = None, None
    recording, busy, healthy = False, False, True
    exit_code = 0
    try:
        recorder.start()
        ready = responses.get(timeout=30)
        if ready["event"] != "ready":
            raise RuntimeError(str(ready))
        print("CAMERAS_READY SESSION=" + str(session), flush=True)
        if not args.cameras_only:
            input("Press Enter to start arm + DH teleoperation (Ctrl+C cancels): ")
            stdout = (control_dir / "teleop.stdout.txt").open("w", buffering=1)
            robot = subprocess.Popen([
                sys.executable, str(ROOT / "tools/quest_jaka_hardware_xrobo_compat.py"),
                "--runtime-config", str(runtime_file), "--xrobo-sdk", str(args.xrobo_sdk.resolve()),
                "--xrobo-raw-log", str(control_dir / "quest.raw.jsonl"),
                "--rh56-command-path-absent", "--dh-gripper", "--manual-stop"],
                cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src"),
                               "PYTHONUNBUFFERED": "1"},
                stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=subprocess.STDOUT, start_new_session=True)
        metadata["status"] = "running"
        save_json(session / "session.json", metadata)
        print("COMMANDS (type then Enter): r=record s=success f=failure d=discard q=quit", flush=True)
        print("Grip release pauses following; it does not finish an episode.", flush=True)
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
                elif response["event"] == "error":
                    healthy = False
                    metadata["capture_error"] = response["error"]
                    print("CAPTURE_FAILED: no more episodes; robot remains under operator control. q exits.", flush=True)
            if robot is not None and robot.poll() is not None:
                metadata["robot_returncode"] = robot.returncode
                if robot.returncode != 0:
                    exit_code = 1
                print("ROBOT_EXIT=" + str(robot.returncode) + " LOG=" + str(control_dir / "teleop.stdout.txt"), flush=True)
                break
            if not recorder.is_alive() and healthy:
                raise RuntimeError("camera recorder exited unexpectedly")
            now = time.monotonic()
            if now >= next_status:
                n = None if args.cameras_only else latest_native(control_dir)
                print("STATUS recording=" + str(recording) + " camera_ok=" + str(healthy)
                      + " robot_stream_fresh=" + str(n is not None and
                          0 <= time.monotonic_ns() - native_time(n) < 1_000_000_000), flush=True)
                next_status = now + 2
            if not select.select([sys.stdin], [], [], 0.1)[0]:
                continue
            line = sys.stdin.readline()
            if not line or line.strip().lower() == "q":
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
                    if not has_successful_dh_command(control_dir):
                        print("NOT_READY: use the controller to set the gripper starting opening, then press r again; no successful gripper command is recorded yet", flush=True)
                        continue
            elif command == "r" or not recording:
                print("INVALID_CAPTURE_STATE", flush=True)
                continue
            commands.put_nowait({"action": command, "timestamp_ns": time.monotonic_ns()})
            busy = True
    except KeyboardInterrupt:
        print("OPERATOR_STOP", flush=True)
    except BaseException as exc:
        metadata["error"] = str(exc)
        exit_code = 1
        print("COLLECTION_ERROR=" + str(exc), flush=True)
    finally:
        stop.set()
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
            recorder.join(timeout=15)
            if recorder.is_alive():
                recorder.terminate()
                recorder.join(timeout=5)
                metadata["capture_error"] = "recorder_shutdown_timeout"
        if stdout is not None:
            stdout.close()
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
                        quality = synchronize_episode(episode, files[0])
                        quality["session_fault"] = bool(metadata.get("control_error") or
                            metadata.get("control_abort_reason") or metadata.get("capture_error") or
                            metadata.get("robot_returncode") != 0)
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
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
