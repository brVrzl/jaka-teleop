#!/usr/bin/env python3
"""Prepare immutable DH raw sessions as audited state7/action7 candidates or ACT data."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from episode_dataset.dh_collection import materialize_dh_episode
from episode_dataset.validation import validate_episode


def check_hdf5(path: Path, *, expected_rows: int) -> dict:
    """Check the complete low-dimensional arrays without loading videos into RAM."""
    import h5py
    import numpy as np

    with h5py.File(path, "r") as handle:
        state, action = handle["observations/qpos"], handle["action"]
        timestamps = handle["timestamp_ns"]
        if expected_rows <= 0 or state.shape != (expected_rows, 7):
            raise ValueError(f"state shape mismatch: {state.shape}")
        if action.shape != state.shape or timestamps.shape != (expected_rows,):
            raise ValueError("action/timestamp shape mismatch")
        previous = None
        for start in range(0, expected_rows, 1024):
            end = min(start + 1024, expected_rows)
            for name, dataset in (("state", state), ("action", action)):
                values = dataset[start:end]
                if not np.isfinite(values).all():
                    raise ValueError(f"non-finite {name}")
                if not ((values[:, 6] >= 0) & (values[:, 6] <= 1)).all():
                    raise ValueError(f"{name} DH channel must lie in [0, 1]")
            stamps = timestamps[start:end]
            if not np.issubdtype(stamps.dtype, np.integer):
                raise ValueError("timestamp_ns must contain integers")
            if (stamps <= 0).any() or not (np.diff(stamps) > 0).all():
                raise ValueError("timestamp_ns must increase strictly")
            if previous is not None and stamps[0] <= previous:
                raise ValueError("timestamp_ns regressed across blocks")
            previous = int(stamps[-1])
        images = {}
        for role in ("workspace", "wrist"):
            data = handle[f"observations/images/{role}"]
            if (data.ndim != 4 or data.shape[0] != expected_rows
                    or data.shape[-1] != 3 or data.dtype != np.dtype("uint8")):
                raise ValueError(f"{role} RGB shape/type mismatch: {data.shape}")
            images[role] = list(data.shape)
    return {"rows": expected_rows, "state_dim": 7, "action_dim": 7,
            "images": images, "numeric_check_pass": True}


def latest_session(raw_root: Path) -> Path:
    candidates = [p.parent for p in raw_root.glob("session_*/session.json")
                  if p.is_file()]
    if not candidates:
        raise ValueError(f"no recorded session under {raw_root}")
    return max(candidates, key=lambda p: ((p / "session.json").stat().st_mtime_ns,
                                          p.name))


def prepare_session(session: Path, output_root: Path, *, reviewed_success=False) -> tuple[Path, dict]:
    """Write a unique derived run; success labels always require explicit review."""
    session, output_root = session.resolve(), output_root.resolve()
    if not (session / "session.json").is_file():
        raise ValueError(f"session.json missing: {session}")
    session_metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
    if not (session / "episodes").is_dir():
        raise ValueError(f"episodes directory missing: {session}")
    if output_root.is_relative_to(session):
        raise ValueError("derived output must be outside the raw session")
    output_root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(
        prefix=f"{session.name}_{datetime.now():%Y%m%d_%H%M%S}_", dir=output_root))
    report = {
        "schema_version": "jaka_dh.session_materialization.v1",
        "source_session": str(session), "output_root": str(run),
        "source_identity": {key: session_metadata.get(key) for key in
                            ("git_head", "source_provenance", "native_worker_path", "native_worker_sha256")},
        "reviewed_success": bool(reviewed_success),
        "state_dim": 7, "action_dim": 7,
        "arm_action_source": "accepted_event", "episodes": [],
        "successful_episodes": 0, "failed_episodes": 0,
        "training_ready": False, "status": "running",
    }

    def write_report():
        temporary = run / "materialization.json.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                        allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(run / "materialization.json")

    write_report()
    for episode in sorted((session / "episodes").glob("episode_*")):
        if not episode.is_dir():
            continue
        item = {"source_episode": str(episode), "status": "pending"}
        report["episodes"].append(item)
        try:
            if episode.name.endswith(".partial"):
                item.update(status="skipped", reason="unfinished_partial_episode")
                continue
            metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
            item["source_status"] = metadata.get("status")
            if metadata.get("status") != "success":
                item.update(status="skipped", reason="raw_episode_not_success")
                continue
            derived = materialize_dh_episode(
                episode, run / episode.name, reviewed_success=reviewed_success,
                state_dim=7, arm_action_source="accepted_event")
            item["derived_episode"] = str(derived)
            validation = validate_episode(derived, deep=True)
            item["validation"] = validation
            if not validation["valid"]:
                raise ValueError(f"derived validation failed: {validation['errors']}")
            if reviewed_success:
                if not validation["training_eligible"]:
                    raise ValueError("reviewed episode is not training eligible")
                from episode_dataset.exporters import export_act_hdf5
                hdf5 = export_act_hdf5(derived, run / f"{episode.name}.hdf5")
                item["hdf5"] = str(hdf5)
                item["hdf5_check"] = check_hdf5(
                    hdf5, expected_rows=validation["sample_count"])
                item["status"] = "training_ready"
            else:
                item["status"] = "candidate_ready"
            report["successful_episodes"] += 1
        except Exception as exc:
            item.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            report["failed_episodes"] += 1
        finally:
            write_report()
    ready = report["successful_episodes"] > 0 and report["failed_episodes"] == 0
    report["status"] = ("training_ready" if reviewed_success else "candidate_ready") if ready else "incomplete"
    report["training_ready"] = bool(ready and reviewed_success)
    write_report()
    return run, report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="?", type=Path)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/jaka_dh_episodes")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/jaka_dh_derived")
    parser.add_argument("--reviewed-success", action="store_true",
                        help="operator has reviewed every raw successful episode in this session")
    args = parser.parse_args(argv)
    if (args.session is None) == (not args.latest):
        parser.error("specify a session OR --latest")
    try:
        session = latest_session(args.raw_root) if args.latest else args.session
        run, report = prepare_session(session, args.output_root,
                                      reviewed_success=args.reviewed_success)
    except (OSError, ValueError) as exc:
        print(f"MATERIALIZATION_ERROR={exc}", file=sys.stderr)
        return 2
    print(f"DERIVED_ROOT={run}")
    print(f"MATERIALIZATION_REPORT={run / 'materialization.json'}")
    print(f"PREPARED_EPISODES={report['successful_episodes']}")
    print(f"FAILED_EPISODES={report['failed_episodes']}")
    if report["status"] == "incomplete":
        print("SESSION_MATERIALIZATION=FAIL")
        return 2
    print("STATE7_ACTION7_TRAINING_DATA=PASS" if report["training_ready"]
          else "STATE7_ACTION7_CANDIDATES=PASS; review required before training")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
