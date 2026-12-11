#!/usr/bin/env python3
"""Summarize a closed diagnostic session; do not import hardware adapters."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="?", type=Path)
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/jaka_dh_diagnostics")
    args = parser.parse_args()
    if args.session is None:
        candidates = list(args.raw_root.glob("session_*/session.json"))
        if not candidates:
            parser.error("no diagnostic session found")
        session = max(candidates, key=lambda p: p.stat().st_mtime_ns).parent
    else:
        session = args.session
    metrics_files = list((session / "control").glob("*.native_metrics.json"))
    cycles_files = list((session / "control").glob("*.native_cycles.jsonl"))
    if len(metrics_files) != 1 or len(cycles_files) != 1:
        parser.error("exactly one metrics and cycles stream is required")
    metrics = json.loads(metrics_files[0].read_text())
    rows = [json.loads(line) for line in cycles_files[0].open() if line.strip()]
    if len(rows) < 3:
        parser.error("too few native cycle records")
    stamp = np.array([r["host_monotonic_ns"] for r in rows], dtype=np.int64)
    seconds = (stamp - stamp[0]) / 1e9
    command = np.array([r["emitted_command_rad"] for r in rows])
    measured = np.array([r["measured_joint_rad"] for r in rows])
    selected = (seconds >= .6) & (np.abs(np.gradient(command[:, 5], seconds)) > .05)
    delay = None
    if np.count_nonzero(selected) >= 30:
        delays = np.arange(0, .601, .005)
        errors = [np.mean((measured[selected, 5] - np.interp(seconds[selected] - d, seconds, command[:, 5]))**2)
                  for d in delays]
        delay = round(float(delays[int(np.argmin(errors))] * 1000), 1)
    report = {
        "session": str(session),
        "outcome": metrics.get("outcome"),
        "error_code": metrics.get("error_code"),
        "hard_timing_misses": metrics.get("hard_timing_misses"),
        "missed_deadlines": metrics.get("missed_deadlines"),
        "maximum_tracking_difference_rad_per_joint": metrics.get("maximum_tracking_difference_rad_per_joint"),
        "j6_curve_shift_estimate_ms": delay,
        "estimate_semantics": "telemetry curve alignment, not a device end-to-end latency measurement",
        "health_query_max_ms": max(r.get("health_query_duration_ns", 0) for r in rows) / 1e6,
        "dh_feedback_records": sum(isinstance(r.get("dh_cached_feedback"), dict) for r in rows),
        "diagnostic_only": True,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
