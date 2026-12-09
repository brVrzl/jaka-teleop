import hashlib
import json
from pathlib import Path
import runpy

import pytest
from tools.capture_state7_guard import verify_baseline, verify_worker


def test_selected_worker_requires_hash_and_feedback_support(tmp_path):
    worker = tmp_path / "worker"
    worker.write_bytes(b"test-JAKA_DH_FEEDBACK_CACHE-controller_health_monitor_async")
    expected = hashlib.sha256(worker.read_bytes()).hexdigest()
    assert verify_worker(worker, expected) == expected
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_worker(worker, "0" * 64)
    worker.write_bytes(b"old binary")
    with pytest.raises(ValueError, match="lacks DH feedback"):
        verify_worker(worker, hashlib.sha256(worker.read_bytes()).hexdigest())
    worker.write_bytes(b"test-JAKA_DH_FEEDBACK_CACHE")
    with pytest.raises(ValueError, match="asynchronous controller health"):
        verify_worker(worker, hashlib.sha256(worker.read_bytes()).hexdigest())


def test_baseline_rejects_changes_without_writing(tmp_path):
    control = tmp_path / "hardware.py"
    control.write_bytes(b"baseline")
    manifest = {"files": {"hardware.py": hashlib.sha256(control.read_bytes()).hexdigest()}}
    assert verify_baseline(tmp_path, manifest) == 1
    control.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed or missing"):
        verify_baseline(tmp_path, manifest)
    assert control.read_bytes() == b"modified"


def test_source_release_manifest_preserves_runtime_and_excludes_build_products():
    root = Path(__file__).resolve().parents[2]
    baseline = json.loads((root / "tools/capture_state7_baseline.json").read_text(encoding="utf-8"))
    assert verify_baseline(root, baseline) > 0
    assert "src/episode_dataset/dh_state.py" in baseline["files"]
    assert "tools/quest_jaka_hardware.py" in baseline["files"]
    assert "native/jaka_servo_worker/main.cpp" in baseline["files"]
    assert not any(name.startswith("build/") or name.endswith(".so") for name in baseline["files"])


def test_new_collector_preserves_selected_worker_override_and_bounds_duration(tmp_path):
    from tools.quest_jaka_collect_dh_state7 import source_provenance, main
    assert source_provenance(tmp_path)["kind"] == "filesystem"
    sdk = tmp_path / "sdk.so"
    sdk.write_bytes(b"test")
    config = tmp_path / "runtime.yaml"
    config.write_text("runtime:\n  bounded_duration_sec: 30\n")
    with pytest.raises(SystemExit) as exc:
        main(["--runtime-config", str(config), "--xrobo-sdk", str(sdk),
              "--task", "test", "--duration-sec", "300"])
    assert exc.value.code == 2
