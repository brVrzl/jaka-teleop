import json
from types import SimpleNamespace

import pytest

from tools import capture_state7_guard as guard
from tools import register_dh_capture_worker as registration


def release(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("source release\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {source.name: guard.digest(source)}}), encoding="utf-8")
    worker = tmp_path / "worker"
    worker.write_bytes(b"JAKA_DH_FEEDBACK_CACHE controller_health_monitor_async")
    return source, manifest, worker, tmp_path / "selected.json"


def completed(passed=5, returncode=0):
    return SimpleNamespace(returncode=returncode, stdout=f"{passed} passed in 0.5s\n", stderr="")


def test_registration_binds_checked_release_and_worker(tmp_path, monkeypatch, capsys):
    _, manifest, worker, selected = release(tmp_path)
    monkeypatch.setattr(registration, "require_linux", lambda: None)
    def run(command, **kwargs):
        assert kwargs["cwd"] == tmp_path
        assert kwargs["env"]["JAKA_SERVO_WORKER"] == str(worker)
        assert all(any(name in item for item in command) for name in registration.HEALTH_TESTS)
        return completed()
    monkeypatch.setattr(registration.subprocess, "run", run)
    document = registration.register_worker(tmp_path, worker, manifest, selected)
    assert document["offline_health_tests_passed"] is True
    assert document["offline_health_tests"]["passed"] == len(registration.HEALTH_TESTS)
    assert document["source_manifest_sha256"] == guard.digest(manifest)
    assert guard.verify_selected_worker(tmp_path, manifest, selected) == (worker, guard.digest(worker), 1)
    assert guard.main(["--root", str(tmp_path), "--manifest", str(manifest),
                       "--worker-selection", str(selected), "--print-worker"]) == 0
    output = capsys.readouterr()
    assert output.out.splitlines()[-1] == str(worker)


@pytest.mark.parametrize("result", [completed(passed=1), completed(returncode=1),
                                      SimpleNamespace(returncode=0, stdout="5 skipped in 0.1s\n", stderr="")])
def test_incomplete_validation_preserves_existing_selection(tmp_path, monkeypatch, result):
    _, manifest, worker, selected = release(tmp_path)
    selected.write_text("previous registration", encoding="utf-8")
    monkeypatch.setattr(registration, "require_linux", lambda: None)
    monkeypatch.setattr(registration.subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(ValueError, match="all required Linux"):
        registration.register_worker(tmp_path, worker, manifest, selected)
    assert selected.read_text(encoding="utf-8") == "previous registration"


@pytest.mark.parametrize("modified", ["source", "worker", "manifest"])
def test_changes_during_validation_are_not_registered(tmp_path, monkeypatch, modified):
    source, manifest, worker, selected = release(tmp_path)
    monkeypatch.setattr(registration, "require_linux", lambda: None)
    def run(*args, **kwargs):
        {"source": source, "worker": worker, "manifest": manifest}[modified].write_bytes(b"changed")
        return completed()
    monkeypatch.setattr(registration.subprocess, "run", run)
    with pytest.raises(ValueError, match="changed|mismatch"):
        registration.register_worker(tmp_path, worker, manifest, selected)
    assert not selected.exists()


def test_selected_worker_rejects_checkout_source_and_validation_mismatches(tmp_path, monkeypatch):
    _, manifest, worker, selected = release(tmp_path)
    monkeypatch.setattr(registration, "require_linux", lambda: None)
    monkeypatch.setattr(registration.subprocess, "run", lambda *args, **kwargs: completed())
    document = registration.register_worker(tmp_path, worker, manifest, selected)
    for field, value, message in [
        ("project", str(tmp_path / "another-checkout"), "another project"),
        ("source_manifest_sha256", "0" * 64, "source manifest SHA256"),
        ("worker_sha256", "0" * 64, "selected worker SHA256"),
        ("offline_health_tests_passed", False, "no successful offline"),
    ]:
        selected.write_text(json.dumps({**document, field: value}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            guard.verify_selected_worker(tmp_path, manifest, selected)


def test_environment_path_overrides_are_resolved_from_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("JAKA_CAPTURE_MANIFEST", "release/source.json")
    monkeypatch.setenv("JAKA_CAPTURE_WORKER_SELECTION", "local/selected.json")
    assert guard.manifest_path(tmp_path) == tmp_path / "release/source.json"
    assert guard.selection_path(tmp_path) == tmp_path / "local/selected.json"


def test_registration_requires_linux(monkeypatch):
    monkeypatch.setattr(registration.sys, "platform", "win32")
    with pytest.raises(ValueError, match="requires Linux"):
        registration.require_linux()
