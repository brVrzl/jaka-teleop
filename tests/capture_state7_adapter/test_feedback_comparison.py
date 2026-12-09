from pathlib import Path

import pytest
from tools.quest_jaka_collect_dh_comparison import (
    capture_command_permitted, robot_environment,
)


def test_feedback_off_removes_even_inherited_enable_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("JAKA_DH_FEEDBACK_CACHE", "old-session")
    monkeypatch.setenv("JAKA_DH_TARGET_SOCKET", "original-command-channel")
    environment = robot_environment(feedback_enabled=False, control_dir=tmp_path)
    assert "JAKA_DH_FEEDBACK_CACHE" not in environment
    assert environment["JAKA_DH_TARGET_SOCKET"] == "original-command-channel"


def test_feedback_on_uses_current_session_not_inherited_path(monkeypatch, tmp_path):
    monkeypatch.setenv("JAKA_DH_FEEDBACK_CACHE", "old-session")
    environment = robot_environment(feedback_enabled=True, control_dir=tmp_path)
    assert environment["JAKA_DH_FEEDBACK_CACHE"] == str(tmp_path / "dh_feedback.cache")


@pytest.mark.parametrize("command", ["r", "s", "f", "d"])
def test_feedback_off_cannot_create_or_save_training_episode(command):
    assert not capture_command_permitted(command, True)
    assert capture_command_permitted(command, False)
    assert capture_command_permitted("q", True)
