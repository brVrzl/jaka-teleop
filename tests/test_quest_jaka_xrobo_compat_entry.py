from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from tools import quest_jaka_hardware_xrobo_compat as compat
from tools.quest_jaka_hardware_xrobo_compat import COMPAT_MODE, _parser


def test_compat_entry_requires_sdk_and_runtime_config() -> None:
    args = _parser().parse_args(
        [
            "--runtime-config",
            "configs/data_collection/thor_xrobo_compat_trial.yaml",
            "--xrobo-sdk",
            "libPXREARobotSDK.so",
        ]
    )

    assert COMPAT_MODE == "xrobo-native-compat-v1"
    assert str(args.runtime_config).endswith("thor_xrobo_compat_trial.yaml")


def test_compat_entry_keeps_original_entry_name_outside_wrapper_argv() -> None:
    source = __import__(
        "tools.quest_jaka_hardware_xrobo_compat",
        fromlist=["main"],
    ).__file__
    entry_file = __import__("pathlib").Path(source)
    text = entry_file.read_text(encoding="utf-8")

    assert "quest_jaka_hardware_xrobo_shadow_v3 as base" in text
    assert '"bounded-normal-teleop"' in text
    assert "base.main()" in text


def test_compat_runtime_config_normalizes_runtime_mode_by_yaml_field(
    tmp_path: Path,
) -> None:
    source = tmp_path / "runtime.yaml"
    source.write_text(
        "runtime:\n"
        '  quest_input_mode: "right-touch-v1"\n'
        "  robot_ip: 192.168.71.50\n",
        encoding="utf-8",
    )

    context = compat._compat_runtime_config(
        source,
        replacement_mode="hts-ctrl-v1",
    )
    try:
        normalized = compat.base.load_yaml(
            Path(context.name) / "runtime.yaml"
        )
    finally:
        context.cleanup()

    assert normalized["runtime"]["quest_input_mode"] == "hts-ctrl-v1"
    assert normalized["runtime"]["robot_ip"] == "192.168.71.50"


def test_edg_omits_new_worker_transport_flag() -> None:
    assert compat.base._servo_transport_worker_args("edg") == []
    assert compat.base._servo_transport_worker_args("legacy-servoj") == [
        "--servo-transport",
        "legacy-servoj",
    ]


def test_compat_entry_composes_configured_end_effector_for_live_ik(
    monkeypatch,
) -> None:
    calls = {}

    class Generator:
        def __init__(self, config, *, mjcf_path=None):
            self.config = config
            self.mjcf_path = mjcf_path

    def build_viewer_mjcf(
        source,
        output,
        *,
        arm_only,
        end_effector_component,
    ):
        calls["build"] = {
            "source": source,
            "output": output,
            "arm_only": arm_only,
            "component": end_effector_component,
        }
        Path(output).write_text("<mujoco/>", encoding="utf-8")
        return output

    monkeypatch.setattr(compat.base, "SharedJakaTargetGenerator", Generator)
    monkeypatch.setattr(compat.base, "build_viewer_mjcf", build_viewer_mjcf)
    compat._install_end_effector_target_model()

    config = SimpleNamespace(
        mjcf_path=Path("base.xml"),
        raw={
            "simulation": {
                "end_effector_component": "dh.xml",
            }
        },
    )
    generator = compat.base.SharedJakaTargetGenerator(config)

    assert generator.mjcf_path.name == "model.xml"
    assert calls["build"]["source"] == Path("base.xml")
    assert calls["build"]["arm_only"] is True
    assert calls["build"]["component"] == "dh.xml"
