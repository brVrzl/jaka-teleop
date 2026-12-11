"""Runtime placement must reach bounded arm/DH capture, before hardware I/O."""
from pathlib import Path
import sys
import pytest

@pytest.mark.skipif(not sys.platform.startswith("linux"),reason="Linux runtime entry")
def test_bounded_capture_loads_control_cpu_and_fifo_priority():
    from tools import quest_jaka_hardware as module
    args=module._parser().parse_args([
        "bounded-normal-teleop","--runtime-config",
        "configs/data_collection/xrobo_dh8_capture_check.yaml",
        "--rh56-command-path-absent",
    ])
    module._apply_runtime_config(args)
    assert args.native_control_cpu==6
    assert args.native_control_realtime_priority==10

@pytest.mark.skipif(not sys.platform.startswith("linux"),reason="Linux realtime limits")
def test_missing_realtime_privilege_is_rejected_before_hardware(monkeypatch):
    from tools import quest_jaka_hardware as module
    monkeypatch.setattr(module.resource,"getrlimit",lambda key:(0,0))
    with pytest.raises(SystemExit,match="RLIMIT_RTPRIO"):
        module._require_realtime_priority_limit(10)
