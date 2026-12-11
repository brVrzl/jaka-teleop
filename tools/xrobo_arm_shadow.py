#!/usr/bin/env python3
"""XRobo手柄到共享机械臂控制核心的影子验证，不连接控制柜。"""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

from quest_jaka_sim import (
    ReplayConfig,
    SharedJakaTargetGenerator,
    SmoothQuestJakaSession,
)
from quest_jaka_sim.output import RecordingArmTargetAdapter
from quest_jaka_sim.simulation import build_viewer_mjcf
from quest_jaka_sim.xrobo_input import XRoboSimulationRouter
from motion_input.xrobo_process import XRoboProcessReceiver as XRoboNativeReceiver


def main():
    """接收手柄并生成关节目标，输出仅写入日志。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/sim/quest_jaka_dh_proxy.yaml"),
    )
    parser.add_argument("--duration-sec", type=float, default=60.0)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()

    if not math.isfinite(args.duration_sec) or not 0 < args.duration_sec <= 300:
        parser.error("duration-sec必须在0到300秒之间")

    config = ReplayConfig.load(args.config)
    if config.raw.get("hand_retargeting", {}).get("enabled", False):
        parser.error("请使用关闭灵巧手控制的DH配置")

    args.log_dir.mkdir(parents=True, exist_ok=False)
    model = build_viewer_mjcf(
        config.mjcf_path,
        args.log_dir / "model.xml",
        arm_only=True,
        end_effector_component=config.raw.get("simulation", {}).get(
            "end_effector_component"
        ),
    )
    generator = SharedJakaTargetGenerator(config, mjcf_path=model)
    output = RecordingArmTargetAdapter()
    session = SmoothQuestJakaSession(
        config, generator, arm_output=output
    )
    router = XRoboSimulationRouter(
        stale_after_s=float(config.raw["clutches"]["stale_after_ms"]) / 1000
    )
    receiver = XRoboNativeReceiver(
        args.sdk, args.log_dir / "raw.jsonl"
    )

    hz = float(config.raw.get("rates", {}).get("target_generation_hz", 60))
    period = 1 / hz
    accepted = ticks = 0
    started = time.monotonic()
    next_tick = next_status = started
    stop_reason = "duration_complete"

    print("SHADOW ONLY：不连接控制柜，不发送机械臂或夹爪命令。", flush=True)
    print("使用配置初始关节角，不代表真机当前姿态。", flush=True)
    print("先松开Grip，再按住并移动；Ctrl+C退出。", flush=True)

    try:
        with ExitStack() as stack:
            stack.callback(receiver.close)
            stream = stack.enter_context(
                (args.log_dir / "events.jsonl").open("x", encoding="utf-8")
            )
            receiver.start()

            while time.monotonic() - started < args.duration_sec:
                receiver.raise_if_failed()
                for packet in receiver.drain():
                    if (
                        time.monotonic_ns() - packet.receive_monotonic_ns
                        > router.input.stale_ns
                    ):
                        session.arm_clutch.fault(
                            time.monotonic_ns(),
                            "XROBO_QUEUED_CALLBACK_EXPIRED",
                        )
                        session.buffer.clear()
                        continue
                    router.ingest(packet, session)

                now = time.monotonic()
                if now < next_tick:
                    time.sleep(min(0.001, next_tick - now))
                    continue

                stamp = time.monotonic_ns()
                router.poll(stamp, session)
                session.control_tick(stamp)
                record = dict(session.latest_event_record)
                record["shadow_only"] = True
                record["hardware_authorized"] = False
                record["shadow_joint_target_rad"] = (
                    generator.last_safe_joint_target.tolist()
                )
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

                accepted += len(output.targets)
                output.targets.clear()
                output.heartbeats.clear()
                ticks += 1

                if now >= next_status:
                    stream.flush()
                    print(
                        f"SHADOW arm={session.arm_clutch.state.value} "
                        f"reason={record.get('reason')} accepted={accepted} "
                        f"Grip={(router.input.frame or {}).get('right_controller', {}).get('grip')} "
                        f"Trigger={(router.input.frame or {}).get('right_controller', {}).get('trigger')} "
                        f"input={router.input.preview_rejection(stamp)}",
                        flush=True,
                    )
                    next_status = now + 1
                next_tick = now + period
    except KeyboardInterrupt:
        stop_reason = "operator_interrupt"

    summary = {
        "shadow_only": True,
        "hardware_authorized": False,
        "accepted": accepted,
        "ticks": ticks,
        "elapsed_s": time.monotonic() - started,
        "stop_reason": stop_reason,
        "input": router.telemetry(),
    }
    (args.log_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
