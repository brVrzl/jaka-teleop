#!/usr/bin/env python3
"""Operator session loop; postprocess only after robot and cameras have stopped."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_dh_session import prepare_session


def prepare_confirmed_session(session, output_root):
    doc = json.loads((session / "session.json").read_text(encoding="utf-8"))
    review = doc.get("operator_review") or {}
    if doc.get("status") != "closed":
        raise ValueError("session is not closed; robot cleanup must finish first")
    if review.get("reviewed_success") is not True or doc.get("easy_finish_command") != "s":
        return None
    success = []
    for path in (session / "episodes").glob("episode_*"):
        if path.is_dir() and path.suffix != ".partial":
            meta = json.loads((path / "episode.json").read_text(encoding="utf-8"))
            if meta.get("status") == "success":
                success.append(path.name)
    if success != [review.get("episode")]:
        raise ValueError("operator review does not match the single successful episode")
    return prepare_session(session, output_root, reviewed_success=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/jaka_dh_derived")
    args = parser.parse_args(argv)
    valid = failed = 0
    print("一条命令采集。回车开始一条；录制时 r=开始，s=确认成功并保存，f=失败，q=退出。")
    print("s保存后自动停止本轮、校验七维数据并导出。每轮仍保留60秒上限。")
    while True:
        try:
            choice = input(f"已通过 {valid} 条｜回车开始下一条，q退出：").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if choice == "q":
            break
        if choice:
            continue
        with tempfile.TemporaryDirectory(prefix="jaka-easy-result-") as directory:
            result_file = Path(directory) / "session.json"
            process = subprocess.Popen(
                ["bash", str(ROOT / "scripts/run_capture_easy_ready_once.sh"),
                 "--session-result-file", str(result_file)], cwd=ROOT)
            try:
                returncode = process.wait()
            except KeyboardInterrupt:
                print("正在结束本轮并保存日志……", flush=True)
                # Terminal Ctrl+C already reached the foreground child.
                previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
                try:
                    try:
                        process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        process.wait(timeout=15)
                finally:
                    signal.signal(signal.SIGINT, previous_sigint)
                break
            if not result_file.is_file():
                print(f"本轮未建立完整session，未计入有效数据。退出码={returncode}")
                failed += 1
                continue
            result = json.loads(result_file.read_text(encoding="utf-8"))
            session = Path(result["session"])
            print("原始数据：" + str(session))
            try:
                prepared = prepare_confirmed_session(session, args.output_root)
                if prepared is None:
                    print("本条未确认成功，原始记录保留，未导出训练文件。")
                else:
                    run, report = prepared
                    if not report["training_ready"]:
                        failed += 1
                        print("数据检查未通过，未计入有效条数。报告：" + str(run / "materialization.json"))
                    else:
                        valid += report["successful_episodes"]
                        print("数据检查通过：state7 / action7，双相机数量一致。")
                        print("训练数据：" + str(run))
            except Exception as error:
                failed += 1
                print("数据检查失败，原始记录保留：" + str(error))
            if result.get("finish_command") == "q":
                break
    print(f"采集结束。本次通过 {valid} 条，检查或启动失败 {failed} 条。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
