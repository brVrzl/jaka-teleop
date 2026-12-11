"""XRobo右手按键到DH夹爪的现场调试入口，默认仅预览。

不使用仿真输出入口，不控制机械臂。控制器tracking/session仍未验证；
仅供空载有人观察的夹爪联调，不是已验收的生产遥操。
"""
import argparse
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
import time


class TriggerGate:
    """释放后重新接管；采用双阈值避免按键抖动。"""
    def __init__(self):
        self.reset()

    def reset(self):
        """断流/无效输入后清除接管，下一次必须先释放两个扳机。"""
        self.ready = False
        self.active = False
        self.closed = False

    def update(self, controller):
        """返回0/1000目标或None；B键停止程序。"""
        if controller.get('secondaryButton') is True:
            raise KeyboardInterrupt
        grip, trigger = controller['grip'], controller['trigger']
        if grip <= .2:
            self.active = False
            self.ready = trigger <= .2
            self.closed = False
            return None
        if not self.active:
            if not self.ready or grip < .8 or trigger > .2:
                return None
            self.active = True
            self.ready = False
            self.closed = False
        if trigger >= .8:
            self.closed = True
        elif trigger <= .2:
            self.closed = False
        return 0 if self.closed else 1000


def main():
    """单线程写API；始终消费输入队列，仅对最新有效目标限频下发。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', type=Path, required=True)
    parser.add_argument('--ip', default='192.168.71.50')
    parser.add_argument('--execute', action='store_true', help='empty-gripper supervised hardware test')
    args = parser.parse_args()
    from motion_input.xrobo import XRoboNativeInput
    from motion_input.xrobo_native import XRoboNativeReceiver
    source = XRoboNativeInput(.15)
    gate = TriggerGate()
    root = Path(__file__).resolve().parents[2]
    log = root / 'logs' / ('quest-gripper-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.jsonl')
    receiver = XRoboNativeReceiver(args.sdk, log)
    last_target = None
    last_write = 0.
    next_status = 0.
    hand = None
    next_feedback = 0.
    print('MODE:', 'SUPERVISED HARDWARE' if args.execute else 'PREVIEW / NO JAKA CONNECTION', flush=True)
    print('Release Grip+Trigger, then hold Grip; Trigger closes/opens. B or Ctrl+C exits.', flush=True)
    print('Loss/release sends no new target; it does NOT mechanically stop an existing target.', flush=True)
    with ExitStack() as stack:
        if args.execute:
            from .tio import TioConfig, JakaTio, bundled_sdk
            from .protocol import FORCE, SPEED, POSITION
            config = TioConfig.from_mapping(dict(
                robot_ip=args.ip, model='PGE-50-26-O-S-M1', channel=1,
                slave_id=1, baudrate=115200, parity=78,
                signals=dict(initialization='init', grip='gripperstate', position='gripperpos'),
                hardware_confirmed=True, framing_confirmed=True, firmware_version=''))
            hand = stack.enter_context(JakaTio(config, bundled_sdk(root)))
            hand.start_feedback()
            # 与现场已验证的空载测试一致，不初始化、不上电、不使能机械臂。
            hand.write(FORCE, 20, authorize_motion=True)
            time.sleep(.3)
            hand.write(SPEED, 10, authorize_motion=True)
            time.sleep(.3)
        receiver.start()
        stack.callback(receiver.close)
        try:
            while True:
                receiver.raise_if_failed()
                for packet in receiver.drain():
                    ok = source.ingest(packet.payload.decode(), packet.receive_monotonic_ns)
                    if not ok or source.interrupted:
                        gate.reset()
                now = time.monotonic_ns()
                rejection = source.preview_rejection(now)
                target = None
                if rejection is not None:
                    gate.reset()
                else:
                    target = gate.update(source.frame['right_controller'])
                if target is not None and target != last_target and time.monotonic() - last_write >= .3:
                    if hand is not None:
                        print('SENDING position=', target, flush=True)
                        hand.write(POSITION, target, authorize_motion=True)
                    print(('SUBMITTED' if hand else 'PREVIEW'), 'position=', target, flush=True)
                    last_target, last_write = target, time.monotonic()
                if hand is not None and time.monotonic() >= next_feedback:
                    feedback = hand.read_feedback()
                    labels = {0: 'moving', 1: 'stopped/no object', 2: 'object held', 3: 'object lost'}
                    print('FEEDBACK cache: init=', feedback.initialization,
                          'grip=', feedback.grip, labels.get(feedback.grip),
                          'position=', feedback.position_permille, flush=True)
                    next_feedback = time.monotonic() + .5
                if time.monotonic() >= next_status:
                    controller = source.frame['right_controller'] if source.frame else {}
                    print('INPUT', 'grip=', controller.get('grip'), 'trigger=', controller.get('trigger'),
                          'active=', gate.active, 'rejection=', rejection, flush=True)
                    next_status = time.monotonic() + 1
                time.sleep(.005)
        except KeyboardInterrupt:
            print('Stopped. No automatic release or power change.', flush=True)


if __name__ == '__main__':
    main()
