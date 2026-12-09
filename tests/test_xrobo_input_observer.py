import json
import unittest

from tools.xrobo_input_observer import parse_tracking


class XRoboObserverTests(unittest.TestCase):
    def payload(self, **right):
        return json.dumps({'functionName': 'Tracking', 'value': json.dumps({
            'Controller': {'right': dict(pose='1,2,3,0,0,0,1', grip=0,
                                         trigger=1, **right)}})})

    def test_observation_preserves_missing_source_validity(self):
        frame = parse_tracking(self.payload())
        self.assertEqual(frame['position_m'], [1, 2, 3])
        self.assertEqual(frame['right_controller']['grip'], 0)
        self.assertEqual(frame['right_controller']['trigger'], 1)
        self.assertEqual(frame['missing'], ['is_tracked', 'status', 'connected'])
        self.assertIsNone(frame['source_sequence'])
        self.assertIsNone(frame['source_session'])

    def test_invalid_pose_rejected(self):
        envelope = json.loads(self.payload())
        value = json.loads(envelope['value'])
        value['Controller']['right']['pose'] = 'nan,0,0,0,0,0,1'
        envelope['value'] = json.dumps(value)
        with self.assertRaises(ValueError):
            parse_tracking(json.dumps(envelope))

    def test_other_events_are_not_tracking_samples(self):
        self.assertIsNone(parse_tracking('{"functionName":"Other"}'))


def test_native_unknown_validity_and_zero_disconnect_cannot_authorize():
    from motion_input.xrobo import XRoboNativeInput
    raw = json.dumps({'functionName':'Tracking','value':json.dumps({
        'timeStampNs':1000000000,'predictTime':1000.,'appState':{'focus':True},
        'Head':{'pose':'0,1,0,0,0,0,1','status':3},
        'Controller':{'right':{'pose':'0,0,0,0,0,0,-1','grip':0.,'trigger':0.,'secondaryButton':False}}})})
    source = XRoboNativeInput()
    assert not source.ingest(raw, 1000000000)
    assert source.reason == 'zero_controller_pose'
    assert source.frame['controller_tracked'] is None
    assert source.frame['source_session'] is None
    assert source.frame['hardware_authorized'] is False


def test_native_duplicate_restart_gap_and_coordinate_preservation():
    from motion_input.xrobo import XRoboNativeInput
    def raw(utc, elapsed):
        return json.dumps({'functionName':'Tracking','value':json.dumps({
            'timeStampNs':utc,'predictTime':elapsed,'appState':{'focus':True},
            'Head':{'pose':'0,1,0,0,0,0,1','status':3},
            'Controller':{'right':{'pose':'1,2,3,0,0,0,1','grip':1.,'trigger':.7}}})})
    source = XRoboNativeInput()
    assert source.ingest(raw(100,100),1_000_000_000)
    assert source.frame['position_m'] == [1,2,3]  # No second Z flip.
    assert not source.ingest(raw(100,100),1_010_000_000)
    assert source.ingest(raw(200,200),1_200_000_000)
    assert source.interrupted
    assert source.preview_rejection(1_400_000_000) == 'callback_stale'
    assert source.ingest(raw(300,1),1_410_000_000)
    assert source.interrupted
    assert not source.ingest(raw(2_000_000_300,10001),1_420_000_000)
    assert source.reason == 'source_clocks_inconsistent'


def test_native_callback_records_raw_bytes_and_host_time_without_source_sequence(tmp_path):
    import ctypes as C
    from motion_input.xrobo_native import DeviceState, XRoboNativeReceiver
    receiver = XRoboNativeReceiver('/unused', tmp_path/'raw.jsonl', capacity=1)
    receiver.log = receiver.log_path.open('x')
    state = DeviceState(b'TestDevice', b'{"functionName":"Tracking","value":"{}"}')
    receiver._callback(None, 1 << 25, 0, C.pointer(state))
    packet, = receiver.drain()
    row = json.loads(receiver.log_path.read_text())
    assert packet.payload.decode() == row['raw_payload']
    assert packet.receive_monotonic_ns == row['host_callback_monotonic_ns']
    assert 'source_sequence' not in row
    receiver._callback(None, 1 << 5, 0, None)
    assert receiver.drain()[0].payload == b'{}'  # Invalidate, never replay a cached pose.
    receiver._callback(None, 1 << 25, 0, C.pointer(state))
    receiver._callback(None, 1 << 25, 0, C.pointer(state))
    import pytest
    with pytest.raises(RuntimeError, match='overflow'):
        receiver.raise_if_failed()
    assert receiver.dropped == 1
    receiver.log.close()


def test_compatibility_adapter_accepts_stock_pose_grip_and_trigger():
    from motion_input.xrobo import COMPAT_MODE, XRoboCompatibilityInput

    raw = json.dumps({
        'functionName': 'Tracking',
        'value': json.dumps({
            'timeStampNs': 1_000_000_000,
            'predictTime': 1000.0,
            'appState': {'focus': True},
            'Head': {'pose': '0,1,0,0,0,0,1', 'status': 3},
            'Controller': {
                'right': {
                    'pose': '0.2,0.1,-0.3,0,0,0,1',
                    'grip': 0.8,
                    'trigger': 0.4,
                    'secondaryButton': False,
                }
            },
        }),
    })
    source = XRoboCompatibilityInput(session_seed='compat-test')

    assert source.ingest(raw, 1_000_000_000)
    metadata = source.compatibility_metadata()
    assert metadata['input_mode'] == COMPAT_MODE
    assert metadata['source_tracking_fields_available'] is False
    assert metadata['source_session'] == 'compat-test:0'
    assert metadata['source_sequence'] == 1
    assert source.frame['right_controller']['grip'] == 0.8
    assert source.frame['right_controller']['trigger'] == 0.4


def test_compatibility_adapter_starts_new_session_after_source_restart():
    from motion_input.xrobo import XRoboCompatibilityInput

    def payload(utc, elapsed):
        return json.dumps({
            'functionName': 'Tracking',
            'value': json.dumps({
                'timeStampNs': utc,
                'predictTime': elapsed,
                'appState': {'focus': True},
                'Head': {'pose': '0,1,0,0,0,0,1', 'status': 3},
                'Controller': {
                    'right': {
                        'pose': '0.2,0.1,-0.3,0,0,0,1',
                        'grip': 0.0,
                        'trigger': 0.0,
                        'secondaryButton': False,
                    }
                },
            }),
        })

    source = XRoboCompatibilityInput(session_seed='compat-test')
    assert source.ingest(payload(1_000_000_000, 1000.0), 1_000_000_000)
    assert source.ingest(
        payload(1_011_000_000, 1011.0), 1_011_000_000
    )
    assert source.session_generation == 0
    assert source.sequence == 2

    assert source.ingest(payload(1_022_000_000, 1.0), 1_022_000_000)
    assert source.session_generation == 1
    assert source.sequence == 1
    assert source.last_continuity_reason is None


def test_compatibility_adapter_rejects_non_finite_or_out_of_range_control():
    from motion_input.xrobo import XRoboCompatibilityInput

    raw = json.dumps({
        'functionName': 'Tracking',
        'value': json.dumps({
            'timeStampNs': 1_000_000_000,
            'predictTime': 1000.0,
            'appState': {'focus': True},
            'Head': {'pose': '0,1,0,0,0,0,1', 'status': 3},
            'Controller': {
                'right': {
                    'pose': '0.2,0.1,-0.3,0,0,0,1',
                    'grip': 1.5,
                    'trigger': 0.4,
                    'secondaryButton': False,
                }
            },
        }),
    })

    assert not XRoboCompatibilityInput().ingest(raw, 1_000_000_000)


def test_compatibility_router_reaches_shared_target_boundary_with_grip_and_trigger():
    from types import SimpleNamespace

    from quest_jaka_sim.xrobo_input import XRoboCompatibilityRouter

    raw = json.dumps({
        'functionName': 'Tracking',
        'value': json.dumps({
            'timeStampNs': 1_000_000_000,
            'predictTime': 1000.0,
            'appState': {'focus': True},
            'Head': {'pose': '0,1,0,0,0,0,1', 'status': 3},
            'Controller': {
                'right': {
                    'pose': '0.2,0.1,-0.3,0,0,0,1',
                    'grip': 0.9,
                    'trigger': 0.35,
                    'secondaryButton': False,
                }
            },
        }),
    }).encode()

    class Clutch:
        def fault(self, *_args, **_kwargs):
            raise AssertionError('valid compatibility input must not fault')

    class Buffer:
        def __init__(self):
            self.clears = 0

        def clear(self):
            self.clears += 1

    class Session:
        def __init__(self):
            self.arm_clutch = Clutch()
            self.buffer = Buffer()
            self.parallel_trigger = None
            self.state = None
            self.clutch_samples = None

        def ingest_shared_state(self, state, *, pose_only=False):
            self.state = state
            assert pose_only is True
            return True

        def set_clutch_samples(self, **kwargs):
            self.clutch_samples = kwargs

    session = Session()
    router = XRoboCompatibilityRouter(stale_after_s=.15)
    assert router.ingest(
        SimpleNamespace(payload=raw, receive_monotonic_ns=1_000_000_000),
        session,
    )

    assert session.state.right.tracking_valid is True
    assert session.state.right.wrist_pose.position_m == (0.2, 0.1, -0.3)
    assert session.state.raw_source_metadata['input_mode'] == (
        'xrobo-native-compat-v1'
    )
    assert session.clutch_samples['index'].value == 0.9
    assert session.parallel_trigger.value == 0.35
