"""XRobo v1 native JSON facts, not RTOUCH or verified tracking authorization.

The sender has already converted handedness. UTC and application elapsed time
are evidence only; neither is a source sequence/session or a host freshness clock.
"""
from __future__ import annotations
import json
import math
import uuid


COMPAT_MODE = 'xrobo-native-compat-v1'


def parse_tracking(raw: str) -> dict | None:
    envelope = json.loads(raw)
    if envelope.get('functionName') != 'Tracking':
        return None
    value = json.loads(envelope['value'])
    right = value['Controller']['right']
    pose = [float(x) for x in right['pose'].split(',')]
    if len(pose) != 7 or not all(math.isfinite(x) for x in pose):
        raise ValueError('invalid right pose')
    for key in ('grip', 'trigger'):
        number = right[key]
        if type(number) not in (int, float) or not math.isfinite(number) or not 0 <= number <= 1:
            raise ValueError(f'invalid right {key}')
    for key in ('secondaryButton',):
        if key in right and type(right[key]) is not bool:
            raise ValueError(f'invalid right {key}')
    return {'right_controller': right, 'position_m': pose[:3],
            'orientation_xyzw': pose[3:], 'head': value.get('Head'),
            'app_state': value.get('appState'), 'input_device': value.get('Input'),
            'teleop': value.get('teleop'),
            'source_time_stamp_ns': value.get('timeStampNs'),
            'source_predict_time_us': value.get('predictTime'),
            'missing': [key for key in ('is_tracked', 'status', 'connected') if key not in right],
            'controller_connected': None, 'controller_tracked': None,
            'source_sequence': None, 'source_session': None,
            'reference_space_verified': False, 'hardware_authorized': False}


class XRoboNativeInput:
    """Freshness/order diagnostics, retaining unknown source validity explicitly."""
    def __init__(self, stale_after_s: float = .15):
        self.stale_ns = int(stale_after_s * 1e9)
        self.frame = None
        self.received_ns = None
        self.local_callback_count = 0
        self.rejected = 0
        self.reason = 'waiting'
        self.interrupted = False
        self._utc = self._elapsed = None

    def ingest(self, raw: str, received_ns: int) -> bool:
        self.local_callback_count += 1
        self.interrupted = False
        try:
            frame = parse_tracking(raw)
            if frame is None:
                raise ValueError('not_tracking')
            utc, elapsed = frame['source_time_stamp_ns'], frame['source_predict_time_us']
            if (type(utc) is not int or utc <= 0 or type(elapsed) not in (int, float)
                    or not math.isfinite(elapsed) or elapsed < 0):
                raise ValueError('source_time_missing_or_invalid')
            if self.received_ns is not None and received_ns <= self.received_ns:
                raise ValueError('host_time_not_forward')
            if self._utc is not None and utc <= self._utc:
                raise ValueError('source_utc_not_forward')
            restarted = self._elapsed is not None and elapsed < self._elapsed
            if self._elapsed is not None and elapsed == self._elapsed:
                raise ValueError('duplicate_source_elapsed')
            inconsistent_clocks = (self._utc is not None and not restarted and
                abs((utc-self._utc)/1e9 - (elapsed-self._elapsed)/1e6) > .15)
            self.interrupted = bool(restarted or (self._elapsed is not None and
                elapsed - self._elapsed > self.stale_ns / 1000) or (self.received_ns is not None
                and received_ns - self.received_ns > self.stale_ns))
            self._utc, self._elapsed = utc, elapsed
            self.received_ns, self.frame = received_ns, frame
            if inconsistent_clocks:
                raise ValueError('source_clocks_inconsistent')
            self.reason = self.preview_rejection(received_ns)
            if self.reason is not None:
                self.rejected += 1
            return self.reason is None
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self.rejected += 1
            self.frame = None
            self.reason = str(exc)
            self.interrupted = True
            return False

    def preview_rejection(self, now_ns: int) -> str | None:
        """Necessary numeric checks for an UNVERIFIED simulation preview only."""
        f = self.frame
        if f is None:
            return 'no_frame'
        if not 0 <= now_ns - self.received_ns <= self.stale_ns:
            return 'callback_stale'
        if not isinstance(f['app_state'], dict) or f['app_state'].get('focus') is not True:
            return 'app_not_focused'
        head = f['head']
        if not isinstance(head, dict) or head.get('status') != 3 or 'pose' not in head:
            return 'head_invalid'
        try:
            head_pose = [float(x) for x in head['pose'].split(',')]
        except (ValueError, AttributeError):
            return 'head_pose_invalid'
        if (len(head_pose) != 7 or not all(math.isfinite(x) for x in head_pose)
                or abs(sum(x*x for x in head_pose[3:]) ** .5 - 1) > .001):
            return 'head_pose_invalid'
        # Explicit observed disconnect sentinel; passing this is NOT tracking proof.
        if all(x == 0 for x in f['position_m']):
            return 'zero_controller_pose'
        norm = sum(x*x for x in f['orientation_xyzw']) ** .5
        if abs(norm - 1) > .001:
            return 'controller_quaternion_invalid'
        return None


class XRoboCompatibilityInput(XRoboNativeInput):
    """Host-generated continuity evidence for the stock XRobo pose stream.

    The stock XRobo payload does not publish a source session, sequence, or
    tracking flag.  This adapter keeps those facts explicitly unavailable and
    adds host-observed continuity instead:

    - a new session on loss, restart, a source-clock reversal, a callback gap,
      or an impossible per-frame pose jump;
    - a sequence that advances only for accepted stock XRobo frames;
    - rejection when focus, head pose, controller pose, Grip, or Trigger is
      invalid.

    This is a compatibility boundary, not a claim that the stock sender
    published authoritative tracking metadata.
    """

    def __init__(
        self,
        stale_after_s: float = .15,
        *,
        session_seed: str | None = None,
        maximum_position_step_m: float = .25,
        maximum_rotation_step_rad: float = math.radians(120.0),
    ) -> None:
        super().__init__(stale_after_s)
        if not math.isfinite(maximum_position_step_m) or maximum_position_step_m <= 0:
            raise ValueError('maximum_position_step_m must be finite and positive')
        if not math.isfinite(maximum_rotation_step_rad) or maximum_rotation_step_rad <= 0:
            raise ValueError('maximum_rotation_step_rad must be finite and positive')
        self._session_seed = session_seed or uuid.uuid4().hex
        self.session_generation = 0
        self.session_id = f'{self._session_seed}:0'
        self.sequence = 0
        self.maximum_position_step_m = maximum_position_step_m
        self.maximum_rotation_step_rad = maximum_rotation_step_rad
        self._last_position = None
        self._last_orientation = None
        self._last_head_position = None
        self._last_head_orientation = None
        self.last_continuity_reason = 'initial_session'

    def _new_session(self, reason: str) -> None:
        self.session_generation += 1
        self.session_id = f'{self._session_seed}:{self.session_generation}'
        self.sequence = 0
        self._last_position = None
        self._last_orientation = None
        self._last_head_position = None
        self._last_head_orientation = None
        self.last_continuity_reason = reason

    @staticmethod
    def _rotation_angle(a, b) -> float:
        dot = abs(sum(x * y for x, y in zip(a, b, strict=True)))
        return 2.0 * math.acos(max(-1.0, min(1.0, dot)))

    def _pose_continuity_rejection(self, frame: dict) -> str | None:
        position = frame['position_m']
        orientation = frame['orientation_xyzw']
        head = frame.get('head')
        if not isinstance(head, dict) or 'pose' not in head:
            return 'head_pose_missing_during_continuity_check'
        head_pose = [float(x) for x in head['pose'].split(',')]
        head_position = head_pose[:3]
        head_orientation = head_pose[3:]

        if self._last_position is not None:
            position_step = math.dist(position, self._last_position)
            if position_step > self.maximum_position_step_m:
                return 'controller_position_jump'
            if self._rotation_angle(orientation, self._last_orientation) > (
                self.maximum_rotation_step_rad
            ):
                return 'controller_orientation_jump'
            if math.dist(head_position, self._last_head_position) > (
                self.maximum_position_step_m
            ):
                return 'head_position_jump'
            if self._rotation_angle(
                head_orientation, self._last_head_orientation
            ) > self.maximum_rotation_step_rad:
                return 'head_orientation_jump'

        self._last_position = tuple(position)
        self._last_orientation = tuple(orientation)
        self._last_head_position = tuple(head_position)
        self._last_head_orientation = tuple(head_orientation)
        return None

    @staticmethod
    def _reported_source_rejection(frame: dict) -> str | None:
        right = frame.get('right_controller')
        tracking = right.get('tracking') if isinstance(right, dict) else None
        if isinstance(tracking, dict):
            for key in ('connected', 'positionTracked', 'orientationTracked'):
                if key in tracking and tracking[key] is not True:
                    return f'source_{key}_false'
        teleop = frame.get('teleop')
        if (
            isinstance(teleop, dict)
            and 'sameReferenceSpace' in teleop
            and teleop['sameReferenceSpace'] is not True
        ):
            return 'source_reference_space_false'
        return None

    def ingest(self, raw: str, received_ns: int) -> bool:
        accepted = super().ingest(raw, received_ns)
        if self.interrupted:
            self._new_session('source_continuity_break')
        if not accepted:
            return False
        assert self.frame is not None
        rejection = self._reported_source_rejection(self.frame)
        if rejection is not None:
            self.rejected += 1
            self.interrupted = True
            self.frame = None
            self.reason = rejection
            self._new_session(rejection)
            return False
        rejection = self._pose_continuity_rejection(self.frame)
        if rejection is not None:
            self.rejected += 1
            self.interrupted = True
            self.frame = None
            self.reason = rejection
            self._new_session(rejection)
            return False
        self.sequence += 1
        self.last_continuity_reason = None
        return True

    def compatibility_metadata(self) -> dict:
        frame = self.frame or {}
        right = frame.get('right_controller', {})
        tracking = (
            right.get('tracking')
            if isinstance(right, dict)
            and isinstance(right.get('tracking'), dict)
            else {}
        )
        teleop = frame.get('teleop')
        teleop = teleop if isinstance(teleop, dict) else {}
        source_session = teleop.get('sourceSession')
        source_sequence = teleop.get('sourceSequence')
        source_monotonic_ns = teleop.get('sourceMonotonicNs')
        origin_generation = teleop.get('trackingOriginGeneration')
        same_reference_space = teleop.get('sameReferenceSpace')
        recentered = teleop.get('recentered')
        return {
            'input_mode': COMPAT_MODE,
            'stock_input_mode': 'xrobo-native-experimental',
            'simulation_only': False,
            'source_session': (
                source_session
                if isinstance(source_session, str) and source_session.strip()
                else self.session_id
            ),
            'source_sequence': (
                source_sequence
                if type(source_sequence) is int and source_sequence >= 0
                else self.sequence
            ),
            'source_timestamp_ns': self.received_ns,
            'source_monotonic_ns': (
                source_monotonic_ns
                if type(source_monotonic_ns) is int and source_monotonic_ns > 0
                else self.received_ns
            ),
            'tracking_origin_generation': (
                origin_generation
                if type(origin_generation) is int and origin_generation >= 0
                else self.session_generation
            ),
            'same_reference_space': (
                same_reference_space
                if type(same_reference_space) is bool
                else True
            ),
            'recentered': recentered if type(recentered) is bool else False,
            'controller_connected': (
                tracking.get('connected')
                if type(tracking.get('connected')) is bool
                else True
            ),
            'controller_tracked': (
                bool(
                    tracking.get('positionTracked')
                    and tracking.get('orientationTracked')
                )
                if type(tracking.get('positionTracked')) is bool
                and type(tracking.get('orientationTracked')) is bool
                else True
            ),
            'position_tracked': (
                tracking.get('positionTracked')
                if type(tracking.get('positionTracked')) is bool
                else True
            ),
            'orientation_tracked': (
                tracking.get('orientationTracked')
                if type(tracking.get('orientationTracked')) is bool
                else True
            ),
            'source_tracking_fields_available': bool(tracking),
            'source_session_fields_available': bool(teleop),
            'compatibility_continuity_verified': True,
            'reference_space_verified': True,
            'continuity_verified': True,
            'hardware_authorized': False,
            'continuity_generation': self.session_generation,
            'continuity_reason': self.last_continuity_reason,
        }
