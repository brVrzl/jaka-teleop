"""Absolute-time overlap fusion, with an independent fresh-live-prediction gate.

Historical contributors are forecasts, not freshly acquired observations. Their
original timestamps and weights remain explicit; they never extend the live
250ms watchdog or allow fallback when inference stops.
"""
import numpy as np
import copy
from act_temporal_executor import AbsoluteTimeTemporalEnsembler
from dh_act_boundary import select_action, LOW, HIGH, PERIOD_NS

PROFILES = {
    'standard': {'max_source_horizon':59, 'coefficient':0.01},
    'short1s': {'max_source_horizon':29, 'coefficient':0.1},
}

def profile_settings(name):
    if name not in PROFILES:
        raise ValueError('temporal profile must be standard or short1s')
    return PROFILES[name].copy()


class TemporalPolicy:
    def __init__(self, max_source_horizon=59, coefficient=0.01):
        self.anchor_ns = None
        self.last_input_ns = None
        self.last_tick = None
        self.last_selection = None
        self.ensemble = AbsoluteTimeTemporalEnsembler(
            action_dim=7, chunk_size=60, coefficient=coefficient,
            max_source_horizon=max_source_horizon, max_prediction_age_ticks=max_source_horizon, capacity=4096)

    def select(self, record, now_ns):
        # Preserve current input/provenance/shape/finiteness/age validation.
        select_action(record, now_ns)
        stamp = record['input_ns']
        if self.anchor_ns is None:
            self.anchor_ns = stamp
        if self.last_input_ns is not None and stamp < self.last_input_ns:
            raise ValueError('live prediction timestamp regressed')
        if stamp != self.last_input_ns:
            self.ensemble.add_prediction(
                query_id=stamp, query_timestamp_ns=stamp,
                query_command_tick=(stamp-self.anchor_ns)//PERIOD_NS,
                chunk=np.asarray(record['action_chunk_raw'], dtype=float))
            self.last_input_ns = stamp
        tick = (now_ns-self.anchor_ns)//PERIOD_NS
        if self.last_tick is not None and tick < self.last_tick:
            raise ValueError('command clock regressed')
        if tick == self.last_tick:
            action, raw, provenance = self.last_selection
            provenance = copy.deepcopy(provenance)
            provenance['same_tick_reuse'] = True
            provenance['live_observation_ns'] = stamp
            return action.copy(), int((now_ns-stamp)//PERIOD_NS), raw, provenance
        selection = self.ensemble.select(command_tick=tick)
        if selection.fallback_used or selection.action is None:
            raise ValueError('no aligned temporal forecast; fallback forbidden')
        action = selection.action.copy()
        if not np.isfinite(action).all():
            raise ValueError('nonfinite fused action')
        if np.any(action[:6] < LOW) or np.any(action[:6] > HIGH):
            raise ValueError('fused target exceeds joint manufacturer envelope')
        raw = float(action[6]); action[6] = np.clip(raw, 0., 1.)
        provenance = selection.as_dict()
        provenance['live_observation_ns'] = stamp
        provenance['oldest_forecast_observation_ns'] = min(c.query_timestamp_ns for c in selection.contributors)
        provenance['historical_forecasts_are_not_fresh_observations'] = True
        for c in provenance['contributors']:
            c.pop('predicted_action')  # full source chunks already live in predictions.jsonl
        self.last_tick = tick
        self.last_selection = (action.copy(), raw, copy.deepcopy(provenance))
        return action, int((now_ns-stamp)//PERIOD_NS), raw, provenance
