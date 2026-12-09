"""Bounded chunk consumption with a smooth, absolute-time handover.

Current inference must remain fresh even while an earlier forecast is consumed.
All forecast timestamps are preserved. This prevents silent prefix truncation;
it cannot guarantee correct object localization or monotonic task progress.
"""
import numpy as np
from dh_act_boundary import select_action,LOW,HIGH,PERIOD_NS

class CommittedChunkPolicy:
    COMMIT_NS=30*PERIOD_NS
    MIN_BRIDGE_NS=400_000_000
    MAX_BRIDGE_NS=600_000_000

    def __init__(self,velocity_limits):
        self.limits=np.asarray(velocity_limits,float)
        if self.limits.shape!=(6,) or not np.isfinite(self.limits).all() or (self.limits<=0).any():
            raise ValueError('invalid original runtime velocity limits')
        self.active=None;self.incoming=None;self.bridge_start=None;self.bridge_duration=None
        self.last_live_ns=None;self.last_now=None

    def _sample(self,record,now_ns):
        horizon=(now_ns-record['input_ns'])//PERIOD_NS
        if not 0<=horizon<60:raise ValueError('committed forecast horizon expired; no fallback')
        return np.asarray(record['action_chunk_raw'][horizon],float).copy(),int(horizon)

    def select(self,record,now_ns):
        select_action(record,now_ns)  # original <=250ms live input/provenance gate
        stamp=record['input_ns']
        if self.last_live_ns is not None and stamp<self.last_live_ns:raise ValueError('live prediction timestamp regressed')
        if self.last_now is not None and now_ns<self.last_now:raise ValueError('command clock regressed')
        self.last_live_ns=stamp;self.last_now=now_ns
        if self.active is None:self.active=record
        old,old_horizon=self._sample(self.active,now_ns)
        if self.incoming is None and now_ns-self.active['input_ns']>=self.COMMIT_NS:
            if stamp<=self.active['input_ns']:raise ValueError('no new live forecast for chunk handover')
            new,_=self._sample(record,now_ns)
            # Smootherstep peak derivative is 1.875. Native bounds still apply
            # to total trajectory motion; this only bounds handover contribution.
            required=int(np.ceil(1.875*np.max(np.abs(new[:6]-old[:6])/self.limits)*1e9))
            duration=max(self.MIN_BRIDGE_NS,required)
            if duration>self.MAX_BRIDGE_NS:raise ValueError('chunk discontinuity requires too long a handover; stop')
            self.incoming=record;self.bridge_start=now_ns;self.bridge_duration=duration
        alpha=0.;new_horizon=None;incoming_stamp=None
        if self.incoming is not None:
            incoming_stamp=self.incoming['input_ns'];new,new_horizon=self._sample(self.incoming,now_ns)
            u=float(np.clip((now_ns-self.bridge_start)/self.bridge_duration,0,1))
            alpha=u*u*u*(10+u*(-15+6*u))
            action=(1-alpha)*old+alpha*new
        else:action=old
        if not np.isfinite(action).all() or np.any(action[:6]<LOW) or np.any(action[:6]>HIGH):
            raise ValueError('committed action is nonfinite or outside joint envelope')
        raw=float(action[6]);action[6]=np.clip(raw,0,1)
        info={'execution_mode':'chunk_commit_smooth','live_observation_ns':stamp,
              'active_forecast_observation_ns':self.active['input_ns'],'active_horizon':old_horizon,
              'incoming_forecast_observation_ns':incoming_stamp,'incoming_horizon':new_horizon,
              'bridge_alpha':alpha,'bridge_duration_ms':None if self.bridge_duration is None else self.bridge_duration/1e6,
              'historical_forecasts_are_not_fresh_observations':True,'fallback_used':False}
        if self.incoming is not None and alpha>=1:
            self.active=self.incoming;self.incoming=None;self.bridge_start=None;self.bridge_duration=None
        selected_horizon=new_horizon if alpha>=1 else old_horizon
        return action,selected_horizon,raw,info
