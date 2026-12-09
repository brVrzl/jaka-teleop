"""DH ACT command boundary; no SDK login and no hardware on import."""
import struct
import math
import numpy as np
LOW=np.array([-6.28,-2.09,-2.27,-6.28,-2.09,-6.28])
HIGH=np.array([6.28,2.09,2.27,6.28,2.09,6.28])
MAX_POLICY_AGE_NS=250_000_000
PERIOD_NS=33_333_333

class OpenStartGate:
 """Require three distinct recent controller-cache queries after requesting open.

 This confirms host-query cache values, not device sampling freshness.
 """
 def __init__(self,requested_ns,timeout_ns=10_000_000_000):
  self.requested_ns=requested_ns;self.deadline_ns=requested_ns+timeout_ns
  self.count=0;self.last_query_ns=None;self.confirmed_ns=None
 def update(self,record,now_ns):
  if now_ns>self.deadline_ns:raise ValueError('startup opening timeout: need three recent open feedback queries in updated model observations; arm held at measured start')
  if record is None:return False
  state=np.asarray(record.get('state',[]),dtype=float)
  stamp=record.get('input_ns');query=record.get('dh_query_ns')
  if (record.get('command_authority') is not False or state.shape!=(7,) or not np.isfinite(state).all()
      or type(stamp) is not int or type(query) is not int
      or not self.requested_ns<=query<=stamp<=now_ns
      or now_ns-stamp>MAX_POLICY_AGE_NS or stamp-query>100_000_000):return False
  if not 0.95<=state[6]<=1.0:
   self.count=0;self.confirmed_ns=None;self.last_query_ns=query;return False
  if self.last_query_ns is not None and query<self.last_query_ns:return False
  if self.last_query_ns is not None and query-self.last_query_ns>MAX_POLICY_AGE_NS:
   self.count=0;self.confirmed_ns=None
  if query!=self.last_query_ns:
   self.last_query_ns=query;self.count+=1
  if self.count<3:return False
  if self.confirmed_ns is None:self.confirmed_ns=query
  select_action(record,now_ns)  # validate freshness and bounds; allow legitimate close at a grasp pose
  return True

def request_startup_open(dh_socket,dh_path,now_ns):
 """Use existing single-SDK native target channel; no arm target is published."""
 dh_socket.sendto(struct.pack('<Qq',now_ns+MAX_POLICY_AGE_NS,1000),str(dh_path))

def validate_trial_duration(value):
 seconds=float(value)
 if not math.isfinite(seconds) or not 0<seconds<=60:raise ValueError('model trial duration must be finite, >0 and <=60 seconds')
 return seconds

def seed_measured_startup(adapter,joints):
 q=np.asarray(joints,dtype=float)
 if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('invalid startup measured joints')
 if not adapter.apply_joint_position(q):raise RuntimeError('startup hold publication failed')
 return adapter.last_sequence

def validate_initial_target(action,measured,maximum_jump_rad):
 """Reuse shared-config target jump bound; never move to a model-selected start."""
 q=np.asarray(measured,dtype=float);a=np.asarray(action,dtype=float)
 limit=float(maximum_jump_rad)
 if q.shape!=(6,) or a.shape!=(7,) or not np.isfinite(q).all() or not np.isfinite(a).all():raise ValueError('invalid startup target or measured joints')
 if not math.isfinite(limit) or limit<=0:raise ValueError('invalid configured startup jump boundary')
 delta=a[:6]-q
 if np.max(np.abs(delta))>limit:
  j=int(np.argmax(np.abs(delta)))
  raise ValueError('model startup rejected before motion: J%d target difference %.2f deg exceeds shared-config joint target jump %.2f deg; operator must choose a demonstrated start posture'%(j+1,np.degrees(delta[j]),np.degrees(limit)))
 return delta

def select_action(record,now_ns):
 if record.get('command_authority') is not False:raise ValueError('prediction provenance must be command-disabled')
 stamp=record['input_ns'];age=now_ns-stamp
 if type(stamp) is not int or not 0<=age<=MAX_POLICY_AGE_NS:raise ValueError('policy observation expired or future: age_ms=%.3f limit_ms=250'%(age/1e6))
 chunk=np.asarray(record['action_chunk_raw'],dtype=np.float64)
 if chunk.shape!=(60,7) or not np.isfinite(chunk).all():raise ValueError('policy chunk must be finite [60,7]')
 i=age//PERIOD_NS;a=chunk[i].copy()
 if np.any(a[:6]<LOW) or np.any(a[:6]>HIGH):raise ValueError('joint manufacturer envelope exceeded')
 raw=float(a[6]);a[6]=np.clip(raw,0.,1.)
 # ACT regression has no bounded output activation. Saturate the actuator command,
 # retain raw value in command log, and keep arm/freshness/nonfinite checks intact.
 return a,int(i),raw

def send_action(adapter,dh_socket,dh_path,action,*,observation_ns,now_ns):
 if not adapter.apply_joint_position(action[:6],source_capture_ns=observation_ns,local_receive_ns=now_ns,processing_ns=now_ns):raise RuntimeError('JAKA publication failed')
 # Existing native single-session DH channel: normalized 0=close,1=open.
 target=1000 if float(action[6])>=0.5 else 0
 dh_socket.sendto(struct.pack('<Qq',observation_ns+MAX_POLICY_AGE_NS,target),str(dh_path))
 return target
