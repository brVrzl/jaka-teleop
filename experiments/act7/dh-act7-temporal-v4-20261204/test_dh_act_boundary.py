import json,unittest,struct,socket,tempfile
from pathlib import Path
import numpy as np
from dh_act_boundary import select_action,send_action,seed_measured_startup,validate_trial_duration,validate_initial_target,MAX_POLICY_AGE_NS,OpenStartGate,request_startup_open
class BoundaryTests(unittest.TestCase):
 def open_record(self,t,pos=1.,target=1.):
  r=self.record([0,0,0,0,0,0,target]);r.update(input_ns=t,state=[0,0,0,0,0,0,pos],dh_query_ns=t-1);return r
 def test_open_gate_requires_distinct_post_request_queries(self):
  g=OpenStartGate(1_000_000_000)
  self.assertFalse(g.update(self.open_record(999_999_999),1_010_000_000))
  for t in (1_010_000_000,1_020_000_000):self.assertFalse(g.update(self.open_record(t),t))
  self.assertFalse(g.update(self.open_record(1_020_000_000),1_020_000_001))
  self.assertTrue(g.update(self.open_record(1_030_000_000),1_030_000_000))
 def test_closed_feedback_blocks_but_model_can_close_after_open_confirmed(self):
  g=OpenStartGate(1_000_000_000)
  for t in (1_010_000_000,1_020_000_000,1_030_000_000):self.assertFalse(g.update(self.open_record(t,pos=0.),t))
  for t in (1_040_000_000,1_050_000_000):self.assertFalse(g.update(self.open_record(t,target=0.),t))
  self.assertTrue(g.update(self.open_record(1_060_000_000,target=0.),1_060_000_000))
  with self.assertRaisesRegex(ValueError,'timeout'):g.update(None,11_000_000_001)
 def test_future_or_stale_feedback_cannot_confirm(self):
  g=OpenStartGate(1_000_000_000);r=self.open_record(1_200_000_000)
  r['dh_query_ns']=1_200_000_001;self.assertFalse(g.update(r,1_200_000_001))
  r['dh_query_ns']=1_000_000_001;self.assertFalse(g.update(r,1_200_000_001))
 def test_startup_open_wire(self):
  class Socket:
   def sendto(self,data,path):self.data=data;self.path=path
  s=Socket();request_startup_open(s,'unused',1_000_000_000)
  self.assertEqual(struct.unpack('<Qq',s.data),(1_250_000_000,1000))
 def test_open_confirmation_resets_after_feedback_gap(self):
  g=OpenStartGate(1_000_000_000)
  for t in (1_010_000_000,1_020_000_000):self.assertFalse(g.update(self.open_record(t),t))
  self.assertFalse(g.update(self.open_record(1_400_000_000),1_400_000_000))
  self.assertEqual(g.count,1)
  self.assertFalse(g.update(self.open_record(1_390_000_000),1_400_000_001))
 def test_bounded_trial_duration(self):
  for value in ('10','30','60'):self.assertEqual(validate_trial_duration(value),float(value))
  for value in ('0','-1','61','nan','inf'):
   with self.assertRaises(ValueError):validate_trial_duration(value)
 def record(self,action=None):return dict(input_ns=1_000_000_000,command_authority=False,action_chunk_raw=np.tile([0,0,0,0,0,0,.5] if action is None else action,(60,1)).tolist())
 def test_seven_channels_and_horizon(self):
  a,i,raw=select_action(self.record(),1_100_000_000);self.assertEqual(i,3);self.assertEqual(a.shape,(7,));self.assertEqual(raw,.5)
 def test_expired_and_future(self):
  for now in (999_999_999,1_000_000_000+MAX_POLICY_AGE_NS+1):
   with self.assertRaises(ValueError):select_action(self.record(),now)
 def test_bad_dimensions_nonfinite_and_envelope(self):
  for chunk in (np.zeros((60,12)),np.full((60,7),np.nan),np.tile([7,0,0,0,0,0,0],(60,1))):
   r=self.record();r['action_chunk_raw']=chunk.tolist()
   with self.assertRaises(ValueError):select_action(r,1_000_000_000)
 def test_gripper_bounded_projection(self):
  for v,expected in ((-.01,0),(1.01,1),(-.02354,0),(1.025,1),(-1.,0),(2.,1)):
   a,_,raw=select_action(self.record([0,0,0,0,0,0,v]),1_000_000_000);self.assertEqual(a[6],expected);self.assertEqual(raw,v)
 def test_startup_mismatch_rejected_using_shared_jump_limit(self):
  np.testing.assert_array_equal(validate_initial_target([0]*7,[0]*6,.22),np.zeros(6))
  with self.assertRaisesRegex(ValueError,'J6'):
   validate_initial_target([0,0,0,0,0,-.674,1],[0]*6,.22)
  for limit in (0,-1,float('nan')):
   with self.assertRaises(ValueError):validate_initial_target([0]*7,[0]*6,limit)
 def test_measured_startup_seed(self):
  class Adapter:
   last_sequence=4
   def apply_joint_position(self,q):self.q=list(q);return True
  a=Adapter();self.assertEqual(seed_measured_startup(a,[.1]*6),4);self.assertEqual(a.q,[.1]*6)
  for q in ([0]*7,[float('nan')]*6):
   with self.assertRaises(ValueError):seed_measured_startup(a,q)
 def test_real_unix_dh_wire_and_arm_boundary(self):
  class Adapter:
   def apply_joint_position(self,arm,**kw):self.arm=list(arm);self.kw=kw;return True
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'dh';rx=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM);rx.bind(str(p));tx=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
   try:
    ad=Adapter();send_action(ad,tx,p,np.array([.1,.2,.3,.4,.5,.6,.75]),observation_ns=1_000_000_000,now_ns=1_010_000_000)
    self.assertEqual(struct.unpack('<Qq',rx.recv(16)),(1_250_000_000,1000));self.assertEqual(ad.arm,[.1,.2,.3,.4,.5,.6])
   finally:rx.close();tx.close()
 def test_failed_arm_publish_never_sends_dh(self):
  class Adapter:
   def apply_joint_position(self,*_,**kw):return False
  class DH:
   def sendto(self,*_):raise AssertionError('must not command DH after arm failure')
  with self.assertRaises(RuntimeError):send_action(Adapter(),DH(),'unused',np.zeros(7),observation_ns=1,now_ns=1)
class BinaryWireTests(unittest.TestCase):
 def test_regression_values_use_native_accepted_binary_targets(self):
  class Adapter:
   def apply_joint_position(self,*args,**kw):return True
  class Socket:
   def sendto(self,data,path):self.data=data
  for value,expected in [(0.,0),(.25,0),(.499,0),(.5,1000),(.76,1000),(.999,1000),(1.,1000)]:
   sock=Socket();target=send_action(Adapter(),sock,'unused',np.array([0]*6+[value]),observation_ns=1_000_000_000,now_ns=1_010_000_000)
   self.assertEqual(target,expected)
   self.assertEqual(struct.unpack('<Qq',sock.data),(1_250_000_000,expected))

if __name__=='__main__':unittest.main()
