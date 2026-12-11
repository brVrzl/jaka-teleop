import unittest
import numpy as np
from chunk_policy import CommittedChunkPolicy
from dh_act_boundary import PERIOD_NS,MAX_POLICY_AGE_NS

def rec(t,q=0.):
    a=np.tile([q,0,0,0,0,0,1.],(60,1))
    return {'input_ns':t,'command_authority':False,'action_chunk_raw':a.tolist()}

class Tests(unittest.TestCase):
 def test_future_points_are_consumed_despite_new_queries(self):
    p=CommittedChunkPolicy([1]*6);record=None;horizons=[];values=[]
    for tick in range(30):
        now=1_000_000_000+tick*PERIOD_NS
        if tick%3==0:
            record=rec(now);record['action_chunk_raw'][14:]=np.tile([0,0,0,0,0,0,0.],(46,1)).tolist()
        a,h,_,_=p.select(record,now);horizons.append(h);values.append(a[6])
    self.assertEqual(horizons[-1],29);self.assertEqual(values[14],0.)
 def test_handover_has_no_instant_target_jump(self):
    p=CommittedChunkPolicy([1]*6);p.select(rec(1_000_000_000),1_000_000_000)
    now=2_000_000_000;r=rec(now,.1);a,_,_,info=p.select(r,now)
    self.assertEqual(a[0],0.);self.assertEqual(info['bridge_alpha'],0.)
    middle=now+200_000_000
    a,_,_,info=p.select(rec(middle,.1),middle);self.assertAlmostEqual(a[0],.05)
    end=now+400_000_000
    a,_,_,_=p.select(rec(end,.1),end);self.assertAlmostEqual(a[0],.1)
 def test_no_motion_from_old_plan_when_live_inference_expires(self):
    p=CommittedChunkPolicy([1]*6);r=rec(1_000_000_000);p.select(r,1_000_000_000)
    with self.assertRaisesRegex(ValueError,'expired'):p.select(r,1_000_000_000+MAX_POLICY_AGE_NS+1)
 def test_large_discontinuity_stops_instead_of_jumping(self):
    p=CommittedChunkPolicy([1]*6);p.select(rec(1_000_000_000),1_000_000_000)
    with self.assertRaisesRegex(ValueError,'discontinuity'):p.select(rec(2_000_000_000,1.),2_000_000_000)
 def test_handover_samples_both_chunks_at_absolute_time(self):
    p=CommittedChunkPolicy([1]*6);p.select(rec(1_000_000_000),1_000_000_000)
    r=rec(2_000_000_000)
    for i,row in enumerate(r['action_chunk_raw']):row[0]=i*.001
    p.select(r,2_000_000_000)
    fresh=rec(2_400_000_000,.5)
    a,_,_,info=p.select(fresh,2_400_000_000)
    self.assertAlmostEqual(a[0],.012);self.assertEqual(info['incoming_horizon'],12)
 def test_future_regressed_or_nonfinite_input_rejected(self):
    p=CommittedChunkPolicy([1]*6);p.select(rec(1_000_000_000),1_000_000_000)
    for r in [rec(999_999_999),rec(1_100_000_001)]:
        with self.assertRaises(ValueError):p.select(r,1_100_000_000)
    r=rec(1_100_000_000);r['action_chunk_raw'][55][6]=float('nan')
    with self.assertRaises(ValueError):p.select(r,1_100_000_000)

if __name__=='__main__':unittest.main()
