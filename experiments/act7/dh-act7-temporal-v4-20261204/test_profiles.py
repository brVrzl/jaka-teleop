import unittest
from temporal_policy import TemporalPolicy,profile_settings
from dh_act_boundary import PERIOD_NS,MAX_POLICY_AGE_NS
from test_temporal_policy import prediction

class Profiles(unittest.TestCase):
 def test_default_unchanged_and_unknown_rejected(self):
  self.assertEqual(profile_settings('standard'),{'max_source_horizon':59,'coefficient':.01})
  with self.assertRaises(ValueError):profile_settings('unknown')
 def test_short_profile_reaches_later_gripper_transition(self):
  p=TemporalPolicy(**profile_settings('short1s'));values=[];record=None
  for tick in range(90):
   now=1_000_000_000+tick*PERIOD_NS
   if tick%3==0:record=prediction(now,0.,1.,at=14)
   action,_,_,info=p.select(record,now);values.append(action[6])
   self.assertTrue(all(c['source_horizon']<=29 for c in info['contributors']))
  self.assertGreater(max(values),.5)
 def test_short_profile_does_not_extend_live_freshness(self):
  p=TemporalPolicy(**profile_settings('short1s'));r=prediction(1_000_000_000,0.,1.)
  p.select(r,1_000_000_000)
  with self.assertRaisesRegex(ValueError,'expired'):p.select(r,1_000_000_000+MAX_POLICY_AGE_NS+1)

if __name__=='__main__':unittest.main()
