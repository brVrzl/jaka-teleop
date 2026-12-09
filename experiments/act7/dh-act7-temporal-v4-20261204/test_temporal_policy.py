import unittest
import numpy as np
from temporal_policy import TemporalPolicy
from dh_act_boundary import select_action, PERIOD_NS, MAX_POLICY_AGE_NS


def prediction(stamp, before, after, at=14):
    chunk = np.zeros((60,7));chunk[:,6] = after;chunk[:at,6] = before
    return {'input_ns':stamp, 'command_authority':False,'action_chunk_raw':chunk.tolist()}


class TemporalTests(unittest.TestCase):
    def test_receding_gripper_transition_is_no_longer_discarded(self):
        for before,after in [(0.,1.),(1.,0.)]:
            p=TemporalPolicy();latest=[];fused=[];record=None
            for tick in range(90):
                now=1_000_000_000+tick*PERIOD_NS
                if tick%3==0:record=prediction(now,before,after)
                latest.append(select_action(record,now)[0][6])
                a,_,_,info=p.select(record,now);fused.append(a[6])
                self.assertFalse(info['fallback_used'])
            self.assertTrue(all(x==before for x in latest))
            self.assertTrue(any(abs(x-before)>.5 for x in fused))

    def test_live_timeout_stops_even_with_buffered_future(self):
        p=TemporalPolicy();r=prediction(1_000_000_000,0.,1.)
        p.select(r,1_000_000_000)
        with self.assertRaisesRegex(ValueError,'expired'):
            p.select(r,1_000_000_000+MAX_POLICY_AGE_NS+1)

    def test_duplicate_records_are_not_reweighted(self):
        p=TemporalPolicy();r=prediction(1_000_000_000,0.,1.)
        for tick in range(3):p.select(r,1_000_000_000+tick*PERIOD_NS)
        self.assertEqual(p.ensemble.stats()['predictions_added'],1)

    def test_absolute_tick_alignment_and_original_provenance(self):
        p=TemporalPolicy();r=prediction(1_000_000_000,0.,1.)
        r['action_chunk_raw'][4][0]=.123
        a,_,_,info=p.select(r,1_000_000_000+4*PERIOD_NS)
        self.assertAlmostEqual(a[0],.123)
        c=info['contributors'][0]
        self.assertEqual(c['source_horizon'],4)
        self.assertEqual(c['query_timestamp_ns'],r['input_ns'])

    def test_regressed_future_and_nonfinite_predictions_stop(self):
        p=TemporalPolicy();r=prediction(1_000_000_000,0.,1.)
        p.select(r,1_000_000_000)
        for bad in [prediction(999_999_999,0.,1.),prediction(1_100_000_001,0.,1.)]:
            with self.assertRaises(ValueError):p.select(bad,1_100_000_000)
        bad=prediction(1_100_000_000,0.,1.);bad['action_chunk_raw'][50][6]=float('nan')
        with self.assertRaises(ValueError):p.select(bad,1_100_000_000)

    def test_history_is_reset_between_trials(self):
        a=TemporalPolicy();a.select(prediction(1_000_000_000,0.,1.),1_000_000_000)
        b=TemporalPolicy();r=prediction(2_000_000_000,1.,0.)
        _,_,_,info=b.select(r,2_000_000_000)
        self.assertEqual(info['num_contributors'],1)

    def test_scheduler_jitter_does_not_consume_same_tick_twice(self):
        p=TemporalPolicy();r=prediction(1_000_000_000,0.,1.)
        a,*_=p.select(r,1_000_000_000)
        b,_,_,info=p.select(r,1_000_000_001)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(info['same_tick_reuse'])

if __name__=='__main__':unittest.main()
