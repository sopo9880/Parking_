"""Regression checks for evidence-based exits and causal re-identification."""
import unittest
from lifecycle import Lifecycle
from stress import make_scenario,process,score


class LifecycleTests(unittest.TestCase):
    def verify(self,scenario,gap,method="F"):
        frames,truth,links,graph,structure,focus,missing,departure=make_scenario(scenario,gap)
        output,events,_=process(method,frames,graph,structure)
        return score(output,events,truth,links,focus,missing,departure)

    def test_parked_timeout_does_not_explain_exit(self):
        stats=self.verify("parked_departure_unobserved",4)
        self.assertIsNone(stats["confirmed_fov_exit_delay_s"])
        self.assertEqual(stats["ghost_duration_s"],2.)

    def test_outward_edge_support_confirms_panel_exit(self):
        stats=self.verify("edge_exit",4)
        self.assertEqual(stats["confirmed_fov_exit_delay_s"],1.5)
        self.assertEqual(stats["ghost_duration_s"],0.)

    def test_reappearance_restores_clear_parked_identity(self):
        stats=self.verify("rekey_parked",16)
        self.assertEqual(stats["id_switches"],0)
        self.assertEqual(stats["wrong_merges"],0)

    def test_similar_crossing_does_not_force_identity(self):
        self.assertEqual(self.verify("crossing",16)["wrong_merges"],0)

    def test_prefix_is_unchanged_when_later_frames_are_added(self):
        frames,_,_,graph,structure,*_=make_scenario("moving_cover",16)
        preview,transitions,_=process("F",frames[:20],graph,structure)
        whole,every,_=process("F",frames,graph,structure)
        self.assertEqual(whole[:20],preview)
        self.assertEqual([e for e in every if e["frame"]<20],transitions)

    def test_detector_clock_order(self):
        engine=Lifecycle("F")
        engine.step(0,[])
        with self.assertRaises(ValueError):engine.step(0,[])


if __name__=="__main__":
    unittest.main()
