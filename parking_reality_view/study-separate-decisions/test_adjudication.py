"""Focused checks for immutable count history and observation-based return."""
import unittest

from adjudicate import reversal,can_return,pause_inside


def box(x):
    return [x,54,x+30,74,.9,2]


class AdjudicationChecks(unittest.TestCase):
    def test_loss_return_requires_shared_and_later_observations(self):
        old=[(20,box(5)),(20.5,box(7)),(21,box(10))]
        arrival=[(20.5,box(7)),(21,box(10)),(21.5,box(12)),(22,box(15))]
        self.assertTrue(can_return("top_left",old,arrival,21))
        self.assertFalse(can_return("top_left",old,arrival[:3],21))
        self.assertFalse(can_return("top_left",old,[(t,box(45)) for t,_ in arrival],21))

    def test_reversal_changes_only_the_current_later_packet(self):
        opened={"id":"lost","sign":-1,"seen":10}
        before={"candidate":"lost","t":15,"delta":-1,"parent":None}
        ledger=[before.copy()]
        with self.assertRaises(ValueError):
            reversal(ledger,before,opened,20,"RETURN",21,"witness")
        self.assertTrue(reversal(ledger,before,opened,20,"RETURN",19.5,"witness"))
        self.assertFalse(reversal(ledger,before,opened,25,"RETURN"))
        self.assertEqual(ledger[0],before)
        self.assertEqual((ledger[1]["t"],ledger[1]["seen"],ledger[1]["delta"]),(20,19.5,1))

    def test_pause_requires_observed_motion_on_both_sides(self):
        stopped=[(i*.5,box(x)) for i,x in enumerate([2,6,10,10,10,10])]
        self.assertFalse(pause_inside(stopped))
        self.assertTrue(pause_inside(stopped+[(3.,box(14))]))


if __name__=="__main__":
    unittest.main()
