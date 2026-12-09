"""Exercise the audited decision and preserve the previously frozen alternatives."""
import unittest
from unittest.mock import patch
import numpy as np

from corrected import Corrected,TracedAnonymous
from crossing import Evidence,Hold


def pair():
    car=np.array([10,20,50,50,.9,2],float)
    rival=car+np.array([80,0,80,0,0,0],float)
    return Hold(0.,1,Evidence(0.,car,np.array([40.,0.]),()),
                Evidence(0.,rival,np.array([-40.,0.]),()))


class ReleaseTests(unittest.TestCase):
    def test_while_approaching_both_routes_abstain(self):
        engine=Corrected(5)
        engine.holds["subject"]=pair()
        self.assertEqual(engine.exit_options("subject",.2,np.empty((0,6)),None,set()),[])
        self.assertEqual(engine.suspended_options("subject",pair(),.2,np.empty((0,6)),
                                                  set(),((),())),[])

    def test_disagreement_blocks_neither_route_from_overriding_the_other(self):
        engine=Corrected(5)
        engine.holds["subject"]=pair()
        dets=np.array([[50.,30,100,50,.9,2],[10.,30,40,50,.9,2]])
        with patch.object(TracedAnonymous,"exit_options",return_value=[(.16,0)]), patch.object(
                TracedAnonymous,"suspended_options",return_value=[(1,.9)]):
            self.assertEqual(engine.exit_options("subject",1.2,dets,None,set()),[])
            self.assertEqual(engine.suspended_options("subject",pair(),1.2,dets,set(),((),())),[])

    def test_separated_and_agreeing_routes_are_retained(self):
        engine=Corrected(5)
        engine.holds["subject"]=pair()
        dets=np.array([[50.,30,100,50,.9,2],[10.,30,40,50,.9,2]])
        with patch.object(TracedAnonymous,"exit_options",return_value=[(.16,0)]), patch.object(
                TracedAnonymous,"suspended_options",return_value=[(0,.9)]):
            self.assertEqual(engine.exit_options("subject",1.2,dets,None,set()),[(.16,0)])


if __name__=="__main__":
    unittest.main()
