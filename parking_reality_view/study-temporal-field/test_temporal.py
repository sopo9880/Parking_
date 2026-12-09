"""Exercise optional assignment, causal clocks, and exact checkpoint resumption."""
import unittest

import numpy as np

from core import Frame,assignment,fit


SETTINGS={"window_stride_s":1.,"commit_lag_s":2.5,"max_gap_s":1.5}


def sequence(count):
    row=np.array([[10,10,20,20,.8,2.]],float)
    return [Frame(i/2,i,row,np.array([[15.,15.]]),np.array([15.]),np.zeros((1,24)),
                  np.zeros((1,2)),np.array([False]),i) for i in range(count)]


class GraphTests(unittest.TestCase):
    def test_global_assignment_can_reserve_competing_destinations(self):
        chosen=assignment([(0,10,.9),(0,11,.8),(1,10,.85)])
        self.assertEqual(set(chosen),{(0,11),(1,10)})

    def test_causal_publication_never_precedes_witness_and_is_one_to_one(self):
        ordered=sequence(31)
        links=[[]]+[[(i-1,i,.92,.91)] for i in range(1,len(ordered))]
        for mode in ("immediate","window","temporal"):
            result=fit(ordered,links,2,SETTINGS,mode)
            self.assertTrue(all(at>=ordered[b].t and b>a for a,b,at in result))
            self.assertEqual(len({a for a,_,_ in result}),len(result))
            self.assertEqual(len({b for _,b,_ in result}),len(result))

    def test_resume_equals_uninterrupted(self):
        ordered=sequence(151)
        links=[[]]+[[(i-1,i,.92,.91)] for i in range(1,len(ordered))]
        expected=fit(ordered,links,2,SETTINGS,"temporal")
        snapshot={}
        def interrupt(state):
            if state["frame"]==120:
                snapshot.update(frame=state["frame"],links=list(state["links"]),
                                committed_until=state["committed_until"])
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            fit(ordered,links,2,SETTINGS,"temporal",save_state=interrupt)
        self.assertEqual(fit(ordered,links,2,SETTINGS,"temporal",state=snapshot),expected)


if __name__=="__main__":
    unittest.main()
