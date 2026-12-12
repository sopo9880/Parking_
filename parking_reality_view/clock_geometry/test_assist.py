"""Small support invariants. No external annotations needed."""
from collections import Counter
import unittest

from assist import evidence
from assist_score import evaluate_location, summary


class Support(unittest.TestCase):
    def test_no_current_target(self):
        edges=[((1,4),(2,5)), ((1,7),(2,9))]
        self.assertEqual(evidence(1,[(1,4),(1,7)],edges),[])
        self.assertEqual(evidence(1,[(1,4),(1,7),(2,9)],edges),[[7,[(2,9)]]])

    def test_one_location_two_observers(self):
        edges=[((1,0),(2,0)),((2,0),(3,1)),((1,0),(3,1))]
        self.assertEqual(evidence(2,[(1,0),(3,1)],edges),[[0,[(1,0),(3,1)]]])

    def test_no_transitivity(self):
        self.assertEqual(evidence(1,[(3,1)],[((1,0),(2,0)),((2,0),(3,1))]),[])
        with self.assertRaises(ValueError):evidence(1,[],[((1,0),(1,1))])

    def test_no_double_credit(self):
        a=Counter()
        evaluate_location(a,1,True,True,None,True)
        evaluate_location(a,0,False,True,'same',False)
        evaluate_location(a,1,False,True,'unknown',False)
        evaluate_location(a,1,False,False,None,False)
        got=summary(a,[])
        self.assertEqual(a['extra_occupied'],1)
        self.assertEqual(got['extra_precision'],.5)
        self.assertEqual(got['recovered'],.5)
        self.assertEqual(got['union']['positive_coverage'],2/3)


if __name__=='__main__':unittest.main()
