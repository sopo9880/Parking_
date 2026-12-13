"""Tiny fabricated boxes only. No real video or field judgments."""
import unittest
import numpy as np

from witness import alternatives, assigned, endpoint
from witness_score import phase_record, witness_summary


def arr(*starts):
    return np.asarray([[x,0,x+.2,.2] for x in starts]).reshape(-1,4)


class Witness(unittest.TestCase):
    def test_competition(self):
        self.assertEqual(assigned(arr(.00,.04),arr(.04)),{1:0})
        self.assertEqual(assigned(arr(.15),arr(.8)),{})
        self.assertEqual(assigned(arr(),arr(.5)),{})

    def test_cardinality_beats_exact_match(self):
        self.assertEqual(assigned(arr(.10,.15),arr(.15,.20)),{0:0,1:1})

    def test_both_witnesses(self):
        a,b=arr(.01,.4),arr(.4,.7)
        result=endpoint(a,b,[a,a],[arr(.01,.4,.7),b])
        self.assertEqual(result,dict(direct=1,left=1,right=1,repeat_front=[1,1],
            repeat_other=[1,0],own=[2,2],other=[1,0]))
        self.assertEqual(endpoint(b,b,[b],[b])['own'],[])
        self.assertEqual(endpoint(arr(),arr(),[a],[b])['direct'],0)

    def test_existing_pair_competes_in_missing_frame(self):
        result=endpoint(arr(.0,.045),arr(.045),[arr(.0,.045)],[arr(.045)])
        self.assertEqual(result['direct'],1)
        self.assertEqual(result['other'],[0])

    def test_common_offset(self):
        got=alternatives([[1,2,1],[2,1,1]],[[1,3,1],[3,1,1]])
        self.assertEqual(got['synchronous'],[1,1])
        self.assertEqual(set(got['independent']),{0,1,2})
        self.assertEqual(len(got['independent']),8)

    def test_classification(self):
        got=phase_record([([1,0,-1],1),([-2,-1],-1),([1,2],0)])
        self.assertEqual((got['same_sign'],got['same_amount'],got['reference_sign_all']),(2,0,1))
        self.assertEqual((got['nominal_stable_wrong'],got['both_signs']),(1,1))

    def test_excess_direction_and_omitted_first_window(self):
        left=endpoint(arr(.1),arr(),[arr(.1)],[arr(.1)])
        none=endpoint(arr(),arr(),[arr()],[arr()])
        sample=dict(detail=[dict(witness=None),
           dict(witness=[left,none,none],offsets=dict(synchronous=[-1],by_stream=[[-1],[0],[0]]))])
        stats=witness_summary(sample,[(0,0,0)]*3,[0,0],1)
        self.assertEqual(stats['intervals']['all']['repeated_covers_abs_delta'],1)
        self.assertEqual(stats['boxes']['all']['persistent_around_both'],1)


if __name__=='__main__':unittest.main()
