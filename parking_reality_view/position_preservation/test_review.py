"""Small deterministic regressions. No photographs or local truth tables needed."""
import unittest
import numpy as np

from rate import protected
from peers import partition, group_contributions, temporal_control, label_relation
from recount import inside
from score_scale import restore
from evaluate import gate

A,B,C = (1,1),(2,1),(3,1)
GRAPH = {A:{B},B:{A}}


class Scoring(unittest.TestCase):
    def test_primary_not_reassigned(self):
        # A maximum reallocation could give two, but this proposal can only hit the existing car.
        r=protected(np.array([[1.,0,11,10]]),np.array([[0.,0,10,10]]),
                    np.array([[0.,0,10,10],[4.,0,14,10]]))
        self.assertEqual((r['tp'],r['maximum_tp'],r['duplicate'],r['joint']),(1,2,1,0))

    def test_no_prediction(self):
        x=np.empty((0,4))
        self.assertEqual(protected(x,x,x)['joint'],1)
        self.assertEqual(protected(x,np.ones((1,4))*[0,0,4,4],x)['unmatched_add'],1)

    def test_fill_gap(self):
        b=np.array([[0.,0,10,10],[18.,0,28,10]])
        r=protected(b[:1],b[1:],b)
        self.assertEqual((r['correct_add'], r['joint'], r['duplicate']),(1,1,0))

    def test_boundary(self):
        self.assertTrue(inside([0,0,.5,1],[.25,0,.75,1]))
        self.assertFalse(inside([0,0,.5,1],[.25,0,.75,1],True))

    def test_return_to_native(self):
        prediction=[36.,27.,360.,270.,.7,2]
        x={'key':'x','frame':[prediction],'evidence':{'additions':[{'box':prediction}]}}
        result=restore(x)
        self.assertAlmostEqual(result['native'][0,2],1000)
        self.assertAlmostEqual(result['evidence']['additions'][0]['box'][1],75)
        self.assertEqual(result['native'][0,4],.7)
        self.assertEqual(prediction[2],360.)

    def test_no_field_if_control_larger(self):
        def record(n):
            return dict(absolute=10-n,positions=dict(extra=10,extra_hit=n,joint=1,f1=n/12))
        s={k:record(n) for k,n in zip('ABCD',[0,10,9,10])}
        r=dict(mapped=s['A'],account={'exact_locations':1})
        row={'all':r,'both':r}
        verdict=gate(dict(cnr_center=s,epfl_all=s),dict(A=row,C=row))
        self.assertFalse(verdict['extension_allowed'])


class MultipleCameras(unittest.TestCase):
    def test_witness_never_adds_when_already_counted(self):
        z=group_contributions({A},{B},GRAPH,{A:7,B:7},{7})
        self.assertEqual((z['formed_new'],z['joined_reference']),(0,1))

    def test_new_pair_counts_once(self):
        z=group_contributions({C},{A,B},GRAPH,{A:7,B:7,C:9},{7,9})
        self.assertEqual((z['formed_new'],z['newly_covered']),(1,1))

    def test_duplicate_and_unknown(self):
        z=group_contributions({A},{B,C},{},{A:7,B:7},{7})
        self.assertEqual((z['formed_new'],z['already_seen'],z['unmapped']),(2,1,1))

    def test_do_not_chain(self):
        with self.assertRaises(AssertionError):
            partition({A,B,C},{A:{B},B:{A,C},C:{B}})

    def test_missing_mapping_not_counted_as_confirmed(self):
        self.assertEqual(label_relation(None,None),'unverified')
        self.assertEqual(label_relation(7,5),'different')

    def test_direct_new_label_is_not_new_count(self):
        z=group_contributions({A},{B},GRAPH,{B:7},{7})
        self.assertEqual((z['now_mapped'],z['formed_new']),(1,0))

    def test_other_day_control_same_target(self):
        views=(1,2,3)
        group=[(views,1,{1:(1,1,0)}, {B},{A}), (views,2,{}, {C},set()),
               (views,2,{}, {A,B},set())]
        z=temporal_control(group,{views:GRAPH})
        self.assertEqual((z['matched_fraction'],z['other_day_fraction']),(1.,.5))


if __name__=='__main__':
    unittest.main()
