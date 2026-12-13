import unittest

from anchors import fit, assignment
from points import assignments
from patch_loss import classify

R={1:[.5,.5,.2,.2],2:[.1,.1,.1,.1]}
A=[[.52,.5,.68,.7],[.1,.1,.2,.2]]


class OrderedTests(unittest.TestCase):
    def test_future_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Future'):fit([dict(t=3000)])
        with self.assertRaisesRegex(ValueError,'full'):fit([dict(t=0)])

    def test_map_uses_exactly_one_detection(self):
        self.assertEqual(assignment({'a':A},{'a':[A[0]]}),{'a':[[0,0]]})
        self.assertEqual(assignment({'a':[]},{'a':[A[0]]}),{'a':[]})
        with self.assertRaises(ValueError):assignment({'a':[]},{'x':[]})

    def test_multiplicity(self):
        box=[[0,0,.1,.1]]
        p={'a':[24,27],'b':[23,27]}
        result,near=assignments(box,p,'bottom12')
        self.assertEqual(set(result),{'a'})
        self.assertFalse(result['a']['sole'])
        self.assertEqual(near,{'a':1,'b':1})
        result,_=assignments(box,p,'center12')
        self.assertEqual(result,{})
        active,_=assignments(box,p,'contains')
        self.assertEqual(len(active),1)

    def test_no_assigned(self):
        self.assertEqual(assignments([],{'a':[9,20]},'bottom20'),({},{'a':0}))
        self.assertEqual(assignments(A,{},'center20'),({},{}))

    def test_maximize_count_before_distance(self):
        a=[[0,.0,.1,.1],[.02,0,.18,.1]]
        r,_=assignments(a,{'a':[7,27],'b':[31,27]},'bottom20')
        self.assertEqual((r['a']['index'],r['b']['index']),(0,1))

    def test_miss_reasons(self):
        s,r,g=classify({1,2},R,A,[A[0]],[(0,0)],{0:1,1:2})
        self.assertEqual((s['hit'],s['lost'],g),(1,1,{1}))
        self.assertEqual(r[2]['no_center_no_eligible_box'],1)
        _,r,_=classify({2},R,A[:1],[],[],{0:1})
        self.assertEqual(r[2]['no_representative_center'],1)
        _,r,_=classify({1},R,A,[[.55,.56,.60,.60]],[],{0:1,1:2})
        self.assertEqual(r[1]['unused_center_below_iou'],1)
        _,r,_=classify({1},R,[A[0],A[0]],[A[0]],[(1,0)],{0:1})
        self.assertEqual(r[1]['eligible_box_taken'],1)

    def test_adjacency_not_identity(self):
        # The anchor is in a different labeled region, although the current detection is nearby.
        patch={1:[.5,.5,.2,.2],2:[.7,.5,.2,.2]}
        _,r,_=classify({1},patch,[A[0],[.65,.51,.76,.69]],[[.64,.51,.75,.69]],[(1,0)],{0:1,1:2})
        self.assertEqual(r[1]['center_used_elsewhere'],1)



class Stability(unittest.TestCase):
    def test_repeat_not_extra_evidence(self):
        from stability import equal_weight
        def obs(loc,yes):
            return dict(value='OCCUPIED',local=loc,direct=yes,active=yes,sole_direct=yes,sole_active=yes)
        actual=equal_weight([obs('one',True)]*50+[obs('two',False)])
        self.assertEqual(actual['by_support']['direct']['macro_support'],.5)

    def test_multiple_anchors(self):
        from stability import count_changes
        r=count_changes([{1},{2},{1,2},set(),{1}])
        self.assertEqual((r['concurrent'],r['present_toggles'],r['changes_without_blank']),(1,2,1))
