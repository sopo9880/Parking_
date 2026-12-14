"""Synthetic invariants only. No original media, judgments, or private paths needed."""
from collections import Counter
from itertools import product
import unittest
import numpy as np

from cars import CarCheck, counts, pairs
from partition_check import group_names, group_stats
from place_control import same_place
from site_control import rotate
from site_run import expression
from site_score import compared
from local_page import window
from witness import adjacency

ONE=[.1,.1,.25,.25]
TWO=[.6,.1,.85,.45]
CLIP=[.9,.8,1,.96]
BOUND=[0,0,.86,.96]
R=np.array([ONE,TWO])
RECT={1:np.array([0,0,.4,.4]),2:np.array([.6,.1,.25,.44])}


class TestObjectGrade(unittest.TestCase):
    def test_fixed_tp(self):
        c=CarCheck((BOUND,R),[ONE],[ONE,TWO,CLIP],RECT)
        t,flags=c.assess([0,1,2])
        self.assertEqual(t['found'],1)
        self.assertEqual(t['already_matched'],1)
        self.assertEqual(flags[2],'outside')
        self.assertEqual((t['tp'],t['submitted'],t['requested']),(2,3,3))
        self.assertEqual(counts(t)['fp'],1)
        self.assertEqual(c.support(2),'unique_miss')
        self.assertEqual(c.support(1),'unique_hit')

    def test_competing(self):
        c=CarCheck((BOUND,R),[],[TWO,TWO],RECT)
        t,_=c.assess([1,0])
        self.assertEqual((t['found'],t['competing']),(1,1))
        with self.assertRaises(ValueError):c.assess([1,1])

    def test_missing(self):
        c=CarCheck(None,[TWO],[ONE],RECT)
        v,_=c.assess([0])
        self.assertEqual(v['proposal_missing_file'],1)
        self.assertIsNone(counts(v)['precision'])
        self.assertIsNone(counts(v)['mae'])

    def test_zero_labels(self):
        c=CarCheck((BOUND,np.empty((0,4))),[],[ONE],RECT)
        t,_=c.assess([0])
        self.assertEqual(t['no_match'],1)
        self.assertIsNone(counts(t)['recall'])

    def test_equal_count_different_car(self):
        c=CarCheck((BOUND,R),[ONE,ONE],[],RECT)
        t,_=c.assess([])
        self.assertEqual((t['exact'],t['complete']),(1,0))

    def test_cardinality_over_highest_score(self):
        self.assertEqual(pairs(np.array([[1,.50],[.51,0.4]])),{0:1,1:0})


class TestUnion(unittest.TestCase):
    def setUp(self):
        self.items=[(1,0),(2,7),(3,6)]
        a,b,c=self.items
        self.graph=group_names(adjacency([1,2,3],[(a,b),(a,c),(b,c)]))

    def test_three_are_counted_once(self):
        pts=set(self.items)
        self.assertEqual(group_stats(pts,{77},{p:77 for p in pts},self.graph),(1,1,0,0,0,0,1))

    def test_missing_mapping_masks_count(self):
        # A new supporting source can affect post-hoc count while leaving the actual total unchanged.
        a,b,_=self.items
        old=group_stats({a},{20},{b:20},self.graph)
        new=group_stats({a,b},{20},{b:20},self.graph)
        self.assertEqual(old[:3],(1,0,1))
        self.assertEqual(new[:3],(1,1,0))

    def test_false_fusion_count(self):
        x,y,z=self.items
        self.assertEqual(group_stats(self.items,{30,31},{x:30,y:31,z:31},self.graph),(1,1,0,0,1,0,0))

    def test_missing_link(self):
        with self.assertRaises(ValueError):group_names({(1,1):{(1,8)}})
        a,b,c=self.items
        with self.assertRaises(ValueError):group_names({a:{b},b:{a,c},c:{b}})


class TestControl(unittest.TestCase):
    def test_exact_convolution(self):
        data={1:[(1,1),(0,0),(0,1)],2:[(1,1),(0,0)]}
        calc=same_place(data)
        dist=Counter()
        for i,j in product(range(3),range(2)):
            dist[int(i in (0,2))+int(j==0)]+=1
        np.testing.assert_allclose(calc['distribution'],[dist[t]/6 for t in range(3)])
        self.assertEqual(calc['with_evidence'],2)
        self.assertEqual(calc['mixed_places'],2)

    def test_rotations_same_columns(self):
        a=[[1,1],[1,1]]
        z=[[0,1],[1,0]]
        y=[[1,2],[2,1]]
        v=rotate(a,z,y)
        self.assertEqual(v['sum']['equal'],1)
        self.assertEqual(v['pooled']['higher'],1)
        self.assertEqual(v['camera_2']['actual_abs'],0)
        with self.assertRaises(ValueError):rotate(a,z[:1],y)

    def test_only_supplement(self):
        with self.assertRaises(ValueError):compared([2],[1],[2])

    def test_index_selector(self):
        f=list(range(0,36901,26))
        e=expression(f)
        self.assertEqual(e.count('eq('),len(f))
        limit=depth=0
        for c in e:
            depth+=int(c=='(')-int(c==')')
            limit=max(limit,depth)
        self.assertLess(limit,16)
        self.assertEqual(depth,0)
        for invalid in ([-1],[0,0],[3,2],['1'],[]):
            with self.assertRaises(ValueError):expression(invalid)

    def test_context_edges(self):
        for b in [ONE,TWO,CLIP,[0,0,1,1]]:
            x,y,s=window(b)
            self.assertGreaterEqual(min(x,y),0)
            self.assertLessEqual(x+s,216)
            self.assertLessEqual(y+s,122)
