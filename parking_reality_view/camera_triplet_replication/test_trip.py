import unittest
from trip import nearest,triplets,sample
from crp_aggregate import calc
class Triple(unittest.TestCase):
 def test_tie(self):self.assertIsNone(nearest([0,120],60))
 def test_edges(self):self.assertEqual(nearest([0,80],100),80);self.assertEqual(nearest([0,80],-20),0)
 def test_empty(self):self.assertIsNone(nearest([],10))
 def test_all(self):self.assertEqual(triplets([[0,300],[60,360],[120,420]]),[(0,60,120),(300,360,420)])
 def test_span(self):self.assertFalse(triplets([[0],[120],[180]]))
 def test_ambiguous(self):self.assertFalse(triplets([[0],[60],[-60,60]]))
 def test_not_mutual(self):self.assertEqual(triplets([[0,61],[60],[60]]),[(61,60,60)])
 def test_duplicate(self):
    with self.assertRaises(ValueError):triplets([[0,0],[10],[12]])
 def test_midpoints(self):self.assertEqual(sample(list(range(8)),2),[2,6]);self.assertEqual(sample([2,9],24),[2,9]);self.assertEqual(sample([]),[])
 def test_grouped(self):
    v=dict(n=3,gt=10,pred=6,t50=5,t75=4,ae=4,exact=1,eligible=1,joint=0,complete=0);q=calc({'groups':{'1':{a:v for a in 'OMSJX'}}});self.assertEqual(q['total']['X']['f50'],10/16);self.assertEqual(q['criteria'],[False,True,False,True,True,False])

