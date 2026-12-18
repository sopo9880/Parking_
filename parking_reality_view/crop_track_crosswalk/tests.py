import unittest
from joins import *
class Test(unittest.TestCase):
 def test_unique(self):self.assertEqual(unique_inter([{1,2},{2,3}]),2)
 def test_no_obs(self):self.assertIsNone(unique_inter([]));self.assertIsNone(voting([]))
 def test_tie(self):self.assertIsNone(voting([{1,2}]*3))
 def test_vote(self):self.assertEqual(voting([{3},{3},{3},set()]),3);self.assertIsNone(voting([{3},{3},set()]))
 def test_only_one(self):self.assertIsNone(voting([{3}]))
 def test_time(self):
  idx={(1,3):[(2,4,7)],(1,6):[(8,4,7)]};self.assertEqual(options(idx,1,4,4,7),({2},{2}))
 def test_size(self):
  idx={(1,3):[(2,4,7),(6,12,23)]};self.assertEqual(options(idx,1,3,6,9),({2,6},{2}))
 def test_clip(self):
  z=makeindex([[2,14,50,-5,-3,30,12]]);self.assertEqual(z[2,50],[(14,25,9)])
 def test_leave_camera(self):
  rows=[[3,1,41,10,11],[3,2,91,19,20]];i={(1,41):[(8,10,11)],(2,91):[(9,19,20)]};q=infer(rows,i);self.assertEqual(q[3,1]['S'],9);self.assertEqual(q[3,2]['S'],8)
