import unittest,numpy as np
from vcl import *
class T(unittest.TestCase):
 def test_count(self):
  a=np.zeros((7,10),bool);a[1:3,2:6]=1;self.assertEqual(moments(a),[8,28,12,108,42,20])
 def test_rank(self):
  a=np.ones((4,20),bool);self.assertGreater(elong(moments(a)),2.2);self.assertAlmostEqual(elong(moments(a)),elong(moments(a.T)))
 def test_degenerate(self):self.assertIsNone(elong(moments(np.ones((1,12)))));self.assertIsNone(elong([0]*6))
 def test_diagonal(self):
  a=np.eye(30,dtype=bool)|np.eye(30,k=1,dtype=bool);self.assertGreater(elong(moments(a)),2.2);self.assertEqual(boxelong([0,0,30,30]),1)
 def test_methods(self):
  r=[[7,[0,0,3,9],moments(np.ones((6,6)))],[5,[1,1,2,2],[0]*6],[2,[1,1,2,2],[0]*6]];d=methods(r);self.assertEqual(d['S'],[1]);self.assertEqual(d['G'],[1]);self.assertEqual(d['W'],[0,1]);self.assertEqual(d['V'],[0,1,2])
 def test_matching(self):self.assertEqual(match([[0,0,4,4],[10,0,14,4]],[[10,0,14,4],[0,0,4,4]]),{0:1,1:0})
 def test_threshold(self):self.assertEqual(match([[0,0,2,1]],[[0,0,1,1]]),{0:0});self.assertFalse(match([[0,0,2.01,1]],[[0,0,1,1]]))
 def test_empty(self):self.assertFalse(match([],[[1,1,2,2]]));self.assertFalse(match([[1,1,2,2]],[]))
 def test_duplicate(self):self.assertEqual(len(match([[0,0,2,2]]*2,[[0,0,2,2]])),1)
if __name__=='__main__':unittest.main()

