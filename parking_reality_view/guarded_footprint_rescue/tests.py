import unittest
from rescue import *
class T(unittest.TestCase):
 def test_iou(self):
  a=iou([[0,0,10,10]],[[5,0,15,10],[10,10,15,15]]);np.testing.assert_allclose(a,[[1/3,0]])
 def test_empty(self):self.assertEqual(iou([],[]).shape,(0,0));self.assertEqual(match(np.zeros((2,0)),.5),{})
 def test_distinct(self):
  a=match(np.array([[.51,1.],[.49,.51]]),.5);self.assertEqual(a,{0:0,1:1})
 def test_duplicate(self):
  y=[[0,0,10,10]];v=choose(y,y,y);self.assertEqual(v['A'],[])
 def test_rescue(self):
  a=choose([],[[0,0,10,10],[20,20,30,30]],[[20,20,30,30]]);self.assertEqual(a,{'A':[0,1],'D':[1],'X':[0]})
 def test_witness_once(self):
  a=choose([],[[0,0,10,10],[1,1,11,11]],[[0,0,10,10]]);self.assertEqual(len(a['D']),1)
 def test_oldpriority(self):
  y,h=extra(np.array([[.6,.55]]),np.array([[.9,.7]]),[0],.5);self.assertEqual(y,{0:0});self.assertEqual(h,{0:1})
 def test_no_duplicate_credit(self):
  y,h=extra(np.array([[.7]]),np.array([[.9]]),[0],.5);self.assertFalse(h);self.assertTrue(y)
 def test_no_prior(self):
  y,h=extra(np.zeros((0,1)),np.array([[.8]]),[0],.75);self.assertEqual(h,{0:0})

