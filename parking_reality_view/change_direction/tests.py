import unittest,numpy as np
from direction import *
class Test(unittest.TestCase):
 def test_bound(self):self.assertEqual(gate(np.array([.5,-.5,.499,-.499])).tolist(),[1,-1,0,0])
 def test_quotas(self):self.assertEqual(budget(np.array([4,2,1,0]),np.array([1,0,-1,-1])).tolist(),[1,0,-1,-1])
 def test_tie(self):self.assertEqual(budget(np.zeros(3),np.array([-1,0,1])).tolist(),[1,-1,0])
 def test_zero(self):self.assertFalse(budget(np.zeros(4),np.zeros(4)).any())
 def test_offset(self):
  v=np.array([[1,1,1],[2,2,2]]);d=andir(v,v,v);self.assertTrue((d['D']==1).all());self.assertFalse(d['K'].any())
 def test_one(self):
  v=np.array([[0,0,0],[1,0,-1]]);d=andir(v,v,v);self.assertEqual(d['K'].tolist(),[1,0,-1])
 def test_crossing(self):
  v=np.array([[-.1,.1,.2],[.1,-.1,.3]]);self.assertEqual(andir(v,v,v)['A'].tolist(),[1,-1,0])
 def test_reverse(self):
  v=np.array([[0,0,0,0],[0,2,-1,.1]]);self.assertTrue(np.array_equal(andir(v,v,v)['K'],-andir(v[::-1],v[::-1],v[::-1])['K']))
if __name__=='__main__':unittest.main()
