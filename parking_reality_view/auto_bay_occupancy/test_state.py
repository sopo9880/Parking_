import unittest,numpy as np
from state_math import *
from stats import ratios
class Test(unittest.TestCase):
 def test_inside(self):
    s=score_h([[1,1],[3,1]],[[0,0,2,2]]);np.testing.assert_allclose(s,[1,np.exp(-2)])
 def test_empty(self):
    np.testing.assert_equal(score_h([[1,1]],[]),[0]);self.assertEqual(len(score_h([],[])),0)
 def test_sampling(self):
    a=np.arange(4).reshape(2,2,1);np.testing.assert_allclose(bilinear(a,[[-3,-1],[.5,.5],[3,3]]).ravel(),[0,1.5,3])
 def test_abstain(self):
    v={'H':np.array([.8,.4]),'M':np.array([.4,.1]),'F':np.array([.6,.25])};o=classify(v,dict.fromkeys(v,.5));np.testing.assert_equal(o['A'],[-1,0])
 def test_phantom(self):
    m=[[2,1,2],[1,4,3],[2,1,0]];z=ratios(m);self.assertEqual(z['empty']['tp'],2);self.assertEqual(z['empty']['precision'],.4);self.assertEqual(z['empty']['recall'],.4)
 def test_absent(self):
    self.assertIsNone(ratios([[0,0,0],[0,9,0],[0,1,0]])['empty']['precision'])
 def test_learning(self):
    x=np.array([[-2.],[-1.],[1.],[2.]]);y=np.array([0,0,1,1]);s=pred(x,train(x,y,np.ones(4)));np.testing.assert_array_equal(s>.5,y)
if __name__=='__main__':unittest.main()

