import unittest,numpy as np
from handoff import *
class Test(unittest.TestCase):
 def test_cross(self):
    r=np.array([[[-4,1]],[[-2,1]],[[-1,1]],[[0,1]],[[2,1]],[[3,1]]],float);x,y,t=events(r,0,4);self.assertEqual((len(x),len(y),t),(1,1,{0:0}))
 def test_back(self):
    r=np.array([[[-2,1]],[[-1,1]],[[-2,1]]],float);x,y,t=events(r,0,4);self.assertEqual(t,{})
 def test_gap(self):
    r=np.array([[[-2,1]],[[0,1]],[[np.nan,np.nan]],[[0,1]],[[2,1]]]);self.assertFalse(events(r,0,4)[2])
 def test_direct(self):
    r=np.array([[[-4.,1]],[[4.,1]],[[3.,1]]]);self.assertEqual(events(r,0,4)[2],{0:0})
 def test_no_reuse(self):
    e=[(0,-1,0.,(1.,0.))];j=[(10,1,0.),(11,1,1.)];p,_,_=infer(e,j,4,'T');self.assertEqual(p,{0:0})
 def test_open(self):
    e=[(0,-1,0.,None)];j=[(101,1,0.)];self.assertEqual(infer(e,j,4,'T')[0],{})
 def test_symmetric(self):
    e=[(0,-1,-1.,(2.,0.)),(0,-1,1.,(2.,0.))];j=[(10,1,0.)];self.assertEqual(infer(e,j,4,'U')[0],{});self.assertEqual(infer(e,j,4,'T')[2],1)
if __name__=='__main__':unittest.main()

