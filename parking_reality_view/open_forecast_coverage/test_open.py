import unittest,numpy as np
from open_math import *
class Tests(unittest.TestCase):
 def test_strict(self):self.assertEqual(gates(np.array([20,25,30])),(True,True))
 def test_flex(self):self.assertEqual(gates(np.array([20,21,22,23,26,28])),(False,True))
 def test_short(self):self.assertEqual(gates(np.array([20,21,22,23,24,25])),(False,False))
 def test_const(self):
    t=np.array([0,2,3,5,7,10]);x=np.column_stack((t*1.,t*.5));out=future_operator(tuple(t-10))@(x-x[-1]);self.assertTrue(np.allclose(out,[10.,5.]))
 def test_clip(self):self.assertIsNone(proxy(np.arange(11),np.zeros((11,2))))
 def test_interp(self):
    t=np.array([0,1,3,6,8,10]);x=np.column_stack((t,np.zeros_like(t)));f,a,R,s=proxy(t,x);self.assertTrue(np.allclose(a,[10,0]));self.assertAlmostEqual(f[-1],6/11)
if __name__=='__main__':unittest.main()
