import unittest,numpy as np
from light import *
class Test(unittest.TestCase):
 def test_gamma(self):
    a=np.arange(256,dtype=np.uint8).reshape(16,16);b=gamma(a);self.assertEqual(b[0,0],0);self.assertEqual(b[-1,-1],255);self.assertTrue(np.all(b>=a));self.assertTrue(np.all(np.diff(b.ravel().astype(int))>=0))
 def test_weights(self):
    np.testing.assert_array_equal(weight(np.array([0,30,70,110,255],np.uint8)),[1,1,.5,0,0])
 def test_shape(self):
    a=np.random.default_rng(483).integers(0,256,(71,127,3),dtype=np.uint8);arms,gate=conditions(a);self.assertEqual(set(arms),set('OGCS'));self.assertTrue(all(x.shape==a.shape and x.dtype==a.dtype for x in arms.values()))
 def test_dark(self):
    a=np.full((48,64,3),40,np.uint8);self.assertTrue(conditions(a)[1])
 def test_bright(self):
    a=np.full((48,64,3),190,np.uint8);self.assertFalse(conditions(a)[1])
 def test_identity(self):
    a=np.random.default_rng(50).integers(0,256,(48,64,3),dtype=np.uint8);b=a.copy();res,_=conditions(a);self.assertTrue(np.array_equal(res['O'],b));self.assertTrue(np.array_equal(a,b))
 def test_exact_cut(self):
    a=np.full((48,64,3),75,np.uint8);self.assertFalse(conditions(a)[1])
if __name__=='__main__':unittest.main()

