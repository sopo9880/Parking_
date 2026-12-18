import unittest
from edge_math import *
class Check(unittest.TestCase):
 def test_sign(self):
    g=np.random.default_rng(121);a=g.normal(size=200);b=np.roll(a,-7);self.assertEqual(fit(a,b,32)[0],-7)
 def test_tie(self):
    self.assertEqual(fit(np.ones(180),np.ones(180),32),(0.,-1.,0.))
 def test_size(self):
    v=np.arange(143);self.assertEqual(pack(v).nbytes,35)
 def test_affine(self):
    a=np.arange(160,dtype=float);np.testing.assert_array_equal(pack(a),pack(a*2+15))
 def test_dense(self):
    g=np.random.default_rng(77);a=g.integers(0,180,(160,240),dtype=np.uint8);a[:15]=5;a[30:50]=26;a[:,140:146]=3;b=np.roll(a,(8,-12),axis=(0,1));z,n=solve(a,b);np.testing.assert_allclose(z['D'],[-12,8]);self.assertTrue(n==100)
 def test_alias(self):
    a=np.tile(np.array([41,89,170,33,98,215,10,200]*16,np.uint8),(160,1));self.assertTrue(np.array_equal(a,np.roll(a,16,axis=1)));z,_=solve(a,a);self.assertIsNone(z['G'])
if __name__=='__main__':unittest.main()

