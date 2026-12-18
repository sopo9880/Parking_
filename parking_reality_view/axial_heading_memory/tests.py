import unittest
from axis import *
class A(unittest.TestCase):
 def test_static(self):self.assertFalse(np.isfinite(decide(np.zeros((6,2)),np.zeros(6))).any())
 def test_unobserved(self):self.assertFalse(np.isfinite(decide(np.ones((4,2)),np.full(4,np.nan))).any())
 def test_forward(self):
  x=np.stack([np.arange(8),np.zeros(8)],axis=1);self.assertTrue(np.cos(decide(x,np.zeros(8))[-1]).min()>.99)
 def test_backward_cold(self):
  x=np.stack([-np.arange(8),np.zeros(8)],axis=1);self.assertTrue(np.cos(decide(x,np.zeros(8))[-1]).max()<-.99)
 def test_reverse_after_forward(self):
  x=np.stack([np.r_[np.arange(10),8,7,6],np.zeros(13)],axis=1);z=decide(x,np.zeros(13))[-1];self.assertLess(cos(z[0]),-.99);self.assertGreater(cos(z[1]),.99);self.assertGreater(cos(z[2]),.99)
 def test_causal(self):
  rng=np.random.default_rng(82);x=rng.normal(size=(22,2));a=rng.uniform(0,pi,22);self.assertTrue(np.allclose(decide(x,a)[:12],decide(x[:12],a[:12]),equal_nan=True))
 def test_pi_invariance(self):
  x=np.stack([np.arange(12),np.zeros(12)],axis=1);a=np.linspace(.1,.5,12);z=decide(x,(a+pi)%pi);self.assertTrue(np.allclose(z,decide(x,a),equal_nan=True))
 def test_gap(self):self.assertEqual([z.tolist() for z in chunks(np.array([0,1,1,0,1,1]))],[[1,2],[4,5]])
 def test_other_solver(self):
  rng=np.random.default_rng(120);x=rng.normal(size=(80,2));a=rng.uniform(0,pi,80);a[::5]=np.nan
  y,z=decide(x,a),reference(x,a);self.assertTrue(np.array_equal(np.isfinite(y),np.isfinite(z)));self.assertTrue(np.all(np.cos((y-z)[np.isfinite(y)])>.999999))
