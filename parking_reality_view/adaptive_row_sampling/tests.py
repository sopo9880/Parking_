import unittest,math
from warp import *
class T(unittest.TestCase):
 def test_ends(self):
  for b in [-1.4,0.,1.4]:np.testing.assert_allclose(forward(np.array([0.,1.]),b),[0.,1.],atol=1e-12)
 def test_inverse(self):
  y=np.linspace(0,1,1001)
  for b in [-np.log(4),0.,np.log(4)]:np.testing.assert_allclose(inverse(forward(y,b),b),y,atol=1e-12)
 def test_order(self):
  for b in [-1.3,0,1.3]:self.assertTrue(np.all(np.diff(forward(np.linspace(0,1,1024),b))>0))
 def test_top_heavy(self):self.assertGreater(forward(.5,1.),.5);self.assertLess(forward(.5,-1.),.5)
 def test_no_calibration(self):self.assertEqual(fit([]),(0.,0,0))
 def test_constant_height(self):
  boxes=[[0,20+i*85,10,50+i*85]for i in range(8)for _ in range(6)];self.assertAlmostEqual(fit([boxes])[0],0.)
 def test_horizontal(self):
  y=np.arange(45,dtype=np.uint8);im=np.tile(y[None,:,None],(40,1,3));np.testing.assert_array_equal(prepare(im,.7),im)
 def test_identity_bits(self):
  mask=np.arange(60).reshape(1,6,10)%2;b=np.array([[2.,1.,7.,5.]]);x,m=restore(b,mask,6,0);np.testing.assert_array_equal(m,mask);np.testing.assert_allclose(x,b)
 def test_restore_boxes(self):
  b=np.array([[4.,150.,11.,510.]]);z=np.log(3);bo=b.copy();bo[:,[1,3]]=720*forward(bo[:,[1,3]]/720,z);raw,_=restore(bo,np.zeros((1,720,12)),720,z);np.testing.assert_allclose(raw,b,atol=1e-9)

