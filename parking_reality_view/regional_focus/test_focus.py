import unittest
from focus import *
class T(unittest.TestCase):
 def setUp(self):self.im=np.random.default_rng(5).integers(0,255,(180,320,3),np.uint8)
 def test_identity(self):self.assertTrue(np.array_equal(altered(self.im,1)['N'],self.im))
 def test_side(self):
    for side in (0,1):
        x=altered(self.im,side)['B'];keep=slice(160,None) if side==0 else slice(None,160);self.assertTrue(np.array_equal(x[:,keep],self.im[:,keep]));self.assertFalse(np.array_equal(x,self.im))
 def test_gamma(self):self.assertTrue(np.array_equal(altered(self.im,0)['T'],np.rint(.55*self.im.astype(np.float32)).astype(np.uint8)))
 def test_flat(self):x=features(np.zeros_like(self.im));self.assertTrue(np.isfinite(x).all());self.assertEqual(x.shape,(5,2))
 def test_constant(self):
    x=features(self.im);self.assertTrue((x>0).all());self.assertEqual(sum(alarms(x,x)['R']),0)
 def test_strict(self):self.assertTrue(not any(alarms(.55*np.ones((5,2)),np.ones((5,2)))['A']));self.assertEqual(sum(alarms(.54*np.ones((5,2)),np.ones((5,2)))['W']),4)
 def test_quad(self):self.assertEqual(quad([[0,0,0,0],[5,4,5,4],[2,5,2,5],[5,5,5,5]],10,10).tolist(),[0,1,2,3]);self.assertEqual(quad([],2,2).size,0)
if __name__=='__main__':unittest.main()

