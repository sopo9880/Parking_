import unittest,numpy as np
from appearance import feature,profiles,corroborate
class Test(unittest.TestCase):
    def test_illumination(self):
        a=np.arange(100,dtype=np.uint8).reshape(10,10);bb=[.2,.2,.8,.8]
        # uint8 interpolation rounds; exact additive invariance is not promised.
        self.assertLessEqual(np.max(np.abs(feature(a,bb)-feature(a+10,bb))),.25)
    def test_const(self):self.assertTrue(np.all(feature(np.zeros((15,20),np.uint8),[0,0,1,1])==0))
    def test_shape(self):self.assertEqual(feature(np.full((15,20),60,np.uint8),[0,0,1,1]).shape,(96,))
    def test_range(self):
        a=np.random.default_rng(5).integers(0,256,size=(40,40),dtype=np.uint8);v=feature(a,[0,0,1,1]);self.assertTrue(np.max(np.abs(v))<=3)
    def test_few(self):self.assertFalse(corroborate(np.zeros(4),[np.zeros((2,4)),np.ones((5,4))])[0])
    def test_equal(self):self.assertFalse(corroborate(np.zeros(4),[np.zeros((3,4)),np.zeros((3,4))])[0])
    def test_empty(self):self.assertTrue(corroborate(np.zeros(4),[np.zeros((3,4)),np.ones((3,4))])[0])
    def test_daily(self):
        x=np.array([[1],[2],[3],[4],[5]],np.float32);p=profiles(x,np.array([0,0,1,1,1]),['a','a','a','b','b'])
        self.assertEqual(p[0].tolist(),[[1.5]]);self.assertEqual(p[1].tolist(),[[4.5]])
if __name__=='__main__':unittest.main()
