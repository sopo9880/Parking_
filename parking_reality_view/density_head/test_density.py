import unittest,numpy as np
from density_math import values,hist,valid,fit,pred,prior
class Tests(unittest.TestCase):
    def test_corners(self):
        a,xy=values([[0,0,0,0],[160,90,160,90],[10,10,10,10]],(90,160));self.assertEqual(a[8,15],1);self.assertEqual(a[1,1],1);self.assertTrue(np.array_equal(a,hist(xy,(90,160))))
    def test_missing_region(self):self.assertFalse(valid((90,160),[2,2,2,2]).any())
    def test_full_cell(self):self.assertEqual(valid((90,160),[10,10,20,10]).sum(),2)
    def test_prior(self):self.assertTrue(np.array_equal(prior(np.array([4.,0]),np.array([2,0])),[2.,2.]))
    def test_constant(self):
        x=np.ones((10,3));self.assertTrue(np.allclose(pred(x,fit(x,np.repeat(2,10))),2))
    def test_lower(self):
        x=np.arange(30.).reshape(10,3);v=pred(np.array([[-100,-100,-100]]),fit(x,np.arange(10)));self.assertEqual(v[0],0.)
if __name__=='__main__':unittest.main()
