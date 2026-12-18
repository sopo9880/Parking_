import unittest,numpy as np
from point import *
class Test(unittest.TestCase):
 def test_empty(self):self.assertIsNone(lower(np.zeros((0,0))))
 def test_pixel(self):self.assertEqual(lower(np.array([[1]]),3,7),[3.5,7.5])
 def test_rectangle(self):self.assertEqual(lower(np.ones((20,4))),[2.,19.]);self.assertEqual(boxpt([0,0,4,20]),[2,19])
 def test_translation(self):self.assertEqual(lower(np.ones((20,4)),13,19),[15.,38.])
 def test_empty_rows(self):
    a=np.zeros((10,10));a[5,4:7]=1;self.assertEqual(lower(a),[5.5,5.5])
 def test_two_components(self):
    a=np.zeros((7,13));a[4,0]=1;a[4,10]=1;self.assertEqual(lower(a),[5.5,4.5])
 def test_recompute(self):
    rng=np.random.default_rng(3)
    for n in range(1,32):
        a=rng.random((n,n+2))<.12
        for q in [.1,.2]:self.assertEqual(lower(a,3,1,q),ref_hist(a,3,1,q))
if __name__=='__main__':unittest.main()
