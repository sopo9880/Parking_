import unittest,numpy as np
from mix import mix
class Test(unittest.TestCase):
    def setUp(self):
        self.r=np.full((15,15,3),80,np.uint8);self.s=np.full_like(self.r,100);self.m=np.ones((15,15),bool)
    def mix(self,k):return mix(self.r,self.s,self.m,k)[0]
    def test_hard(self):self.assertTrue((self.mix('H0')==100).all())
    def test_alignment(self):self.assertTrue((self.mix('H1')==80).all())
    def test_both(self):self.assertTrue((self.mix('F1')==80).all())
    def test_feather(self):a=self.mix('F0');self.assertTrue(80<a[0,5,0]<100);self.assertEqual(a[7,7,0],100)
    def test_hole(self):self.m[7,7]=False;a=self.mix('F0');self.assertEqual(a[7,7,0],80);self.assertLess(a[7,8,0],100)
    def test_identical(self):self.s[:]=self.r;self.assertTrue(np.array_equal(self.mix('F0'),self.r))
    def test_wrong(self):
        with self.assertRaises(ValueError):self.mix('X')
    def test_empty(self):
        self.m[:]=False
        with self.assertRaises(ValueError):self.mix('H0')
if __name__=='__main__':unittest.main()

