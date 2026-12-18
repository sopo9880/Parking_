import unittest,numpy as np
from core import *
class NR(unittest.TestCase):
    def test_full(self):
        for w,h in [(97,65),(11,7),(243,179)]:
            a=np.zeros((h,w),np.uint8)
            for (l,t,r,b),(x,y,u,v) in tiles(w,h):
                self.assertTrue(0<=x<=l<r<=u<=w and 0<=y<=t<b<=v<=h);a[t:b,l:r]+=1
            self.assertTrue((a==1).all())
    def test_unique(self):
        cores=[k for k,c in tiles(120,80)]
        for x,y in ((0,0),(40,40),(80,39.9),(119.99,79.99)):self.assertEqual(sum(owns(c,x,y) for c in cores),1)
    def test_seam(self):
        self.assertTrue(seam([35,15,45,23],120,80));self.assertFalse(seam([39,20,40,25],120,80))
        self.assertTrue(seam([90,35,95,45],120,80))
    def test_constant(self):
        f=np.full((401,1233,3),97,np.uint8);self.assertTrue((lowpass(f)==97).all())
    def test_frequency(self):
        f=((np.indices((801,1600)).sum(0)%2)*255).astype(np.uint8)
        self.assertEqual(lowpass(f).shape,f.shape);self.assertLess(float(lowpass(f).std()),float(f.std())/2)
    def test_small(self):
        with self.assertRaises(ValueError):list(tiles(5,10))
if __name__=='__main__':unittest.main()

