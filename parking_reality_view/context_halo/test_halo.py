import unittest,numpy as np
from halo import *
class Test(unittest.TestCase):
    def test_partition(self):
        for w,h in [(97,65),(12,7)]:
            a=np.zeros((h,w),int)
            for (l,t,r,b),small,wide in crops(w,h):
                a[t:b,l:r]+=1
                self.assertTrue(wide[0]<=small[0]<=l<r<=small[2]<=wide[2])
                self.assertTrue(wide[1]<=small[1]<=t<b<=small[3]<=wide[3])
            self.assertTrue((a==1).all())
    def test_every_pixel(self):
        f=np.arange(97*61*3,dtype=np.int32).reshape(61,97,3)
        for _,small,wide in crops(97,61):
            l,t,r,b=wide;x,y,u,v=small;a=paired(f,small,wide,'C');g=paired(f,small,wide,'W')
            cx=np.clip(np.arange(l,r),x,u-1);cy=np.clip(np.arange(t,b),y,v-1)
            self.assertTrue(np.array_equal(a,f[cy[:,None],cx[None,:]]));self.assertTrue(np.array_equal(g,f[t:b,l:r]))
    def test_constant(self):
        f=np.full((65,99,3),23,dtype='uint8')
        for _,a,b in crops(99,65):self.assertTrue(np.array_equal(paired(f,a,b,'W'),paired(f,a,b,'C')))
    def test_ownership(self):
        self.assertFalse(owns((0,0,4,6),(3,3,5,5)));self.assertTrue(owns((4,0,8,6),(3,3,5,5)))
    def test_seam(self):
        self.assertTrue(seam((32,4,34,7),99,65));self.assertFalse(seam((33,4,41,7),99,65))
    def test_bad(self):
        with self.assertRaises(ValueError):list(crops(5,50))
if __name__=='__main__':unittest.main()

