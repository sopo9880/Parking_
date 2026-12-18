import unittest
import numpy as np
from readback_core import *
class RB(unittest.TestCase):
    def test_inside(self):
        self.assertEqual(roi([5.1,6.9,9.2,10.0],(20,30)),(3,4,12,12))
    def test_edges(self):
        self.assertEqual(roi([0,0,10,8],(8,10)),(0,0,10,8));self.assertEqual(roi([70,80,90,99],(8,10)),(10,8,10,8))
    def test_unordered(self):
        with self.assertRaises(ValueError):roi([9,0,3,4],(10,10))
    def test_chunks(self):
        for n in range(15):
            idx=[i for l,r in slices(n,4) for i in range(l,r)];self.assertEqual(idx,list(range(n)))
    def test_balanced(self):
        for i in range(8):self.assertEqual({modes(i,r)[0] for r in range(3)},set('FRG'))
    def test_rebuild(self):
        a=np.zeros((17,25),np.uint8);a[4:10,7:14]=1;x,y,r,b=roi([7,4,14,10],a.shape)
        v=np.zeros_like(a);v[y:b,x:r]=a[y:b,x:r];self.assertTrue(np.array_equal(v,a))
if __name__=='__main__':unittest.main()

