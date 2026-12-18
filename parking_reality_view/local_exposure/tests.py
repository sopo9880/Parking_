import unittest,numpy as np
from exposure import *
class T(unittest.TestCase):
 def test_expand(self):self.assertEqual(expand([[10,20,30,40]]).tolist(),[[0,10,40,50]])
 def test_ring(self):
  t=np.full((1,128,128,3),7,np.uint8);t[:,32:96,32:96]=240;self.assertTrue((ring(t)==7).all())
 def test_same(self):self.assertEqual(gains([17],[17]).tolist(),[1])
 def test_clip(self):self.assertEqual(gains([1],[255]).tolist(),[1.5])
 def test_inverse(self):
  a=np.full((1,2,2,3),80,np.uint8);b=a*2;c,d=change(a,b,np.full((1,3),2**.5));self.assertTrue(np.all(c==d))
 def test_static(self):self.assertFalse(pred(np.array([[1,0,2],[1,0,2]])).any())
 def test_median(self):self.assertFalse(pred(np.array([[0,0,0],[1,1,1]])).any())
 def test_direction(self):self.assertEqual(pred(np.array([[0,0,0],[1,0,-1]])).tolist(),[1,0,-1])
if __name__=='__main__':unittest.main()
