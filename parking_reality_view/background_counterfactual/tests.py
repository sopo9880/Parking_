import unittest
from bg_math import *
class T(unittest.TestCase):
 def test_bounds(self):self.assertEqual(crop([-1.2,1.2,12.1,12.1],(10,10)),(0,1,10,10))
 def test_alive(self):self.assertTrue(available([0,0,2,2],np.full((2,2),15)))
 def test_unknown(self):self.assertFalse(available([0,0,0,0],np.zeros((2,2))))
 def test_excl(self):
  im=np.stack([np.full((2,2,3),100 if i<20 else 0,np.uint8) for i in range(35)]);bb=[[[0,0,1,1]]] * 20+[[]]*15;a,c,n,d=build(im,bb);self.assertEqual((a[0,0,0],c[0,0,0],n[0,0]),(100,0,15));self.assertEqual(c[1,1,0],100)
 def test_fallback(self):
  im=np.zeros((16,2,2,3),np.uint8);im[:10]=200;a,c,n,d=build(im,[[[0,0,2,2]]]*16);self.assertEqual(n.max(),0);self.assertTrue(np.array_equal(a,c))
 def test_iou(self):self.assertEqual(pair([[0,0,10,10]],[[0,0,5,10]])[0,0],.5)
 def test_distinct(self):self.assertEqual(count([[0,0,10,10]]*2,[[0,0,10,10]]),1)
 def test_empty(self):self.assertEqual(count([],[]),0)
if __name__=='__main__':unittest.main()
