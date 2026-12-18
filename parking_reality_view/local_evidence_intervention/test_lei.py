import unittest
from intervene import *
class Controls(unittest.TestCase):
 def test_empty(self):self.assertEqual(indices([]),[]);self.assertIsNone(masks(np.zeros((5,5),bool),np.zeros((5,5),bool)))
 def test_conf(self):self.assertEqual(indices([.3,.8,.25,.4]),[2,0,1])
 def test_ties(self):self.assertEqual(indices([.25,.25,.25]),[0,1])
 def test_no_room(self):self.assertIsNone(masks(np.ones((10,10),bool),np.ones((10,10),bool)))
 def test_same_area(self):
    a=np.zeros((54,82),bool);a[12:20,24:34]=1;a[13:15,21:40]=1;t,p,n=masks(a,a);self.assertEqual(n,0);self.assertEqual(t.sum(),p.sum());self.assertFalse(np.any(t&p));self.assertGreater(t.sum(),a.sum())
 def test_copy_not_rectangle(self):
    a=np.zeros((72,120),bool);a[12:24,30:35]=1;a[20:24,31:54]=1;t,p,_=masks(a,a)
    def crop(z):
       y,x=np.where(z);return z[y.min():y.max()+1,x.min():x.max()+1]
    np.testing.assert_array_equal(crop(t),crop(p))
 def test_edit_boundary(self):
    rng=np.random.default_rng(4);im=rng.integers(0,256,(54,64,3),dtype=np.uint8);a=np.zeros((54,64),np.uint8);a[10:23,18:33]=1;b=erase(im,a);self.assertTrue(np.array_equal(b[a==0],im[a==0]));self.assertTrue(np.any(b[a>0]!=im[a>0]))
 def test_iou(self):self.assertEqual(iou([0,0,3,3],[4,0,7,3]),0);self.assertAlmostEqual(iou([0,0,3,3],[1,0,4,3]),.5)
if __name__=='__main__':unittest.main()
