import unittest
from cv_math import *
class Ten(unittest.TestCase):
 def setUp(self):self.x=np.random.default_rng(3).integers(0,255,(100,201,3),np.uint8)
 def test_sizes(self):cw,l,u,p=dims(201);self.assertEqual((cw,l,u),(160,41,160));self.assertEqual(p,20)
 def test_center(self):c,off=frame(self.x,'C',0);self.assertTrue(np.array_equal(c,self.x[:,41:160]));self.assertEqual(off,41)
 def test_pad(self):a,x=frame(self.x,'P',0);b,y=frame(self.x,'C',1);p=y-x;self.assertTrue(np.array_equal(a[:,p:p+b.shape[1]],b));self.assertTrue((a[:,:p]==114).all())
 def test_shared(self):self.assertTrue(np.array_equal(frame(self.x,'C',0)[0],frame(self.x,'C',1)[0]));self.assertFalse(np.array_equal(frame(self.x,'K',0)[0],frame(self.x,'K',1)[0]))
 def test_move(self):self.assertEqual(globalize([[1,2,3,4]],7).tolist(),[[8,2,10,4]])
 def test_edges(self):b,e=prep_boxes([[19,0,21,2],[79,0,81,2],[49,0,51,2]],100,100,[0,0,100,100]);self.assertEqual(b.tolist(),[[20,0,21,2],[49,0,51,2]]);self.assertEqual(e.tolist(),[True,False])
 def test_empty(self):self.assertEqual(prep_boxes([],100,100,[0,0,100,100])[0].shape,(0,4))
if __name__=='__main__':unittest.main()

